"""Run Jin's pinned Encoder against its original-text control on Team 5 VAL/DEV."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from urllib.request import urlopen


UPSTREAM = "86df0e8e84b1f37eb092a47295014d717fe41f50"
ALINA = "775b4fb69e60f260fb1cf421e0f88a7445f0d3e8"
MODEL = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
BLOBS = {
    "encoder.py": "9c102f113579c632846cb226189ce2a8a93e8cf3",
    "data_adapter.py": "a6d99e1404b4405885b8a04859711de9a598ca85",
    "runtime.py": "f0b567737cddbc8e13ab6b37eccaf6a9b168c5d7",
    "starter.py": "20abb432650f1a381f09d4c07587f24ad8ab9ad0",
}
METHODS = ("llmrec_encoder", "original_text_cbf")
FIELDS = ("method", "user_id", "relevant_count", "ndcg_at_10")
TEACHING_REPLAY = """
import sys
sys.path.insert(0, sys.argv.pop(1))
import encoder

class FixedReplies:
    metadata = {"fixture": "deterministic teaching replies"}
    def __init__(self, *args):
        pass
    def generate(self, prompt, max_new_tokens):
        assert max_new_tokens == 160
        return {"text": "" if len(prompt) % 5 == 0 else "Asset category and sector information"}

encoder.LocalGenerator = FixedReplies
encoder.main()
"""


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def download(url):
    with urlopen(url, timeout=60) as response:
        return response.read()


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one upstream occurrence of {old!r}")
    return source.replace(old, new)


def prepare_sources(root, supplied, frozen):
    pristine, adapted = root / "pristine", root / "adapted"
    for folder in (pristine, adapted):
        folder.mkdir(parents=True, exist_ok=True)
    for name, expected in BLOBS.items():
        relative = "far-trans" if name == "starter.py" else "far-trans-llm"
        data = (supplied / name).read_bytes() if supplied else download(
            f"https://raw.githubusercontent.com/dryjins/RecSys-LLMs/{UPSTREAM}/project/{relative}/{name}"
        )
        git_blob = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
        if git_blob != expected:
            raise ValueError(f"Unexpected upstream blob for {name}: {git_blob}")
        (pristine / name).write_bytes(data)
        if name == "data_adapter.py":
            arguments = b"    parser.add_argument('--candidate-count'"
            data = replace_once(
                data, arguments,
                b"    parser.add_argument('--users-file', type=Path)\n" + arguments,
            )
            data = replace_once(
                data,
                b"    users = starter.select_users(profiles, history, 'warm', args.max_users, None)",
                b"    users = starter.select_users(profiles, history, 'warm', args.max_users, args.users_file)\n"
                b"    if not users or any(not history.get(uid) or uid not in profiles for uid in users):\n"
                b"        raise ValueError('Frozen user list must contain only warm, profiled users')",
            )
        elif name == "runtime.py":
            data = replace_once(data, b"torch.bfloat16 if", b"torch.float16 if")
        elif name == "starter.py":
            if sha256(data) != frozen["starter"]["upstream_sha256"]:
                raise ValueError("Upstream starter differs from the team snapshot")
            data += b"\n"
            if sha256(data) != frozen["starter"]["sha256"]:
                raise ValueError("Expected frozen starter hash after restoring final LF")
        (adapted / name).write_bytes(data)
    return pristine, adapted


def command(args, source, out, window, users=None):
    cli = [
        "--starter-dir", str(source), "--data-dir", str(args.data),
        "--output-dir", str(out), "--cutoff", window["cutoff"],
        "--horizon-days", str(window["horizon_days"]), "--max-users", str(window["users"]),
        "--candidate-count", "50", "--model", MODEL, "--revision", REVISION,
        "--on-invalid", "fallback",
    ]
    if users is not None:
        cli.extend(["--users-file", str(users)])
    return cli


def subprocess_run(command_line):
    subprocess.run(command_line, check=True, env=dict(os.environ, PYTHONHASHSEED="42"))


def run_native(args, source, out, window, users=None, *, replay=False):
    cli = command(args, source, out, window, users)
    start = time.perf_counter()
    if replay:
        subprocess_run([sys.executable, "-c", TEACHING_REPLAY, str(source), *cli])
    else:
        subprocess_run([
            sys.executable, str(source / "encoder.py"), *cli, "--device", "cuda", "--allow-download",
        ])
    return time.perf_counter() - start


def validate_teaching(args, pristine, adapted, *, require_fallback=True):
    test = args.out / "teaching"
    status = test / "equivalence.json"
    if status.exists():
        return json.loads(status.read_bytes())
    teaching = {"cutoff": "2021-06-01", "horizon_days": 30, "users": 100}
    native, wrapped = test / "native", test / "wrapped"
    for folder in (native, wrapped):
        if folder.exists():
            shutil.rmtree(folder)
    run_native(args, pristine, native, teaching, replay=True)
    before = json.loads((native / "run_manifest.json").read_bytes())
    users = test / "users.txt"
    users.write_bytes(("\n".join(before["users"]) + "\n").encode())
    run_native(args, adapted, wrapped, teaching, users, replay=True)
    matches = ("encoder_prompts.jsonl", "predictions.csv", "per_user.json", "metrics.json")
    hashes = {}
    for filename in matches:
        expected = (native / filename).read_bytes()
        if expected != (wrapped / filename).read_bytes():
            raise ValueError(f"Teaching outputs differ: {filename}")
        hashes[filename] = sha256(expected.replace(b"\r\n", b"\n"))
    after = json.loads((wrapped / "run_manifest.json").read_bytes())
    before.pop("runtime")
    after.pop("runtime")
    if before != after or (require_fallback and not before["failures"]):
        raise ValueError("Teaching manifests or fallback records differ")
    result = {"status": "passed", "used_real_model": False, "users": len(before["users"]),
              "fallbacks": len(before["failures"]), "normalized_sha256": hashes}
    write_json(status, result)
    return result


def verify_manifest(raw, window, settings, users, frozen):
    manifest = json.loads((raw / "run_manifest.json").read_bytes())
    runtime = manifest["runtime"]
    required = {"cutoff": settings["cutoff"], "end_exclusive": settings["end_exclusive"],
                "users": users, "data_sha256": frozen["source_csv_sha256"], "candidate_count": 50}
    if any(manifest[k] != expected for k, expected in required.items()):
        raise ValueError(f"{window}: run differs from Team 5 protocol")
    if (runtime["model"], runtime["requested_revision"], runtime["dtype"], runtime["invalid_policy"]) != (
        MODEL, REVISION, "torch.float16", "fallback"
    ) or runtime["resolved_revision"] not in (None, REVISION):
        raise ValueError(f"{window}: unexpected model settings")
    if runtime["asset_count"] != settings["eligible_assets"] or (
        runtime["new_calls"] + runtime["cache_hits"] != settings["eligible_assets"]
    ):
        raise ValueError(f"{window}: unexpected asset or generation count")
    return manifest


def write_outputs(raw, out, window, team, reference):
    users, eligible = reference
    sys.path.insert(0, str(team / "scripts"))
    from validate_predictions import validate
    records = json.loads((raw / "per_user.json").read_bytes())
    out.mkdir(parents=True, exist_ok=True)
    rankings = {method: [] for method in METHODS}
    with (raw / "predictions.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            if row["method"] in rankings:
                rankings[row["method"]].append(row)
    validation = {}
    with (out / "predictions.csv").open("w", encoding="utf-8", newline="") as combined:
        cols = ("method", "user_id", "rank", "ISIN")
        both = csv.DictWriter(combined, cols, lineterminator="\n")
        both.writeheader()
        for method, rows in rankings.items():
            target = out / method
            target.mkdir(exist_ok=True)
            path = target / "predictions.csv"
            with path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, cols, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            validation[method] = validate(path, users, eligible, method)
            both.writerows(rows)
    selected = [r for r in records if r["method"] in METHODS]
    with (out / "per_user.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(selected)
    write_json(out / "validation.json", validation)
    return selected


def read_reference(team, old, window, method):
    relative = f"{window}/{method}/per_user.csv"
    if method == "repeat_ppr_cap10":
        data = (team / "outputs" / window / "repeat_ppr_cap/per_user.csv").read_bytes()
    elif old is not None:
        data = (old / relative).read_bytes()
    else:
        data = download(
            "https://raw.githubusercontent.com/alinadmitrakova10/far-trans-llm4rec/"
            f"{ALINA}/final/team_members/alina/results/{relative}"
        )
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def bootstrap(delta):
    import numpy as np
    rng = np.random.default_rng(42)
    values = np.asarray(delta)
    means = values[rng.integers(len(values), size=(1000, len(values)))].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975]).tolist()
    return {"delta": math.fsum(delta) / len(delta), "lo": low, "hi": high}


def compare(records, team, old, window, users, buyers):
    scores = {m: [r for r in records if r["method"] == m] for m in METHODS}
    for method in ("qwen_knn", "tfidf_knn", "repeat_ppr_cap10"):
        scores[method] = read_reference(team, old, window, method)
    relevant = [int(r["relevant_count"]) for r in scores[METHODS[0]]]
    keep = [i for i, count in enumerate(relevant) if count]
    if len(keep) != buyers:
        raise ValueError(f"{window}: unexpected number of purchasing users")
    metrics, vectors = {}, {}
    for method, rows in scores.items():
        if [r["user_id"] for r in rows] != users or [int(r["relevant_count"]) for r in rows] != relevant:
            raise ValueError(f"{window}: unpaired users or relevance counts for {method}")
        values = [float(r["ndcg_at_10"]) for r in rows]
        if any(not 0 <= value <= 1 for value in values):
            raise ValueError(f"{window}: invalid metric for {method}")
        vectors[method] = values
        metrics[method] = {"all": math.fsum(values) / len(users),
                           "nonempty": math.fsum(values[i] for i in keep) / len(keep)}
    pairs = {}
    for control in ("original_text_cbf", "qwen_knn"):
        delta = [a - b for a, b in zip(vectors[METHODS[0]], vectors[control], strict=True)]
        pairs[control] = {"all": bootstrap(delta), "nonempty": bootstrap([delta[i] for i in keep])}
    return {"users": len(users), "buyers": len(keep), "metrics": metrics, "paired_bootstrap": pairs}


def run_window(args, window, frozen, adapted):
    team = args.repo / "final"
    sys.path.insert(0, str(team / "scripts"))
    from validate_predictions import window_reference
    reference = window_reference(window)
    users, _ = reference
    settings = frozen["windows"][window]
    raw = args.out / "native" / window
    raw.mkdir(parents=True, exist_ok=True)
    marker = raw / "completed.json"
    if not marker.exists():
        for filename in ("metrics.json", "run_manifest.json", "predictions.csv", "per_user.json",
                         "generations.jsonl", "encoder_failures.jsonl"):
            (raw / filename).unlink(missing_ok=True)
        shared = args.out / "generation_cache"
        shared.mkdir(exist_ok=True)
        cache = raw / "generation_cache"
        if not cache.is_symlink():
            cache.symlink_to(shared, target_is_directory=True)
        print(f"Starting native Encoder on {window.upper()}", flush=True)
        total = run_native(args, adapted, raw, settings, team / settings["users_file"])
        verify_manifest(raw, window, settings, users, frozen)
        write_json(marker, {"native_wall_seconds": total})
    manifest = verify_manifest(raw, window, settings, users, frozen)
    records = write_outputs(raw, args.out / "results" / window, window, team, reference)
    result = compare(records, team, args.old, window, users, settings["nonempty_truth_users"])
    runtime = manifest["runtime"]
    result["run"] = dict(
        runtime, **json.loads(marker.read_bytes()), invalid=len(manifest["failures"]),
        fallback=sum(item["fallback"] for item in manifest["failures"]),
    )
    write_json(args.out / "results" / window / "summary.json", result)
    print(json.dumps({"window": window, **result}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "data", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--source", type=Path, help="Use locally cached, pinned public source")
    parser.add_argument("--old", type=Path, help="Use local copies of Alina's pinned per-user data")
    parser.add_argument("--mode", choices=("teaching", "full"), default="full")
    args = parser.parse_args()
    for name in ("repo", "data", "out"):
        setattr(args, name, getattr(args, name).resolve())
    args.out.mkdir(parents=True, exist_ok=True)
    frozen = json.loads((args.repo / "final/DEV_PROTOCOL.json").read_bytes())
    for filename, expected in frozen["source_csv_sha256"].items():
        if sha256((args.data / filename).read_bytes()) != expected:
            raise ValueError(f"Unexpected Team 5 source hash for {filename}")
    pristine, adapted = prepare_sources(args.out / "source", args.source, frozen)
    result = validate_teaching(args, pristine, adapted)
    print(json.dumps({"teaching": result}), flush=True)
    if args.mode == "full":
        for window in ("val", "dev"):
            run_window(args, window, frozen, adapted)


if __name__ == "__main__":
    main()
