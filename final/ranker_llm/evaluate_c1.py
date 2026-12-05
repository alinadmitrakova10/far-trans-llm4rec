"""Import and audit supplied LLMRank, then score the fixed VAL and DEV pools."""
import argparse
from collections import defaultdict
import json
from pathlib import Path, PurePosixPath
import re
import runpy
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np

from audit_a2 import audit
from evaluate_a3_lambdamart import V3, frozen_rankings
from evaluate_a3_val import check_summary, measures, paired
from prepare import FINAL, ROOT, bounded_transactions
from run_classical import inputs, read_json, sha256, write_json
from validate_predictions import window_reference


RUN2 = ROOT / "runs/run2_llmrank"
RUN1 = ROOT / "runs/run1_qwen"
STAGES = ("llmrank_val", "llmrank_dev")
ROOT_FILES = {"identity.json", "input_verification.json", "environment.jsonl", "run_summary.json",
              "nvidia-smi.log", "run.log"}
STAGE_FILES = {"raw_generations.jsonl", "predictions.csv", "run_manifest.json", "cost.json"}


def journal(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def import_colab(archive_path, *, val_only=False):
    requested = STAGES[:1] if val_only else STAGES
    required = (ROOT_FILES - {"nvidia-smi.log", "run.log"}) | {
        f"{stage}/{name}" for stage in requested for name in STAGE_FILES
    }
    allowed = ROOT_FILES | {f"{stage}/{name}" for stage in STAGES for name in STAGE_FILES}
    with TemporaryDirectory() as scratch, ZipFile(archive_path) as archive:
        stage_root = Path(scratch)
        seen = set()
        layouts = set()
        for entry in archive.infolist():
            if entry.is_dir():
                continue
            member = PurePosixPath(entry.filename)
            wrapped = bool(member.parts) and member.parts[0] == RUN2.name
            layouts.add(wrapped)
            relative = PurePosixPath(*member.parts[int(wrapped):]).as_posix()
            if len(layouts) != 1 or relative not in allowed or relative in seen:
                raise ValueError(f"Unexpected or duplicate Colab archive entry: {entry.filename}")
            seen.add(relative)
            if val_only and relative.startswith("llmrank_dev/"):
                continue
            path = stage_root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(entry))
        if required - seen:
            raise ValueError(f"Colab archive is missing {sorted(required - seen)}")
        result = audit(stage_root, RUN2.name, val_only=val_only)
        result["colab_zip_sha256"] = sha256(archive_path)
        imported = sorted(name for name in seen if (stage_root / name).is_file())
        previous_path = RUN2 / "audit.json"
        upgrading = (not val_only and previous_path.is_file()
                     and read_json(previous_path)["status"] == "val_verified")
        for relative in imported:
            destination = RUN2 / relative
            content = (stage_root / relative).read_bytes()
            if destination.exists() and destination.read_bytes() != content and not (
                upgrading and relative in {"run_summary.json", "environment.jsonl", "nvidia-smi.log", "run.log"}
            ):
                raise ValueError(f"Archive conflicts with the existing import: {destination}")
        for relative in imported:
            destination = RUN2 / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((stage_root / relative).read_bytes())
        write_json(RUN2 / "audit.json", result)
    return result


def error_groups(rows):
    """Explain measured first parser errors and the two successful extraction paths."""
    groups = defaultdict(list)
    for row in rows:
        if not row["invalid"] and not row["parse_repaired"]:
            continue
        if row["invalid"]:
            label = f"Fallback: {row['error']}"
        elif re.fullmatch(r"```(?:json)?\s*[\s\S]*?\s*```", row["text"].strip(), flags=re.IGNORECASE):
            label = "Accepted after extracting a fenced JSON array"
        else:
            label = "Accepted after extracting a JSON array from surrounding text"
        groups[label].append(row)
    result = {}
    for label, examples in groups.items():
        snippets = []
        for row in examples[:2]:
            text = " ".join(row["text"].split())
            if len(text) > 300:
                text = text[:235] + " … " + text[-62:]
            snippets.append({"id": row["id"], "text": text, "output_tokens": row["output_tokens"]})
        result[label] = {"count": len(examples), "at_token_cap": sum(row["hit_output_cap"] for row in examples),
                         "examples": snippets}
    return result


def summarize(reference, comparison, nonempty):
    return {"reference": measures(reference, nonempty), "comparison": measures(comparison, nonempty),
            "paired_comparison_minus_reference": paired(comparison, reference, nonempty)}


def check_ranking(row, candidates, control):
    if len(row["ranking"]) != 10 or len(set(row["ranking"])) != 10 or not set(row["ranking"]) <= candidates:
        raise ValueError("Generated ranking differs from the frozen candidate set")
    if row["fallback"] and row["ranking"] != control:
        raise ValueError("Recorded fallback differs from the original order")


def evaluate_window(window, settings, starter, source, rows, qwen=None):
    users, eligible = window_reference(window)
    meta, pool, control, team_folder = frozen_rankings(window, users)
    selected = list(pool)
    if selected != [row["user_id"] for row in rows]:
        raise ValueError(f"{window}: response order differs from the frozen segment")
    with bounded_transactions(starter.load_data, settings["end_exclusive"]):
        assets, _, _, truth, end, _ = starter.load_data(source, settings["cutoff"], settings["horizon_days"])
    if set(assets) != eligible or end != settings["end_exclusive"]:
        raise ValueError(f"{window}: starter inputs differ from the frozen window")

    present = np.array([bool(truth.get(uid)) for uid in users])
    segment = np.array([uid in pool for uid in users])
    team_scores = np.array([starter.ndcg10(control[uid], truth.get(uid, set())) for uid in users])
    check_summary(measures(team_scores, present), read_json(team_folder / "metrics.json"))
    buyers = present[segment]
    if int(buyers.sum()) != meta["nonempty"] or int(present.sum()) != settings["nonempty_truth_users"]:
        raise ValueError(f"{window}: buyer counts differ from the frozen cohort")

    candidates = {uid: {isin for isin, _ in pool[uid]} for uid in selected}
    teacher_scores = []
    for row in rows:
        uid = row["user_id"]
        check_ranking(row, candidates[uid], control[uid])
        teacher_scores.append(starter.ndcg10(row["ranking"], truth.get(uid, set())))
    teacher_scores = np.array(teacher_scores)
    valid = np.array([not row["invalid"] for row in rows])
    deployed = team_scores.copy()
    deployed[segment] = teacher_scores
    initial = team_scores[segment]
    lambdamart = read_json(FINAL / "outputs" / window / V3 / "metrics.json")
    result = {
        "segment": summarize(initial, teacher_scores, buyers),
        "valid_only": summarize(initial[valid], teacher_scores[valid], buyers[valid]),
        "full": summarize(team_scores, deployed, present),
        "parser_diagnostics": error_groups(rows),
        "lambdamart_a3": {key: lambdamart[key] for key in ("segment", "timing")},
    }
    if qwen is not None:
        if selected != [row["user_id"] for row in qwen]:
            raise ValueError("Qwen and LLMRank VAL cohorts differ")
        common = valid & np.array([not row["invalid"] for row in qwen])
        qwen_scores = []
        for row in qwen:
            uid = row["user_id"]
            check_ranking(row, candidates[uid], control[uid])
            qwen_scores.append(starter.ndcg10(row["ranking"], truth.get(uid, set())))
        qwen_scores = np.array(qwen_scores)
        result["qwen_val"] = summarize(initial, qwen_scores, buyers)
        result["both_valid_val"] = {
            "control": measures(initial[common], buyers[common]),
            "llmrank_vs_qwen": summarize(qwen_scores[common], teacher_scores[common], buyers[common]),
            "llmrank_vs_control": summarize(initial[common], teacher_scores[common], buyers[common]),
            "qwen_vs_control": summarize(initial[common], qwen_scores[common], buyers[common]),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Original Colab ZIP; omit to use the verified import")
    parser.add_argument("--starter", type=Path)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--val-only", action="store_true", help="Audit and score completed VAL without reading DEV")
    parser.add_argument("--out", type=Path, required=True, help="Write aggregate C1 results to this JSON file")
    args = parser.parse_args()
    llmrank_audit = (import_colab(args.archive, val_only=args.val_only) if args.archive
                     else audit(RUN2, RUN2.name, val_only=args.val_only))
    qwen_audit = audit(RUN1, RUN1.name)
    qwen = journal(RUN1 / "val/raw_generations.jsonl")
    protocol, starter_path, source = inputs(args.starter, args.data_dir)
    starter = SimpleNamespace(**runpy.run_path(str(starter_path)))
    results = {"runtime": {"llmrank": llmrank_audit, "qwen_val": qwen_audit["stages"]["val"]}}
    windows = ("val",) if args.val_only else ("val", "dev")
    for window in windows:
        stage = f"llmrank_{window}"
        rows = journal(RUN2 / stage / "raw_generations.jsonl")
        results[window] = evaluate_window(window, protocol["windows"][window], starter, source, rows,
                                          qwen if window == "val" else None)
        diagnostic_count = sum(item["count"] for item in results[window]["parser_diagnostics"].values())
        verified = llmrank_audit["stages"][stage]
        if diagnostic_count != verified["fallback"] + verified["repaired"]:
            raise ValueError(f"{stage}: parser diagnostics do not cover fallback and repaired answers exactly")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, results)
    print(args.out)


if __name__ == "__main__":
    main()
