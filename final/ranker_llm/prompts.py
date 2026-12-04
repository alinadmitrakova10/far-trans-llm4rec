"""Prepare prompt-only bundles and compare the original June prompt bytes."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from zipfile import ZipFile

from paths import FINAL, POOL_DIR, ROOT, WORK
from input_contract import alias, canonical, common_payload
import llm_ranker
from prepare import snapshot
from run_classical import inputs, read_json, sha256, write_json
import stage3_teacher as teacher
from team_paths import hw2_root


PROMPTS = ROOT / "prompts"
RANK = "source_repeat_ppr_cap10_rank"
OLD_RANK = "source_cbf_rank"
OLD_BUNDLE = "fcd96954ae85ae2b53bec2bff92e9b5750751a3425e1a2c760c1cfeea6a25ee2"
OLD_PAYLOAD = "2c8b82d1f14b8a1a1be25291b93b81482a996880588cc5adba90f10b28dbe1bd"
OLD_TEACHER = "cc21c350eb013ab997e63a4fc0592afa444f671ac329a8d658194694e47a01f3"
JUNE = "50efd4aeb415ba6f0c66dd0793a7c2033cdc32a42b86b58eebbca3e81eaf3417"


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def jsonl(raw):
    return [json.loads(line) for line in raw.splitlines()]


def write_jsonl(path, rows):
    path.write_bytes(b"".join(canonical(row) + b"\n" for row in rows))


def teacher_args(out, cutoff, users, size, source=None):
    return SimpleNamespace(data_dir=source, cutoff=cutoff, device="cuda", on_invalid="fallback",
                           max_users=users, candidate_count=size, history_events=15, shuffle_seed=None,
                           output_dir=out, prepare_only=True)


def teacher_prompts(args, bundle):
    if bundle[3] is not None:
        raise ValueError("The teacher adapter must receive no supervision")
    teacher.ranker.run(args, bundle)
    return jsonl((args.output_dir / "ranker_prompts.jsonl").read_bytes())


def check_old(hw9, source):
    posthoc = hw9 / "outputs/stage5/bundle_posthoc.zip"
    payloads = hw9 / "outputs/stage2/pools/payloads_2021-06-01.jsonl"
    original_teacher = hw9 / "outputs/stage3/teacher_check_original/ranker_prompts.jsonl"
    for path, expected in ((posthoc, OLD_BUNDLE), (payloads, OLD_PAYLOAD), (original_teacher, OLD_TEACHER)):
        if sha256(path) != expected:
            raise ValueError(f"HW9 reference bytes changed: {path}")
    with ZipFile(posthoc) as old:
        reference = jsonl(old.read("main_g.jsonl"))
    originals = jsonl(payloads.read_bytes())
    qwen_equal = 0
    for expected, payload in zip(reference, originals, strict=True):
        rendered = llm_ranker.build_prompt(payload)
        if expected["id"] != f"main_g:{payload['user_alias']}" or digest(expected["prompt"]) != expected["prompt_sha256"]:
            raise ValueError("The old Qwen prompt journal is inconsistent")
        qwen_equal += rendered.encode() == expected["prompt"].encode()
    package = hw2_root(FINAL.parent) / "data/hw2/inputs/team5_alina_t4_protocol_check.zip"
    with ZipFile(package) as old:
        protocol = json.loads(old.read("protocol.json"))
    if protocol["protocol_hash"] != JUNE:
        raise ValueError("Unexpected HW9 reference cohort")
    with TemporaryDirectory(dir=WORK, prefix="teacher-check-") as temp:
        args = teacher_args(Path(temp), protocol["cutoff"], 100, 50, source)
        rebuilt = teacher_prompts(args, teacher.past_bundle(args, protocol))
    teacher_equal = sum(
        left["user_id"] == right["user_id"] and left["prompt"].encode() == right["prompt"].encode()
        for left, right in zip(rebuilt, jsonl(original_teacher.read_bytes()), strict=True))
    result = {"qwen_hw9_exact": qwen_equal, "llmrank_hw9_exact": teacher_equal, "hw9_users": 100}
    write_json(ROOT / "EQUIVALENCE.json", result)
    print(result, flush=True)
    if qwen_equal != 100 or teacher_equal != 100:
        raise ValueError("HW9 byte parity failed. See EQUIVALENCE.json.")
    return result


def candidate_records(window):
    result = {}
    with (POOL_DIR / f"{window}.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            result.setdefault(row["user_id"], []).append(row["ISIN"])
    return result


def new_prompt(payload, pool, wire=None):
    body = llm_ranker.prompt_data(payload)
    if wire is None:
        wire = llm_ranker.wire_aliases(payload)
    else:
        wire = wire.copy()
        missing = sorted({item["asset_alias"] for item in payload["history"]} - wire.keys())
        for asset in missing:
            wire[asset] = f"A{len(wire) + 1:02d}"
        body["history_rows"] = [llm_ranker.table_row(i, llm_ranker.HISTORY_COLUMNS, wire)
                                for i in payload["history"]]
        body["candidate_rows"] = [llm_ranker.table_row(i, llm_ranker.CANDIDATE_COLUMNS, wire)
                                  for i in payload["candidates"]]
    position = body["candidate_columns"].index(OLD_RANK)
    columns = list(body["candidate_columns"])
    columns[position] = RANK
    body["candidate_columns"] = columns
    for rank, row in enumerate(body["candidate_rows"], 1):
        row[position] = rank
    if llm_ranker.INSTRUCTION.count(OLD_RANK) != 1:
        raise ValueError("HW9 prompt template changed")
    text = llm_ranker.INSTRUCTION.replace(OLD_RANK, RANK) + "\n" + canonical(body).decode("utf-8")
    mapping = {wire[alias(isin)]: isin for isin in pool}
    if list(mapping) != [row[0] for row in body["candidate_rows"]]:
        raise ValueError("Prompt aliases are not aligned to the frozen candidate order")
    return text, mapping


def donor_assignment(lengths):
    order = sorted(lengths, key=lambda uid: (lengths[uid], uid))
    blocks = [order[i:i + 5] for i in range(0, len(order), 5)]
    if len(blocks[-1]) == 1:
        blocks[-2].extend(blocks.pop())
    rng = random.Random(0)
    assignments = {}
    for block in blocks:
        shuffled = block.copy()
        while True:
            rng.shuffle(shuffled)
            if all(a != b for a, b in zip(block, shuffled, strict=True)):
                break
        assignments.update(zip(block, shuffled, strict=True))
    return blocks, assignments


def pack_row(stage, key, uid, prompt, pool, alias_to_isin=None):
    data = {"id": f"{stage}:{key}", "user_id": uid, "prompt": prompt, "prompt_sha256": digest(prompt),
            "candidates": pool}
    if alias_to_isin is not None:
        data["alias_to_isin"] = alias_to_isin
    return data


def build_window(window, cutoff, source):
    cached = read_json(WORK / f"{window}_inputs.json")
    users = cached["users"]
    candidate_ids = candidate_records(window)
    if users != list(candidate_ids):
        raise ValueError("Pool order differs from the cached past-only inputs")
    past, events = snapshot(source, cutoff)
    contexts = {uid: {"cutoff": cutoff,
                      "candidate_assets": [{"id": isin} for isin in candidate_ids[uid]],
                      "eligible_asset_ids": list(past.assets),
                      "profile": teacher.starter.profile_context(past.profiles[uid])}
                for uid in users}
    with TemporaryDirectory(dir=WORK, prefix=f"{window}-teacher-") as temp:
        args = teacher_args(Path(temp), cutoff, len(users), 20)
        teacher_rows = teacher_prompts(
            args, (teacher.starter, past.assets, past.history, None, contexts, {}, events, {}, {"users": users}))
    qwen, llmrank, ablation = [], [], []
    if window == "dev":
        blocks, donors = donor_assignment(cached["lengths"])
        write_json(ROOT / "ABLATION.json", {"seed": 0, "blocks": blocks, "donors": donors})
    for uid, payload, row in zip(users, cached["payloads"], teacher_rows, strict=True):
        ordered = candidate_ids[uid]
        key = payload["user_alias"]
        text, mapping = new_prompt(payload, ordered)
        qwen.append(pack_row(window, key, uid, text, ordered, mapping))
        original = teacher.ranker.build_prompt(contexts[uid], past.assets, past.history[uid], events.get(uid, ()))
        if row["user_id"] != uid or row["prompt"].encode() != original.encode():
            raise ValueError(f"{window}: teacher wrapper prompt differs from direct ranker.py")
        llmrank.append(pack_row(f"llmrank_{window}", key, uid, original, ordered))
        if window == "dev":
            donor = donors[uid]
            new = common_payload(key, cutoff, past.assets, past.profiles[uid],
                                 past.history[donor], past.last_buy[donor], ordered)
            altered, alternate_aliases = new_prompt(new, ordered, llm_ranker.wire_aliases(payload))
            if mapping != alternate_aliases:
                raise ValueError("Ablation changed the candidate alias mapping")
            ablation.append(pack_row("ablation", key, uid, altered, ordered, alternate_aliases))
    write_jsonl(PROMPTS / f"{window}.jsonl", qwen)
    write_jsonl(PROMPTS / f"llmrank_{window}.jsonl", llmrank)
    if ablation:
        write_jsonl(PROMPTS / "ablation.jsonl", ablation)
    return len(llmrank)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hw9", type=Path,
                        default=FINAL.parent.parent / "far-trans-llm4rec-daria/hw9_ranker")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--starter", type=Path)
    args = parser.parse_args()
    protocol, _, source = inputs(args.starter, args.data_dir)
    WORK.mkdir(exist_ok=True)
    result = check_old(args.hw9, source)
    PROMPTS.mkdir(exist_ok=True)
    result["llmrank_final_exact"] = {
        name: build_window(name, settings["cutoff"], source)
        for name, settings in protocol["windows"].items()
    }
    write_json(ROOT / "EQUIVALENCE.json", result)


if __name__ == "__main__":
    main()
