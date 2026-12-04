"""T4 inference for the frozen prompt bundle. The runtime receives no supervision."""

import csv
import hashlib
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

from gpu_llm import GPUQwen
from llm_ranker import parse_response
from stage3_runtime import append, check_identity, read_jsonl, sha256
import stage3_teacher as teacher


def decode(stage, row, text):
    ids = row["candidates"]
    try:
        if stage.startswith("llmrank_"):
            ranking, repaired = teacher.ranker.parse_ranking(text, set(ids))
        else:
            mapping = row["alias_to_isin"]
            ranking = [mapping[alias] for alias in parse_response(text, mapping)]
            repaired = False
    except ValueError as error:
        return {"ranking": ids[:10], "invalid": True, "fallback": True,
                "parse_repaired": False, "error": str(error)}
    return {"ranking": ranking, "invalid": False, "fallback": False,
            "parse_repaired": repaired, "error": None}


def run_stage(stage, records, directory, backend, config):
    directory.mkdir(parents=True, exist_ok=True)
    raw = directory / "raw_generations.jsonl"
    previous = read_jsonl(raw)
    if len(previous) > len(records):
        raise ValueError(f"{stage}: journal exceeds frozen cohort")
    backend.cfg = dict(backend.cfg, **config)
    rows = []
    for position, row in enumerate(records):
        digest = hashlib.sha256(row["prompt"].encode("utf-8")).hexdigest()
        if row["prompt_sha256"] != digest:
            raise ValueError(f"{stage}: prompt hash differs")
        identity = {
            "id": row["id"], "user_id": row["user_id"], "prompt_sha256": digest,
            "max_new_tokens": config["max_new_tokens"],
        }
        if position < len(previous):
            entry = previous[position]
            if any(entry[key] != value for key, value in identity.items()):
                raise ValueError(f"{stage}: journal differs from the prompt bundle")
            if any(entry[key] != value for key, value in decode(stage, row, entry["text"]).items()):
                raise ValueError(f"{stage}: stored parsing result differs")
        else:
            completion = backend.generate(row["prompt"])
            entry = {**identity, **completion, **decode(stage, row, completion["text"])}
            append(raw, entry)
        rows.append(entry)
    if stage.startswith("llmrank_"):
        # Preserve the HW9 wrapper's unscored teacher output contract.
        users = [row["user_id"] for row in rows]
        by_user = {row["user_id"]: {"llmrank": row["ranking"],
                                   "candidate_order_first10": source["candidates"][:10]}
                   for row, source in zip(rows, records, strict=True)}
        arguments = SimpleNamespace(output_dir=directory)
        past_only = (None, None, None, None, None, None, None, None,
                     {"users": users, "scored": False, "candidate_count": 20})
        teacher.export_unscored(arguments, past_only, by_user,
                                [row for row in rows if row["invalid"]], "llmrank", backend.metadata)
    else:
        with (directory / "predictions.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("method", "user_id", "rank", "ISIN"))
            writer.writerows((stage, row["user_id"], rank, isin)
                             for row in rows for rank, isin in enumerate(row["ranking"], 1))
    costs = {key: mean(row[key] for row in rows) for key in ("seconds", "input_tokens", "output_tokens")}
    result = {"calls": len(rows), "invalid": sum(row["invalid"] for row in rows),
              "fallback": sum(row["fallback"] for row in rows),
              "repaired": sum(row["parse_repaired"] for row in rows),
              "per_client": costs, "per_1000_clients": {key: value * 1000 for key, value in costs.items()}}
    (directory / "cost.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def run_pipeline(bundle, model_dir, output):
    import torch

    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("Select the T4 GPU runtime")
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    for name, expected in manifest["model_files_sha256"].items():
        if sha256(model_dir / name) != expected:
            raise ValueError(f"Checkpoint SHA-256 differs: {name}")
    output.mkdir(parents=True, exist_ok=True)
    backend = GPUQwen(str(model_dir), manifest["generation"])
    if next(backend.model.parameters()).dtype != torch.float16:
        raise ValueError("Expected actual fp16 weights on T4")
    check_identity(output / "identity.json", {
        "bundle_manifest_sha256": sha256(bundle / "manifest.json"),
        "model_revision": manifest["generation"]["revision"], "runtime": backend.metadata,
    })
    summary = {}
    for stage, details in manifest["stages"].items():
        prompts = bundle / details["path"]
        records = read_jsonl(prompts)
        if len(records) != details["calls"]:
            raise ValueError(f"{stage}: prompt count differs from manifest")
        summary[stage] = run_stage(stage, records, output / stage, backend, {
            "max_new_tokens": details["max_new_tokens"],
            "context_limit_including_output": details["context_limit_including_output"],
        })
        print(stage, summary[stage], flush=True)
    (output / "cost_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
