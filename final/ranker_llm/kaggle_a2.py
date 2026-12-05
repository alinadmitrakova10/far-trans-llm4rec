"""Execute one A2 kernel with the unmodified A1 runner and prompt archive."""
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import gpu_runtime as frozen
from stage3_runtime import check_identity, read_jsonl, sha256


RUNS = {
    "run1_qwen": ("val", "dev", "ablation"),
    "run2_llmrank": ("llmrank_val", "llmrank_dev"),
}


def report(output, manifest, run, summary, status):
    raw = {"run": run, "status": status, "stages": summary,
           "revision": manifest["generation"]["revision"]}
    (output / "run_summary.json").write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")


def summarize(rows):
    result = {"answers": len(rows), "valid": sum(not r["invalid"] for r in rows),
              "fallback": sum(r["fallback"] for r in rows),
              "repaired": sum(r["parse_repaired"] for r in rows)}
    for key in ("input_tokens", "output_tokens", "seconds"):
        values = [row[key] for row in rows]
        result[key] = {"median": median(values), "sum": sum(values), "mean": mean(values)}
    return result


def run_a2(bundle, model_dir, output, run, *, before_stage=None):
    import torch

    if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
        raise RuntimeError("T4 is required")
    manifest = json.loads((bundle / "manifest.json").read_bytes())
    hashes = manifest["model_files_sha256"]
    for filename, expected in hashes.items():
        if sha256(model_dir / filename) != expected:
            raise ValueError(f"Checkpoint SHA-256 mismatch: {filename}")
    output.mkdir(parents=True, exist_ok=True)
    check_identity(output / "identity.json", {
        "run": run, "bundle_manifest_sha256": sha256(bundle / "manifest.json"),
        "model_revision": manifest["generation"]["revision"],
    })

    start = perf_counter()
    backend = frozen.GPUQwen(str(model_dir), manifest["generation"])
    load_seconds = perf_counter() - start
    if next(backend.model.parameters()).dtype != torch.float16:
        raise ValueError("Expected float16 model weights")
    environment = {**backend.metadata, "cuda": torch.version.cuda, "model_load_seconds": load_seconds,
                   "model_revision": manifest["generation"]["revision"], "verified_model_sha256": hashes}
    frozen.append(output / "environment.jsonl", environment)
    print(f"{run}: {environment['device']}, CUDA {environment['cuda']}, model load {load_seconds:.2f}s",
          flush=True)
    summary = {}
    for stage in RUNS[run]:
        if before_stage is not None:
            wait_status = before_stage(stage)
            if wait_status is not None:
                report(output, manifest, run, summary, wait_status)
                return
        details = manifest["stages"][stage]
        path = bundle / details["path"]
        digest = sha256(path)
        if digest != manifest["file_sha256"][details["path"]]:
            raise ValueError(f"{stage}: prompt file changed")
        records = read_jsonl(path)
        if len(records) != details["calls"] or len({row["user_id"] for row in records}) != len(records):
            raise ValueError(f"{stage}: incorrect cohort")
        directory = output / stage
        raw_file = directory / "raw_generations.jsonl"
        done = len(read_jsonl(raw_file))
        print(f"{stage}: resuming at {done}/{len(records)}", flush=True)
        original_append = frozen.append

        def append_with_progress(path, row):
            nonlocal done
            original_append(path, row)
            done += 1
            if done % 10 == 0 or done == len(records):
                print(f"{stage}: {done}/{len(records)}", flush=True)

        frozen.append = append_with_progress
        try:
            frozen.run_stage(stage, records, directory, backend, {
                "max_new_tokens": details["max_new_tokens"],
                "context_limit_including_output": details["context_limit_including_output"],
            })
        finally:
            frozen.append = original_append
        rows = read_jsonl(raw_file)
        summary[stage] = {**summarize(rows), "prompt_sha256": digest}
        print(stage, summary[stage], flush=True)
        if stage == "val" and sum(row["invalid"] for row in rows) * 10 > len(rows):
            examples = [{"id": row["id"], "error": row["error"], "text": row["text"]}
                        for row in rows if row["invalid"]][:5]
            (output / "val_invalid_examples.json").write_text(json.dumps(examples, ensure_ascii=False, indent=2),
                                                             encoding="utf-8")
            report(output, manifest, run, summary, "stopped_val_invalid_rate")
            return
        report(output, manifest, run, summary, "in_progress")
    report(output, manifest, run, summary, "complete")
