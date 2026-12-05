"""Verify downloaded A2 journals and summarize calls without supervision."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
ZIP_SHA = "6247abff01e7843d8a7c5ac6b56642bc08997d238ad1ee8485894fbd799a6d69"


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def audit(directory, run, *, val_only=False):
    if val_only and run != "run2_llmrank":
        raise ValueError("A partial audit is supported only for the independent LLMRank VAL stage")
    archive_path = ROOT / "bundle/ranker_llm_t4.zip"
    if digest(archive_path.read_bytes()) != ZIP_SHA:
        raise ValueError("The local A1 archive changed")
    with TemporaryDirectory() as temporary, ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        for name, expected in manifest["file_sha256"].items():
            if digest(archive.read(name)) != expected:
                raise ValueError(f"A1 checksum differs: {name}")
        archive.extractall(temporary)
        sys.path.insert(0, str(Path(temporary) / "code"))
        from gpu_runtime import decode
        from kaggle_a2 import RUNS
        from stage3_runtime import read_jsonl

        identity = json.loads((directory / "identity.json").read_bytes())
        checked = json.loads((directory / "input_verification.json").read_bytes())
        report = json.loads((directory / "run_summary.json").read_bytes())
        expected_prompts = {key: value for key, value in manifest["file_sha256"].items()
                            if key.startswith("prompts/")}
        revision = manifest["generation"]["revision"]
        expected_manifest_sha = digest(archive.read("manifest.json"))
        if (checked["a1_zip_sha256"] != ZIP_SHA or checked["prompt_files_sha256"] != expected_prompts
                or checked["manifest_sha256"] != expected_manifest_sha
                or identity["bundle_manifest_sha256"] != expected_manifest_sha
                or identity["run"] != run or report["run"] != run or identity["model_revision"] != revision
                or report["revision"] != revision):
            raise ValueError("Run evidence differs from the frozen A1 identity")
        environments = read_jsonl(directory / "environment.jsonl")
        if not environments or any(
                item["model_revision"] != revision or "T4" not in item["device"]
                or item["dtype"] != "float16" or item["verified_model_sha256"] != manifest["model_files_sha256"]
                for item in environments):
            raise ValueError("Runtime, checkpoint or GPU do not match the run contract")

        stages = {}
        expected_stages = RUNS[run][:1] if val_only else RUNS[run]
        for stage in expected_stages:
            path = directory / stage / "raw_generations.jsonl"
            if not path.is_file() and report["status"] == "stopped_val_invalid_rate" and stage != "val":
                continue
            rows = read_jsonl(path)
            settings = manifest["stages"][stage]
            prompts = [json.loads(line) for line in archive.read(settings["path"]).splitlines()]
            if len(rows) != settings["calls"] or len({row["user_id"] for row in rows}) != len(rows):
                raise ValueError(f"{stage}: incomplete or duplicate responses")
            for row, source in zip(rows, prompts, strict=True):
                if (any(row[key] != source[key] for key in ("id", "user_id", "prompt_sha256"))
                        or digest(source["prompt"].encode()) != row["prompt_sha256"]
                        or row["max_new_tokens"] != settings["max_new_tokens"]
                        or any(row[key] != value for key, value in decode(stage, source, row["text"]).items())):
                    raise ValueError(f"{stage}: prompt/response alignment or parsing differs")
            invalid, repaired = sum(row["invalid"] for row in rows), sum(row["parse_repaired"] for row in rows)
            entry = {"answers": len(rows), "valid": len(rows) - invalid,
                     "strict_without_repair": len(rows) - invalid - repaired,
                     "fallback": sum(row["fallback"] for row in rows), "repaired": repaired,
                     "prompt_file_sha256": expected_prompts[settings["path"]],
                     "raw_sha256": digest(path.read_bytes())}
            for key in ("input_tokens", "output_tokens", "seconds"):
                values = [row[key] for row in rows]
                entry[key] = {"median": median(values), "sum": sum(values), "mean": mean(values)}
            stages[stage] = entry
        expected_stop = run == "run1_qwen" and stages["val"]["fallback"] * 10 > stages["val"]["answers"]
        if expected_stop and (report["status"] != "stopped_val_invalid_rate" or set(stages) != {"val"}):
            raise ValueError("The VAL gate did not stop the run")
        allowed_status = {"in_progress", "complete"} if val_only else {"complete"}
        if not expected_stop and (report["status"] not in allowed_status or tuple(stages) != expected_stages):
            raise ValueError("The expected run is not complete")
        status = "val_verified" if val_only else report["status"]
        return {"run": run, "status": status, "stages": stages, "environment": environments}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", choices=("run1_qwen", "run2_llmrank"))
    parser.add_argument("directory", type=Path)
    arguments = parser.parse_args()
    result = audit(arguments.directory, arguments.run)
    (arguments.directory / "audit.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key != "environment"}, indent=2))
