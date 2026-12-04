"""Assemble the inspected prompt bundle and a dormant Colab/Kaggle notebook."""

import argparse
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from paths import BASE_HW8, DARIA, HW8, HW9, ROOT, TEACHER, WORK


STAGES = ("val", "dev", "ablation", "llmrank_val", "llmrank_dev")
CODE = {
    "gpu_runtime.py": ROOT / "gpu_runtime.py",
    "gpu_llm.py": HW8 / "scripts/gpu_llm.py",
    "llm_ranker.py": HW8 / "scripts/llm_ranker.py",
    "input_contract.py": BASE_HW8 / "input_contract.py",
    "stage3_runtime.py": HW9 / "stage3_runtime.py",
    "stage3_teacher.py": HW9 / "stage3_teacher.py",
    "pools.py": DARIA / "pools.py",
    "starter.py": DARIA / "vendor/far-trans/starter.py",
    **{name: TEACHER / name for name in ("ranker.py", "data_adapter.py", "runtime.py")},
}


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def no_labels(value):
    if isinstance(value, dict):
        if {"truth", "labels", "relevant_count", "full_truth_count", "ndcg_at_10"} & value.keys():
            raise ValueError("Supervision is forbidden in the prompt bundle")
        for sub in value.values():
            no_labels(sub)
    elif isinstance(value, list):
        for sub in value:
            no_labels(sub)


def prompt_budget(tokenizer, manifest, files):
    counts, stages = {}, {}
    for stage in STAGES:
        path = f"prompts/{stage}.jsonl"
        rows = [json.loads(line) for line in files[path].splitlines()]
        maximum = 0
        for row in rows:
            if sha_bytes(row["prompt"].encode()) != row["prompt_sha256"]:
                raise ValueError(f"{stage}: prompt digest differs")
            no_labels(row)
            no_labels(json.loads(row["prompt"].split("\n", 1)[1]))
            text = tokenizer.apply_chat_template([{"role": "user", "content": row["prompt"]}],
                                                 tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=False)
            maximum = max(maximum, len(tokenizer(text, truncation=False)["input_ids"]))
        teacher = stage.startswith("llmrank_")
        output = 512 if teacher else 256
        # Keep HW9's teacher limit when the complete prompt fits it.
        limit = 8192 if teacher and maximum + output <= 8192 else 16384
        if maximum + output > limit:
            raise ValueError(f"{stage}: full prompt exceeds the configured context budget")
        counts[stage] = maximum
        stages[stage] = {"path": path, "calls": len(rows), "max_input_tokens": maximum,
                         "max_new_tokens": output, "context_limit_including_output": limit}
    manifest["stages"] = stages
    print("Token-only context check:", counts)


def notebook(archive_sha):
    def markdown(text):
        return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}

    def code(text):
        return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                "source": text.splitlines(keepends=True)}

    return {
        "nbformat": 4, "nbformat_minor": 4,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                     "accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"}},
        "cells": [
            markdown("# FAR-Trans · Team 5 · T4\n"
                     "Подключите T4 и укажите путь к ranker_llm_t4.zip. В Colab удобно хранить журнал на Drive. "
                     "В Kaggle архив можно подключить как вход, а журнал писать в /kaggle/working. "
                     "Пакеты transformers и huggingface_hub нужны в среде T4. "
                     "Для последующего запуска установите RUN = True."),
            code(
                "from pathlib import Path, PurePosixPath\n"
                "import hashlib, json, sys\n"
                "from zipfile import ZipFile\n\n"
                "RUN = False\n"
                "BUNDLE = Path('ranker_llm_t4.zip')\n"
                "OUTPUT = Path('ranker_llm_runs')\n"
                "MODEL_DIR = None  # local pinned snapshot, or None for a download on the run\n"
                "UNPACKED = Path('ranker_llm_verified')\n"
                f"EXPECTED_ZIP_SHA256 = '{archive_sha}'\n"
            ),
            code(
                "VERIFIED = False\n"
                "if BUNDLE.is_file():\n"
                "    assert hashlib.sha256(BUNDLE.read_bytes()).hexdigest() == EXPECTED_ZIP_SHA256\n"
                "    with ZipFile(BUNDLE) as archive:\n"
                "        manifest = json.loads(archive.read('manifest.json'))\n"
                "        names = archive.namelist()\n"
                "        assert len(names) == len(set(names))\n"
                "        assert set(names) == {'manifest.json', *manifest['file_sha256']}\n"
                "        for name, expected in manifest['file_sha256'].items():\n"
                "            relative = PurePosixPath(name)\n"
                "            assert not relative.is_absolute() and '..' not in relative.parts\n"
                "            assert hashlib.sha256(archive.read(name)).hexdigest() == expected, name\n"
                "        archive.extractall(UNPACKED)\n"
                "    VERIFIED = True\n"
                "    print('Bundle verified:', EXPECTED_ZIP_SHA256)\n"
                "else:\n"
                "    print('Set BUNDLE to the path of the uploaded ZIP.')\n"
            ),
            code(
                "if RUN:\n"
                "    if not VERIFIED:\n"
                "        raise RuntimeError('Verify the pinned ZIP before running.')\n"
                "    import torch\n"
                "    if not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name():\n"
                "        raise RuntimeError('Select a T4 GPU before running.')\n"
                "    checkpoint = MODEL_DIR\n"
                "    if checkpoint is None:\n"
                "        from huggingface_hub import snapshot_download\n"
                "        checkpoint = snapshot_download(repo_id=manifest['generation']['model'],\n"
                "            revision=manifest['generation']['revision'],\n"
                "            allow_patterns=list(manifest['model_files_sha256']))\n"
                "    sys.path.insert(0, str(UNPACKED / 'code'))\n"
                "    from gpu_runtime import run_pipeline\n"
                "    run_pipeline(UNPACKED, Path(checkpoint), OUTPUT)\n"
                "else:\n"
                "    print('Prepared only. Set RUN = True for the A3 run.')\n"
            ),
            markdown("Порядок журнала — VAL → DEV → ablation → LLMRank VAL → LLMRank DEV. "
                     "Сохраните каталог OUTPUT целиком, включая raw_generations.jsonl, predictions.csv и cost.json. "
                     "Повторное выполнение с тем же каталогом продолжает журнал с первой незавершённой записи."),
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    args = parser.parse_args()
    from transformers import AutoTokenizer

    checkpoint = json.loads((HW8 / "LLM_MODEL.json").read_bytes())
    files = {f"code/{name}": path.read_bytes() for name, path in CODE.items()}
    files.update({f"prompts/{stage}.jsonl": (ROOT / "prompts" / f"{stage}.jsonl").read_bytes()
                  for stage in STAGES})
    equivalence = json.loads((ROOT / "EQUIVALENCE.json").read_bytes())
    pool_checks = json.loads((ROOT / "pools/manifest.json").read_bytes())
    if equivalence["qwen_hw9_exact"] != 100 or equivalence["llmrank_hw9_exact"] != 100:
        raise ValueError("HW9 prompt equivalence failed")
    model_hashes = checkpoint["files_sha256"]
    for name, expected in model_hashes.items():
        if sha_file(args.model_dir / name) != expected:
            raise ValueError(f"Frozen checkpoint hash differs: {name}")
    manifest = {
        "protocol_version": 1, "model_files_sha256": model_hashes,
        "generation": {"model": checkpoint["model_repository"], "revision": checkpoint["revision"],
                       "dtype": "float16", "max_new_tokens": 256, "thinking": False, "do_sample": False,
                       "context_limit_including_output": 16384, "torch_seed": 0},
        "pool_sha256": {name: row["pool_sha256"] for name, row in pool_checks.items()},
        "file_sha256": {name: sha_bytes(raw) for name, raw in sorted(files.items())},
    }
    tok = AutoTokenizer.from_pretrained(str(args.model_dir), local_files_only=True)
    prompt_budget(tok, manifest, files)
    contents = json.dumps(manifest, ensure_ascii=False, indent=2).encode() + b"\n"
    files["manifest.json"] = contents
    output, notebooks = ROOT / "bundle", ROOT / "notebooks"
    output.mkdir(exist_ok=True)
    notebooks.mkdir(exist_ok=True)
    archive = output / "ranker_llm_t4.zip"
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as bundle:
        for name, raw in sorted(files.items()):
            entry = ZipInfo(name)
            entry.compress_type = ZIP_DEFLATED
            bundle.writestr(entry, raw)
    checks = [f"{sha_file(archive)}  ranker_llm_t4.zip"]
    checks.extend(f"{sha_bytes(raw)}  {name}" for name, raw in sorted(files.items()))
    (output / "SHA256SUMS").write_text("\n".join(checks) + "\n", encoding="utf-8", newline="\n")
    (output / "manifest.json").write_bytes(contents)
    (notebooks / "ranker_llm_t4.ipynb").write_text(
        json.dumps(notebook(sha_file(archive)), ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8", newline="\n")
    print("Bundle SHA-256:", sha_file(archive))


if __name__ == "__main__":
    main()
