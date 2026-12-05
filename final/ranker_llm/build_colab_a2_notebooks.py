"""Build the Colab A2 entry points using the frozen A1 archive and A2 runner."""
import hashlib
import json
from zipfile import ZipFile

from build_a2_notebooks import A1_SHA, EXECUTE, ROOT


SETUP = """import hashlib
import json
import sys
from pathlib import Path
from zipfile import ZipFile
from google.colab import drive

drive.mount("/content/drive")
project = Path("/content/drive/MyDrive/FAR-Trans-A2")
archive = project / "ranker_llm_t4.zip"
if not archive.is_file():
    raise FileNotFoundError(f"Upload the original A1 archive to {archive}")
if hashlib.sha256(archive.read_bytes()).hexdigest() != ZIP_SHA:
    raise ValueError("A1 ZIP SHA-256 differs")

bundle = Path("/content/far-trans-a2") / RUN / "bundle"
with ZipFile(archive) as zipped:
    manifest_raw = zipped.read("manifest.json")
    if hashlib.sha256(manifest_raw).hexdigest() != MANIFEST_SHA:
        raise ValueError("A1 manifest SHA-256 differs")
    manifest = json.loads(manifest_raw)
    if sorted(zipped.namelist()) != sorted([*manifest["file_sha256"], "manifest.json"]):
        raise ValueError("Unexpected member in the A1 ZIP")
    for name, expected in manifest["file_sha256"].items():
        if hashlib.sha256(zipped.read(name)).hexdigest() != expected:
            raise ValueError(f"A1 file SHA-256 differs: {name}")
    zipped.extractall(bundle)

output = project / RUN
output.mkdir(parents=True, exist_ok=True)
(output / "input_verification.json").write_text(json.dumps({
    "mode": "original_zip",
    "a1_zip_sha256": ZIP_SHA,
    "manifest_sha256": MANIFEST_SHA,
    "prompt_files_sha256": {name: value for name, value in manifest["file_sha256"].items()
                            if name.startswith("prompts/")},
}, indent=2), encoding="utf-8")
print(f"A1 ZIP and all members verified. Journals: {output}")
"""


GATE = """def before_stage(stage):
    if stage != "llmrank_dev":
        return None

    from gpu_runtime import decode
    from stage3_runtime import read_jsonl

    run1 = project / "run1_qwen"
    details = manifest["stages"]["val"]
    prompts = read_jsonl(bundle / details["path"])
    raw = run1 / "val/raw_generations.jsonl"
    snapshot = raw.read_bytes() if raw.exists() else b""
    # RUN-1 can be appending while this notebook reads its Drive journal.
    rows = [json.loads(line) for line in snapshot.split(b"\\n")[:-1]]
    if len(rows) < details["calls"]:
        print("RUN-2 VAL saved. DEV is waiting for the complete Qwen VAL journal.", flush=True)
        return "awaiting_qwen_val"
    identity = json.loads((run1 / "identity.json").read_bytes())
    if identity != {"run": "run1_qwen", "bundle_manifest_sha256": MANIFEST_SHA,
                    "model_revision": manifest["generation"]["revision"]}:
        raise ValueError("RUN-1 identity differs from frozen A1")
    if len(rows) != len(prompts):
        raise ValueError("Unexpected number of Qwen VAL responses")
    invalid = 0
    for row, prompt in zip(rows, prompts, strict=True):
        if (any(row[key] != prompt[key] for key in ("id", "user_id", "prompt_sha256"))
                or row["max_new_tokens"] != details["max_new_tokens"]):
            raise ValueError("Qwen VAL journal does not match the frozen cohort")
        invalid += decode("val", prompt, row["text"])["invalid"]
    if invalid * 10 > len(rows):
        print(f"Qwen VAL: {invalid}/{len(rows)} invalid. RUN-2 DEV is blocked.", flush=True)
        return "stopped_qwen_val_invalid_rate"
    print(f"Qwen VAL: {invalid}/{len(rows)} invalid. RUN-2 DEV can start.", flush=True)
    return None


"""


LOG = """from contextlib import redirect_stderr, redirect_stdout


class Tee:
    def __init__(self, console, log):
        self.console = console
        self.log = log

    def write(self, message):
        self.log.write(message)
        return self.console.write(message)

    def flush(self):
        self.log.flush()
        self.console.flush()


"""


EXPORT = """import shutil
from google.colab import files

archive_path = shutil.make_archive(f"/content/{RUN}_colab", "zip",
                                   root_dir=project, base_dir=RUN)
files.download(archive_path)
"""


def build():
    archive = ROOT / "bundle/ranker_llm_t4.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != A1_SHA:
        raise ValueError("Expected the original A1 ZIP")
    with ZipFile(archive) as zipped:
        manifest_sha = hashlib.sha256(zipped.read("manifest.json")).hexdigest()
    runtime = (ROOT / "kaggle_a2.py").read_text(encoding="utf-8")
    existing_call = "run_a2(bundle, weights, output, RUN)"
    if EXECUTE.count(existing_call) != 1:
        raise ValueError("The shared A2 notebook entry point changed")

    instructions = (
        "# FAR-Trans A2 · Colab · {run}\n\n"
        "Выберите **Среда выполнения → Сменить среду выполнения → T4 GPU**. "
        "Положите исходный `ranker_llm_t4.zip` в `MyDrive/FAR-Trans-A2/`. "
        "Запустите первые две ячейки. При обрыве запустите их снова с тем же Drive. "
        "Для каждого прогона используйте одну сессию Colab. "
        "Последняя ячейка скачивает архив результатов.\n\n{detail}\n"
    )
    for run, detail in (
        ("run1_qwen", "Qwen выполняет VAL, затем DEV и ablation при доле невалидных на VAL ≤ 10%."),
        ("run2_llmrank", "LLMRank VAL можно запустить сразу. DEV начнётся после проверки полного "
                        "Qwen VAL. Если Qwen VAL ещё идёт, повторно запустите вторую ячейку "
                        "после его завершения. Используйте тот же Drive для обоих ноутбуков."),
    ):
        settings = f"RUN = {run!r}\nZIP_SHA = {A1_SHA!r}\nMANIFEST_SHA = {manifest_sha!r}\n"
        install = f"(bundle / 'code/kaggle_a2.py').write_text({runtime!r}, encoding='utf-8')\n"
        call = existing_call if run == "run1_qwen" else (
            "run_a2(bundle, weights, output, RUN, before_stage=before_stage)")
        logged_call = (
            'with (output / "run.log").open("a", encoding="utf-8", buffering=1) as log:\n'
            '    with redirect_stdout(Tee(sys.stdout, log)), redirect_stderr(Tee(sys.stderr, log)):\n'
            f'        {call}'
        )
        execute = LOG + (GATE if run == "run2_llmrank" else "") + EXECUTE.replace(existing_call, logged_call)
        cells = [{"cell_type": "markdown", "metadata": {},
                  "source": instructions.format(run=run, detail=detail).splitlines(keepends=True)}]
        for source in (settings + SETUP, install + execute, EXPORT):
            compile(source, f"{run}:cell{len(cells)}", "exec")
            cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                          "outputs": [], "source": source.splitlines(keepends=True)})
        notebook = {"nbformat": 4, "nbformat_minor": 4, "cells": cells,
                    "metadata": {"accelerator": "GPU", "colab": {"provenance": [], "gpuType": "T4"},
                                 "kernelspec": {"display_name": "Python 3", "language": "python",
                                                "name": "python3"}}}
        target = ROOT / "notebooks" / f"colab_{run}.ipynb"
        target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
                          encoding="utf-8", newline="\n")


if __name__ == "__main__":
    build()
