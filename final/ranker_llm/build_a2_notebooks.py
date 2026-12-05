"""Build two Kaggle entry points without repackaging the A1 archive."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
A1_SHA = "6247abff01e7843d8a7c5ac6b56642bc08997d238ad1ee8485894fbd799a6d69"
SOURCE = """from pathlib import Path
import hashlib, json, shutil, sys
from zipfile import ZipFile

inputs = Path("/kaggle/input")
working = Path("/kaggle/working")
bundle = working / ".far_trans_a1"
bundle.mkdir(parents=True, exist_ok=True)
output = working / RUN

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

archives = list(inputs.rglob("ranker_llm_t4.zip"))
if archives:
    archive = next((path for path in archives if sha(path) == ZIP_SHA), None)
    if archive is None:
        raise ValueError("Mounted A1 archive SHA-256 differs")
    with ZipFile(archive) as zipped:
        manifest_raw = zipped.read("manifest.json")
        assert hashlib.sha256(manifest_raw).hexdigest() == MANIFEST_SHA
        manifest = json.loads(manifest_raw)
        assert sorted(zipped.namelist()) == sorted([*manifest["file_sha256"], "manifest.json"])
        for name, expected in manifest["file_sha256"].items():
            assert hashlib.sha256(zipped.read(name)).hexdigest() == expected, name
        zipped.extractall(bundle)
    input_mode = "original_zip"
else:
    source = next((p.parent for p in inputs.rglob("manifest.json") if sha(p) == MANIFEST_SHA), None)
    if source is None:
        raise ValueError("Attach the private dataset with the frozen A1 bundle")
    manifest = json.loads((source / "manifest.json").read_bytes())
    for name in (*manifest["file_sha256"], "manifest.json"):
        path = source / name
        expected = manifest["file_sha256"].get(name, MANIFEST_SHA)
        assert sha(path) == expected, name
        destination = bundle / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)
    input_mode = "exact_extracted_members"
print("A1 input verified:", input_mode)

# Optionally attach the previous private notebook output as an input to resume a new session.
checkpoints = [p.parent for p in inputs.rglob("identity.json")
               if p.parent.name == RUN and json.loads(p.read_bytes()).get("run") == RUN]
if not output.exists() and checkpoints:
    if len(checkpoints) != 1:
        raise ValueError("Attach only one previous checkpoint for this run")
    shutil.copytree(checkpoints[0], output)
output.mkdir(exist_ok=True)
(output / "input_verification.json").write_text(json.dumps({
    "mode": input_mode, "a1_zip_sha256": ZIP_SHA, "manifest_sha256": MANIFEST_SHA,
    "prompt_files_sha256": {name: value for name, value in manifest["file_sha256"].items()
                            if name.startswith("prompts/")},
}, indent=2))
"""
EXECUTE = """import subprocess
import torch

if not torch.cuda.is_available() or "T4" not in torch.cuda.get_device_name():
    raise RuntimeError("A2 requires GPU T4")
hardware = subprocess.run(["nvidia-smi"], check=True, capture_output=True, text=True).stdout
(output / "nvidia-smi.log").write_text(hardware, encoding="utf-8")
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "transformers==4.57.6", "huggingface_hub==0.36.0", "hf_xet==1.2.0"], check=True)
from huggingface_hub import snapshot_download
config = manifest["generation"]
weights = Path(snapshot_download(repo_id=config["model"], revision=config["revision"],
                                 allow_patterns=list(manifest["model_files_sha256"]), token=False))
assert weights.name == config["revision"]
sys.path.insert(0, str(bundle / "code"))
from kaggle_a2 import run_a2
run_a2(bundle, weights, output, RUN)
"""


def build():
    archive = ROOT / "bundle/ranker_llm_t4.zip"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != A1_SHA:
        raise ValueError("Expected the original A1 ZIP")
    with ZipFile(archive) as zipped:
        manifest_sha = hashlib.sha256(zipped.read("manifest.json")).hexdigest()
        manifest = json.loads(zipped.read("manifest.json"))
        for name, expected in manifest["file_sha256"].items():
            if hashlib.sha256(zipped.read(name)).hexdigest() != expected:
                raise ValueError(f"A1 member changed: {name}")
    runtime = (ROOT / "kaggle_a2.py").read_text(encoding="utf-8")
    for run in ("run1_qwen", "run2_llmrank"):
        setup = f"RUN = {run!r}\nZIP_SHA = {A1_SHA!r}\nMANIFEST_SHA = {manifest_sha!r}\n"
        install_runtime = f"(bundle / 'code/kaggle_a2.py').write_text({runtime!r}, encoding='utf-8')\n"
        sources = (setup + SOURCE, install_runtime + EXECUTE)
        for index, source in enumerate(sources, start=1):
            compile(source, f"{run}:cell{index}", "exec")
        cells = [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": source.splitlines(keepends=True)} for source in sources]
        notebook = {"nbformat": 4, "nbformat_minor": 4, "cells": cells,
                    "metadata": {"accelerator": "GPU", "kaggle": {"accelerator": "gpu", "isInternetEnabled": True},
                                 "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}}
        output = ROOT / "notebooks" / f"kaggle_{run}.ipynb"
        output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    build()
