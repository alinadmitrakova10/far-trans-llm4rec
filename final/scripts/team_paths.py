"""Resolve the read-only HW2 inputs for the relocated team checkout."""

import os
from pathlib import Path


def hw2_root(repository):
    configured = os.environ.get("FAR_TRANS_HW2_ROOT")
    if configured:
        return Path(configured).expanduser().resolve()
    local = repository / "project_group_2module"
    if local.is_dir():
        return local
    return repository.parent / "RecSys-LLMs" / "project_group_2module"


def hw2_inputs(project):
    root = hw2_root(project.parent)
    data = root / "data/hw2/temporal/raw"
    if os.environ.get("FAR_TRANS_HW2_ROOT"):
        return root / "hw2", root / "data/hw2/inputs/starter_used_in_colab.py", data
    bundled = project / "inputs"
    return bundled / "hw2", bundled / "starter_used_in_colab.py", data
