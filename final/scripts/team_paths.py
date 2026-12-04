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
