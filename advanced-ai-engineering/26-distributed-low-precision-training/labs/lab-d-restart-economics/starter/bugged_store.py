"""Write one checkpoint: the tensors first, and the manifest last."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from disk import Disk


def save(disk: Disk, step: int, state: dict[str, np.ndarray]) -> None:
    """Layout: see restore.newest_restorable. The manifest marks the checkpoint as complete."""
    folder = f"step-{step:08d}"
    files = {}
    for name, value in state.items():
        path = f"{folder}/{name}.bin"
        data = np.ascontiguousarray(value, dtype=np.float64).tobytes()
        disk.write(path, data)
        files[f"{name}.bin"] = {"sha256": hashlib.sha256(disk.read(path)).hexdigest(), "shape": list(value.shape)}
    disk.write(f"{folder}/manifest.json", json.dumps({"step": step, "files": files}).encode())
