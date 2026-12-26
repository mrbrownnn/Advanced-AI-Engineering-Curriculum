"""Find the newest checkpoint that can really be restored. You write the TODO."""
from __future__ import annotations

import hashlib
import json

import numpy as np

from disk import Disk


def newest_restorable(disk: Disk) -> tuple[int, dict[str, np.ndarray]] | None:
    """(step, state) of the newest checkpoint that passes every check, or None.

    Layout, written by bugged_store.save: "step-00000020/<tensor>.bin" for each tensor (raw float64
    bytes), and last "step-00000020/manifest.json" = {"step": 20, "files": {"<tensor>.bin":
    {"sha256": ..., "shape": [...]}}}. A crash can leave any part out, or cut a file short,
    also the manifest. Such a checkpoint is skipped, and never raises.
    """
    for folder in sorted({n.split("/")[0] for n in disk.names()}, reverse=True):
        try:
            manifest = json.loads(disk.read(f"{folder}/manifest.json"))
            state = {}
            for name, entry in manifest["files"].items():
                data = disk.read(f"{folder}/{name}")
                if hashlib.sha256(data).hexdigest() != entry["sha256"]:
                    raise ValueError(name)
                state[name.removesuffix(".bin")] = np.frombuffer(data).reshape(entry["shape"])
            return manifest["step"], state
        except (OSError, ValueError, KeyError):
            continue
    return None
