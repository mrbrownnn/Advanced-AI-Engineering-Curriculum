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
    raise NotImplementedError("HINT: go from the newest to the oldest. What must be present, and what must match, before you trust one?")
