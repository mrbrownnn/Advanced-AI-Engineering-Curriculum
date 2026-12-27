"""The deployment path of a checkpoint: actions to token IDs, and token IDs to robot commands.

Follows the layout described in the README source trace: actions are normalized to [-1, 1] with
stored 1st and 99th percentiles, 256 edges give 255 bins, and the last IDs of the vocabulary
stand for the bins. Dimensions with mask False (the gripper) are not normalized.
"""
from __future__ import annotations

import numpy as np

VOCAB = 32000


class Adapter:
    def __init__(self, stats: dict[str, dict[str, np.ndarray]], edges: int = 256):
        self.stats = stats                           # key -> {"q01", "q99", "mask"}
        self.edges = np.linspace(-1.0, 1.0, edges)
        self.centers = (self.edges[:-1] + self.edges[1:]) / 2

    def _stats(self, key: str):
        if key not in self.stats:
            raise KeyError(f"no statistics for {key!r}; have {sorted(self.stats)}")
        s = self.stats[key]
        return s["q01"], s["q99"], s["mask"]

    def to_ids(self, actions: np.ndarray, key: str) -> np.ndarray:
        """Training side. The lowest bin has ID VOCAB - 1. Trained weights depend on these IDs."""
        q01, q99, mask = self._stats(key)
        x = np.where(mask, 2 * (actions - q01) / (q99 - q01) - 1, actions)
        return VOCAB - np.digitize(np.clip(x, -1.0, 1.0), self.edges)

    def to_actions(self, ids: np.ndarray, key: str) -> np.ndarray:
        """Robot side. IDs outside the action range fall into the nearest bin."""
        q01, q99, mask = self._stats(key)
        index = np.clip(VOCAB - np.asarray(ids) - 1, 0, len(self.centers) - 1)
        x = self.centers[index]
        return np.where(mask, 0.5 * (x + 1) * (q99 - q01) + q01, x)
