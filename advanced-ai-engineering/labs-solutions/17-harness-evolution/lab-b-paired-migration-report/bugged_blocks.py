"""Quick user-level summary of a paired log."""
from __future__ import annotations

from blocks import block_effects, mean_interval


def user_summary(rows: list[dict], confidence: float = 0.95) -> dict:
    """{"n_blocks","mean","lower","upper"} with the user as the independent block."""
    effects = block_effects(rows, "user_id")
    mean, lower, upper = mean_interval(effects, confidence)
    return {"n_blocks": len(effects), "mean": mean, "lower": lower, "upper": upper}
