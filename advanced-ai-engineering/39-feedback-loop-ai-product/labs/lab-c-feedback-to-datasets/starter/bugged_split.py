"""Training split: keep evaluation content and late feedback out of training."""
from __future__ import annotations


def split_train(votes, eval_items, snapshot_day: int):
    """(train_votes, manifest).

    Contract (Lesson 39.3, "Separate"): nothing that entered evaluation may be
    trained on, and training uses only feedback from before `snapshot_day`.
    `manifest` counts dropped votes under "after_snapshot" and "in_eval";
    each dropped vote is counted once, "after_snapshot" first.
    """
    held_out = {item.trace_id for item in eval_items}
    seen = {(v.user_id, v.source_id) for v in votes if v.trace_id in held_out}
    train, manifest = [], {"after_snapshot": 0, "in_eval": 0}
    for v in votes:
        if v.day >= snapshot_day:
            manifest["after_snapshot"] += 1
        elif v.trace_id in held_out or (v.user_id, v.source_id) in seen:
            manifest["in_eval"] += 1
        else:
            train.append(v)
    return train, manifest
