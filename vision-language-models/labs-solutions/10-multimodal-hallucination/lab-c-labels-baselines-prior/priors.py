"""Reference implementation of LAB C."""
from __future__ import annotations

import hashlib
import json


def fingerprint(rows) -> dict:
    keys = sorted(json.dumps([r["image_id"], r["object"], r["label"]]) for r in rows)
    yes = sum(r["label"] == "yes" for r in rows)
    return {"rows": len(rows), "yes": yes, "no": len(rows) - yes,
            "sha256": hashlib.sha256("\n".join(keys).encode()).hexdigest()}


def constant_baselines(labels) -> dict:
    labels = list(labels)
    pi = sum(y == "yes" for y in labels) / len(labels)
    return {"yes_share": pi, "always_yes": pi, "always_no": 1 - pi, "best": max(pi, 1 - pi)}


def relabel(rows, corrected: dict) -> list[dict]:
    new = [{**r, "label": corrected.get((r["image_id"], r["object"]), r["label"])} for r in rows]
    return [r for r in new if r["label"] != "ambiguous"]


def recall_ceiling(rows, corrected: dict) -> float:
    truth = [corrected.get((r["image_id"], r["object"]), "yes") for r in rows if r["label"] == "yes"]
    clear = [t for t in truth if t != "ambiguous"]
    return sum(t == "yes" for t in clear) / len(clear)


def image_gain(acc_image: float, acc_control: float) -> tuple[float, float]:
    return acc_image - acc_control, acc_control / acc_image


def retained_above(acc_image: float, acc_control: float, constant: float) -> float | None:
    if acc_image <= constant:
        return None
    return (acc_control - constant) / (acc_image - constant)


def _share(flags):
    flags = list(flags)
    return sum(flags) / len(flags) if flags else None


def override_rate(preds, truths, blind) -> float | None:
    return _share(p == b for p, t, b in zip(preds, truths, blind, strict=True) if p != t)


def prior_agreement(preds, labels, blind) -> dict:
    z = list(zip(preds, labels, blind, strict=True))
    return {"FP": _share(b == "yes" for p, y, b in z if y == "no" and p == "yes"),
            "FP_base": _share(b == "yes" for _, y, b in z if y == "no"),
            "FN": _share(b == "no" for p, y, b in z if y == "yes" and p == "no"),
            "FN_base": _share(b == "no" for _, y, b in z if y == "yes")}


def ranks(scores: dict[str, float]) -> dict[str, int]:
    return {k: 1 + sum(o > v for o in scores.values()) for k, v in scores.items()}
