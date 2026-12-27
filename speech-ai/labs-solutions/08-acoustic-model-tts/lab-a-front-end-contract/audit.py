"""Front-end audit: length budget, symbol contract, fault attribution (Lesson 8.1)."""
from __future__ import annotations

import math
from collections import Counter

STAGES = ("normalization", "g2p", "contract", "acoustic")


def intersperse(ids, blank=0):
    out = [blank] * (2 * len(ids) + 1)
    out[1::2] = ids
    return out


def frame_budget(seconds, sample_rate, hop):
    return math.ceil(seconds * sample_rate / hop)


def encode(symbols, inventory):
    ids, unknown = [], []
    for position, symbol in enumerate(symbols):
        if symbol in inventory:
            ids.append(inventory[symbol])
        else:
            unknown.append(position)
    return ids, unknown


def inventory_report(training, inference):
    train = Counter(s for row in training for s in row)
    infer = Counter(s for row in inference for s in row)
    return {"unknown": {s: c for s, c in infer.items() if s not in train},
            "vanished": {s: c for s, c in train.items() if s not in infer}}


def drift(old, new):
    return sorted(k for k in old if k in new and list(old[k]) != list(new[k]))


def _spoken(symbols):
    return [s for s in symbols if s not in ",."]


def first_fault(want_words, got_words, want_symbols, got_symbols, unknown, heard_words):
    if list(want_words) != list(got_words):
        return "normalization"
    if _spoken(want_symbols) != _spoken(got_symbols):
        return "g2p"
    if unknown:
        return "contract"
    if list(heard_words) != list(want_words):
        return "acoustic"
    return None


def front_end_share(records):
    wrong = [r for r in records if r["heard_wrong"]]
    if not wrong:
        return None
    return sum(r["fault"] in STAGES[:3] for r in wrong) / len(wrong)


def rates_by_category(records):
    totals, faults = Counter(), {}
    for r in records:
        totals[r["category"]] += 1
        faults.setdefault(r["category"], Counter())[r["fault"]] += 1
    return {c: {s: faults[c][s] / n for s in STAGES} for c, n in totals.items()}
