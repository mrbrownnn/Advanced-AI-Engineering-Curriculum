"""Reference: episode evaluation and decomposition."""
from __future__ import annotations


def run_episodes(tools, episodes, chooser, shortlist=None, count_tokens=None):
    rows = []
    for e in episodes:
        shown = tools if shortlist is None else shortlist(e["query"])
        chosen, args = chooser(e["query"], shown)
        by_name = {t["name"]: t for t in shown}
        valid = chosen in by_name and all(args.get(a) not in (None, "") for a in by_name[chosen]["args"])
        gold = e["gold"]
        rows.append({
            "id": e["id"], "gold": gold, "chosen": chosen,
            "gold_shown": None if gold is None else gold in by_name,
            "args_valid": valid,
            "correct": chosen is None if gold is None else chosen == gold and valid,
            "c_tools": 286 + sum(count_tokens(t["name"] + " " + t["description"]) for t in shown),
        })
    return rows


def _share(flags):
    flags = list(flags)
    return sum(flags) / len(flags) if flags else None


def decompose(rows):
    rel = [r for r in rows if r["gold"] is not None]
    shown = [r for r in rel if r["gold_shown"]]
    hit = [r for r in shown if r["chosen"] == r["gold"]]
    return {
        "recall": _share(r["gold_shown"] for r in rel),
        "choice": _share(r["chosen"] == r["gold"] for r in shown),
        "args_ok": _share(r["args_valid"] for r in hit),
        "end_to_end": _share(r["correct"] for r in rel),
        "irrelevance_accuracy": _share(r["correct"] for r in rows if r["gold"] is None),
        "mean_c_tools": sum(r["c_tools"] for r in rows) / len(rows) if rows else None,
    }


def paired(rows_a, rows_b):
    a = {r["id"]: r["correct"] for r in rows_a}
    b = {r["id"]: r["correct"] for r in rows_b}
    if a.keys() != b.keys():
        raise ValueError("paired comparison needs the same episode ids")
    gains = sum(b[i] and not a[i] for i in a)
    regressions = sum(a[i] and not b[i] for i in a)
    return {"n": len(a), "gains": gains, "regressions": regressions, "delta": (gains - regressions) / len(a)}


def knee(accuracy_by_n, tolerance):
    ns = sorted(accuracy_by_n)
    base, last = accuracy_by_n[ns[0]], ns[0]
    for n in ns[1:]:
        if base - accuracy_by_n[n] > tolerance:
            break
        last = n
    return last
