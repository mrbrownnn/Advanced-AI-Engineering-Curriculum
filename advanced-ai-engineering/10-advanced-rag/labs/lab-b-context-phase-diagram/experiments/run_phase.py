"""Lab B experiment: query route x packing x depth x budget x order, per slice.

Every cell answers the same cases with the same random draw, so differences are paired.
The reader is synthetic (fixtures/reader.py): read its assumptions before you read a number.
    python experiments/run_phase.py
"""
import itertools
import math
import pathlib
import sys
from collections import Counter

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
sys.path.insert(0, str(LAB / "fixtures"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from packing import fill_budget, order_context, select_context  # noqa: E402
from query_guard import changed_constraints, guarded  # noqa: E402
from reader import Assumptions, answer_is_correct  # noqa: E402
from stages import earliest_loss, has_evidence  # noqa: E402
from world import SLICES, Retriever, decompose_search, expand, make_world, rewrite  # noqa: E402

SEED = 3
chunks, cases = make_world(SEED)
index = Retriever(chunks)
ROUTES = {
    "original": lambda q: q,
    "rewrite": rewrite,
    "guarded": lambda q: guarded(q, rewrite(q)),
    "expand": expand,
    "decompose": None,
}
DEPTHS, BUDGETS, ORDERS = (3, 8, 20), (600, 1500), ("rank", "reverse", "ends")
PACKERS = {"concat": fill_budget,
           "select@0.8": lambda c, b: select_context(c, b, 0.8),
           "select@1.0": lambda c, b: select_context(c, b, 1.0)}
PROFILES = ("flat", "ends", "recency")

rows = []
for route, depth in itertools.product(ROUTES, DEPTHS):
    for case in cases:
        before = index.calls
        if route == "decompose":
            cands, drift = decompose_search(index, case, depth), set()
        else:
            q = ROUTES[route](case.query)
            cands, drift = index.search(q, depth), changed_constraints(case.query, q)
        searches = index.calls - before
        for (pname, pack), budget in itertools.product(PACKERS.items(), BUDGETS):
            picked = pack(cands, budget)
            opportunity = has_evidence(case.required, picked)
            tokens = sum(c.tokens for c in picked)
            for order, profile in itertools.product(ORDERS, PROFILES):
                ctx = order_context(picked, order)
                ok = answer_is_correct(case, ctx, Assumptions(profile))
                rows.append({"route": route, "depth": depth, "packer": pname, "budget": budget, "order": order,
                             "profile": profile, "slice": case.slice, "case": case.case_id,
                             "faithful": not drift, "in_candidates": has_evidence(case.required, cands),
                             "opportunity": opportunity, "correct": ok, "tokens": tokens,
                             "unreadable_in_context": sum(not c.readable for c in ctx),
                             # synthetic latency model: 0.05 s per search, 0.3 s per transform call
                             "latency_s": 0.05 * searches + 0.3 * (route != "original") + tokens / 5000,
                             "loss": earliest_loss(case.required, chunks, cands, ctx, ok)})


by_route = {route: [r for r in rows if r["route"] == route] for route in ROUTES}


def pick(route, **want):
    return [r for r in by_route[route] if all(r[k] == v for k, v in want.items())]


def rate(rs, key):
    return round(sum(r[key] for r in rs) / len(rs), 3)


def paired(a, b, key):
    """Mean of b - a over cases, with a normal 95% half-width. Unit: one case."""
    d = [int(y[key]) - int(x[key]) for x, y in zip(a, b)]
    assert [x["case"] for x in a] == [y["case"] for y in b]
    m = sum(d) / len(d)
    se = math.sqrt(sum((x - m) ** 2 for x in d) / (len(d) - 1) / len(d))
    return round(m, 3), round(1.96 * se, 3)


base = dict(depth=8, packer="select@1.0", budget=1500, order="rank", profile="flat")
report = {"cases_per_slice": len(cases) // len(SLICES)}
print(f"Route x slice at {base}; cells are opportunity / faithful / correct")
report["routes"] = {}
for route in ROUTES:
    cell = {s: [rate(pick(route=route, slice=s, **base), k) for k in ("opportunity", "faithful", "correct")] for s in SLICES}
    report["routes"][route] = cell
    print(f"  {route:10}", {s: "/".join(f"{x:.2f}" for x in v) for s, v in cell.items()})

print("Paired change in opportunity against the original query, same cell [mean, 95% half-width]")
report["route_effect"] = {}
for route in list(ROUTES)[1:]:
    e = {s: paired(pick(route="original", slice=s, **base), pick(route=route, slice=s, **base), "opportunity")
         for s in SLICES if s != "noanswer"}
    report["route_effect"][route] = e
    print(f"  {route:10}", e)

print("Packing: opportunity on answerable slices, original query")
report["packing"] = {}
for depth, budget in itertools.product(DEPTHS, BUDGETS):
    for p in PACKERS:
        rs = [r for r in pick(route="original", depth=depth, budget=budget, packer=p, order="rank", profile="flat")
              if r["slice"] != "noanswer"]
        v = {"all": rate(rs, "opportunity"), "tokens": round(rate(rs, "tokens")),
             "unreadable_chunks": sum(r["unreadable_in_context"] for r in rs),
             **{s: rate([r for r in rs if r["slice"] == s], "opportunity") for s in ("identifier", "negation")}}
        report["packing"][f"k{depth}/B{budget}/{p}"] = v
        print(f"  k={depth:2} B={budget:4} {p:11}", v)

print("Order: correct rate on answerable cases with opportunity, by assumed reader profile")
report["order"] = {}
for prof in PROFILES:
    v = {o: rate([r for r in pick(route="expand", depth=20, budget=1500, packer="select@1.0", order=o, profile=prof)
                  if r["opportunity"]], "correct") for o in ORDERS}
    report["order"][prof] = v
    print(f"  {prof:8}", v)

print("Depth on the no-answer slice (correct = abstained)")
report["noanswer_depth"] = {k: rate(pick(route="original", slice="noanswer", **{**base, "depth": k}), "correct") for k in DEPTHS}
print("  ", report["noanswer_depth"])
report["loss_stages"] = {r: dict(Counter(x["loss"] for x in pick(route=r, **base))) for r in ROUTES}
report["latency_s"] = {r: rate(pick(route=r, **base), "latency_s") for r in ROUTES}
print("Earliest loss by route:", report["loss_stages"])
print("Mean synthetic latency (s):", report["latency_s"])

KEEP = ("route", "depth", "packer", "slice", "case", "faithful", "in_candidates", "opportunity", "correct", "tokens", "loss")
raw = [{k: r[k] for k in KEEP} for r in rows if r["profile"] == "flat" and r["order"] == "rank"
       and r["budget"] == 1500 and r["packer"] != "select@0.8"]
path = labkit.write_run(LAB, "phase", raw, {
    "question": "Which transformation and packing choices raise evidence opportunity, on which slices?",
    "workload": {"seed": SEED, "chunks": len(chunks), "cases": len(cases), "cells": len(rows) // len(cases)},
    "aggregated_metrics": report,
    "known_limitations": ["raw.jsonl keeps one slice of the grid (see KEEP); the tables cover all cells",
                          "templated corpus and rewriter", "synthetic reader; order effects are assumed per profile"],
})
print(f"wrote {len(raw)} raw rows (flat profile, rank order, budget 1500) to {path}")
