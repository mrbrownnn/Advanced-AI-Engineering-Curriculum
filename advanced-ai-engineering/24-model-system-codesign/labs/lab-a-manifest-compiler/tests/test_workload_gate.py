"""The generator must be matched by construction of the draw, and the gate must not leak."""
import copy

import numpy as np
import pytest

from gate import comparable, contract_hash, gate_failures
from workload import Request, cdf_gap, is_matched, length_gaps, matched_workload
from world import GATE, LENGTH_TOLERANCE, WORKLOAD

GOOD = {"quality": {"aggregate": (-0.6, 0.3), "long_context": (-0.9, 0.4)},
        "latency": dict(GATE["latency_limits"]), "failures": 1, "requests": 1000}


def test_cdf_gap():
    assert cdf_gap([1, 2, 3], [1, 2, 3]) == 0 and cdf_gap([1, 2], [5, 6]) == 1
    assert cdf_gap([1, 1, 1, 2], [1, 2, 2, 2]) == pytest.approx(0.5), "HINT: step over all ties before you compare."
    assert cdf_gap([1, 2, 3, 4], [1, 2]) == pytest.approx(0.5), "HINT: the samples may differ in size."


def test_seeds_change_the_order_but_not_the_population():
    a, b = matched_workload(WORKLOAD, 400, 1), matched_workload(WORKLOAD, 400, 2)
    assert a == matched_workload(WORKLOAD, 400, 1), "HINT: same seed, same list."
    assert [r.arrival_s for r in a] != [r.arrival_s for r in b], "HINT: arrivals are random."
    assert [r.prompt_tokens for r in a] != [r.prompt_tokens for r in b], "HINT: the order is random."
    assert max(length_gaps(a, b).values()) < 0.01, f"{length_gaps(a, b)} HINT: does the seed still pick the lengths?"
    assert is_matched(a, b, LENGTH_TOLERANCE)


def test_population_follows_the_contract():
    w = matched_workload(WORKLOAD, 401, 3)
    assert [r.id for r in w] == list(range(401)) and all(x.arrival_s < y.arrival_s for x, y in zip(w, w[1:]))
    chat = [r for r in w if r.kind == "chat"]
    assert len(chat) in (280, 281), "HINT: class counts are not a random draw."
    assert np.mean([r.prompt_tokens for r in chat]) == pytest.approx(2100, rel=0.04), \
        "HINT: mean_prompt is the arithmetic mean, not the median of the lognormal."
    logs = np.log([r.prompt_tokens for r in chat])
    assert logs.std() == pytest.approx(0.8, rel=0.05), "HINT: sigma lives in log space."
    assert abs(np.corrcoef(logs, [r.output_tokens for r in chat])[0, 1]) < 0.2, "HINT: pair lengths at random."
    assert abs(np.corrcoef(logs, [r.arrival_s for r in chat])[0, 1]) < 0.2, "HINT: long prompts must not arrive last."


def test_arrivals_are_poisson():
    gaps = np.diff([0.0] + [r.arrival_s for r in matched_workload(WORKLOAD, 4000, 5)])
    assert gaps.mean() == pytest.approx(0.2, rel=0.06), "HINT: rate_per_s is requests per second."
    assert gaps.std() / gaps.mean() == pytest.approx(1.0, abs=0.08), "HINT: evenly spaced arrivals have no bursts."


def test_gaps_are_per_class():
    a = [Request(i, "chat" if i < 90 else "documents", i, 100, 10) for i in range(100)]
    b = [Request(r.id, r.kind, r.arrival_s, 100 if r.kind == "chat" else 900, 10) for r in a]
    g = length_gaps(a, b)
    assert g["documents/prompt"] == 1 and g["chat/prompt"] == 0 and g["mix"] == 0, "HINT: do not pool the classes."
    assert not is_matched(a, b, 0.2), "HINT: every entry has to be inside the tolerance."
    only_chat = [r for r in a if r.kind == "chat"]
    assert length_gaps(a, only_chat)["documents/prompt"] == 1.0, "HINT: a class that vanished is not a match."
    assert length_gaps(a, only_chat)["mix"] == pytest.approx(0.1)


def test_gate_worked_examples():
    assert gate_failures(GATE, GOOD) == [], "HINT: both lower bounds are above the margin; a limit that is met passes."
    bad = copy.deepcopy(GOOD)
    bad["quality"]["long_context"] = (-1.4, -0.2)
    assert gate_failures(GATE, bad) == ["quality/long_context"], "HINT: compare the low end, slice by slice."
    assert comparable(GATE, {"mha": GOOD, "gqa": bad}) == ["mha"], "HINT: a cheap candidate that fails is out."
    edge = copy.deepcopy(GOOD)
    edge["quality"]["aggregate"] = (-1.0, 0.5)
    assert gate_failures(GATE, edge) == ["quality/aggregate"], "HINT: strictly above."


def test_missing_evidence_fails():
    for drop, name in (("quality", "quality/long_context"), ("latency", "latency/chat_p95_ttft_s"), ("failures", "failure_rate")):
        e = copy.deepcopy(GOOD)
        if drop == "failures":
            del e["failures"]
        else:
            del e[drop][name.split("/")[1]]
        assert gate_failures(GATE, e) == [name], "HINT: nobody measured it, so nobody may claim it."
    assert gate_failures(GATE, {**GOOD, "failures": 20}) == ["failure_rate"], "HINT: failed requests count."


def test_contract_hash():
    flipped = dict(reversed(list(GATE.items())))
    assert contract_hash(GATE) == contract_hash(flipped), "HINT: key order is not content."
    moved = copy.deepcopy(GATE)
    moved["quality_margins"]["long_context"] = 2.0
    assert contract_hash(GATE) != contract_hash(moved), "HINT: nested values are content."
