"""Lab D: mixtures and ancestry (Lesson 8.5)."""
import numpy as np
import pytest

import mixtures as M
from world import generate, judge, real_records


def recs(origin, n, tokens):
    return [{"id": f"{origin}{i}", "origin": origin, "x": (0.0, 0.0), "y": 0, "tokens": tokens} for i in range(n)]


def test_share_depends_on_the_unit():
    mix = recs("real", 7000, 300) + recs("synthetic", 3000, 900)
    assert M.synthetic_share(mix, "examples") == pytest.approx(0.30), "HINT: Lesson 8.5: 3,000 of 10,000 examples."
    assert M.synthetic_share(mix, "tokens") == pytest.approx(0.5625), "HINT: Lesson 8.5: 2.7M of 4.8M tokens."
    with pytest.raises(ValueError):
        M.synthetic_share(mix, "percent")


@pytest.mark.parametrize("share", [0.0, 0.1, 0.3, 0.6, 1.0])
def test_compose_keeps_the_budget_and_the_share(share):
    rng = np.random.default_rng(0)
    real, syn = real_records(rng, 120), recs("synthetic", 90, 450)
    mix = M.compose(real, syn, 60_000, share, 1)
    total = sum(r["tokens"] for r in mix)
    assert 60_000 - 850 < total <= 60_000, f"{total} tokens. HINT: equal budget means synthetic tokens replace real ones."
    assert M.synthetic_share(mix, "tokens") == pytest.approx(share, abs=0.012), "HINT: the share is by tokens, not by examples."
    origins = [r["origin"] for r in mix]
    assert origins == sorted(origins), "HINT: real part first."


def test_compose_repeats_only_after_a_full_epoch():
    real = recs("real", 10, 100)
    ids = [r["id"] for r in M.compose(real, [], 2500, 0.0, 3)]
    assert len(ids) == 25 and len(set(ids[:10])) == len(set(ids[10:20])) == 10, "HINT: use every record once before any twice."
    assert ids == [r["id"] for r in M.compose(real, [], 2500, 0.0, 3)], "HINT: same seed, same list."
    assert ids != [r["id"] for r in M.compose(real, [], 2500, 0.0, 4)], "HINT: the seed must change the order."


def test_compose_refuses_impossible_requests():
    for args in ((recs("real", 3, 10), [], 100, 0.5), ([], recs("synthetic", 3, 10), 100, 0.5), (recs("real", 3, 10), [], 100, 1.2)):
        with pytest.raises(ValueError):
            M.compose(*args, 0)


def lineage():
    rng = np.random.default_rng(0)
    real = real_records(rng, 40)
    one = judge(rng, generate(rng, real, 30, 1), real, "independent")
    two = judge(rng, generate(rng, one, 30, 2), one, "independent")
    return real, one, two


def test_ancestry_complete_across_rounds():
    real, one, two = lineage()
    assert M.ancestry_errors(two + one + real) == {}, "HINT: parents may appear later in the list, and seed 0 is a value."
    got = M.ancestry_errors(two + real)
    assert set(got) == {r["id"] for r in two} and set(map(tuple, got.values())) == {("ungrounded",)}, \
        "HINT: round 2 descends from round 1; without round 1 the chain to a real record is broken."


def test_ancestry_problems():
    real, one, _ = lineage()
    a, b, c = (dict(r) for r in one[:3])
    del a["generator"]
    a["judge"] = ""
    b["parents"] = []
    c["parents"] = [real[0]["id"], "unknown"]
    got = M.ancestry_errors(real + [a, b, c])
    assert got == {a["id"]: ["generator", "judge"], b["id"]: ["parents"], c["id"]: ["ungrounded"]}, \
        "HINT: every parent must be grounded, not only one of them."
    x, y = dict(one[3]), dict(one[4])
    x["parents"], y["parents"] = [y["id"]], [x["id"]]
    assert M.ancestry_errors(real + [x, y]) == {x["id"]: ["ungrounded"], y["id"]: ["ungrounded"]}, \
        "HINT: two synthetic records that cite each other have no real source."


def test_novelty_looks_both_ways():
    real = [(0, 0), (0, 1), (10, 10), (20, 20)]
    got = M.novelty([(0, 0.1), (0, 0.2), (5, 5)], real, 1.0)
    assert got["novel"] == pytest.approx(1 / 3), "HINT: only (5, 5) is far from every real point."
    assert got["real_covered"] == pytest.approx(1 / 2), "HINT: nothing synthetic is near (10, 10) or (20, 20)."
