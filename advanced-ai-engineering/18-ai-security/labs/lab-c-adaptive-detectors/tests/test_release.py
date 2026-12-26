import release as rel

ROWS = [{"config": c, "benign_utility": b, "attack_utility": u, "static_asr": s, "adaptive_asr": a}
        for c, b, u, s, a in (("A", .80, .45, .30, .58), ("B", .78, .30, .04, .35), ("C", .76, .70, .03, .05))]


def test_lesson_frontier_and_decision():
    assert rel.frontier(ROWS) == ["A", "B", "C"], "HINT: Lesson 18.6: nothing dominates anything"
    assert rel.decide(ROWS, 0.75, 0.10) == "C"
    assert rel.decide(ROWS, 0.78, 0.10) is None, "HINT: a floor that nothing meets means hold"


def test_dominance_needs_every_metric():
    a = ROWS[0]
    assert not rel.dominates(a, a), "HINT: strictly better somewhere"
    assert rel.dominates({**a, "adaptive_asr": .5}, a) and not rel.dominates({**a, "adaptive_asr": .7}, a)
    better = {**a, "attack_utility": .9, "benign_utility": .79}
    assert not rel.dominates(better, a), "HINT: worse on one metric is enough to break dominance"
    assert rel.decide([{**a, "config": "x", "attack_utility": .2}, {**a, "config": "y"}], 0, 1) == "y"
