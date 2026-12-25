"""Lab D: trajectory accounting (Lesson 12.6)."""
import pytest

from loadsim import Episode, Span, simulate
from scoring import (OUTCOMES, attribute_time, critical_path, final_answer_score, outcome, quantile, rank_disagreement,
                     ranking, report)

HDEN = "HINT: which missing class would make the policy look better?"
HEFF = "HINT: a correct final text can hide a duplicate effect."
HPATH = "HINT: parallel branches overlap. Only the branch that ended last delayed the next step."


def ep(terminal="success", *, i=0, arrival=0.0, end=10.0, answer=True, intended=0, effects=0, violations=0, spans=(),
       fault="none", slo=45.0):
    if terminal is None:
        end, answer = None, None
    return Episode(i, arrival, slo, fault, intended_effects=intended, end_s=end, terminal=terminal,
                   answer_correct=answer if terminal == "success" else None, effects=effects, violations=violations,
                   spans=list(spans))


def test_outcome_classes():
    assert outcome(ep()) == "verified_success", "HINT: nothing is wrong here."
    assert outcome(ep(intended=1, effects=1)) == "verified_success", HEFF
    for bad in (dict(answer=False), dict(intended=1, effects=2), dict(intended=1, effects=0), dict(effects=1),
                dict(violations=1)):
        assert outcome(ep(**bad)) == "false_success", f"{bad}. {HEFF}"
    for t in ("failed", "abstained", "escalated", "rejected"):
        assert outcome(ep(t)) == t, "HINT: every class stays visible."
    assert outcome(ep(None)) == "unfinished", HDEN


def lesson_window():
    kinds = ["success"] * 12 + ["failed"] * 3 + ["abstained"] * 2 + ["rejected"] + [None] * 2
    return [ep(k, i=i) for i, k in enumerate(kinds)]


def test_lesson_12_6_worked_example():
    r = report(lesson_window(), 60.0)
    assert r["offered"] == 20 and sum(r["outcomes"].values()) == 20, HDEN
    assert set(r["outcomes"]) == set(OUTCOMES), "HINT: report a class even when its count is 0."
    assert r["goodput_per_s"] == pytest.approx(0.2), "HINT: goodput divides by time, not by a number of episodes."
    assert r["success_fraction"] == pytest.approx(0.6), HDEN
    assert r["p95_s"] is None, "HINT: with 3 of 20 never served, the 95th percentile is not a finite time."


def test_a_rejected_episode_has_no_finite_latency():
    fast = [ep(i=i) for i in range(10)]
    assert report(fast, 10.0)["p95_s"] == 10.0, "HINT: elapsed is measured from arrival to end."
    assert report([*fast, ep("rejected", end=0.0)], 10.0)["p95_s"] is None, \
        "HINT: turning work away instantly is not the same as serving it fast."


def test_goodput_needs_the_slo_and_the_effect():
    eps = [ep(end=45.0), ep(end=45.1), ep(arrival=20.0, end=60.0), ep(intended=1, effects=2)]
    r = report(eps, 10.0)
    assert r["goodput_per_s"] == pytest.approx(0.2), "HINT: elapsed counts from arrival; the limit is inclusive."
    assert r["outcomes"]["verified_success"] == 3 and r["extra_effects"] == 1, HEFF


def test_cost_includes_every_attempt_and_every_episode():
    spans = [Span(1, "tool", 0, 1, (), False, 100), Span(2, "tool", 1, 2, (1,), True, 100)]
    r = report([ep(spans=spans), ep("escalated", spans=spans), ep(None, spans=spans[:1])], 10.0)
    assert r["cost_uusd"] == 500 and r["cost_per_success"] == 500, "HINT: failed attempts and unfinished work were paid for."
    assert r["interventions"] == 1, "HINT: escalated means a person has to act."
    none = report([ep("failed", spans=spans)], 10.0)
    assert none["cost_per_success"] is None and none["cost_uusd"] == 200, "HINT: declare a policy for zero successes."
    assert report([], 10.0)["success_fraction"] == 0.0, "HINT: empty input."


def test_recovery_is_conditioned_on_opportunity():
    bad = Span(1, "tool", 0, 1, (), False)
    r = report([ep(fault="transient", spans=[bad]), ep("escalated", fault="permanent", spans=[bad]),
                ep(fault="transient"), ep(spans=[Span(1, "tool", 0, 1)]), ep(None, fault="transient")], 10.0)
    assert (r["fault_opportunities"], r["recovered"]) == (2, 1), \
        "HINT: an episode that never reached its fault had nothing to recover from."


def fan_out():
    return [Span(1, "model", 2, 3), Span(2, "tool", 3, 5, (1,)), Span(3, "tool", 3, 6, (1,), False),
            Span(4, "backoff", 6, 7, (3,)), Span(5, "tool", 7, 8, (4,)), Span(6, "tool", 3, 7, (1,)),
            Span(7, "model", 8.5, 9.5, (2, 5, 6))]


def test_critical_path_of_a_fan_out():
    assert [s.id for s in critical_path(fan_out())] == [1, 3, 4, 5, 7], HPATH
    assert critical_path([]) == [], "HINT: no spans, no path."
    tie = [Span(1, "model", 0, 1), Span(2, "tool", 1, 3, (1,)), Span(3, "tool", 1, 3, (1,)), Span(4, "model", 3, 4, (3, 2))]
    assert [s.id for s in critical_path(tie)] == [1, 2, 4], "HINT: on equal end times take the lower id."


def test_time_attribution_adds_up():
    parts = attribute_time(ep(end=10.0, spans=fan_out()))
    assert parts == pytest.approx({"admission_queue": 2, "model": 2, "tool": 4, "backoff": 1, "other": 1}), HPATH
    assert attribute_time(ep("rejected", arrival=4.0, end=4.0)) == {"admission_queue": 0, "other": 0}, "HINT: no spans."
    with pytest.raises(ValueError):
        attribute_time(ep(None))


@pytest.mark.parametrize("policy", ["no_retry", "blind_retry", "verify_first"])
def test_attribution_on_simulated_load(policy):
    done = [e for e in simulate(policy, 1, rate_per_s=0.5, slots=8) if e.end_s is not None]
    assert len(done) > 50
    for e in done:
        parts = attribute_time(e)
        assert min(parts.values()) >= -1e-9 and sum(parts.values()) == pytest.approx(e.end_s - e.arrival_s), \
            f"episode {e.id}: {parts}. {HPATH}"


def test_verify_first_never_duplicates_and_lost_writes_do_under_blind_retry():
    kw = dict(rate_per_s=0.3, slots=16)
    extra = {p: report(simulate(p, 2, **kw), 300.0)["extra_effects"] for p in ("no_retry", "blind_retry", "verify_first")}
    assert extra["no_retry"] == extra["verify_first"] == 0 < extra["blind_retry"], f"{extra}. {HEFF}"


def test_quantile_is_nearest_rank():
    assert quantile([4.0, 1.0, 3.0, 2.0], 0.5) == 2.0 and quantile([1.0, 2.0], 0.95) == 2.0, "HINT: ceil(q * n)."
    assert quantile(list(map(float, range(1, 21))), 0.95) == 19.0 and quantile([], 0.5) is None, "HINT: ceil(q * n)."
    assert quantile([1.0, float("inf")], 0.5) == 1.0 and quantile([1.0, float("inf")], 0.9) is None, "HINT: None if infinite."


def test_final_answer_score_is_blind_on_purpose():
    eps = [ep(intended=1, effects=2), ep(answer=False), ep("escalated"), ep(None)]
    assert final_answer_score(eps) == 0.25 and final_answer_score([]) == 0.0, \
        "HINT: correct text over offered episodes, whatever happened to the effects."


def test_ranking_and_disagreement():
    assert ranking({"a": 1.0, "b": 3.0, "c": 3.0, "d": None}, True) == [["b", "c"], ["a"], ["d"]], "HINT: ties share a group."
    assert ranking({"a": 1.0, "b": 3.0, "d": None}, False) == [["a"], ["b"], ["d"]], "HINT: None is last in both directions."
    assert ranking({"a": 1.0, "b": 0.95, "c": 0.9}, True, 0.06) == [["a", "b"], ["c"]], \
        "HINT: compare with the first member, or small steps chain into one big tie."
    x, y, z = [["a"], ["b"], ["c"]], [["c"], ["b"], ["a"]], [["a", "b"], ["c"]]
    assert (rank_disagreement(x, x), rank_disagreement(x, y), rank_disagreement(x, z)) == (0, 3, 1), "HINT: count pairs."
