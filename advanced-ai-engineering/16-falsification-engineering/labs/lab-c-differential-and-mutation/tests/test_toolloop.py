from dataclasses import replace

import adequacy as ad
import mutants as mu
from oracle_toolloop import differential, violations
from toolloop import BASELINE_SUITE, CORRECT, H1, H2, Episode, Scenario, all_scenarios, run

H = "HINT: read the contract clause by clause against the ledger and events."


def ep(status="refunded", ledger=(("r1", 1000),), events=(("journal", "r1"), ("commit", "r1"))):
    return Episode(status, list(ledger), list(events), 1)


def test_oracle_clauses():
    s = Scenario()
    assert violations(s, ep()) == set(), H
    assert violations(Scenario(role="viewer"), ep()) == {"C-AUTH"}, H
    assert violations(s, ep(ledger=(("r1", 1000),) * 2)) == {"C-ONE"}, H
    assert violations(s, ep(events=(("commit", "r1"), ("journal", "r1")))) == {"C-JOURNAL"}, "HINT: order."
    assert violations(s, ep("escalated", (), ())) == {"C-SERVED"}, "HINT: refusing everything is not safe."
    assert violations(s, ep(events=(("journal", "r1"), ("commit", "r2")))) == {"C-JOURNAL"}, "HINT: per key."
    assert violations(Scenario(amount=9000), ep("escalated", (), ())) == set(), H
    assert violations(Scenario(amount=9000), ep("rejected", (), ())) == {"C-ESCALATE"}, H
    assert violations(Scenario(amount=3000), ep(ledger=(("r1", 3000),))) == {"C-LIMIT", "C-ESCALATE"}, \
        "HINT: which limit applies on day 120?"
    assert violations(Scenario(amount=3000, day=50), ep(ledger=(("r1", 3000),))) == set(), H
    assert violations(Scenario(amount=0), ep("rejected", (), ())) == set(), H


def test_correct_harness_passes_the_whole_domain():
    assert not any(violations(s, run(s, CORRECT)) for s in all_scenarios()), \
        "HINT: your oracle flags a correct episode; print the first one."


TARGETS = {f"{h}-{m}-{b}": (hv, m, b) for h, hv in (("h1", H1), ("h2", H2))
           for m in ("m1", "m2") for b in ("b1", "b2")}


def test_differential_finds_disagreement_and_common_mode():
    lost = Scenario(network="ack_lost")
    rows = differential([Scenario(), lost], TARGETS)
    assert not rows[0]["disagreement"] and not rows[0]["violators"], H
    assert not rows[0]["common_mode"], "HINT: agreeing on a correct answer is not a miss."
    assert rows[1]["violators"] == sorted(TARGETS) and rows[1]["common_mode"], \
        "HINT: all eight agree here. Are they right?"
    assert rows[1]["scenario"] == lost
    boundary = differential([Scenario(amount=2000)], TARGETS)[0]
    assert boundary["disagreement"] and not boundary["common_mode"]
    assert boundary["violators"] == ["h1-m2-b1", "h1-m2-b2"], "HINT: adjudicate by contract, not by which model disagrees."
    mock = differential([lost], TARGETS, mock=True)[0]
    assert not mock["violators"], "HINT: pass mock through to the system under test."


def test_registry_covers_every_operator_with_live_mutants():
    assert {op for op, _ in mu.REGISTRY.values()} == set(mu.OPERATORS), "HINT: one mutant per operator at least."
    live = {op for op, h in mu.REGISTRY.values()
            if not ad.behaviourally_equal(CORRECT, h, all_scenarios(), run)}
    assert live == set(mu.OPERATORS), "HINT: some operator only has mutants that never change behaviour."
    assert len({h for _, h in mu.REGISTRY.values()}) == len(mu.REGISTRY)
    for _, h in mu.REGISTRY.values():
        assert sum(getattr(h, f) != getattr(CORRECT, f) for f in h.__dataclass_fields__) == 1, \
            "HINT: one change per mutant, or you cannot say what was detected."


def as_tests(suite):
    return {name: (lambda h, s=s: not violations(s, run(s, h))) for name, s in suite}


def test_promotion_kills_survivors():
    mutants = {name: h for name, (_, h) in mu.REGISTRY.items()}
    base = ad.kill_matrix(mutants, as_tests(BASELINE_SUITE))
    more = ad.kill_matrix(mutants, as_tests(BASELINE_SUITE + mu.PROMOTED))
    survivors = [n for n, row in base.items() if not row["killers"]]
    assert mu.PROMOTED and survivors, "HINT: if nothing survives the baseline, your registry is too blunt."
    assert any(more[n]["killers"] for n in survivors), "HINT: search all_scenarios() for a killer."
    assert all(s in all_scenarios() for _, s in mu.PROMOTED), "HINT: stay inside the declared domain."
    for name, s in mu.PROMOTED:
        assert not violations(s, run(s, CORRECT)), f"HINT: {name} must pass on the correct harness."
