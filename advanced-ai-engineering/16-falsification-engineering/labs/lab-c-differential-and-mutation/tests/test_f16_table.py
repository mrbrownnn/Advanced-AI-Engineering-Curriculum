import adequacy as ad
import f16_suite as f16
from payments import FIXED

H = "HINT: each row of the Lesson 16.4 table is one Config change; each test is one observation."

TABLE = {"M1": ["T3"], "M2": ["T3", "T4"], "M3": ["T1", "T3"], "M4": ["T3"], "M5": [], "M6": []}


def test_base_passes_everything():
    assert set(f16.TESTS) == {"T1", "T2", "T3", "T4"}, H
    assert all(t(FIXED) for t in f16.TESTS.values()), "HINT: a test that fails on the base system kills nothing."
    assert f16.PROBE(FIXED)


def test_kill_table():
    assert set(f16.MUTANTS) == set(TABLE) and all(m != FIXED for m in f16.MUTANTS.values()), H
    matrix = ad.kill_matrix(f16.MUTANTS, f16.TESTS)
    assert {k: v["killers"] for k, v in matrix.items()} == TABLE, H


def test_score_before_and_after_promotion():
    before = {k: v for k, v in f16.TESTS.items() if k != "T3"}
    for tests, want in ((before, 0.40), (f16.TESTS, 0.80)):
        assert ad.triage(ad.kill_matrix(f16.MUTANTS, tests), {"M5"})["score"] == want, H


def test_m6_is_not_equivalent():
    assert not f16.PROBE(f16.MUTANTS["M6"]), "HINT: find an execution where M6 and the base differ."
