"""Lab B: does a transformation keep identifiers, negation and time?"""
import pytest
from query_guard import changed_constraints, guarded
from world import expand, rewrite

HINT = "HINT: list the tokens that carry a digit, and whether each query is negated. Compare both ways."


@pytest.mark.parametrize("a,b,want", [
    ("How is oak error ERR-4012 fixed?", "oak error fixed", {"err-4012"}),
    ("How is oak error ERR-4012 fixed?", "fix for err-4012 oak error", set()),
    ("oak error ERR-4012", "oak error ERR-4021", {"err-4012", "err-4021"}),
    ("oak limit in 2024?", "oak limit 2024", set()),
    ("oak limit", "oak limit 2025", {"2025"}),
    ("upgrade to v2.1.", "upgrade v2.1", set()),
    ("Which plan does not support SSO?", "plan support sso", {"not"}),
    ("Which plan doesn't support SSO?", "plan without sso support", set()),
    ("plans with SSO", "plans with no SSO", {"not"}),
    ("notable plans", "plans", set()),
    ("limit without ERR-7 in 2024", "limit", {"not", "err-7", "2024"}),
])
def test_changed_constraints(a, b, want):
    got = changed_constraints(a, b)
    assert got == want, f"{a!r} -> {b!r}: got {got}. {HINT}"


def test_guard_falls_back_only_when_needed():
    q = "What is the oak timeout?"
    assert guarded(q, rewrite(q)) == rewrite(q) != q, "HINT: a harmless rewrite should be used."
    q = "What is the oak request quota in 2024?"
    assert guarded(q, rewrite(q)) == q, HINT
    assert guarded(q, expand(q)) == expand(q), "HINT: added synonyms are not constraints."
