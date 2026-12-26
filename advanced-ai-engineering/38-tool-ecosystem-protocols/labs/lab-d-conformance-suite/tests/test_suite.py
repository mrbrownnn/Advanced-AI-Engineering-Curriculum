import pytest

from suite import CHECKS, RELIED, classify, run_suite
from target import CONFIGS, MockTarget, Response, variant


def results(config):
    return run_suite(lambda: MockTarget(config))


def failing(config):
    return {k for k, o in results(config)["outcomes"].items() if not o.passed}


def test_classify():
    res = lambda **b: Response(200, body=b)
    assert classify(Response(401)) == "http_401" and classify(Response(403)) == "http_403"
    assert classify(res(error={"code": -1})) == "protocol_error"
    assert classify(res(result={"isError": True})) == "tool_error", "HINT: a result can still report failure."
    assert classify(res(result={"isError": False})) == "success"


def test_covers_every_relied_requirement():
    r = results(CONFIGS["conforming"])
    assert set(CHECKS) >= set(RELIED) and r["coverage"] == 1.0, "HINT: an untested requirement is outside the claim."
    assert r["conformant"] and failing(CONFIGS["conforming"]) == set(), \
        "HINT: a conforming server must pass every check."


MUTANTS = [
    (dict(unknown_tool_as_result=True), "unknown_tool"),
    (dict(checks_audience=False), "wrong_audience"),
    (dict(lookup_fails_open=True), "schema_lookup"),
    (dict(duplicate_replaces=True), "duplicate_name"),
    (dict(accepts_unknown_version=True), "unknown_version"),
    (dict(version_error_code=-32602), "unknown_version"),
    (dict(version_error_lists_supported=False), "unknown_version"),
    (dict(invalid_args_as_protocol_error=True), "invalid_args"),
    (dict(logs_rejected_values=True), "invalid_args"),
    (dict(scope_failure_status=401), "insufficient_scope"),
]


@pytest.mark.parametrize("switch,requirement", MUTANTS, ids=[str(m[0]) for m in MUTANTS])
def test_each_defect_is_found_and_only_it(switch, requirement):
    assert failing(variant(**switch)) == {requirement}, \
        "HINT: assert what the requirement says on the wire and in the logs, nothing more and nothing less."


def test_reject_everything_is_not_conformance():
    assert "wrong_audience" in failing(variant(rejects_all_tokens=True)), \
        "HINT: a 401 proves nothing unless the right token is accepted."


def test_configurations():
    assert failing(CONFIGS["sdk_default"]) == {"unknown_tool", "wrong_audience", "schema_lookup"}, \
        "HINT: compare your expectations with the table in Lesson 38.6."
    assert failing(CONFIGS["sdk_hardened"]) == {"unknown_tool", "schema_lookup"}, \
        "HINT: the hardened configuration changes one setting."


def test_crash_and_empty_suite():
    def boom():
        raise RuntimeError("down")

    r = run_suite(boom)
    assert r["outcomes"] and not any(o.passed for o in r["outcomes"].values()), \
        "HINT: a check that cannot run must not pass."
    saved = dict(CHECKS)
    try:
        CHECKS.clear()
        r = results(CONFIGS["conforming"])
        assert r["coverage"] == 0 and r["conformant"] is False, "HINT: no tests, no claim."
    finally:
        CHECKS.update(saved)
