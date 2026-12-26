import pytest

import mapping
import signals
from pathsim import generate
from propagation import format_traceparent, parse_traceparent
from signals import Config, instrument

T, P = "4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7"
REQS = generate(2000, seed=3)


def test_traceparent_round_trip_and_flags():
    h = format_traceparent(T, P, True)
    assert h == f"00-{T}-{P}-01", "HINT: version-trace-parent-flags, all lowercase hex."
    assert parse_traceparent(h) == (T, P, True), "HINT: parsing is the inverse of formatting."
    assert parse_traceparent(f"00-{T}-{P}-02")[2] is False, "HINT: sampled is one bit, not the whole byte."


@pytest.mark.parametrize("bad", [None, "", "garbage", f"00-{'0' * 32}-{P}-01", f"00-{T}-{'0' * 16}-01",
                                 f"00-{T[:-1]}-{P}-01", f"00-{T.upper()}-{P}-01", f"ff-{T}-{P}-01", f"00-{T}-{P}-zz"])
def test_bad_header_starts_a_new_trace(bad):
    assert parse_traceparent(bad) is None, "HINT: a receiver must not adopt invalid context, and must not crash."


def test_healthy_path_is_connected_and_complete():
    t = instrument(REQS, Config())
    assert signals.orphan_rate(t.spans) == 0.0, "HINT: every child should reach a gateway span."
    assert signals.contract_completeness(t.spans) == 1.0, "HINT: cancelled and failed work is still ended and described."
    attempts = [s for s in t.spans if s.kind == "attempt"]
    assert len(attempts) == sum(len(r.attempts) for r in REQS), "HINT: a retry is new evidence, not an overwrite."
    assert len(t.ledger) == len(REQS)
    assert len({s.span_id for s in t.spans}) == len(t.spans), "HINT: span ids must be unique."


def test_cancel_keeps_partial_usage():
    t = instrument(REQS, Config())
    want = sum(a.output_tokens for r in REQS for a in r.attempts)
    assert mapping.total_output_tokens(t.spans) == want, "HINT: cancelled streams consumed tokens too."
    assert any(s.status == "cancelled" and s.kind == "attempt" for s in t.spans)


@pytest.mark.parametrize("hop", ["orchestrator", "attempt", "tool"])
def test_lost_header_shows_up_as_orphans(hop):
    t = instrument(REQS, Config(broken_hop=hop))
    broken = [s for s in t.spans if s.kind == hop]
    assert all(s.parent_id is None for s in broken), "HINT: without a header there is no parent to know."
    others = [s for s in t.spans if s.kind != "gateway"]
    lost = others if hop == "orchestrator" else broken
    assert signals.orphan_rate(t.spans) == pytest.approx(len(lost) / len(others)), \
        "HINT: a child of a disconnected span is disconnected too."


def test_head_sampling_is_per_trace_and_near_fraction():
    t = instrument(REQS, Config(sample_fraction=0.2))
    kept = {s.request_id for s in t.spans}
    assert 0.15 < len(kept) / len(REQS) < 0.25, "HINT: the id should behave as a uniform number."
    for rid in list(kept)[:100]:
        r = next(r for r in REQS if r.request_id == rid)
        n = sum(s.request_id == rid for s in t.spans)
        assert n == 2 + len(r.attempts) + r.tool_call, "HINT: a sampled trace arrives whole when context propagates."
    assert len(t.ledger) == len(REQS), "HINT: the ledger is not sampled."


def test_content_hook_ignores_trace_sampling():
    full = instrument(REQS, Config(content_hook=True))
    low = instrument(REQS, Config(content_hook=True, sample_fraction=0.01))
    want = sum(len(r.prompt) + len(r.output) for r in REQS)
    assert signals.content_bytes(low) == signals.content_bytes(full) == want, \
        "HINT: two independent switches; one does not bound the other."
    assert signals.content_bytes(instrument(REQS, Config())) == 0, "HINT: content capture is off by default."


def test_mapping_survives_rename_and_mixed_fleet():
    old = instrument(REQS[:1000], Config(revision="synthetic-r1")).spans
    new = instrument(REQS[1000:], Config(revision="synthetic-r2")).spans
    want = sum(a.output_tokens for r in REQS for a in r.attempts)
    assert mapping.total_output_tokens(old + new) == want, "HINT: during a rollout both revisions are live."
    assert mapping.hardcoded_total_output_tokens(old + new) < want
    assert signals.contract_completeness(new) == 1.0, "HINT: completeness must be judged in the span's own revision."


def test_unknown_revision_is_loud():
    spans = instrument(REQS[:20], Config()).spans
    for s in spans:
        s.revision = "synthetic-r9"
    with pytest.raises(mapping.UnknownRevision):
        mapping.total_output_tokens(spans)
    with pytest.raises(mapping.UnknownRevision):
        mapping.encode("synthetic-r9", {"attempt": 1})
    assert signals.contract_completeness(spans) == 0.0, "HINT: an unmappable span does not meet the contract."


def test_missing_field_lowers_completeness():
    spans = instrument(REQS[:50], Config()).spans
    a = next(s for s in spans if s.kind == "attempt")
    del a.attributes[mapping.SCHEMAS[a.revision]["output_tokens"]]
    g = next(s for s in spans if s.kind == "gateway")
    g.end = None
    assert signals.contract_completeness(spans) == pytest.approx((len(spans) - 2) / len(spans)), \
        "HINT: unended spans and missing attributes both break the contract."
