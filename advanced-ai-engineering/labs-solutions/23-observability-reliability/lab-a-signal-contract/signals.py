"""Instrument the synthetic path and measure what the telemetry can still answer."""
from __future__ import annotations

from dataclasses import dataclass, field

import mapping
from pathsim import MODEL, new_id
from propagation import format_traceparent, parse_traceparent

KINDS = ("gateway", "orchestrator", "attempt", "tool")


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: str | None
    kind: str             # one of KINDS
    request_id: str
    start: float          # s
    end: float | None     # s
    status: str           # "ok" | "error" | "cancelled"
    revision: str
    attributes: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Config:
    revision: str = "synthetic-r1"
    sample_fraction: float = 1.0      # head sampling of trace envelopes
    content_hook: bool = False        # prompt/output capture, independent of sampling
    broken_hop: str | None = None     # a KIND whose incoming traceparent header is lost


@dataclass
class Telemetry:
    spans: list            # exported (sampled) spans only
    ledger: list           # one dict per request: request_id, terminal, attempts
    content: list          # one dict per captured request: request_id, bytes


def sample_decision(trace_id: str, fraction: float) -> bool:
    """Head sampling from the trace id alone: same id, same answer, at every hop.

    Use the last 14 hex digits as a uniform number in [0, 1) and keep if it is < fraction.
    """
    return int(trace_id[-14:], 16) / 16 ** 14 < fraction


def instrument(requests, cfg: Config) -> Telemetry:
    """Emit spans, ledger rows and content records for every request.

    Tree per request: gateway -> orchestrator -> one "attempt" span per provider attempt,
    plus one "tool" span if the request calls a tool (child of orchestrator).

    Ids: trace_id = new_id(request_id, "trace", length=32); span_id = new_id(request_id, tag)
    with a different tag for every span.

    Context crosses each hop as a traceparent header (format it in the parent, parse it in
    the child). If cfg.broken_hop names the child's kind, the header does not arrive: the
    child starts a new trace (a new trace id) with parent_id None.

    A span is exported only if sample_decision(its trace id) is true. A child that received
    a header obeys the header's sampled flag instead of deciding again.

    Times: gateway and orchestrator span the request; attempts use the attempt clocks;
    the tool span lies inside the request. Every span is ended, including cancelled ones.
    Status: gateway/orchestrator = request terminal; attempt = attempt outcome; tool "ok".

    Attributes: only attempt spans carry them, encoded with mapping.encode for
    cfg.revision: model, input_tokens, output_tokens, attempt (1, 2, ...).

    Ledger: one row per request ALWAYS, sampled or not.
    Content: if cfg.content_hook, one record per request ALWAYS, sampled or not, with the
    UTF-8 byte count of prompt plus output.
    """
    spans, ledger, content = [], [], []
    for r in requests:
        ledger.append({"request_id": r.request_id, "terminal": r.terminal, "attempts": len(r.attempts)})
        if cfg.content_hook:
            content.append({"request_id": r.request_id,
                            "bytes": len(r.prompt.encode()) + len(r.output.encode())})
        root = _span(r, cfg, None, "gateway", "gateway", r.start, r.end, r.terminal)
        orch = _span(r, cfg, root, "orchestrator", "orch", r.start, r.end, r.terminal)
        children = []
        for i, a in enumerate(r.attempts, 1):
            values = {"model": MODEL, "input_tokens": r.input_tokens,
                      "output_tokens": a.output_tokens, "attempt": i}
            s = _span(r, cfg, orch, "attempt", f"attempt{i}", a.start, a.end, a.outcome)
            s[0].attributes = mapping.encode(cfg.revision, values)
            children.append(s)
        if r.tool_call:
            children.append(_span(r, cfg, orch, "tool", "tool", r.end - 0.005, r.end, "ok"))
        spans += [s for s, sampled in (root, orch, *children) if sampled]
    return Telemetry(spans, ledger, content)


def _span(r, cfg, parent, kind, tag, start, end, status):
    ctx = None
    if parent is not None and cfg.broken_hop != kind:
        p, sampled = parent
        ctx = parse_traceparent(format_traceparent(p.trace_id, p.span_id, sampled))
    if ctx:
        trace_id, parent_id, sampled = ctx
    else:
        parts = (r.request_id, "trace") if parent is None else (r.request_id, "trace", tag)
        trace_id, parent_id = new_id(*parts, length=32), None
        sampled = sample_decision(trace_id, cfg.sample_fraction)
    span = Span(trace_id, new_id(r.request_id, tag), parent_id, kind, r.request_id,
                start, end, status, cfg.revision)
    return span, sampled


def orphan_rate(spans) -> float:
    """Fraction of non-gateway spans with no parent chain to a gateway span in the same trace.

    A span that starts a brand-new trace is an orphan even though its parent_id is None.
    Return 0.0 if there are no non-gateway spans.
    """
    by_key = {(s.trace_id, s.span_id): s for s in spans}
    total = orphans = 0
    for s in spans:
        if s.kind == "gateway":
            continue
        total += 1
        node = s
        while node is not None and node.kind != "gateway":
            node = by_key.get((node.trace_id, node.parent_id))
        orphans += node is None
    return orphans / total if total else 0.0


def contract_completeness(spans) -> float:
    """Fraction of spans that satisfy the contract. Return 0.0 for an empty list.

    Every span: end is set and >= start, status in {"ok","error","cancelled"}, revision is
    known to the mapping layer. Attempt spans also: model, input_tokens, output_tokens and
    attempt are all readable through mapping.read (0 is a value; missing is not).
    """
    good = 0
    for s in spans:
        ok = s.end is not None and s.end >= s.start and s.status in {"ok", "error", "cancelled"}
        ok = ok and s.revision in mapping.SCHEMAS
        if ok and s.kind == "attempt":
            ok = all(mapping.read(s, k) is not None for k in mapping.SCHEMAS[s.revision])
        good += ok
    return good / len(spans) if spans else 0.0


def content_bytes(telemetry: Telemetry) -> int:
    """Total captured content bytes."""
    return sum(c["bytes"] for c in telemetry.content)
