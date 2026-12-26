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
    raise NotImplementedError("HINT: the decision must be a pure function of the id")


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
    raise NotImplementedError("HINT: ledger and content come before any sampling decision")




def orphan_rate(spans) -> float:
    """Fraction of non-gateway spans with no parent chain to a gateway span in the same trace.

    A span that starts a brand-new trace is an orphan even though its parent_id is None.
    Return 0.0 if there are no non-gateway spans.
    """
    raise NotImplementedError("HINT: walk parents until you reach a gateway or fall off")


def contract_completeness(spans) -> float:
    """Fraction of spans that satisfy the contract. Return 0.0 for an empty list.

    Every span: end is set and >= start, status in {"ok","error","cancelled"}, revision is
    known to the mapping layer. Attempt spans also: model, input_tokens, output_tokens and
    attempt are all readable through mapping.read (0 is a value; missing is not).
    """
    raise NotImplementedError("HINT: list what the contract requires, then count spans that have all of it")


def content_bytes(telemetry: Telemetry) -> int:
    """Total captured content bytes."""
    raise NotImplementedError("HINT: sum what was captured")
