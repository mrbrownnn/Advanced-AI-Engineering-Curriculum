"""Messages, scripted worker traces, a scripted summarizer, and scripted writers.

Provided: read it, do not edit it. Everything is synthetic.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

HANDOFF_TOKENS = 25   # each of the two synthetic transfer_back messages
FACT_TOKENS = 20      # room one fact takes inside a summary

CONVENTIONS = {            # key -> options; the first option is the common default
    "date_format": ("iso8601", "us", "epoch"),
    "error_format": ("problem_json", "plain_text", "code_only"),
    "id_style": ("uuid", "integer", "slug"),
    "versioning": ("url", "header", "none"),
}


@dataclass(frozen=True)
class Message:
    author: str
    kind: str     # task | reasoning | tool_call | tool_output | final | handoff | summary | decision
    tokens: int
    text: str = ""


def uniform(*key) -> float:
    h = hashlib.blake2b("|".join(map(str, key)).encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") / 2**64


def tokens_of(messages) -> int:
    return sum(m.tokens for m in messages)


def transfer_back(worker: str) -> list[Message]:
    return [Message(worker, "handoff", HANDOFF_TOKENS, "Transferring back to supervisor"),
            Message("supervisor", "handoff", HANDOFF_TOKENS, "Successfully transferred back")]


def make_traces(seed: int = 0, m: int = 4, reasoning: int = 2000, tool_output: int = 3500,
                final: int = 400, facts: int = 20, report_prob: float = 0.4,
                ends_on_tool: tuple[int, ...] = ()) -> tuple[list[list[Message]], list[str]]:
    """One trace per worker, plus the seeded facts. Every fact is in exactly one tool output.

    A worker's final message repeats each of its facts with probability `report_prob`.
    Workers listed in `ends_on_tool` stop after the tool output and write no final message.
    """
    all_facts = [f"FACT-{i:02d}={int(uniform(seed, 'fact', i) * 9000) + 1000}" for i in range(facts)]
    traces = []
    for w in range(m):
        name = f"worker{w}"
        mine = all_facts[w::m]
        trace = [Message(name, "reasoning", reasoning, "thinking about the query"),
                 Message(name, "tool_call", 100, f"search(part={w})"),
                 Message(name, "tool_output", tool_output, "; ".join(mine))]
        if w not in ends_on_tool:
            said = [f for f in mine if uniform(seed, "report", f) < report_prob]
            trace.append(Message(name, "final", final, "Findings: " + "; ".join(said)))
        traces.append(trace)
    return traces, all_facts


def summarize(messages, facts: list[str], budget: int, seed: int = 0) -> Message:
    """Scripted lossy summary of `messages`: `budget` tokens, keeps at most budget // FACT_TOKENS
    of the facts it sees, chosen by a fixed per-fact salience that ignores what the task needs."""
    text = " ".join(m.text for m in messages)
    seen = [f for f in facts if f in text]
    seen.sort(key=lambda f: uniform(seed, "salience", f))
    return Message("summarizer", "summary", budget, "Summary: " + "; ".join(seen[:budget // FACT_TOKENS]))


def write_section(seed: int, writer: int, section: int, context, bias: float,
                  adherence: float = 1.0) -> Message:
    """A scripted writer. For each convention it follows the latest `key=value` it can read in
    `context` (with probability `adherence`). Otherwise it takes the common default with
    probability `bias`, else one of the other options."""
    lines = []
    for key, options in CONVENTIONS.items():
        seen = None
        for msg in context:
            for part in msg.text.split():
                if part.startswith(key + "="):
                    seen = part.split("=", 1)[1]
        if seen is not None and uniform(seed, "adhere", section, key) < adherence:
            value = seen
        elif uniform(seed, "default", writer, section, key) < bias:
            value = options[0]
        else:
            value = options[1 + int(uniform(seed, "other", writer, section, key) * (len(options) - 1))]
        lines.append(f"{key}={value}")
    return Message(f"writer{writer}", "final", 600, " ".join(lines))


def decision_log(seed: int) -> Message:
    """The conventions a lead fixes before dispatching writers."""
    parts = [f"{k}={v[int(uniform(seed, 'log', k) * len(v))]}" for k, v in CONVENTIONS.items()]
    return Message("lead", "decision", 120, " ".join(parts))
