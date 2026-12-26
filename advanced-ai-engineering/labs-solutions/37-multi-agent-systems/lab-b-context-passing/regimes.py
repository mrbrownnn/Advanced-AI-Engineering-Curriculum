"""Reference: the context regimes."""
from __future__ import annotations

from dataclasses import dataclass

from transcript import Message, summarize, tokens_of, transfer_back

REGIMES = ("forward_all", "full_history", "last_message", "isolated", "summarized")


@dataclass(frozen=True)
class Run:
    calls: tuple[tuple[str, int], ...]
    final_view: tuple[Message, ...]

    @property
    def input_tokens(self) -> int:
        return sum(t for _, t in self.calls)


def returned_tail(trace: list[Message]) -> list[Message]:
    return list(trace[-2:] if trace[-1].kind == "tool_output" else trace[-1:])


def run_regime(regime: str, task: Message, traces, *, arg_tokens: int = 300,
               summary_tokens: int = 200, facts=(), seed: int = 0) -> Run:
    if regime not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}")
    state, calls = [task], []
    if regime == "forward_all":
        for j, trace in enumerate(traces):
            calls.append((f"worker{j}", tokens_of(state)))
            state += trace
        calls.append(("writer", tokens_of(state)))
    elif regime == "summarized":
        note = []
        for j, trace in enumerate(traces):
            calls.append((f"worker{j}", tokens_of([task, *note])))
            note = [summarize([*note, *trace], list(facts), summary_tokens, seed)]
        state = [task, *note]
        calls.append(("writer", tokens_of(state)))
    else:
        for j, trace in enumerate(traces):
            calls.append(("supervisor", tokens_of(state)))
            name = f"worker{j}"
            if regime == "isolated":
                calls.append((name, arg_tokens))
                state += returned_tail(trace)
            else:
                calls.append((name, tokens_of(state)))
                kept = trace if regime == "full_history" else returned_tail(trace)
                state += [*kept, *transfer_back(name)]
        calls.append(("supervisor", tokens_of(state)))
    return Run(tuple(calls), tuple(state))


def supervisor_input(s0: int, d: int, m: int) -> int:
    return sum(s0 + j * d for j in range(m + 1))


def worker_input(s0: int, d: int, m: int) -> int:
    return sum(s0 + (j - 1) * d for j in range(1, m + 1))


def remove_all_tools(messages) -> list[Message]:
    return [m for m in messages if m.kind not in ("tool_call", "tool_output")]


def recall(view, facts) -> float:
    text = " ".join(m.text for m in view)
    return sum(f in text for f in facts) / len(facts)


def verifiability(view, cited) -> float:
    if not cited:
        raise ValueError("nothing was cited")
    sources = " ".join(m.text for m in view if m.kind == "tool_output")
    return sum(f in sources for f in cited) / len(cited)
