"""F-16 as a Hypothesis rule-based state machine. You write this.

The machine builds a trace step by step (open, read, note, transfer) and its
invariant asks your oracle about the receiver side after every step. Raise each
invariant from its own line (Lesson 16.2, "same failure").
"""
from __future__ import annotations


def find_duplicate_effect(seed: int, max_examples: int = 200):
    """Return the first trace the machine finds that violates INV-ONE-EFFECT.

    Requirements: a RuleBasedStateMachine whose preconditions keep every trace in
    the domain; Hypothesis seeded with `seed` (hypothesis.seed works on the
    class); no example database; generation phase only, so what you return is
    the ORIGINAL trace, not Hypothesis's shrunk one. Same seed, same trace.
    Raise LookupError if nothing is found.
    """
    raise NotImplementedError("HINT: run_state_machine_as_test with settings(phases=[Phase.generate], database=None); save the trace before raising")
