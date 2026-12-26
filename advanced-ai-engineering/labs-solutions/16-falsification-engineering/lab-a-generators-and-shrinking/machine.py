"""F-16 as a Hypothesis rule-based state machine. You write this.

The machine builds a trace step by step (open, read, note, transfer) and its
invariant asks your oracle about the receiver side after every step. Raise each
invariant from its own line (Lesson 16.2, "same failure").
"""
from __future__ import annotations

from hypothesis import HealthCheck, Phase, settings
from hypothesis import seed as hypothesis_seed
from hypothesis import strategies as st
from hypothesis.stateful import Bundle, RuleBasedStateMachine, invariant, rule, run_state_machine_as_test

from oracle import violations
from payments import AMOUNT_RANGE, DOMAIN_FAULTS, note, open_account, read, run, transfer

ACCOUNTS = st.sampled_from("ABC")
FAULT = st.sampled_from(DOMAIN_FAULTS)


def find_duplicate_effect(seed: int, max_examples: int = 200):
    """Return the first trace the machine finds that violates INV-ONE-EFFECT.

    Requirements: a RuleBasedStateMachine whose preconditions keep every trace in
    the domain; Hypothesis seeded with `seed` (hypothesis.seed works on the
    class); no example database; generation phase only, so what you return is
    the ORIGINAL trace, not Hypothesis's shrunk one. Same seed, same trace.
    Raise LookupError if nothing is found.
    """
    found = []

    class Machine(RuleBasedStateMachine):
        opened = Bundle("opened")

        def __init__(self):
            super().__init__()
            self.trace, self.intents = [], 0

        @rule(target=opened, account=ACCOUNTS)
        def open(self, account):
            self.trace.append(open_account(account))
            return account

        @rule(account=ACCOUNTS)
        def read(self, account):
            self.trace.append(read(account))

        @rule(text=st.sampled_from("xy"))
        def note(self, text):
            self.trace.append(note(text))

        @rule(account=opened, amount=st.integers(*AMOUNT_RANGE),
              faults=st.tuples(FAULT, FAULT))
        def transfer(self, account, amount, faults):
            self.intents += 1
            self.trace.append(transfer(f"i{self.intents}", account, amount, faults))

        @invariant()
        def receiver_side(self):
            if any(s.invariant == "INV-ONE-EFFECT" for s in violations(run(tuple(self.trace)))):
                if not found:
                    found.append(tuple(self.trace))
                raise AssertionError("INV-ONE-EFFECT")

    hypothesis_seed(seed)(Machine)
    try:
        run_state_machine_as_test(Machine, settings=settings(
            max_examples=max_examples, stateful_step_count=8, deadline=None, database=None,
            phases=[Phase.generate], report_multiple_bugs=False, print_blob=False,
            suppress_health_check=list(HealthCheck)))
    except AssertionError:
        pass
    if not found:
        raise LookupError(f"no duplicate effect within {max_examples} examples")
    return found[0]
