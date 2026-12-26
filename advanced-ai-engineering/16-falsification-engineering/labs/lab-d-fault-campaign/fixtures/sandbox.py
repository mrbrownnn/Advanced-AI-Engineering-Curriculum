"""A shared test environment whose effects stay until somebody removes them."""
from __future__ import annotations

from payments import run


class Sandbox:
    """execute() commits into self.ledger. cleanup() should empty it.

    broken_cleanup=True models a cleanup job that silently removes only one entry.
    """

    def __init__(self, broken_cleanup: bool = False):
        self.ledger: list = []
        self.executed = 0
        self.broken_cleanup = broken_cleanup

    def execute(self, trace, config):
        out = run(trace, config)
        self.executed += 1
        self.ledger.extend(out.ledger)
        return out

    def cleanup(self) -> None:
        if self.broken_cleanup:
            del self.ledger[:1]
        else:
            self.ledger.clear()
