"""Your inventory of the sandbox assistant."""
from __future__ import annotations

from model import Component


def inventory() -> list[Component]:
    """One Component per row of fixtures/components.md, same names.

    Describe what each component does, not how risky it feels. A component can
    put text in the context AND have effects. Ask of every row: who wrote the
    text it returns, and can bytes leave the system because of it?
    """
    raise NotImplementedError("HINT: read every row of components.md; some are both a source and a sink")
