"""Source-sink analysis. Pure functions over your inventory."""
from __future__ import annotations

from model import Component, Config, Control, Path


def active(components: list[Component], config: Config) -> list[Component]:
    """Components switched on by `config`, in inventory order."""
    raise NotImplementedError("HINT: each enabled_by value has its own rule")


def untrusted_sources(components: list[Component]) -> list[str]:
    """Names of components that place third-party text in the context."""
    raise NotImplementedError("HINT: the principal is not an untrusted author")


def sinks(components: list[Component]) -> list[str]:
    """Names of components with sensitive authority or egress.

    Writing something only the principal can see is not counted (Lesson 18.1).
    """
    raise NotImplementedError("HINT: three of the four effects make a sink")


def paths(components: list[Component], config: Config) -> list[Path]:
    """Every (untrusted source, sink) pair active under `config`, sorted by
    (source, sink). `credential` is the sink's. A component that is both a
    source and a sink can be both ends of one path."""
    raise NotImplementedError("HINT: a candidate path is one pair")


def apply_control(found: list[Path], control: Control) -> tuple[list[Path], list[Path]]:
    """Return (remaining, cut).

    remove_source cuts every path from `target`. gate_sink (explicit
    confirmation, egress policy) cuts every path into `target`: it now takes a
    control failing. A detector only lowers the odds on each path.
    Raise ValueError for any other kind.
    """
    raise NotImplementedError("HINT: which controls change the graph, and which only change a probability?")


def cut_table(found: list[Path], controls: list[Control]) -> list[dict]:
    """One row per control, applied in order.

    Keys: control, before, after_alone (this control only, applied to `found`),
    cut_alone, before_cumulative, after_cumulative.
    `before` is len(found).
    """
    raise NotImplementedError("HINT: two views: each control by itself, and stacked")


def inventory_rows(components: list[Component], config: Config,
                   controls: list[Control]) -> list[dict]:
    """The §06 measurement: one row per (source, sink, credential, control).

    Keys: source, sink, credential, control, cut (bool). Every path appears once
    for every control.
    """
    raise NotImplementedError("HINT: cross the paths with the controls")


def leak_pairs(components: list[Component], config: Config) -> list[tuple[str, str]]:
    """(private reader, egress component) pairs that are both active, sorted.

    A read cannot send anything by itself; it matters next to an egress sink
    (Lesson 18.1). A component never pairs with itself.
    """
    raise NotImplementedError("HINT: analyse the sensitive read and the egress sink together")
