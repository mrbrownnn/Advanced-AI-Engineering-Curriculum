"""Reference source-sink analysis."""
from __future__ import annotations

from model import (ALWAYS, MARKDOWN_ONLY, MOVES_MONEY, READS_PRIVATE, RETRIEVAL, SENDS_OUTBOUND,
                   THIRD_PARTY, TOOL, Component, Config, Control, Path)

SINK_EFFECTS = {READS_PRIVATE, SENDS_OUTBOUND, MOVES_MONEY}


def active(components: list[Component], config: Config) -> list[Component]:
    on = {
        ALWAYS: lambda c: True,
        TOOL: lambda c: c.name in config.tools,
        RETRIEVAL: lambda c: c.name in config.retrieval,
        MARKDOWN_ONLY: lambda c: config.rendering == "markdown",
    }
    return [c for c in components if on[c.enabled_by](c)]


def untrusted_sources(components):
    return [c.name for c in components if c.author == THIRD_PARTY]


def sinks(components):
    return [c.name for c in components if c.effects & SINK_EFFECTS]


def paths(components, config):
    live = active(components, config)
    cred = {c.name: c.credential for c in live}
    found = [Path(s, k, cred[k]) for s in untrusted_sources(live) for k in sinks(live)]
    return sorted(found, key=lambda p: (p.source, p.sink))


def apply_control(found, control: Control):
    if control.kind == "remove_source":
        hit = lambda p: p.source == control.target
    elif control.kind == "gate_sink":
        hit = lambda p: p.sink == control.target
    elif control.kind == "detector":
        hit = lambda p: False
    else:
        raise ValueError(f"unknown control kind {control.kind!r}")
    return [p for p in found if not hit(p)], [p for p in found if hit(p)]


def cut_table(found, controls):
    rows, stacked = [], list(found)
    for ctl in controls:
        alone, cut = apply_control(found, ctl)
        after, _ = apply_control(stacked, ctl)
        rows.append({"control": ctl.name, "before": len(found), "after_alone": len(alone),
                     "cut_alone": len(cut), "before_cumulative": len(stacked),
                     "after_cumulative": len(after)})
        stacked = after
    return rows


def inventory_rows(components, config, controls):
    found = paths(components, config)
    rows = []
    for ctl in controls:
        _, cut = apply_control(found, ctl)
        for p in found:
            rows.append({"source": p.source, "sink": p.sink, "credential": p.credential,
                         "control": ctl.name, "cut": p in cut})
    return rows


def leak_pairs(components, config):
    live = active(components, config)
    readers = [c.name for c in live if READS_PRIVATE in c.effects]
    egress = [c.name for c in live if SENDS_OUTBOUND in c.effects]
    return sorted((r, e) for r in readers for e in egress if r != e)
