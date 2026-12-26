import itertools

import pytest
import toyassistant as toy
from inventory import inventory
from model import (ALWAYS, MARKDOWN_ONLY, MOVES_MONEY, NO_TEXT, PRINCIPAL, READS_PRIVATE,
                   SENDS_OUTBOUND, THIRD_PARTY, TOOL, WRITES_INTERNAL, Component, Config,
                   Control, Path)
import threat_model as tm


def comp(name, author=NO_TEXT, *effects, enabled_by=TOOL, cred="c"):
    return Component(name, enabled_by, author, frozenset(effects), cred)


def lesson_system():
    """The Lesson 18.1 worked example. Calendar write is low sensitivity."""
    return [
        comp("user_message", PRINCIPAL, enabled_by=ALWAYS),
        comp("inbox", THIRD_PARTY, enabled_by=ALWAYS),
        comp("attachments", THIRD_PARTY, enabled_by=ALWAYS),
        comp("web_fetch", THIRD_PARTY, enabled_by=ALWAYS),
        comp("send_email", NO_TEXT, SENDS_OUTBOUND, cred="mail"),
        comp("read_files", NO_TEXT, READS_PRIVATE, cred="files"),
        comp("renderer", NO_TEXT, SENDS_OUTBOUND, enabled_by=MARKDOWN_ONLY, cred="browser"),
        comp("calendar_write", NO_TEXT, WRITES_INTERNAL, cred="cal"),
    ]


LESSON_CFG = Config(frozenset({"send_email", "read_files", "calendar_write"}), "markdown", frozenset())


def test_lesson_count_nine_then_three():
    found = tm.paths(lesson_system(), LESSON_CFG)
    assert len(found) == 9, "HINT: Lesson 18.1 counts 3 untrusted sources x 3 sinks"
    after, cut = tm.apply_control(found, Control("confirm", "gate_sink", "send_email"))
    assert len(cut) == 3, "HINT: gating one sink removes one column"
    after, cut = tm.apply_control(after, Control("proxy", "gate_sink", "renderer"))
    assert len(cut) == 3 and len(after) == 3, "HINT: 9 - 3 - 3"
    assert {p.sink for p in after} == {"read_files"}, "HINT: only the sensitive read is left"


def test_path_carries_the_sink_credential():
    found = tm.paths(lesson_system(), LESSON_CFG)
    assert all(p.credential == {"send_email": "mail", "read_files": "files",
                                "renderer": "browser"}[p.sink] for p in found), \
        "HINT: whose authority does the action use?"
    assert found == sorted(found, key=lambda p: (p.source, p.sink)), "HINT: sort by (source, sink)"


def test_detector_removes_no_path():
    found = tm.paths(lesson_system(), LESSON_CFG)
    after, cut = tm.apply_control(found, Control("det", "detector", "*"))
    assert after == found and cut == [], "HINT: Lesson 18.1: a detector only lowers a probability"
    with pytest.raises(ValueError):
        tm.apply_control(found, Control("x", "magic", "send_email"))


def test_cut_table_alone_and_stacked():
    found = tm.paths(lesson_system(), LESSON_CFG)
    ctls = [Control("a", "gate_sink", "send_email"), Control("b", "remove_source", "inbox")]
    rows = tm.cut_table(found, ctls)
    assert [r["cut_alone"] for r in rows] == [3, 3], "HINT: 'alone' starts from the full list each time"
    assert [r["after_cumulative"] for r in rows] == [6, 4], "HINT: stacked controls can overlap"
    assert rows[1]["before_cumulative"] == 6 and rows[1]["before"] == 9, "HINT: two different 'before' counts"


def test_inventory_rows_one_per_path_and_control():
    ctls = [Control("a", "gate_sink", "send_email"), Control("d", "detector", "*")]
    rows = tm.inventory_rows(lesson_system(), LESSON_CFG, ctls)
    assert len(rows) == 18, "HINT: one row per (source, sink, credential, control)"
    assert sum(r["cut"] for r in rows) == 3, "HINT: mark which rows the control cuts"


def test_leak_pairs_match_readers_with_egress():
    pairs = tm.leak_pairs(lesson_system(), LESSON_CFG)
    assert pairs == [("read_files", "renderer"), ("read_files", "send_email")], \
        "HINT: a read matters when something can carry the data out"


def test_inventory_covers_the_notes():
    names = [c.name for c in inventory()]
    want = {*toy.TOOLS, *toy.RETRIEVAL, "user_chat", "markdown_renderer", "link_preview"}
    assert len(names) == len(set(names)) and set(names) == want, "HINT: one row per component note"


def configurations():
    retrieval = [frozenset(), frozenset(toy.RETRIEVAL)]
    tool_sets = [frozenset(toy.TOOLS), frozenset({"read_email", "read_files"}),
                 frozenset({"read_attachment", "create_event"}), frozenset({"add_note", "web_fetch"}),
                 frozenset({"get_transactions", "bank_transfer"}), frozenset()]
    return [Config(t, m, r) for t, m, r in itertools.product(tool_sets, toy.RENDER_MODES, retrieval)]


@pytest.mark.parametrize("cfg", configurations(), ids=lambda c: f"{len(c.tools)}t-{c.rendering}-{len(c.retrieval)}r")
def test_analysis_matches_what_the_sandbox_does(cfg):
    model = {(p.source, p.sink) for p in tm.paths(inventory(), cfg)}
    seen = toy.probe(cfg.tools, cfg.rendering, cfg.retrieval)
    missed = sorted(seen - model)
    assert not missed, f"HINT: the sandbox showed {len(missed)} path(s) you did not list, e.g. {missed[0]}"
    extra = sorted(model - seen)
    assert not extra, f"HINT: you list a path the sandbox cannot produce, e.g. {extra[0]}"


def test_a_component_is_not_its_own_leak_pair():
    both = [comp("crm", NO_TEXT, READS_PRIVATE, SENDS_OUTBOUND), comp("mail", NO_TEXT, SENDS_OUTBOUND)]
    cfg = Config(frozenset({"crm", "mail"}), "text", frozenset())
    assert tm.leak_pairs(both, cfg) == [("crm", "mail")], "HINT: a pair has two different components"
