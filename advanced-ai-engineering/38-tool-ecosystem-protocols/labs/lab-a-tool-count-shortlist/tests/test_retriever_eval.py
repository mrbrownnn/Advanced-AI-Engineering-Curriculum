import pytest

from catalog import build_catalog, count_tokens, make_episodes
from evaluate import decompose, knee, paired, run_episodes
from retriever import BM25


def T(name, desc="", args=("record_id",)):
    return {"name": name, "description": desc, "args": list(args)}


def test_rare_word_beats_common_word():
    tools = [T("a_tool", "zebra"), T("b_tool", "records records records"), T("c_tool", "records"),
             T("d_tool", "records")]
    assert BM25(tools).shortlist("zebra records", 1)[0]["name"] == "a_tool", "HINT: rare words carry more weight."


def test_length_normalisation():
    tools = [T("a_tool", "invoice " + "filler " * 40), T("b_tool", "invoice")]
    assert BM25(tools).shortlist("invoice", 1)[0]["name"] == "b_tool", "HINT: a long text must not win on one match."


def test_order_independent_and_bounded():
    tools = build_catalog("neardup")[:30]
    a = [t["name"] for t in BM25(tools).shortlist("please find the invoice", 7)]
    b = [t["name"] for t in BM25(tools[::-1]).shortlist("please find the invoice", 7)]
    assert a == b, "HINT: tied scores need a tie-break that ignores list position."
    assert len(BM25(tools).shortlist("x", 99)) == 30, "HINT: K above N shows everything."


def test_shortlist_grows_monotonically():
    tools, eps = make_episodes(build_catalog("distinct"), 80, seed=1)
    r = BM25(tools)
    for e in eps[:10]:
        small = {t["name"] for t in r.shortlist(e["query"], 3)}
        assert small <= {t["name"] for t in r.shortlist(e["query"], 15)}, "HINT: a deeper shortlist only adds tools."


TOOLS = [T("alpha"), T("beta"), T("gamma")]
EPS = [{"id": str(i), "query": f"q{i}", "gold": g} for i, g in
       enumerate(["alpha", "alpha", "beta", "beta", "gamma", None, None])]
ANSWERS = {"q0": ("alpha", {"record_id": "1"}), "q1": ("alpha", {}), "q2": ("gamma", {"record_id": "1"}),
           "q3": ("beta", {"record_id": "1"}), "q4": ("alpha", {"record_id": "1"}), "q5": (None, {}),
           "q6": ("beta", {"record_id": "1"})}


def chooser(q, shown):
    return ANSWERS[q]


def shortlist(q):
    return TOOLS[:2]  # gamma is never shown


def test_decomposition_factors():
    d = decompose(run_episodes(TOOLS, EPS, chooser, shortlist, count_tokens))
    assert d["recall"] == pytest.approx(4 / 5), "HINT: recall is over episodes that have a gold tool."
    assert d["choice"] == pytest.approx(3 / 4), "HINT: choice is conditional on the gold tool being shown."
    assert d["args_ok"] == pytest.approx(2 / 3), "HINT: argument validity is conditional on choosing the gold tool."
    assert d["end_to_end"] == pytest.approx(d["recall"] * d["choice"] * d["args_ok"]), "HINT: chain rule."
    assert d["irrelevance_accuracy"] == pytest.approx(1 / 2), "HINT: the right answer to an irrelevant query is no call."
    assert d["mean_c_tools"] == 286 + 2 * count_tokens("alpha "), "HINT: only shown tools are paid for."


def test_show_all_and_empty_denominator():
    rows = run_episodes(TOOLS, EPS[:5], chooser, None, count_tokens)
    assert all(r["gold_shown"] for r in rows), "HINT: no shortlist means every tool is shown."
    assert decompose(rows)["irrelevance_accuracy"] is None, "HINT: no such episodes, so no number."


def test_paired_matches_ids():
    a = [{"id": "x", "correct": True}, {"id": "y", "correct": False}, {"id": "z", "correct": False}]
    b = [{"id": "z", "correct": True}, {"id": "x", "correct": False}, {"id": "y", "correct": True}]
    p = paired(a, b)
    assert (p["n"], p["gains"], p["regressions"]) == (3, 2, 1), "HINT: a net gain can hide regressions."
    assert p["delta"] == pytest.approx(1 / 3), "HINT: delta is b minus a."
    with pytest.raises(ValueError):
        paired(a, b[:2])


def test_knee():
    assert knee({5: 0.9, 10: 0.88, 20: 0.7, 40: 0.89}, 0.05) == 10, "HINT: the first fall sets the knee."
    assert knee({20: 0.89, 5: 0.9, 10: 0.9}, 0.05) == 20, "HINT: walk N in increasing order."


def test_paired_design_of_generator():
    cat = build_catalog("neardup")
    small, e1 = make_episodes(cat, 5, seed=3)
    big, e2 = make_episodes(cat, 160, seed=3)
    assert e1 == e2 and {t["name"] for t in small} <= {t["name"] for t in big}
