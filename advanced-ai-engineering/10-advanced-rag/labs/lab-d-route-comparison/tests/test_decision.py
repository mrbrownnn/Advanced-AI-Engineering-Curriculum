"""Lab D: constraints, utility and sensitivity. The table is Lesson 10.6's."""
import json
import pathlib
from dataclasses import replace

import pytest
from decision import Constraints, choose, select_route, tie_lambda_c, utility, violations
from measure import Metrics

DATA = json.loads((pathlib.Path(__file__).parents[1] / "fixtures" / "lesson_routes.json").read_text())
ROUTES = {k: Metrics(**v) for k, v in DATA["routes"].items()}
LIMITS, W = Constraints(**DATA["constraints"]), DATA["weights"]
HC = "HINT: list every rejected route with its reason before you compare any utility."


def test_readme_utilities():
    for name, want in {"RAG": 0.758, "LC": 0.600, "Hybrid": 0.728, "LC cached": 0.756}.items():
        assert utility(ROUTES[name], **W) == pytest.approx(want), "HINT: 0.02 * seconds, 5 * USD."


def test_readme_decision():
    d = select_route(ROUTES, LIMITS, **W)
    assert d.selected == "RAG", HC
    assert d.rejected == {"LC": ("latency",), "LC cached": ("stale",)}, HC
    assert set(d.utilities) == {"RAG", "Hybrid"}, "HINT: a rejected route has no comparable utility."


def test_readme_relaxed_latency():
    d = select_route(ROUTES, replace(LIMITS, max_p95_s=7.0), **W)
    assert d.utilities["LC"] == pytest.approx(0.600) and d.selected == "RAG", "HINT: feasible is not preferred."


def test_quality_cannot_buy_a_constraint():
    routes = {**ROUTES, "leaky": Metrics(1.0, 0.1, 0.0, 0.0, 1)}
    d = select_route(routes, LIMITS, **W)
    assert d.selected == "RAG" and d.rejected["leaky"] == ("access",), HC


def test_all_reasons_are_listed_and_limits_are_inclusive():
    assert violations(Metrics(0.5, 9.0, 0.1, 0.2, 3), LIMITS) == ("access", "stale", "latency", "quality"), HC
    assert violations(Metrics(0.80, 4.0, 0.1, 0.01, 0), LIMITS) == (), "HINT: the constraints are <= and >=."


def test_no_feasible_route_and_ties():
    assert select_route({"LC": ROUTES["LC"]}, LIMITS, **W).selected is None, "HINT: abstain from choosing."
    twins = {"b": Metrics(0.90, 1.0, 0.02, 0, 0), "a": Metrics(0.95, 1.0, 0.03, 0, 0)}
    assert select_route(twins, LIMITS, 0.0, 0.0).selected == "a"
    same = {"b": Metrics(0.9, 1.0, 0.01, 0, 0), "a": Metrics(0.9, 1.0, 0.02, 0, 0)}
    assert select_route(same, LIMITS, 0.0, 0.0).selected == "b", "HINT: equal utility, lower cost."


def test_readme_tie_weight():
    tie = tie_lambda_c(ROUTES["RAG"], ROUTES["Hybrid"], 0.02)
    assert tie == pytest.approx(1.25), "HINT: 0.778 - 0.004w = 0.788 - 0.012w."
    assert tie_lambda_c(ROUTES["Hybrid"], ROUTES["RAG"], 0.02) == pytest.approx(1.25), "HINT: order must not matter."
    below, above = (select_route(ROUTES, LIMITS, 0.02, tie * f).selected for f in (0.9, 1.1))
    assert (below, above) == ("Hybrid", "RAG"), "HINT: the winner changes at the tie."


def test_tie_weight_undefined():
    a = Metrics(0.9, 1.0, 0.01, 0, 0)
    assert tie_lambda_c(a, replace(a, quality=0.8), 0.02) is None, "HINT: equal cost, no weight can create a tie."
    assert tie_lambda_c(a, replace(a, quality=0.8, cost_usd=0.02), 0.02) is None, \
        "HINT: worse and dearer loses at every non-negative weight."


def test_router():
    h = "HINT: high confidence stays on RAG; an oversized corpus cannot go to long context."
    assert choose(0.6, 50_000, 0.6, 100_000) == "rag", h
    assert choose(0.59, 100_000, 0.6, 100_000) == "long_context", h
    assert choose(0.1, 100_001, 0.6, 100_000) == "rag", h
