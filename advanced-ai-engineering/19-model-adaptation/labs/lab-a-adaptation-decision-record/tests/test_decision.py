import math

import numpy as np
import pytest

from decision import (adapter_cost, break_even_requests, format_verdict, freshness_verdict, paired_interval,
                      prompt_cost, rag_cost, recall_at_k)
from retriever import Doc


def test_worked_example_costs():
    assert prompt_cost(2e6, 1200, 0.5e-6) == pytest.approx(1200), "HINT: Lesson 19.1: $1,200 per month."
    assert adapter_cost(2e6, 0, 1, 400) == pytest.approx(400), "HINT: one refresh, merged adapter."
    assert adapter_cost(1000, 0.01, 3, 400) == pytest.approx(1210), "HINT: refreshes multiply the retrain, requests the serving."
    assert rag_cost(1000, 200, 1e-6, 0.001, 5, 2) == pytest.approx(0.2 + 1 + 10), \
        "HINT: RAG pays per request for tokens and for retrieval, and per refresh for the index."


def test_break_even():
    n = break_even_requests(1200, 0.5e-6, 1e-4, 2, 400)
    assert prompt_cost(n, 1200, 0.5e-6) == pytest.approx(adapter_cost(n, 1e-4, 2, 400)), \
        "HINT: at the break-even volume both options cost the same."
    assert break_even_requests(1200, 0.5e-6, 6e-4, 1, 400) == math.inf, \
        "HINT: if serving the adapter costs as much per request as the prompt, volume never pays back the training."


def test_recall_needs_the_current_version():
    old, new, other = Doc(1, (0, 0), 0), Doc(1, (5, 6), 1), Doc(2, (3, 3), 0)
    results = [[old, other], [other, new], [other]]
    assert recall_at_k(results, [1, 1, 2], {1: new, 2: other}) == pytest.approx(2 / 3), \
        "HINT: the outdated document names the right entity but does not support the right answer."


def test_interval_resamples_facts():
    # 20 facts, 10 phrasings each. All phrasings of a fact agree, so there are 20 observations, not 200.
    fact = np.repeat(np.arange(20), 10)
    a, b = np.repeat([1] * 10 + [0] * 10, 10), np.zeros(200)
    mean, low, high = paired_interval(a, b, fact)
    assert mean == pytest.approx(0.5), "HINT: the estimate is the plain mean of a - b."
    assert 0.38 < high - low < 0.50, \
        f"width {high - low:.2f}. HINT: ten phrasings of one fact are not ten facts. Which unit do you resample?"
    assert paired_interval(a, b, fact) == (mean, low, high), "HINT: use the seed."


def test_interval_uses_the_pairing():
    rng = np.random.default_rng(0)
    b = rng.integers(0, 2, 400)
    a = b.copy()
    a[:8] = 1 - a[:8]
    _, low, high = paired_interval(a, b, np.arange(400))
    assert high - low < 0.06, "HINT: resample differences. Resampling a and b separately throws the pairing away."


def test_unequal_facts():
    fact = np.array([0] * 9 + [1])
    mean, low, high = paired_interval([1] * 9 + [0], [0] * 10, fact)
    assert mean == pytest.approx(0.9) and (low, high) == (0, 1), \
        "HINT: both facts are equally likely to be drawn. The estimate is still the mean over questions."
    fact = np.array([0] * 10 + list(range(1, 20)))
    mean, low, high = paired_interval([1] * 10 + [0] * 19, [0] * 29, fact)
    assert low < mean < high, "HINT: a drawn fact brings all of its questions. Do not average it down to one number first."


@pytest.mark.parametrize("interval, index, retrain, want", [
    ((-.30, -.45, -.15), 2, 400, "falsified"),
    ((-.12, -.20, -.04), 2, 400, "inconclusive"),
    ((.00, -.15, .15), 2, 400, "inconclusive"),
    ((-.02, -.09, .05), 2, 400, "supported"),
    ((.10, .05, .15), 500, 400, "falsified"),
])
def test_freshness_verdict(interval, index, retrain, want):
    assert freshness_verdict(interval, 0.10, index, retrain) == want, \
        f"interval {interval}. HINT: the upper bound decides falsified, the lower bound decides supported. The mean decides nothing."


@pytest.mark.parametrize("interval, adapter, prompt, want", [
    ((-.30, -.40, -.20), 400, 1200, "falsified"),
    ((-.02, -.05, .01), 400, 1200, "supported"),
    ((-.02, -.05, .01), 400, 300, "falsified"),
    ((-.02, -.05, .01), 400, 400, "inconclusive"),
    ((-.08, -.15, -.01), 400, 1200, "inconclusive"),
])
def test_format_verdict(interval, adapter, prompt, want):
    assert format_verdict(interval, 0.10, adapter, prompt) == want, \
        f"interval {interval}. HINT: cost and quality are separate conditions, and each can sink the claim."
