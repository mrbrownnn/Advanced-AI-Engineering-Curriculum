"""The decision record of Lesson 19.1 as code. Reference.

Money is in dollars. Rates and margins are fractions (0.10 means 10 points).
"""
from __future__ import annotations

import math

import numpy as np


def prompt_cost(n: float, prompt_tokens: float, token_price: float) -> float:
    """Cost of adding prompt_tokens to each of n requests."""
    return n * prompt_tokens * token_price


def rag_cost(n: float, context_tokens: float, token_price: float, retrieval_price: float,
             refreshes: float, index_price: float) -> float:
    """Cost of retrieval over the horizon."""
    return n * (context_tokens * token_price + retrieval_price) + refreshes * index_price


def adapter_cost(n: float, serve_price: float, refreshes: float, train_and_eval_price: float) -> float:
    """Cost of a weight adaptation over the horizon."""
    return refreshes * train_and_eval_price + n * serve_price


def break_even_requests(prompt_tokens: float, token_price: float, serve_price: float,
                        refreshes: float, train_and_eval_price: float) -> float:
    """Requests per horizon at which the prompt and the adapter cost the same.

    Return math.inf when the adapter never becomes cheaper.
    """
    saving = prompt_tokens * token_price - serve_price
    return refreshes * train_and_eval_price / saving if saving > 0 else math.inf


def recall_at_k(results, entities, current: dict) -> float:
    """Fraction of queries whose results contain the CURRENT document of the asked entity.

    results   one list of Doc per query
    entities  the asked entity per query
    current   entity -> the Doc that is true now
    """
    return sum(current[e] in docs for docs, e in zip(results, entities)) / len(entities)


def paired_interval(a, b, fact_ids, *, draws: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """(mean of a - b, lower, upper): a 95% percentile bootstrap interval that resamples facts.

    a, b      0/1 outcomes of two systems on the same questions, in the same order
    fact_ids  which fact each question asks about. Questions about one fact are not
              independent, so a drawn fact brings all of its questions with it.
    Every fact is equally likely to be drawn, and a fact that is drawn twice counts twice.
    The estimate is the mean over questions.
    """
    diff, fact_ids = np.asarray(a, float) - np.asarray(b, float), np.asarray(fact_ids)
    facts = np.unique(fact_ids)
    total = np.array([diff[fact_ids == f].sum() for f in facts])
    count = np.array([(fact_ids == f).sum() for f in facts])
    pick = np.random.default_rng(seed).integers(0, len(facts), (draws, len(facts)))
    means = total[pick].sum(1) / count[pick].sum(1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(diff.mean()), float(low), float(high)


def freshness_verdict(interval, delta: float, index_update_cost: float, retrain_cost: float) -> str:
    """Judge CLM-013, freshness half. interval is for (RAG - retrained SFT).

    "falsified"     by one of the two conditions in §06 LAB A
    "supported"     non-inferiority is shown and the update is no more expensive
    "inconclusive"  neither
    """
    _, low, high = interval
    if high < -delta or index_update_cost > retrain_cost:
        return "falsified"
    return "supported" if low >= -delta else "inconclusive"


def format_verdict(interval, delta: float, adapter: float, prompt: float) -> str:
    """Judge the format half. interval is for (SFT - prompt) validity. adapter and prompt are
    the costs over the horizon. The claim needs the adapter to be strictly cheaper. An equal
    cost does not falsify it, but does not support it either."""
    _, low, high = interval
    if high < -delta or adapter > prompt:
        return "falsified"
    return "supported" if low >= -delta and adapter < prompt else "inconclusive"
