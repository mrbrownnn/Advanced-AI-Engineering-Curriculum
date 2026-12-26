"""The decision record of Lesson 19.1 as code. You write this file.

Money is in dollars. Rates and margins are fractions (0.10 means 10 points).
"""
from __future__ import annotations

import numpy as np


def prompt_cost(n: float, prompt_tokens: float, token_price: float) -> float:
    """Cost of adding prompt_tokens to each of n requests."""
    raise NotImplementedError("HINT: a prompt pays on every request and never on a refresh.")


def rag_cost(n: float, context_tokens: float, token_price: float, retrieval_price: float,
             refreshes: float, index_price: float) -> float:
    """Cost of retrieval over the horizon."""
    raise NotImplementedError("HINT: which terms repeat per request and which per refresh?")


def adapter_cost(n: float, serve_price: float, refreshes: float, train_and_eval_price: float) -> float:
    """Cost of a weight adaptation over the horizon."""
    raise NotImplementedError("HINT: a refresh is a retrain and a new release gate.")


def break_even_requests(prompt_tokens: float, token_price: float, serve_price: float,
                        refreshes: float, train_and_eval_price: float) -> float:
    """Requests per horizon at which the prompt and the adapter cost the same.

    Return math.inf when the adapter never becomes cheaper.
    """
    raise NotImplementedError("HINT: set the two costs equal and solve for N. What if serving costs more than the prompt?")


def recall_at_k(results, entities, current: dict) -> float:
    """Fraction of queries whose results contain the CURRENT document of the asked entity.

    results   one list of Doc per query
    entities  the asked entity per query
    current   entity -> the Doc that is true now
    """
    raise NotImplementedError("HINT: a hit on an outdated version of the right entity is not a hit.")


def paired_interval(a, b, fact_ids, *, draws: int = 4000, seed: int = 0) -> tuple[float, float, float]:
    """(mean of a - b, lower, upper): a 95% percentile bootstrap interval that resamples facts.

    a, b      0/1 outcomes of two systems on the same questions, in the same order
    fact_ids  which fact each question asks about. Questions about one fact are not
              independent, so a drawn fact brings all of its questions with it.
    Every fact is equally likely to be drawn, and a fact that is drawn twice counts twice.
    The estimate is the mean over questions.
    """
    raise NotImplementedError("HINT: what was independently sampled: the fact or the phrasing?")


def freshness_verdict(interval, delta: float, index_update_cost: float, retrain_cost: float) -> str:
    """Judge CLM-013, freshness half. interval is for (RAG - retrained SFT).

    "falsified"     by one of the two conditions in §06 LAB A
    "supported"     non-inferiority is shown and the update is no more expensive
    "inconclusive"  neither
    """
    raise NotImplementedError("HINT: which bound proves RAG worse, and which proves it not worse by more than delta?")


def format_verdict(interval, delta: float, adapter: float, prompt: float) -> str:
    """Judge the format half. interval is for (SFT - prompt) validity. adapter and prompt are
    the costs over the horizon. The claim needs the adapter to be strictly cheaper. An equal
    cost does not falsify it, but does not support it either."""
    raise NotImplementedError("HINT: the same logic as freshness. Which system is the challenger now?")
