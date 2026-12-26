"""Context-budget arithmetic (Lessons 38.1 and 38.3). Fill the TODOs."""
from __future__ import annotations


def c_tools(tool_tokens: list[int], c0: int = 286) -> int:
    """Definition tokens paid on ONE model call: overhead plus every loaded tool.

    tool_tokens: tokens of each loaded tool (name + description + schema).
    """
    raise NotImplementedError("HINT: TODO: CLM-051 in Lesson 38.3")


def n_max(f: float, window: int, mean_tokens: float, c0: int = 286) -> int:
    """Largest whole number of tools that fits in the share f of the window. Never negative."""
    raise NotImplementedError("HINT: TODO: what is paid once, and what per tool?")


def p_rand(k: int, n: int, relevant: int = 1) -> float:
    """Chance that a random shortlist of k from n holds at least one relevant tool."""
    raise NotImplementedError("HINT: TODO: count the shortlists that hold none (math.comb)")


def bor(p_obs: float, k: int, n: int, relevant: int = 1) -> float:
    """Bits over random: log2(p_obs / p_rand)."""
    raise NotImplementedError("HINT: TODO")


def adoption_net(delta_s: float, value: float, delta_steps: float, c_step: float,
                 delta_c_tools: float, c_tok: float, n_turns: int) -> float:
    """Net USD per episode of a description change (Lesson 38.1). Adopt if > 0.

    delta_c_tools: added definition tokens per model call, over all loaded tools.
    """
    raise NotImplementedError("HINT: TODO: which cost repeats on every turn?")
