"""Reference: context-budget arithmetic (Lessons 38.1 and 38.3)."""
from __future__ import annotations

import math


def c_tools(tool_tokens, c0=286):
    return c0 + sum(tool_tokens)


def n_max(f, window, mean_tokens, c0=286):
    return max(0, math.floor((f * window - c0) / mean_tokens))


def p_rand(k, n, relevant=1):
    return 1 - math.comb(n - relevant, k) / math.comb(n, k)


def bor(p_obs, k, n, relevant=1):
    return math.log2(p_obs / p_rand(k, n, relevant))


def adoption_net(delta_s, value, delta_steps, c_step, delta_c_tools, c_tok, n_turns):
    return delta_s * value - delta_steps * c_step - delta_c_tools * c_tok * n_turns
