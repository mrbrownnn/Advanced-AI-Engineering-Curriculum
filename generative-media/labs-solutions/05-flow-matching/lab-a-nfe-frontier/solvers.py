"""Reference: time grid and fixed-step ODE solvers (Lessons GM5.1 and GM5.3)."""
from __future__ import annotations


def time_grid(n: int, shift: float = 1.0) -> list[float]:
    noise = [1 - k / n for k in range(n + 1)]
    return [1 - shift * s / (1 + (shift - 1) * s) for s in noise]


def euler(v, x, grid) -> list:
    path = [x]
    for t, t_next in zip(grid, grid[1:]):
        x = x + (t_next - t) * v(x, t)
        path.append(x)
    return path


def heun(v, x, grid) -> list:
    path = [x]
    for t, t_next in zip(grid, grid[1:]):
        h = t_next - t
        first = v(x, t)
        second = v(x + h * first, t_next)
        x = x + h * (first + second) / 2
        path.append(x)
    return path


def steps_for_nfe(solver: str, nfe: int) -> int:
    per_step = {"euler": 1, "heun": 2}[solver]
    if nfe < per_step or nfe % per_step:
        raise ValueError(f"{solver} cannot spend exactly {nfe} evaluations")
    return nfe // per_step
