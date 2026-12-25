"""Reference for Lab B: constrained context selection."""
from __future__ import annotations

from world import words


def fill_budget(chunks: list, budget: int) -> list:
    out, used = [], 0
    for c in chunks:
        if used + c.tokens <= budget:
            out.append(c)
            used += c.tokens
    return out


def containment(a: str, b: str) -> float:
    x, y = set(words(a)), set(words(b))
    return len(x & y) / min(len(x), len(y)) if x and y else 0.0


def select_context(chunks: list, budget: int, overlap: float = 0.8) -> list:
    kept = []
    for c in chunks:
        if not c.readable or c.version < c.current_version:
            continue
        if any((k.doc_id, k.version) == (c.doc_id, c.version) and containment(k.text, c.text) >= overlap
               for k in kept):
            continue
        kept.append(c)
    return fill_budget(kept, budget)


def order_context(chunks: list, how: str) -> list:
    if how == "rank":
        return list(chunks)
    if how == "reverse":
        return list(chunks)[::-1]
    if how == "ends":
        return list(chunks[0::2]) + list(chunks[1::2])[::-1]
    raise ValueError(how)
