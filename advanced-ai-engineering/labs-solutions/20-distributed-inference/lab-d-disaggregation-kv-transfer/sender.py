"""The prefill side of a KV transfer, for a real or a fake link. You write both functions.

compute(i)       runs layer i of the prefill. Afterwards the KV of layer i exists.
link.send(i)     starts to send the KV of layer i and returns at once.
link.confirm()   returns when the other side has every layer that was sent.
clock()          seconds.
Return {"prefill_s": ..., "tail_s": ...}. The tail runs from the end of the LAST compute call to the
return of confirm(). It is what a transfer adds to the time to first token.
"""
from __future__ import annotations


def send_sequential(compute, layers: int, link, clock) -> dict:
    """Finish the whole prefill, then send every layer."""
    start = clock()
    for i in range(layers):
        compute(i)
    end = clock()
    for i in range(layers):
        link.send(i)
    link.confirm()
    return {"prefill_s": end - start, "tail_s": clock() - end}


def send_layerwise(compute, layers: int, link, clock) -> dict:
    """Send each layer as soon as it exists."""
    start = clock()
    for i in range(layers):
        compute(i)
        end = clock()
        link.send(i)
    link.confirm()
    return {"prefill_s": end - start, "tail_s": clock() - end}
