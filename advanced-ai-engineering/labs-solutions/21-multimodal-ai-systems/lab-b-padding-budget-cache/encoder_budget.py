"""Per-step encoder scheduling under a budget, as Lesson 21.3 describes the pinned vLLM path."""
from __future__ import annotations


def schedule_encoder(items: list[dict], window: tuple[int, int], budget: int,
                     cached: set, cache_free: int) -> dict:
    """Decide what to encode this step and where the decoder tokens must stop.

    items: [{"id", "offset", "embeds"}] in increasing placeholder offset; the item's
    placeholders occupy [offset, offset + embeds). window: [start, end) of decoder
    tokens this step wants to process. budget: max embeds to ENCODE this step.
    cache_free: free encoder-cache space, in embeds. cached: ids already encoded.

    An item is considered only if its placeholders overlap the window. A cached item
    costs nothing. Otherwise it is encoded if the total encoded embeds stays <= budget
    and <= cache_free. At the first item that does not fit, stop: it and every later
    item are deferred, and token_end becomes its offset (never below start).

    Returns {"encode": [ids in order], "token_end": int}.
    """
    start, end = window
    encode, used = [], 0
    for item in items:
        if item["offset"] >= end or item["offset"] + item["embeds"] <= start:
            continue
        if item["id"] in cached:
            continue
        if used + item["embeds"] > min(budget, cache_free):
            return {"encode": encode, "token_end": max(start, item["offset"])}
        used += item["embeds"]
        encode.append(item["id"])
    return {"encode": encode, "token_end": end}
