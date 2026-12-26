"""Stays red until the planted bug in bugged_encoder_cache.py is fixed."""
import copy

from bugged_encoder_cache import EncoderCache

COUNTS = {1003520: 1222, 12845056: 2691}


def encode(media, contract):
    return [0.0] * COUNTS[contract["processor_config"]["max_pixels"]]


def test_hits_still_work(contract):
    cache = EncoderCache(lambda: contract, encode)
    for _ in range(3):
        cache.get(b"img")
    assert (cache.misses, cache.hits) == (1, 2), "HINT: an unchanged contract must still hit."


def test_served_embeddings_match_the_live_contract(contract):
    live = copy.deepcopy(contract)
    cache = EncoderCache(lambda: live, encode)
    for max_pixels in (1003520, 12845056, 1003520):
        live = {**live, "processor_config": {**live["processor_config"], "max_pixels": max_pixels}}
        for media in (b"seen-before", b"seen-before", f"new-{max_pixels}".encode()):
            assert len(cache.get(media)) == COUNTS[max_pixels], \
                "HINT: log expected and returned embed counts and the hit counter around a reload."
