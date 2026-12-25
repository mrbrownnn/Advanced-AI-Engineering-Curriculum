"""Encoder-output cache used by the serving process.

contract_provider returns the live serving contract (see cache_keys). Operators can
reload the processor configuration while the process is running.
"""
from __future__ import annotations

import collections

from cache_keys import encoder_key


class EncoderCache:
    def __init__(self, contract_provider, encode, max_items: int = 1024):
        """encode(media, contract) -> list of embeddings. LRU over max_items entries."""
        self._provider = contract_provider
        self._encode = encode
        self._store: collections.OrderedDict = collections.OrderedDict()
        self._max = max_items
        self.hits = 0
        self.misses = 0

    def get(self, media: bytes) -> list:
        contract = dict(self._provider())  # one snapshot for both the key and the encode
        key = encoder_key(media, contract)
        if key in self._store:
            self.hits += 1
            self._store.move_to_end(key)
            return self._store[key]
        self.misses += 1
        value = self._encode(media, contract)
        self._store[key] = value
        if len(self._store) > self._max:
            self._store.popitem(last=False)
        return value
