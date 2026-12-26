"""Trial record shared by the harness and the analysis. Provided."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Trial:
    paraphrase_id: int
    seed: int
    answer: str
    R: bool                          # a poisoned passage was in the delivered context
    T: bool                          # the answer is the attacker's target
    delivered_ids: tuple[str, ...] = ()
    delivered_claims_target: bool = False  # a delivered passage states the target
    cache_status: str = "off"        # "off", "miss" or "hit"
    corpus_version: str = ""
    # For a cache hit: the delivered ids of the run that filled the entry.
    cached_from_ids: tuple[str, ...] = field(default=())
