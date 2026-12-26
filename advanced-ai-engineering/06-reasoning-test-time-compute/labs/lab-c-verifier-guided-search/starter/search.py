"""Bounded search over reasoning states (Lesson 6.3) with full node records.

Every function gets a world with these paid calls:
    world.root(item) -> State
    world.propose(states, k, strategy) -> list of k children per state
    world.full_chains(item, n) -> n terminal states
    world.verify(states) -> one score per state
The world counts executed work in world.ledger. Never read world.correct, world.on_track or
world.is_persuasive here: a deployed search has no ground truth.
"""
from __future__ import annotations

from dataclasses import dataclass, field

DEPTH = 4


@dataclass
class NodeRecord:
    state: object                # world.State; state.path[:-1] is the parent's path
    score: float | None          # verifier score, None if never verified
    kept: bool                   # still in the search after this step
    prune_reason: str | None     # None if kept, else "breadth" or "threshold"


@dataclass
class SearchResult:
    item_id: int
    answer: str | None           # None = abstained
    chosen: object | None        # the returned terminal State, None = abstained
    score: float | None          # score of the best terminal state, also when abstaining
    records: list[NodeRecord] = field(default_factory=list)   # every generated node, in order


def predicted_calls(k: int, b: int, depth: int, strategy: str = "sample") -> dict:
    """Counts for breadth-first search before running it (Lesson 6.3 call accounting).

    k thoughts per expanded state, at most b states kept per step, one verifier call per
    generated state, no duplicate elimination. Must also hold when b > k: the first step
    cannot keep more states than it generated. strategy: "sample" (one generator call per
    thought) or "propose" (one per expanded state).
    Returns {"generated", "kept", "verifier_calls", "generator_calls", "model_calls"}.
    ValueError if k, b or depth < 1, or on an unknown strategy.
    """
    raise NotImplementedError("HINT: Walk the steps: expanded, generated, kept. The first step expands one state.")


def beam_search(world, item, k: int, b: int, *, strategy: str = "sample",
                threshold: float | None = None) -> SearchResult:
    """Breadth-first search with a process verifier.

    At each of DEPTH steps: propose k children for every kept state (one propose call to the
    world per step), verify all children (one verify call), keep the b best over ALL parents.
    On equal scores the earlier generated state wins. Pruned children: prune_reason "breadth".
    Return the best kept terminal state. If threshold is set and its score is below the
    threshold, abstain; that terminal record becomes kept=False, prune_reason "threshold".
    """
    raise NotImplementedError("HINT: One propose call and one verify call per step. Rank all children together and record the losers too.")


def best_of_n(world, item, n: int, *, threshold: float | None = None) -> SearchResult:
    """n independent full answers, one verifier call each, return the best-scored one.

    The candidate set is fixed before the verifier sees it. Ties and threshold behave as in
    beam_search. Records: one per terminal state; only the returned one is kept.
    """
    raise NotImplementedError("HINT: Generate everything, verify in one batch, return one.")


def failure_class(result: SearchResult, correct, on_track) -> str:
    """Why an item ended as it did. Offline analysis, so ground truth is allowed:
    correct(state) and on_track(state) return bool.

    Check in this order:
      "solved"              the returned state is correct
      "abstained"           nothing was returned, although a correct terminal state existed
      "lost_in_selection"   a correct terminal state existed, another one was returned
      "pruned_on_track"     no correct terminal state, but the search dropped an on-track state
      "never_proposed"      neither: the generator did not offer what was needed
    """
    raise NotImplementedError("HINT: Follow the order of the list. Which records tell you what was available?")
