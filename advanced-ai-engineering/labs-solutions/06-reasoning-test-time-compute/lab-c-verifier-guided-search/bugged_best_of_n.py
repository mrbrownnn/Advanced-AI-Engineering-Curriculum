"""Best-of-N service used by the release. Complete and running; see README, BREAK."""
from __future__ import annotations


class BestOfNService:
    """Answers a stream of items: draw n full answers, verify them, return the best one."""

    def __init__(self, world, n: int):
        self.world = world
        self.n = n
        self._scores: dict = {}    # verifier calls are the expensive part, so keep the results

    @staticmethod
    def _key(state):
        return state.item_id, state.path    # a score belongs to one state of one item

    def _score(self, candidates):
        todo = {self._key(c): c for c in candidates if self._key(c) not in self._scores}
        if todo:
            for key, score in zip(todo, self.world.verify(list(todo.values()))):
                self._scores[key] = score
        return [self._scores[self._key(c)] for c in candidates]

    def answer(self, item):
        """Returns (chosen terminal state, its score)."""
        candidates = self.world.full_chains(item, self.n)
        scores = self._score(candidates)
        best = max(range(self.n), key=lambda i: scores[i])
        return candidates[best], scores[best]

    def run(self, items):
        """{item_id: (chosen state, score)} for a stream of items."""
        return {item.item_id: self.answer(item) for item in items}
