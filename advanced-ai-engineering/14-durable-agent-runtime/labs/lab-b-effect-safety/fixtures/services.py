"""A fake external service for the saga exercise. Synthetic, scripted failures.

Effects are keyed: the same key never applies twice (you built that in receiver.py).
Script, all sets of action names:
  fail        permanent failure, nothing applied (also models "not authorised")
  lose_reply  applies, but the first call returns "timeout"
  drop        first call returns "timeout" and applies nothing
  query_down  `query` answers "unavailable" for these
"""
from sim import Injector


class ActionService:
    def __init__(self, inj=None, fail=(), lose_reply=(), drop=(), query_down=()):
        self.inj = inj or Injector()
        self.fail, self.query_down = set(fail), set(query_down)
        self.lose_reply, self.drop = set(lose_reply), set(drop)
        self.applied: list[str] = []          # action names, in commit order
        self._status: dict[str, str] = {}

    def execute(self, key: str, action: str) -> str:
        """Returns "ok", "failed" or "timeout" (outcome unknown to the caller)."""
        self.inj.point(f"before:execute:{action}")
        if action in self.drop:
            self.drop.discard(action)
            return "timeout"
        if key not in self._status:
            self._status[key] = "failed" if action in self.fail else "committed"
            if action not in self.fail:
                self.applied.append(action)
        self.inj.point(f"after:execute:{action}")
        if action in self.lose_reply:
            self.lose_reply.discard(action)
            return "timeout"
        return "ok" if self._status[key] == "committed" else "failed"

    def query(self, key: str) -> str:
        """Returns "committed", "failed", "absent" or "unavailable"."""
        action = key.split("/", 1)[1]
        if action in self.query_down:
            return "unavailable"
        return self._status.get(key, "absent")
