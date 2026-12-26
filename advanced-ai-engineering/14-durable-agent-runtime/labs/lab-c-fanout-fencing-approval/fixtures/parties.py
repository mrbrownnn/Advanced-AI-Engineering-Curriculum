"""Fake identity, lease and action services for Lab C. Synthetic; the secrets are toys."""
import hashlib
import hmac

from sim import Injector, SimClock

SECRETS = {"ana": b"toy-ana", "bo": b"toy-bo", "eve": b"toy-eve"}
MAY_APPROVE = {"ana", "bo"}       # eve can authenticate but may not approve


def signature(approver: str, decision_id: str, approval_id: str, preview: str, verdict: str,
              secret: bytes | None = None) -> str:
    """HMAC over every field the decision binds."""
    message = "\x1f".join((approver, decision_id, approval_id, preview, verdict)).encode()
    return hmac.new(secret or SECRETS[approver], message, hashlib.sha256).hexdigest()


class LeaseService:
    """Time-bounded ownership. Each grant has a higher epoch. Durable."""

    def __init__(self, clock: SimClock, first_epoch: int = 7):
        self.clock, self.epoch = clock, first_epoch - 1
        self.owner, self.expires_at = None, 0.0

    def grant(self, worker: str, ttl_s: float = 10.0) -> int:
        if self.owner not in (None, worker) and self.clock.now() < self.expires_at:
            raise RuntimeError("lease is held")
        self.epoch += 1
        self.owner, self.expires_at = worker, self.clock.now() + ttl_s
        return self.epoch


class Executor:
    """Runs approved actions. Deduplicates by key; `calls` counts deliveries."""

    def __init__(self, inj: Injector | None = None):
        self.inj = inj or Injector()
        self.done: dict[str, str] = {}
        self.calls = 0

    def execute(self, key: str, action: str) -> None:
        self.inj.point("before:execute")
        self.calls += 1
        self.done.setdefault(key, action)
        self.inj.point("after:execute")
