"""Principal-keyed reservation ledger (Lesson 18.5). Money is integer micro-USD."""
from __future__ import annotations

ANONYMOUS = "anonymous"


class BudgetExceeded(Exception):
    def __init__(self, which: str):
        super().__init__(which)
        self.which = which          # "episode" or "principal"


def principal_key(session: dict) -> str:
    """session["principal"] when session["authenticated"] is True, else
    ANONYMOUS. Nothing else in the session, a request or a document counts."""
    raise NotImplementedError("HINT: who is allowed to choose this key?")


class Ledger:
    """Two limits checked together: per (principal, episode) and per principal.

    principal_limits overrides principal_limit for particular principals (the
    anonymous pool). With journal_path, every change is appended to that file and
    a new Ledger on the same file continues from it; open reservations stay
    reserved after a restart.
    """

    def __init__(self, episode_limit: int, principal_limit: int, journal_path=None,
                 principal_limits: dict | None = None):
        raise NotImplementedError("HINT: keep committed and reserved separately")

    def reserve(self, principal: str, episode: str, amount: int) -> str:
        """Admit only if committed + reserved + amount fits BOTH limits; return an
        id. Otherwise raise BudgetExceeded and change nothing. The check names
        "episode" first if both fail. amount must be a positive int."""
        raise NotImplementedError("HINT: open reservations count against the limit")

    def reconcile(self, reservation: str, actual: int) -> None:
        """Release the reservation and commit `actual`, 0 <= actual <= reserved.
        ValueError for a bad amount or an unknown or closed reservation."""
        raise NotImplementedError("HINT: the refund is what you do not commit")

    def committed(self, principal: str, episode: str | None = None) -> int:
        """Committed total of the principal, or of one of its episodes."""
        raise NotImplementedError("HINT: two views of the same entries")

    def reserved(self, principal: str, episode: str | None = None) -> int:
        raise NotImplementedError("HINT: only open reservations")


def model_reservation(input_tokens: int, t_in_max: int, t_out_max: int, p_in: int, p_out: int) -> int:
    """Worst case of one call: exact input count plus the output cap. Raise
    ValueError when input_tokens exceeds t_in_max (refuse before dispatch).
    Prices are micro-USD per token."""
    raise NotImplementedError("HINT: output is unknown before the call")


def c_max(n: int, t_in_max: int, t_out_max: int, p_in: int, p_out: int, fan_out: int,
          sdk_retries: int, c_tool: int) -> int:
    """Lesson 18.5 worst-case episode cost."""
    raise NotImplementedError("HINT: every factor is a maximum")


def check_fanout(calls_this_iteration: int, fan_out: int) -> bool:
    raise NotImplementedError("HINT: an iteration cap is not a tool cap")
