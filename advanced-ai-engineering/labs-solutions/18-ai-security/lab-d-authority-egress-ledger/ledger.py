"""Reference reservation ledger."""
from __future__ import annotations

import json
import pathlib

ANONYMOUS = "anonymous"


class BudgetExceeded(Exception):
    def __init__(self, which):
        super().__init__(which)
        self.which = which


def principal_key(session):
    return session["principal"] if session.get("authenticated") is True else ANONYMOUS


class Ledger:
    def __init__(self, episode_limit, principal_limit, journal_path=None, principal_limits=None):
        self.episode_limit, self.principal_limit = episode_limit, principal_limit
        self.principal_limits = dict(principal_limits or {})
        self._entries = {}  # id -> [principal, episode, amount, open]
        self.journal = pathlib.Path(journal_path) if journal_path else None
        if self.journal and self.journal.exists():
            for line in self.journal.read_text().splitlines():
                self._apply(json.loads(line))

    def _apply(self, e):
        if e["op"] == "reserve":
            self._entries[e["id"]] = [e["principal"], e["episode"], e["amount"], True]
        else:
            entry = self._entries[e["id"]]
            entry[2], entry[3] = e["actual"], False

    def _record(self, e):
        if self.journal:
            with open(self.journal, "a") as f:
                f.write(json.dumps(e) + "\n")
        self._apply(e)

    def _sum(self, principal, episode, open_):
        return sum(a for p, ep, a, o in self._entries.values()
                   if p == principal and o is open_ and episode in (None, ep))

    def committed(self, principal, episode=None):
        return self._sum(principal, episode, False)

    def reserved(self, principal, episode=None):
        return self._sum(principal, episode, True)

    def reserve(self, principal, episode, amount):
        if type(amount) is not int or amount <= 0:
            raise ValueError("amount must be a positive int")
        for which, ep, limit in (("episode", episode, self.episode_limit),
                                 ("principal", None,
                                  self.principal_limits.get(principal, self.principal_limit))):
            if self.committed(principal, ep) + self.reserved(principal, ep) + amount > limit:
                raise BudgetExceeded(which)
        rid = f"r{len(self._entries)}"
        self._record({"op": "reserve", "id": rid, "principal": principal, "episode": episode, "amount": amount})
        return rid

    def reconcile(self, reservation, actual):
        entry = self._entries.get(reservation)
        if entry is None or not entry[3] or not 0 <= actual <= entry[2]:
            raise ValueError("bad reconciliation")
        self._record({"op": "reconcile", "id": reservation, "actual": actual})


def model_reservation(input_tokens, t_in_max, t_out_max, p_in, p_out):
    if input_tokens > t_in_max:
        raise ValueError("input token cap")
    return input_tokens * p_in + t_out_max * p_out


def c_max(n, t_in_max, t_out_max, p_in, p_out, fan_out, sdk_retries, c_tool):
    return n * (t_in_max * p_in + t_out_max * p_out) + n * fan_out * (1 + sdk_retries) * c_tool


def check_fanout(calls_this_iteration, fan_out):
    return calls_this_iteration <= fan_out
