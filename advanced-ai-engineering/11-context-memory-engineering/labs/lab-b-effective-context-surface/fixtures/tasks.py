"""Seeded task generator for Lab B. Provided. All facts are synthetic."""
from __future__ import annotations

import random
from dataclasses import dataclass

TASKS = ("lookup", "hop", "sum", "latest", "no_answer")
_WORDS = ("review planning travel weather garden kitchen meeting coffee window paper music "
          "holiday corner bridge summer writing picture market station river").split()
_TEAMS = ("alpha", "bravo", "delta", "gamma")


@dataclass(frozen=True)
class Item:
    task: str
    evidence: tuple[str, ...]      # lines that must be read, in order; empty for no_answer
    distractors: tuple[str, ...]   # lines that share two of three key parts
    question: dict
    expected: str                  # "unknown" for no_answer


def fact(key, value) -> str:
    return f"{key[0]}-{key[1]} {key[2]} is {value}."


def filler(n: int, seed: int) -> list[str]:
    """n filler sentences of about 40 tokens each. The first k lines do not depend on n."""
    rng = random.Random(f"filler-{seed}")
    return ["Notes about " + " ".join(rng.choice(_WORDS) for _ in range(28)) + "." for _ in range(n)]


def make_item(task: str, n_distractors: int, seed: int, n_facts: int = 4) -> Item:
    rng = random.Random(f"item-{task}-{seed}")
    team, num = rng.choice(_TEAMS), str(rng.randint(10, 99))
    key = (team, num, "quota")
    val = lambda: str(rng.randint(100, 999))  # noqa: E731
    q = {"type": task, "key": key}
    if task == "lookup":
        expected = val()
        ev = [fact(key, expected)]
    elif task == "hop":
        other = f"{rng.choice([t for t in _TEAMS if t != team])}-{rng.randint(10, 99)}"
        expected = val()
        key = (team, num, "upstream")
        q = {"type": "hop", "key": key, "then": "quota"}
        ev = [fact(key, other), fact((*other.split("-"), "quota"), expected)]
    elif task == "sum":
        vals = [val() for _ in range(n_facts)]
        ev, expected = [fact(key, v) for v in vals], str(sum(map(int, vals)))
    elif task == "latest":
        vals = rng.sample(range(100, 999), n_facts)
        ev, expected = [fact(key, v) for v in vals], str(vals[-1])
    elif task == "no_answer":
        ev, expected, q = [], "unknown", {"type": "lookup", "key": key}
    else:
        raise ValueError(task)
    used = {num}
    ds = []
    while len(ds) < n_distractors:
        n2 = str(rng.randint(10, 99))
        if n2 not in used:
            used.add(n2)
            ds.append(fact((team, n2, key[2]), f"{rng.choice(_TEAMS)}-{rng.randint(10, 99)}" if task == "hop" else val()))
    return Item(task, tuple(ev), tuple(ds), q, expected)
