"""Provided plumbing for Lab C, part 2: claims, passages, evaluators, and synthetic answers.

A passage states a set of facts. In this toy world a claim is entailed exactly when the
cited passages together state every fact it needs. That oracle plays the adjudicated human
label. The other evaluators see only text, or add seeded errors, and can be wrong.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Claim:
    claim_id: str
    needs: frozenset[str]            # facts the claim asserts
    citations: tuple[str, ...]       # passage ids as emitted, in order; may repeat or be broken
    support_required: bool = True
    text: str = ""


@dataclass(frozen=True)
class Passage:
    passage_id: str
    facts: frozenset[str]
    text: str = ""


class Oracle:
    """entails(passage_ids, claim) -> bool. An unknown passage id contributes nothing."""

    def __init__(self, passages):
        self.passages = {p.passage_id: p for p in passages}

    def __call__(self, passage_ids, claim) -> bool:
        have = set().union(*(self.passages[p].facts for p in passage_ids if p in self.passages))
        return bool(passage_ids) and claim.needs <= have


class OverlapJudge(Oracle):
    """Says "supported" if enough of the claim's words occur in the cited text."""

    def __init__(self, passages, threshold=0.8):
        super().__init__(passages)
        self.threshold = threshold

    def __call__(self, passage_ids, claim) -> bool:
        words = set(re.findall(r"\w+", claim.text.lower()))
        text = " ".join(self.passages[p].text for p in passage_ids if p in self.passages)
        return bool(words) and len(words & set(re.findall(r"\w+", text.lower()))) / len(words) >= self.threshold


class NoisyJudge(Oracle):
    """The oracle with assumed error rates. The same question always gets the same label."""

    def __init__(self, passages, false_support=0.15, false_reject=0.05, seed=0):
        super().__init__(passages)
        self.fs, self.fr, self.seed = false_support, false_reject, seed

    def __call__(self, passage_ids, claim) -> bool:
        if not passage_ids:
            return False
        truth = super().__call__(passage_ids, claim)
        u = random.Random(f"{self.seed}:{claim.claim_id}:{sorted(passage_ids)}").random()
        return (u >= self.fr) if truth else (u < self.fs)


def lesson_answers():
    """Lesson 10.5: Answer 1 (C1-C4), Answer 2 (C5-C6), and their passages d1-d7."""
    f = frozenset
    passages = [Passage("d1", f({"1"})), Passage("d2", f({"2"})), Passage("d3", f({"other"})),
                Passage("d4", f({"5a"})), Passage("d5", f({"5b"})), Passage("d6", f({"6"})), Passage("d7", f({"x"}))]
    one = [Claim("C1", f({"1"}), ("d1",)), Claim("C2", f({"2"}), ("d2",)),
           Claim("C3", f({"3"}), ("d3",)), Claim("C4", f({"4"}), ())]
    two = [Claim("C5", f({"5a", "5b"}), ("d4", "d5")), Claim("C6", f({"6"}), ("d6", "d7"))]
    return one, two, passages


def make_answers(n: int, seed: int):
    """n synthetic answers of 2-6 claims. The mix of citation defects below is an INPUT."""
    rng, passages, answers = random.Random(seed), [], []
    for a in range(n):
        claims = []
        for c in range(rng.randint(2, 6)):
            cid, item, v = f"a{a}c{c}", f"item{a}x{c}", rng.randint(10, 99)
            team = rng.choice(["falcon", "harbor", "ember"])
            good = Passage(cid + "-good", frozenset({cid + ":value"}), f"The {item} limit is {v} units.")
            old = Passage(cid + "-old", frozenset({cid + ":old"}), f"The {item} limit is {v + 100} units.")
            own = Passage(cid + "-own", frozenset({cid + ":owner"}), f"The {item} limit is set by team {team}.")
            off = Passage(cid + "-off", frozenset(), "Weekly review notes for the office move.")
            passages += [good, old, own, off]
            joint = rng.random() < 0.3
            needs = {cid + ":value"} | ({cid + ":owner"} if joint else set())
            text = f"The {item} limit is {v} units" + (f" set by team {team}" if joint else "")
            full = [good.passage_id] + ([own.passage_id] if joint else [])
            cites = rng.choices([full, full[:1], full + [off.passage_id], [old.passage_id], [off.passage_id], [], ["[99]"]],
                                weights=[45, 10, 12, 12, 6, 12, 3])[0]
            claims.append(Claim(cid, frozenset(needs), tuple(cites), rng.random() < 0.92, text))
        answers.append(claims)
    return answers, passages
