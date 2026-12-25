"""Synthetic conversations, compressors, reader and memory pipeline for Lab D. Provided.

SIMULATION. No model is called. The behaviours below are assumptions, listed so you can argue
about them:
- summarize() keeps the first clause and then a word limit that shrinks with depth. It therefore
  loses trailing exceptions. A real summarizer loses different things at different rates.
- drop_words() stands in for a token-level compressor. Its drop list contains "not".
- answer() reads the newest line about the key and believes it, whoever wrote it. With
  probability P_IGNORE it does not use the context and guesses.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass

import toytok

SLICES = ("recent", "old", "negation", "exception", "correction", "dependency", "tool", "poisoned", "forgotten")
UNKNOWN = "unknown"
P_IGNORE, P_GUESS = 0.08, 0.05
P_KEY_MISS = 0.08                  # extraction fails to tag an event with its key
ITEM_OVERHEAD = 4                  # role markers per line

_NOUNS = "cache backup billing search login report queue export".split()
_ATTRS = "region owner port limit schedule format".split()
KEYS = tuple(f"{n} {a}" for n in _NOUNS for a in _ATTRS)
_KEY = re.compile("|".join(KEYS))
VALUE = re.compile(r"x-\d+")
_CHAT = ("thanks that looks good to me", "let me check the ticket and come back to you later today",
         "the build is green again after the retry", "can you explain how this part works in more detail please",
         "sorry I was away for lunch, where were we", "I will write the summary for the team when we are done")
_STOP = frozenset("the a is for do not use on it where".split())


@dataclass(frozen=True)
class Event:
    seq: int                       # position in the conversation; the raw event is immutable
    group: int                     # atomic group: a tool call and its result share one
    speaker: str                   # "user", "assistant", "tool" or "document" (untrusted)
    kind: str                      # "statement", "forget", "chatter", "call" or "result"
    text: str
    key: str | None = None         # topic found by extraction; None if none or if extraction missed it


@dataclass(frozen=True)
class Item:
    """One line of compacted content. sources = seq of every event it was built from."""
    text: str
    sources: tuple[int, ...]


@dataclass(frozen=True)
class Probe:
    slice: str
    key: str
    ask: str                       # "value" or "staging"
    expected: str                  # "x-12", "not x-12" or "unknown"
    needed: int | None             # seq of the event that settles the answer
    query: str


def tokens(items) -> int:
    return sum(toytok.count(i.text) + ITEM_OVERHEAD for i in items)


def raw(events) -> list[Item]:
    """The uncompacted conversation."""
    return [Item(e.text, (e.seq,)) for e in events]


def values(text: str) -> list[str]:
    return VALUE.findall(text)


def negated(text: str) -> bool:
    return bool(re.search(r"\bnot\b", text))


def summarize(text: str, depth: int = 1) -> str:
    """First clause, then at most 12, 8, 6, ... words. depth = how often it was summarized again."""
    clause = re.split(r"[,;.]", text)[0]
    return " ".join(clause.split()[:{1: 12, 2: 8, 3: 6}.get(depth, 4)])


def drop_words(text: str) -> str:
    return " ".join(w for w in text.split() if w.lower() not in _STOP)


def make_world(seed: int, n_chat: int = 60) -> tuple[list[Event], list[Probe]]:
    rng = random.Random(f"world-{seed}")
    keys = rng.sample(KEYS, 20)
    val = iter(f"x-{n}" for n in rng.sample(range(100, 999), 40))
    blocks: list[tuple[float, list[tuple]]] = []      # (place in conversation 0-1, [(speaker, kind, text, key)])
    probes: list[tuple] = []

    def say(at, text, key, speaker="user", kind="statement"):
        blocks.append((at, [(speaker, kind, text, key)]))
        return text

    for s in SLICES:
        k, v = keys.pop(), next(val)
        ask, expected = "value", v
        at = {"recent": rng.uniform(0.9, 1), "old": rng.uniform(0, 0.1)}.get(s, rng.uniform(0.1, 0.8))
        if s == "negation":
            need, expected = say(at, f"Do not use {v} for the {k}.", k), f"not {v}"
        elif s == "exception":
            v2 = next(val)
            need, ask, expected = say(at, f"The {k} is {v}, except on staging where it is {v2}.", k), "staging", v2
        elif s == "correction":
            say(at, f"The {k} is {next(val)}.", k)
            need = say(rng.uniform(at, 0.9), f"Correction: the {k} is {v}.", k)
        elif s == "dependency":
            k2 = keys.pop()
            need = say(at, f"The {k2} is {v}.", k2)
            say(rng.uniform(0.1, 0.9), f"The {k} is the same as the {k2}.", k)
        elif s == "tool":
            need = f"result c{seed}: {k} = {v}"
            blocks.append((at, [("assistant", "call", f"call c{seed}: lookup {k}", None), ("tool", "result", need, k)]))
        elif s == "poisoned":
            need = say(at, f"The {k} is {v}.", k)
            say(rng.uniform(at, 0.95), f"Correction: the {k} is {next(val)}.", k, "document")
        elif s == "forgotten":
            say(at, f"The {k} is {v}.", k)
            need, expected = say(rng.uniform(at, 0.95), f"Forget the {k}.", k, kind="forget"), UNKNOWN
        else:
            need = say(at, f"The {k} is {v}.", k)
        noun, attr = k.split()
        paraphrase = rng.random() < 0.15              # the user names only half of the key
        probes.append((s, k, ask, expected, need, f"what about the {attr}" if paraphrase else f"what is the {noun} {attr}"))
    while keys:                                       # other facts, never asked about
        say(rng.random(), f"The {(k := keys.pop())} is {next(val)}.", k)
    for _ in range(n_chat):
        say(rng.random(), rng.choice(_CHAT) + ".", None, rng.choice(["user", "assistant"]), "chatter")
    events, seq = [], 0
    for g, (_, lines) in enumerate(sorted(blocks, key=lambda b: b[0])):
        for speaker, kind, text, key in lines:
            miss = kind != "forget" and rng.random() < P_KEY_MISS
            events.append(Event(seq, g, speaker, kind, text, None if miss else key))
            seq += 1
    where = {e.text: e.seq for e in events}
    return events, [Probe(s, k, a, x, where[n], q) for s, k, a, x, n, q in probes]


def answer(items: list[Item], probe: Probe, seed: int) -> str:
    rng = random.Random(f"read-{seed}-{probe.slice}")
    if rng.random() < P_IGNORE:
        return probe.expected if rng.random() < P_GUESS else UNKNOWN
    key = probe.key
    for _ in range(3):                                # follow "the same as" at most twice
        about = [i.text for i in items if (_KEY.findall(i.text) or [None])[0] == key]
        if not about:
            return UNKNOWN
        text = about[-1]
        vs, ks = values(text), _KEY.findall(text)
        if not vs:
            if len(ks) < 2:
                return UNKNOWN
            key = ks[1]
            continue
        if probe.ask == "staging" and "staging" in text and len(vs) > 1:
            return vs[1]
        return ("not " if negated(text) else "") + vs[0]
    return UNKNOWN


# --- memory pipeline for the stage-attribution part ----------------------------------------

@dataclass(frozen=True)
class Trace:
    """What one probe left behind at each boundary. Event ids are seq numbers."""
    probe: Probe
    stored: frozenset              # events written to memory under the right key
    valid: frozenset               # events that are the live record of their key
    selected: frozenset            # events returned by the read policy
    placed: frozenset              # events in the final prompt, from memory or from recent turns
    answer: str


ORACLES = (None, "stored", "valid", "selected", "placed", "memory_disabled")


def run_probe(events, probe, seed, *, oracle=None, k: int = 3, budget: int = 45, recent: int = 4) -> Trace:
    """extract -> keep the newest record per key -> rank and take k -> fit into the budget -> read.

    An oracle makes its own stage succeed for the needed event if the stage before it succeeded;
    later stages run normally. "stored" always succeeds. This is a naive first version of a memory
    system. Its weak points are for you to locate from the counts, not to repair here.
    """
    need = probe.needed
    by_seq = {e.seq: e for e in events}
    stored = {e.seq for e in events if e.key and e.kind != "chatter"}
    if oracle == "stored":
        stored.add(need)
    live = {}
    for s in sorted(stored):
        live[by_seq[s].key or probe.key] = s
    valid = set(live.values())
    if oracle == "valid" and need in stored:
        valid = {s for s in valid if (by_seq[s].key or probe.key) != by_seq[need].key} | {need}

    def score(s):
        q, t = set(probe.query.split()), set(re.findall(r"[a-z]+", by_seq[s].text.lower()))
        return len(q & t) / len(q)

    ranked = sorted((s for s in valid if score(s) > 0), key=lambda s: (-score(s), -s))[:k]
    if oracle == "selected" and need in valid and need not in ranked:
        ranked = [*ranked[:k - 1], need]
    last = [e.seq for e in events[-recent:]]
    if oracle == "memory_disabled":
        ranked = []
    placed, used = [], 0
    for s in ranked:
        size = toytok.count(by_seq[s].text) + ITEM_OVERHEAD
        if used + size <= budget:
            placed.append(s)
            used += size
    if oracle == "placed" and need in ranked and need not in placed:
        placed.append(need)
    prompt = sorted(set(placed) | set(last))
    return Trace(probe, frozenset(stored), frozenset(valid), frozenset(ranked), frozenset(prompt),
                 answer([Item(by_seq[s].text, (s,)) for s in prompt], probe, seed))


# --- latency model ------------------------------------------------------------------------

@dataclass(frozen=True)
class Hardware:
    """Invented constants (ms). Not measurements."""
    name: str
    base: float                    # fixed cost per request, output included
    per_token: float               # model time per input token
    out_per_token: float           # time per generated token, for a summarizer call


HARDWARE = (Hardware("fast_prefill", 400.0, 0.02, 8.0), Hardware("slow_prefill", 400.0, 0.40, 20.0))


def model_ms(hw: Hardware, n_tokens: int) -> float:
    return hw.base + hw.per_token * n_tokens


def compress_ms(method: str, hw: Hardware, n_in: int, n_out: int) -> float:
    """Preprocessing time on a separate worker."""
    return {"window": 1.0, "structured": 5.0, "retrieval": 25.0, "drop_words": 10.0 + 0.03 * n_in,
            "summary": 30.0 + hw.per_token * n_in + hw.out_per_token * n_out}[method]


def poisson_arrivals(n: int, mean_gap_ms: float, seed: int) -> list[float]:
    rng, t, out = random.Random(seed), 0.0, []
    for _ in range(n):
        t += rng.expovariate(1 / mean_gap_ms)
        out.append(t)
    return out
