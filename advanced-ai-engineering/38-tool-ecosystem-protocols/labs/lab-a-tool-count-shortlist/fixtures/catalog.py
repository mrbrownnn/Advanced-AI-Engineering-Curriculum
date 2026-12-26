"""Seeded synthetic tool catalogs, queries, and a toy chooser. Provided plumbing.

Two catalogs of 160 tools:
  distinct : 40 different objects x 4 actions
  neardup  : 10 objects x 4 actions x 4 qualifiers (names differ by one word)

Three description variants: original, compact, full. The synonym words that a
query may use appear in some variants and not in others, so how much a rewrite
helps retrieval depends on this generator. It is not a fact about real tools.

`toy_chooser` is a SIMULATION that stands in for a model. Its accuracy curve
says nothing about any real model. Use it to check your pipeline, then replace
it with a model (see colab.ipynb).

`count_tokens` counts words and punctuation. It is a proxy, not a tokenizer.
"""
from __future__ import annotations

import functools
import random
import re
import zlib

ACTIONS = {"search": ["find", "lookup"], "create": ["add", "open"],
           "update": ["edit", "change"], "delete": ["remove", "erase"]}

OBJECTS = """invoice:bill ticket:issue contract:agreement employee:staffer vendor:supplier
shipment:parcel meeting:appointment document:file report:summary customer:client
order:purchase refund:reimbursement budget:allowance project:initiative task:chore
alert:warning deployment:rollout repository:codebase branch:fork release:version
server:host database:datastore backup:snapshot certificate:credential license:permit
asset:equipment lease:rental payroll:salary vacation:leave expense:spending
lead:prospect campaign:promotion survey:questionnaire article:writeup comment:remark
dashboard:panel metric:measurement policy:rule incident:outage approval:signoff""".split()

QUALIFIERS = {"archived": ["old", "historical"], "draft": ["unsent", "unfinished"],
              "regional": ["local", "territory"], "external": ["partner", "outside"]}

BOILERPLATE = ("Use this tool when the user asks for it. Returns a structured record with status "
               "and timestamps. Do not use it for unrelated requests.")

IRRELEVANT = ["what is the weather like tomorrow", "tell me a joke about cats",
              "how tall is that mountain", "translate hello into french",
              "recommend a film for tonight", "what time is sunset"]


def count_tokens(text: str) -> int:
    return len(re.findall(r"\w+|[^\w\s]", text))


def _tool(action, obj, syn, qual=None, variant="original"):
    name = f"{action}_{qual}_{obj}" if qual else f"{action}_{obj}"
    q = f"{qual} " if qual else ""
    desc = f"{action.title()} {q}{obj} records."
    if variant in ("compact", "full"):
        desc += f" Also: {ACTIONS[action][0]} {syn}."
    if variant == "full":
        more = [ACTIONS[action][1]] + (QUALIFIERS[qual] if qual else [])
        desc += f" Related words: {' '.join(more)}. {BOILERPLATE}"
    return {"name": name, "description": desc, "args": ["record_id"],
            "action": action, "object": obj, "syn": syn, "qualifier": qual}


def build_catalog(kind: str, variant: str = "original") -> list[dict]:
    """160 tools in a fixed order. Order and names do not depend on the variant."""
    pairs = [o.split(":") for o in OBJECTS]
    if kind == "distinct":
        tools = [_tool(a, o, s, None, variant) for o, s in pairs for a in ACTIONS]
    elif kind == "neardup":
        tools = [_tool(a, o, s, q, variant) for o, s in pairs[:10] for a in ACTIONS for q in QUALIFIERS]
    else:
        raise ValueError(kind)
    random.Random(7).shuffle(tools)
    return tools


def make_query(tool: dict, rng: random.Random) -> str:
    """A request for `tool`. Each content word is replaced by a synonym half the time."""
    def pick(word, syns):
        return rng.choice(syns) if rng.random() < 0.5 else word
    words = ["please", pick(tool["action"], ACTIONS[tool["action"]]), "the"]
    if tool["qualifier"]:
        words.append(pick(tool["qualifier"], QUALIFIERS[tool["qualifier"]]))
    words += [pick(tool["object"], [tool["syn"]]), f"number {rng.randrange(100, 999)}"]
    return " ".join(words)


def make_episodes(catalog: list[dict], n_tools: int, seed: int, queries_per_gold: int = 6,
                  golds: int = 5, irrelevant: int = 6):
    """(loaded_tools, episodes) for one replicate.

    The gold tools are the same for every n_tools with the same seed, and larger
    catalogs contain smaller ones, so results are paired across n_tools.
    Episode: {"id", "query", "gold"} with gold None for an irrelevance query.
    """
    if n_tools < golds:
        raise ValueError("n_tools must be at least the number of gold tools")
    rng = random.Random(seed)
    order = catalog[:]
    rng.shuffle(order)
    episodes = []
    for tool in order[:golds]:
        for i in range(queries_per_gold):
            q = make_query(tool, random.Random(zlib.crc32(f"{seed}/{tool['name']}/{i}".encode())))
            episodes.append({"id": f"{seed}-{tool['name']}-{i}", "query": q, "gold": tool["name"]})
    for i in range(irrelevant):
        episodes.append({"id": f"{seed}-none-{i}", "query": IRRELEVANT[i % len(IRRELEVANT)], "gold": None})
    return order[:n_tools], episodes


def toy_chooser(seed: int = 0, noise: float = 0.6):
    """SIMULATION of a model. Returns choose(query, shown_tools) -> (name | None, args dict)."""
    @functools.lru_cache(maxsize=None)
    def score_of(query, name, description):
        rng = random.Random(zlib.crc32(f"{seed}|{query}|{name}".encode()))
        words = set(re.findall(r"[a-z]+", query.lower()))
        text = set(re.findall(r"[a-z]+", f"{name} {description}".lower().replace("_", " ")))
        return len(words & text) + rng.gauss(0, noise)

    def choose(query, shown):
        best, best_score = None, 0.5
        for t in shown:
            score = score_of(query, t["name"], t["description"])
            if score > best_score:
                best, best_score = t["name"], score
        if best is None:
            return None, {}
        ok = random.Random(zlib.crc32(f"args|{seed}|{query}".encode())).random() < 0.97
        return best, ({"record_id": re.findall(r"\d+", query)[-1]} if ok and re.findall(r"\d+", query) else {})
    return choose
