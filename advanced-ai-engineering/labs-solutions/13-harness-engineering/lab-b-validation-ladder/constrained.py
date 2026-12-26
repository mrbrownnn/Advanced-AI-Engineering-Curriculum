"""Constrained decoding over the toy model: compile a grammar, mask, sample."""
from __future__ import annotations

import json
import random
from dataclasses import dataclass

import schema as js
import toy_model as tm

NARROW = js.SUPPORTED - {"exclusiveMinimum", "exclusiveMaximum", "pattern", "minLength",
                         "maxLength", "format"}
WIDE = js.SUPPORTED - {"format"}


class EmptyLanguage(ValueError):
    """No document satisfies the schema: reject before dispatch."""


@dataclass(frozen=True)
class Grammar:
    language: frozenset      # token tuples of every accepted document
    ignored: frozenset       # schema keywords the backend does not enforce


@dataclass(frozen=True)
class Output:
    text: str
    finish: str              # "eos" | "length"
    tokens: int              # tokens emitted, EOS not counted


def _strip(schema, ignored):
    out = {k: v for k, v in schema.items() if k not in ignored}
    for key in ("properties", "$defs"):
        if key in out:
            out[key] = {name: _strip(s, ignored) for name, s in out[key].items()}
    if "anyOf" in out:
        out["anyOf"] = [_strip(s, ignored) for s in out["anyOf"]]
    for key in ("items", "additionalProperties"):
        if isinstance(out.get(key), dict):
            out[key] = _strip(out[key], ignored)
    return out


def _keywords(schema):
    yield from schema
    for sub in js._subschemas(schema):
        yield from _keywords(sub)


class Compiler:
    """compile() caches by (schema, universe, backend). `hits` counts cache hits."""

    def __init__(self):
        self.cache = {}
        self.hits = 0

    def compile(self, schema: dict, universe: list, backend: frozenset) -> Grammar:
        """The language: documents in `universe` that parse and satisfy the schema as
        this backend enforces it (keywords outside `backend` are not enforced, and are
        reported in `ignored`). `universe` stands in for "all strings".

        Raise schema.UnsupportedKeyword for keywords the validator cannot express, and
        EmptyLanguage if nothing is accepted.
        """
        key = (json.dumps(schema, sort_keys=True), tuple(universe), tuple(sorted(backend)))
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        unknown = js.unsupported_keywords(schema)
        if unknown:
            raise js.UnsupportedKeyword(", ".join(sorted(unknown)))
        ignored = frozenset(_keywords(schema)) & (js.SUPPORTED - backend)
        enforced = _strip(schema, ignored)
        language = set()
        for text in universe:
            try:
                value = json.loads(text)
            except ValueError:
                continue
            if not js.validate(value, enforced):
                language.add(tm.tokenize(text))
        if not language:
            raise EmptyLanguage("no document satisfies the schema")
        grammar = self.cache[key] = Grammar(frozenset(language), ignored)
        return grammar


def allowed_tokens(grammar: Grammar, prefix: tuple) -> set:
    """Tokens that keep the output completable. EOS only if prefix is a whole document."""
    n = len(prefix)
    return {doc[n] if len(doc) > n else tm.EOS for doc in grammar.language if doc[:n] == prefix}


def apply_mask(probs: dict, allowed: set) -> dict:
    """Zero every other token and renormalise. If the model put no mass on any allowed
    token, the mask still forces one: share equally."""
    total = sum(probs.get(t, 0.0) for t in allowed)
    if total <= 0:
        return {t: 1 / len(allowed) for t in allowed}
    return {t: probs.get(t, 0.0) / total for t in allowed}


def generate(model: tm.ToyModel, rng: random.Random, grammar: Grammar | None = None,
             max_tokens: int = 200) -> Output:
    """Sample token by token; mask when a grammar is given. Stop at EOS ("eos") or
    after max_tokens tokens ("length")."""
    out: tuple = ()
    while True:
        probs = model.next_probs(out)
        if grammar is not None:
            probs = apply_mask(probs, allowed_tokens(grammar, out))
        token = tm.sample(probs, rng)
        if token == tm.EOS:
            return Output("".join(out), "eos", len(out))
        if len(out) == max_tokens:
            return Output("".join(out), "length", len(out))
        out += (token,)
