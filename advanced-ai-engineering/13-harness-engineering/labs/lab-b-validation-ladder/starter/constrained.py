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
        raise NotImplementedError("HINT: what does the backend accept when it ignores a keyword?")


def allowed_tokens(grammar: Grammar, prefix: tuple) -> set:
    """Tokens that keep the output completable. EOS only if prefix is a whole document."""
    raise NotImplementedError("HINT: which next tokens still lead to some accepted document?")


def apply_mask(probs: dict, allowed: set) -> dict:
    """Zero every other token and renormalise. If the model put no mass on any allowed
    token, the mask still forces one: share equally."""
    raise NotImplementedError("HINT: masking removes options; it does not add knowledge")


def generate(model: tm.ToyModel, rng: random.Random, grammar: Grammar | None = None,
             max_tokens: int = 200) -> Output:
    """Sample token by token; mask when a grammar is given. Stop at EOS ("eos") or
    after max_tokens tokens ("length")."""
    raise NotImplementedError("HINT: truncation can happen under a grammar too")
