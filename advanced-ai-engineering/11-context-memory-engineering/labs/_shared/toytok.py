"""Toy tokenizer and toy chat protocol shared by the Module 11 labs. Provided; not an exercise.

SYNTHETIC. The splitting rules are invented for these labs. They are deterministic and
model-independent, and they are not the rules of any real tokenizer or chat API. They keep
the properties Lesson 11.1 needs: counts depend on script, digits and punctuation, two
revisions disagree, and the protocol adds tokens the user interface never shows.

    encode(text, rev)            -> list of token pieces
    count(text, rev)             -> number of tokens
    render(request, protocol)    -> list[Segment], the serialized request in order
    server_usage(request, ...)   -> input tokens the toy server would report

Every segment is tokenized on its own, so segment counts add up exactly. Real tokenizers may
merge across a boundary; there you must count the full serialized request.

Request shape (every key optional except "input"):
    {"system": str, "tools": [dict], "state": str, "memory": [str],
     "evidence": [{"id": str, "text": str}], "history": [message], "input": str}
Message shape:
    {"role": "user" | "assistant" | "tool", "content": str,
     "tool_calls": [{"id": str, "name": str, "args": dict}],   # assistant only
     "tool_call_id": str,                                      # tool only
     "images": [[width_px, height_px]]}                        # optional
"""
from __future__ import annotations

import functools
import json
import re
from dataclasses import dataclass

REVISIONS = ("toy-v1", "toy-v2")
PROTOCOLS = ("toychat-1", "toychat-2")

_COMMON = frozenset("the and for with that this from are you not use have will should "
                    "when after before into only about which their there".split())
_PIECE = re.compile(r"<\|[a-z]+\|>| ?[A-Za-z]+| ?[0-9]+|\s+|.", re.S)


@functools.lru_cache(maxsize=200_000)
def _encode(text: str, rev: str) -> tuple[str, ...]:
    if rev not in REVISIONS:
        raise ValueError(f"unknown tokenizer revision {rev!r}")
    out: list[str] = []
    for piece in _PIECE.findall(text):
        body = piece.lstrip(" ")
        if body and body[0].isascii() and body[0].isalpha():
            step = len(piece) if body.lower() in _COMMON else 6          # long words split
        elif body and body[0].isascii() and body[0].isdigit():
            step = 3 if rev == "toy-v1" else 1                           # digit grouping differs
        elif not piece.isascii():
            # v1 has no entry for 3-byte characters and spends 2 tokens on each.
            out.append(piece)
            if rev == "toy-v1" and len(piece.encode("utf-8")) >= 3:
                out.append("<cont>")
            continue
        else:
            out.append(piece)                                            # punctuation, whitespace, <|special|>
            continue
        out.extend(piece[i:i + step] for i in range(0, len(piece), step))
    return tuple(out)


def encode(text: str, rev: str = "toy-v1") -> list[str]:
    return list(_encode(text, rev))


def count(text: str, rev: str = "toy-v1") -> int:
    return len(_encode(text, rev))


def image_tokens(width_px: int, height_px: int) -> int:
    """Invented rule: one token per started 32x32 patch, plus 2 delimiters."""
    return -(-width_px // 32) * -(-height_px // 32) + 2


@dataclass(frozen=True)
class Segment:
    source: str                 # "system", "tools", "state", "memory", "evidence", "history" or "input"
    kind: str                   # "content" or "framing"
    text: str = ""
    image: tuple[int, int] | None = None

    def tokens(self, rev: str = "toy-v1") -> int:
        return image_tokens(*self.image) if self.image else count(self.text, rev)


def compact_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def render(request: dict, protocol: str = "toychat-1") -> list[Segment]:
    """Serialize a request the way the toy server does, hidden parts included."""
    if protocol not in PROTOCOLS:
        raise ValueError(f"unknown protocol {protocol!r}")
    segs: list[Segment] = []

    def block(source: str, role: str, contents: list[Segment]) -> None:
        segs.append(Segment(source, "framing", f"<|start|>{role}<|sep|>"))
        segs.extend(contents)
        segs.append(Segment(source, "framing", "<|end|>\n"))

    if request.get("system"):
        block("system", "system", [Segment("system", "content", request["system"])])
    if request.get("tools"):
        body = [Segment("tools", "content", compact_json(t)) for t in request["tools"]]
        if protocol == "toychat-2":   # hidden text that the caller never wrote
            body.insert(0, Segment("tools", "framing", "You may call the tools below. Reply with one JSON object per call.\n"))
        block("tools", "tools", body)
    if request.get("state"):
        block("state", "state", [Segment("state", "content", request["state"])])
    for m in request.get("memory", []):
        block("memory", "memory", [Segment("memory", "content", m)])
    for e in request.get("evidence", []):
        block("evidence", "context", [Segment("evidence", "framing", f"[{e['id']}] "),
                                      Segment("evidence", "content", e["text"])])
    for m in request.get("history", []):
        body = [Segment("history", "content", m.get("content", ""))]
        body += [Segment("history", "content", compact_json(c)) for c in m.get("tool_calls", [])]
        if m.get("tool_call_id"):
            body.insert(0, Segment("history", "framing", f"id={m['tool_call_id']} "))
        body += [Segment("history", "content", image=tuple(i)) for i in m.get("images", [])]
        block("history", m["role"], body)
    block("input", "user", [Segment("input", "content", request["input"])])
    segs.append(Segment("input", "framing", "<|start|>assistant<|sep|>"))   # primes the answer
    return segs


def server_usage(request: dict, protocol: str = "toychat-1", rev: str = "toy-v1") -> int:
    return sum(s.tokens(rev) for s in render(request, protocol))
