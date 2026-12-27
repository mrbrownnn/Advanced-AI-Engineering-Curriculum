"""PROVIDED: a small synthetic front-end to audit. Read it, do not edit it.

It imitates the stages of a real cleaner (normalize, optional ASCII step, grapheme-to-phoneme)
but it is a toy. "1.0" and "1.1" stand for two releases of a phonemizer. They are not eSpeak,
and the "assisted" normalizer is a simulated error process, not a language model.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import numpy as np

ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
        "fifteen sixteen seventeen eighteen nineteen").split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


@dataclass(frozen=True)
class Item:
    raw: str         # written text
    category: str    # which written form it exercises
    spoken: str      # what a careful reader would say; "," and "." mark pauses


def number(n: int) -> str:
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + (" " + ONES[n % 10] if n % 10 else "")
    if n < 1000:
        return ONES[n // 100] + " hundred" + (" " + number(n % 100) if n % 100 else "")
    return number(n // 1000) + " thousand" + (" " + number(n % 1000) if n % 1000 else "")


def make_corpus(n: int = 200, seed: int = 0) -> list[Item]:
    """n sentences, ten categories in equal shares. The mix is a choice, not a fact about users."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        a, b = int(rng.integers(2, 20)), int(rng.integers(21, 60))
        digits = [int(d) for d in rng.integers(0, 10, 7)]
        phone = "".join(map(str, digits))
        name, said = [("José", "josé"), ("Zoë", "zoë"), ("李", "李"), ("Anna", "anna")][int(rng.integers(4))]
        out.append([
            Item(f"please pay ${a}.{b}, then call us.", "currency",
                 f"please pay {number(a)} dollars {number(b)} cents, then call us."),
            Item(f"the plan started in 20{b}, before the move.", "year",
                 f"the plan started in twenty {number(b)}, before the move."),
            Item(f"we open at {a % 12 + 1}:{b} pm, not later.", "time",
                 f"we open at {number(a % 12 + 1)} {number(b)} p m, not later."),
            Item(f"call {phone[:3]}-{phone[3:]}, then wait.", "phone",
                 f"call {' '.join(ONES[d] for d in digits)}, then wait."),
            Item(f"the box weighs {b}kg, or {a} km of rope.", "unit",
                 f"the box weighs {number(b)} kilograms, or {number(a)} kilometers of rope."),
            Item("meet Dr. Hart on Elm Dr. after lunch.", "abbreviation",
                 "meet doctor hart on elm drive after lunch."),
            Item(f"ask {name}, the other member, first.", "name", f"ask {said}, the other member, first."),
            Item(f"read shop{a}.com/help, then reply.", "url",
                 f"read shop {number(a)} dot com slash help, then reply."),
            Item("use 1/2 of the paper, then stop.", "fraction", "use one half of the paper, then stop."),
            Item("the weather is better there, after the rain.", "plain",
                 "the weather is better there, after the rain."),
        ][i % 10])
    return out


def normalize_rules(item: Item, seed: int = 0) -> str:
    """Predictable and incomplete: the same input always gives the same output."""
    s = item.raw.lower()
    s = re.sub(r"\$(\d+)\.(\d+)", lambda m: f"{number(int(m[1]))} dollars {number(int(m[2]))} cents", s)
    s = re.sub(r"\b1/2\b", "january second", s)
    s = re.sub(r"(\d+):(\d+) pm", lambda m: f"{number(int(m[1]))} {number(int(m[2]))} p m", s)
    s = re.sub(r"(\d+) km\b", lambda m: f"{number(int(m[1]))} kilometers", s)
    s = re.sub(r"\bdr\.", "doctor", s)
    s = re.sub(r"\d+", lambda m: f" {number(int(m[0]))} ", s)
    s = re.sub(r"[/\-:]|\.(?=\w)", " ", s)
    return re.sub(r"\s+([,.])", r"\1", re.sub(r"\s+", " ", s)).strip()


def normalize_assisted(item: Item, seed: int = 0, error_rate: float = 0.06) -> str:
    """Simulated: usually right, sometimes fluent and wrong. error_rate is an assumption."""
    rng = np.random.default_rng((seed, sum(map(ord, item.raw))))
    words = item.spoken.split()
    if rng.random() < error_rate:
        swap = {"dollars": "euros", "p": "a", "kilograms": "grams", "half": "third", "twenty": "nineteen",
                "drive": "street"}
        hits = [i for i, w in enumerate(words) if w.strip(",.") in swap] or [len(words) // 2]
        i = hits[int(rng.integers(len(hits)))]
        tail = words[i][len(words[i].rstrip(",.")):]
        words[i] = swap.get(words[i].strip(",."), "very") + tail
    return " ".join(words)


NORMALIZERS = {"rules": normalize_rules, "assisted": normalize_assisted}

_RULES = [("tch", "tʃ"), ("sh", "ʃ"), ("ch", "tʃ"), ("th", "θ"), ("ph", "f"), ("ee", "iː"), ("ea", "iː"),
          ("oo", "uː"), ("ou", "aʊ"), ("ay", "eɪ"), ("ai", "eɪ"), ("er", "ɚ"), ("a", "æ"), ("b", "b"), ("c", "k"),
          ("d", "d"), ("e", "ɛ"), ("f", "f"), ("g", "ɡ"), ("h", "h"), ("i", "ɪ"), ("j", "dʒ"), ("k", "k"),
          ("l", "l"), ("m", "m"), ("n", "n"), ("o", "ɒ"), ("p", "p"), ("q", "k"), ("r", "ɹ"), ("s", "s"),
          ("t", "t"), ("u", "ə"), ("v", "v"), ("w", "w"), ("x", "k"), ("y", "ɪ"), ("z", "z"),
          ("é", "eɪ"), ("ë", "iː")]


def to_ascii(text: str) -> str:
    """Lossy: marks are removed and letters without an ASCII base disappear."""
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()


def g2p_word(word: str, version: str = "1.0") -> list[str]:
    """Symbols of one word. A letter without a rule passes through unchanged."""
    out, i = [], 0
    while i < len(word):
        for spelling, symbol in _RULES:
            if word.startswith(spelling, i):
                break
        else:
            spelling = symbol = word[i]
        if version == "1.1" and symbol == "ɚ":
            out += ["ə", "ɹ"]
        elif version == "1.1" and symbol == "t" and 0 < i < len(word) - 1 and word[i - 1] == word[i]:
            out.append("ɾ")
        else:
            out.append(symbol)
        i += len(spelling)
    return (["ˈ"] if len(word) > 3 else []) + out


def phonemize(text: str, version: str = "1.0", ascii_step: bool = True, keep_punctuation: bool = True) -> list[str]:
    """Normalized text -> flat symbol list; " " separates words."""
    text = to_ascii(text) if ascii_step else text
    out: list[str] = []
    for token in re.findall(r"\w+|[,.]", text):
        if token in ",.":
            out += [token] if keep_punctuation else []
        else:
            out += ([" "] if out else []) + g2p_word(token, version)
    return out


def intended_symbols(item: Item) -> list[str]:
    """The pronunciation the reader intends, in the notation of release 1.0."""
    return phonemize(item.spoken.replace("李", "lee"), "1.0", ascii_step=False)


def words_of(text: str) -> list[str]:
    return re.findall(r"\w+", text)


def simulated_listener(item: Item, normalized: str, symbols: list[str], unknown: list[int],
                       acoustic_error: float, seed: int, misheard: float = 0.5) -> list[str]:
    """Words a transcriber would write down after synthesis. SIMULATED.

    Each word goes wrong with probability acoustic_error. A word whose symbols differ from
    release 1.0, or whose symbols the model does not know, goes wrong with probability `misheard`.
    """
    rng = np.random.default_rng((seed, sum(map(ord, item.raw)), 7))
    spans, start = [], 0
    for i, s in enumerate(symbols + [" "]):
        if s == " ":
            spans.append((start, i))
            start = i + 1
    said = words_of(normalized)
    if len(said) != len(spans):                  # the ASCII step deleted a whole word
        said = [w for w in said if to_ascii(w)]
    out = []
    for word, (lo, hi) in zip(said, spans):
        got = [s for s in symbols[lo:hi] if s not in ",."]
        want = g2p_word("lee" if word == "李" else word, "1.0")
        changed = got != want or any(lo <= u < hi for u in unknown)
        draw, kind = rng.random(2)
        if draw >= max(acoustic_error, misheard if changed else 0.0):
            out.append(word)
        elif kind < 0.7:
            out.append(word + "~")               # heard as another word
    return out
