"""CTC prefix beam search with optional word-LM fusion.

Each prefix carries two masses: paths that end in blank, and paths that end in its last label.
"""
from __future__ import annotations

import numpy as np

from decode import fused_score

NEG = -np.inf


def _words(prefix, symbols, space):
    text = "".join(" " if c == space else symbols[c] for c in prefix)
    done = text.split()
    return done, bool(text) and not text.endswith(" ")


def _lm(prefix, symbols, space, lm, final):
    """(LM log-probability, word count) of the completed words of a prefix."""
    words, open_word = _words(prefix, symbols, space)
    if open_word and not final:
        words = words[:-1]
    return sum(lm.logp(w, p) for p, w in zip(["<s>"] + words, words)), len(words)


def prefix_beam_search(log_probs, blank=0, beam=8, lm=None, alpha=0.0, beta=0.0,
                       symbols=None, space=1) -> list[tuple[tuple[int, ...], float, float]]:
    """Best first: (label ids, CTC log-probability of that labelling, fused score).

    Without an LM the fused score is the CTC log-probability. The LM and the word
    bonus are applied when a word is completed, and to the last word at the end.
    """
    cache: dict = {}

    def score(prefix, mass, final=False):
        if lm is None:
            return mass
        if (prefix, final) not in cache:
            cache[prefix, final] = _lm(prefix, symbols, space, lm, final)
        return fused_score(mass, *cache[prefix, final], alpha, beta)

    beams = {(): (0.0, NEG)}
    for frame in np.asarray(log_probs, dtype=float).tolist():
        new: dict = {}

        def add(prefix, slot, value):
            masses = new.setdefault(prefix, [NEG, NEG])
            masses[slot] = float(np.logaddexp(masses[slot], value))

        for prefix, (ends_blank, ends_label) in beams.items():
            total = float(np.logaddexp(ends_blank, ends_label))
            add(prefix, 0, total + frame[blank])
            for c, lp in enumerate(frame):
                if c == blank:
                    continue
                if prefix and c == prefix[-1]:
                    add(prefix, 1, ends_label + lp)
                    add(prefix + (c,), 1, ends_blank + lp)
                else:
                    add(prefix + (c,), 1, total + lp)
        ranked = sorted(new.items(), key=lambda kv: -score(kv[0], np.logaddexp(*kv[1])))
        beams = {p: tuple(m) for p, m in ranked[:beam]}
    out = [(p, float(np.logaddexp(*m)), float(score(p, np.logaddexp(*m), final=True))) for p, m in beams.items()]
    return sorted(out, key=lambda x: -x[2])
