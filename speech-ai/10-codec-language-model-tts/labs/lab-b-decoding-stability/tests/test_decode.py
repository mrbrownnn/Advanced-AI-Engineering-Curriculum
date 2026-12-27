"""The loop and the metrics, checked with a scripted model."""
import numpy as np
import pytest

from decode import edit_counts, excess_ngrams, generate
from sampling import Sampler
from toy_tts import EOS, Session, make_sentence


class Script:
    """Next-code distribution is fixed. Code 3 is EOS."""

    def __init__(self, p):
        self.p, self.pushed = np.array(p, dtype=float), []

    def probs(self):
        return self.p

    def push(self, code):
        self.pushed.append(code)


NONE = Sampler("none", top_p=1.1)


def test_eos_is_masked_below_the_minimum_only():
    p = [0.05, 0.05, 0.0, 0.9]
    lengths = [len(generate(Script(p), 3, 4, NONE, seed).codes) for seed in range(60)]
    assert min(lengths) == 8, "HINT: mask EOS while fewer than min_len codes exist, and not one step longer."
    assert max(lengths) < 20
    free = [len(generate(Script(p), 3, 4, Sampler("none", top_p=1.1, mask_eos=False), s).codes) for s in range(60)]
    assert min(free) == 0, "HINT: mask_eos=False removes the guard."


def test_replacement_cannot_smuggle_eos_past_the_guard():
    s = Sampler("code")
    for seed in range(40):
        out = generate(Script([0.5, 0.1, 0.1, 0.3]), 3, 3, s, seed)
        assert len(out.codes) >= 6, "HINT: the replacement draw uses the full distribution. Was EOS still in it?"


def test_max_len_and_bookkeeping():
    m = Script([0.5, 0.5, 0, 0])
    out = generate(m, 3, 2, NONE, 0, prompt_text=5)
    assert (out.min_len, out.max_len, len(out.codes), out.stop) == (4, 40, 40, "max_len"), \
        "HINT: text_tokens already excludes the prompt transcript."
    assert m.pushed == out.codes and len(out.fired) == 40
    assert m.p.tolist() == [0.5, 0.5, 0, 0], "HINT: do not modify the array that the model returned."
    done = generate(Script([0, 0.1, 0, 0.9]), 3, 1, NONE, 0)
    assert done.stop == "eos" and 3 not in done.codes and len(done.fired) == len(done.codes) + 1


def test_prompt_codes_matter_for_the_paper_rule_only():
    p = [0.97, 0.01, 0.02, 0]
    first = {r: generate(Script(p), 3, 1, Sampler(r), 0, prompt_codes=[0]).fired[0] for r in ("paper", "code")}
    assert first == {"paper": True, "code": False}, "HINT: which window does each rule see at step 0?"


def test_seeds_stay_aligned_between_samplers():
    x = make_sentence("normal", 1)
    a = generate(Session(x, 0.3), EOS, x.text_tokens, Sampler("code"), 5)
    b = generate(Session(x, 0.3), EOS, x.text_tokens, Sampler("none"), 5)
    first = a.fired.index(True)
    assert first > 0 and a.codes[:first] == b.codes[:first], \
        "HINT: draw both uniforms at every step, also when the rule does not fire."
    rng = np.random.default_rng(5)
    u = [rng.random(2)[0] for _ in range(3)]
    want = [0 if v < 0.5 else 1 for v in u]
    assert generate(Script([0.5, 0.5, 0, 0]), 3, 2, NONE, 5).codes[:3] == want, \
        "HINT: two uniforms per step, the first one for the draw."


def test_excess_ngrams():
    text = [1, 2, 3, 1, 2, 4]
    assert excess_ngrams(text, text) == 0, "HINT: the text itself repeats 1 2."
    assert excess_ngrams([1, 2, 3, 1, 2, 3, 1, 2, 4], text) == 3, "HINT: count each occurrence beyond the allowed ones."
    assert excess_ngrams([1, 9, 3], text) == 0 and excess_ngrams([9, 8, 9, 8], text) == 1, \
        "HINT: a wrong n-gram is a repetition only from its second occurrence."
    assert excess_ngrams([1], text) == 0


def test_edit_counts():
    assert edit_counts([1, 2, 3], [1, 2, 3]) == (0, 0, 0)
    assert edit_counts([1, 2, 3], [1, 3]) == (0, 0, 1), "HINT: the text is the reference."
    assert edit_counts([1, 2, 3], [1, 2, 9, 3, 3]) == (0, 2, 0)
    assert edit_counts([1, 2, 3, 4], [1, 9, 4]) == (1, 0, 1)
    assert edit_counts([], [1, 2]) == (0, 2, 0) and edit_counts([1], []) == (0, 0, 1)
