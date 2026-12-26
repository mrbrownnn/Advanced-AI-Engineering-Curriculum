import pytest

from data import Example, build_sft_set, contaminated_eval_items, ngram_jaccard

BASE = list(range(100, 116))                     # 16 tokens, 12 distinct 5-grams


def test_jaccard_by_hand():
    one_changed_at_the_end = BASE[:-1] + [7]     # 11 shared, 13 distinct
    assert ngram_jaccard(BASE, one_changed_at_the_end) == pytest.approx(11 / 13), "HINT: shared over distinct."
    assert ngram_jaccard(BASE, BASE[:8]) == pytest.approx(4 / 12), "HINT: divide by the union, not by the shorter text."
    assert ngram_jaccard([1, 1, 1, 1], [1, 1, 1], n=2) == 1, "HINT: sets, so repeats count once."
    assert ngram_jaccard([1, 2], [1, 2]) == 1 and ngram_jaccard([1, 2], [1, 3]) == 0, "HINT: short texts are one n-gram."
    assert ngram_jaccard([], []) == 1, "HINT: see the contract for empty texts."


def test_contamination_is_counted_over_evaluation_items():
    near = BASE[:-1] + [7]
    train = [near, BASE, list(range(50))]
    assert contaminated_eval_items(train, [list(range(200, 216)), BASE]) == [1], \
        "HINT: two training copies of one evaluation item contaminate one item."
    assert contaminated_eval_items([near], [BASE], threshold=11 / 13) == [0], "HINT: the threshold itself counts."
    assert contaminated_eval_items([near], [BASE], threshold=0.9) == [], "HINT: always report the threshold."


def ex(i, prompt, source="agent-desk", trusted=True, day=1):
    return Example(str(i), tuple(prompt), (1, 2), source, trusted, day)


def test_build_sft_set_accounts_for_every_example():
    fresh = [list(range(300 + 20 * i, 316 + 20 * i)) for i in range(4)]
    mined = [ex(0, fresh[0]), ex(1, BASE), ex(2, fresh[1], "partner-form", False),
             ex(3, BASE, "partner-form", False, 99), ex(4, fresh[2], day=30), ex(5, BASE, day=31),
             ex(6, fresh[3], "expert", day=29)]
    kept, manifest = build_sft_set(mined, [BASE], eval_start_day=30)
    assert [e.id for e in kept] == ["0", "6"], f"kept {[e.id for e in kept]}. HINT: three filters, original order."
    assert manifest == {"mined": 7, "kept": 2, "untrusted": 2, "after_cutoff": 2, "near_duplicate": 1,
                        "threshold": 0.8, "ngram": 5, "sources": {"agent-desk": 1, "expert": 1}}, \
        "HINT: the first reason that applies gets the count, and the counts must add up."
