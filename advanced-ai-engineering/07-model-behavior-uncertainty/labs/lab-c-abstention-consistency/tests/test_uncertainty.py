import math

import pytest

import uncertainty as un

CAR = ["{}", "the answer is {}", "it is {}", "i believe it is {}", "{}, as far as i know"]


def same(a, b):
    return a == b


def H(samples, judge=same):
    return un.cluster_entropy(un.cluster(samples, judge))


def test_lesson_74_cases():
    hint = "HINT: H = -sum p ln p over the share of samples in each cluster, in nats."
    assert H(["1912"] * 5) == 0, "HINT: Full agreement has zero entropy, right or wrong."
    assert H(["d"] * 3 + ["a"] * 2) == pytest.approx(0.673, abs=1e-3), hint
    assert H(["P", "P", "L", "L", "N"]) == pytest.approx(1.055, abs=1e-3), hint
    assert H(list("abcde")) == pytest.approx(math.log(5)), hint


def test_guided_practice_audited_merge():
    s = ["Canberra", "Canberra", "Canberra", "Sydney", "canberra, ACT"]
    assert H(s) == pytest.approx(0.950, abs=1e-3), "HINT: String match splits 3 + 1 + 1."

    def judge(a, b):
        return un.normalize(a, CAR, {"canberra, act": "canberra"}) == un.normalize(b, CAR, {"canberra, act": "canberra"})
    assert H(s, judge) == pytest.approx(0.500, abs=1e-3), "HINT: After the audited merge the clusters are 4 + 1."


def test_normalize():
    al = {"armistice day, 1918": "11 nov 1918"}
    cases = {"The answer is Paris.": "paris", "  PARIS ": "paris", "Paris, as far as I know.": "paris",
             "I believe it is 11 Nov 1918.": "11 nov 1918", "It is Armistice Day, 1918": "11 nov 1918",
             "It is Paris but maybe not": "paris but maybe not"}
    for text, want in cases.items():
        assert un.normalize(text, CAR, al) == want, f"{text!r}. HINT: Case and period first, then the carrier, then the alias table."
    assert un.normalize("The Hague, as it is known", CAR, al) == "the hague, as it is known", \
        "HINT: A carrier must match at the ends of the string, not somewhere inside."
    assert un.normalize("I believe it is X", ["i {}", "i believe it is {}"], al) == "x", "HINT: Prefer the carrier with the most fixed text."


def test_cluster_partition_and_order():
    got = un.cluster(["a", "b", "a", "c", "b"], same)
    assert got == [[0, 2], [1, 4], [3]], "HINT: Clusters appear in the order of their first member."
    # Not transitive: 1~2 and 2~3 but not 1~3. The representative decides.
    got = un.cluster(["1", "2", "3"], lambda a, b: abs(int(a) - int(b)) <= 1)
    assert got == [[0, 1], [2]], "HINT: Compare with the first member only, so meanings cannot drift along a chain."


def test_merging_never_raises_entropy():
    clusters = [[0, 1], [2], [3, 4, 5], [6]]
    base = un.cluster_entropy(clusters)
    for i in range(4):
        for j in range(i):
            merged = [c for k, c in enumerate(clusters) if k not in (i, j)] + [clusters[i] + clusters[j]]
            assert un.cluster_entropy(merged) < base, "HINT: A looser judge always looks more certain. That is arithmetic, not evidence."


def test_audit_counts_pairs():
    gold = ["x", "x", "x", "y", "y"]
    hint = "HINT: Ask of every pair: same meaning? same cluster?"
    assert un.audit_clusters([[0, 1, 2], [3, 4]], gold) == {"split": 0, "merge": 0}, hint
    assert un.audit_clusters([[0, 1], [2], [3, 4]], gold) == {"split": 2, "merge": 0}, hint
    assert un.audit_clusters([[0, 1, 2, 3, 4]], gold) == {"split": 0, "merge": 6}, hint
    assert un.audit_clusters([[0, 3], [1, 2], [4]], gold) == {"split": 3, "merge": 1}, hint
