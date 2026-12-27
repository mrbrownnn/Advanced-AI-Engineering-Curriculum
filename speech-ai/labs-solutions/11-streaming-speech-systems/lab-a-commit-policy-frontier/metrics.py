"""Stability, accuracy and latency of a streaming transcript. Reference."""
from __future__ import annotations


def align(ref, hyp):
    n, m = len(ref), len(hyp)
    cost = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        cost[i][0] = i
    for j in range(m + 1):
        cost[0][j] = j
    for i in range(1, n + 1):
        row, up, r = cost[i], cost[i - 1], ref[i - 1]
        for j in range(1, m + 1):
            row[j] = min(up[j - 1] + (r != hyp[j - 1]), up[j] + 1, row[j - 1] + 1)
    i, j, pairs = n, m, []
    while i or j:
        if i and j and cost[i][j] == cost[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            i, j = i - 1, j - 1
            pairs.append((i, j))
        elif i and cost[i][j] == cost[i - 1][j] + 1:
            i -= 1
            pairs.append((i, None))
        else:
            j -= 1
            pairs.append((None, j))
    return pairs[::-1]


def wer(ref, hyp):
    errors = sum(i is None or j is None or ref[i] != hyp[j] for i, j in align(ref, hyp))
    return errors / len(ref)


def revisions(displays):
    count = 0
    for old, new in zip(displays, displays[1:]):
        count += sum(p >= len(new) or new[p] != text for p, text in enumerate(old))
    return count


def commit_latencies(speech, commits):
    texts = [w.text for w, _ in commits]
    ref = [w.text for w in speech]
    return [commits[j][1] - speech[i].end for i, j in align(ref, texts)
            if i is not None and j is not None and ref[i] == texts[j]]
