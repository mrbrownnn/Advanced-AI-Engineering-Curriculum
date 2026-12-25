"""Reference: the exact speculative sampling rule (Lesson 5.5)."""
from __future__ import annotations


def accept_prob(p, q, token):
    return min(1, p[token] / q[token])


def residual(p, q):
    left = [max(0, a - b) for a, b in zip(p, q)]
    mass = sum(left)
    return [x / mass for x in left] if mass > 0 else list(p)


def _paths(p, q, resample, draft="sample"):
    """Yield (token, probability, accepted) for one position."""
    after = residual(p, q) if resample == "residual" else list(p)
    drafts = enumerate(q) if draft == "sample" else [(max(range(len(q)), key=lambda t: q[t]), 1)]
    for token, pr in drafts:
        if pr == 0:
            continue
        a = accept_prob(p, q, token)
        yield token, pr * a, True
        for other, r in enumerate(after):
            yield other, pr * (1 - a) * r, False


def emitted_distribution(p, q, *, resample="residual", draft="sample"):
    out = [0] * len(p)
    for token, pr, _ in _paths(p, q, resample, draft):
        out[token] += pr
    return out


def enumerate_joint(p1, p2, q1, q2, gamma, *, resample="residual"):
    out = {(a, b): 0 for a in range(len(p1)) for b in range(len(p1))}
    for x1, pr1, accepted in _paths(p1, q1, resample):
        if accepted and gamma == 1:                    # all drafts accepted: bonus token
            for x2, pr2 in enumerate(p2[x1]):
                out[x1, x2] += pr1 * pr2
        else:                                          # draft 2 of this cycle, or draft 1 of the next
            for x2, pr2, _ in _paths(p2[x1], q2[x1], resample):
                out[x1, x2] += pr1 * pr2
    return out


def pick(dist, u):
    total, last = 0.0, 0
    for token, pr in enumerate(dist):
        if pr > 0:
            total, last = total + pr, token
            if u < total:
                return token
    return last


def verify(drafts, p_rows, q_rows, accept_u, emit_u):
    for n, token in enumerate(drafts):
        if accept_u[n] >= accept_prob(p_rows[n], q_rows[n], token):
            return [*drafts[:n], pick(residual(p_rows[n], q_rows[n]), emit_u)], n
    return [*drafts, pick(p_rows[len(drafts)], emit_u)], len(drafts)
