import itertools
import math

import numpy as np
import pytest
import torch

from peakmem import PeakMemory
from rnnt_model import TinyTransducer
from transducer import (NEG, batch_joint_bytes, dense_lattice, joint_bytes, lattice_loss, n_alignments,
                        prune_starts, pruned_lattice, simple_lattice, tiled_lattice)


def setup(b=2, t=5, u=3, v=6, blank=0, seed=0):
    torch.manual_seed(seed)
    m = TinyTransducer(v, d=8).double()
    y = torch.randint(0, v - 1, (b, u))
    y = y + (y >= blank).long()
    return m, torch.randn(b, t, 8, dtype=torch.double), m.predict(y, blank).detach(), y


def brute(blank_lp, token_lp, t, u):
    """Sum over all orders of t blanks and u tokens that end with a blank."""
    blank_lp, token_lp, total, count = blank_lp.tolist(), token_lp.tolist(), 0.0, 0
    for ups in itertools.combinations(range(t + u - 1), u):
        i = j = 0
        lp = 0.0
        for step in range(t + u):
            if step in ups:
                lp, j = lp + token_lp[i][j], j + 1
            else:
                lp, i = lp + blank_lp[i][j], i + 1
        total, count = total + math.exp(lp), count + 1
    return total, count


def test_alignment_counts():
    assert n_alignments(3, 2) == 6 and n_alignments(4, 3) == 20 and n_alignments(5, 0) == 1, \
        "HINT: Lesson 5.4. 3 blanks and 2 tokens, last one a blank: 6 orders."


def test_memory_formulas():
    assert joint_bytes(1, 250, 61, 1024) == 62_464_000 and joint_bytes(1, 250, 5, 1024) == 5_120_000, \
        "HINT: Lesson 5.4 worked example, dense and pruned."
    assert joint_bytes(16, 250, 81, 1024, 2) == 663_552_000, "HINT: guided practice (a), fp16."
    assert batch_joint_bytes([(100, 5), (40, 30)], 10) == 2 * 100 * 31 * 10 * 4, \
        "HINT: padding takes the maximum of T and of U separately."


@pytest.mark.parametrize("blank", [0, 5])
def test_loss_equals_enumeration(blank):
    m, enc, pred, y = setup(blank=blank)
    bl, tl = dense_lattice(m.joiner, enc, pred, y, blank)
    assert bl.shape == (2, 5, 4) and tl.shape == (2, 5, 3), "HINT: U + 1 positions can emit blank, U can emit a token."
    loss = lattice_loss(bl, tl, torch.tensor([5, 5]), torch.tensor([3, 3]))
    for i in range(2):
        p, n = brute(bl[i], tl[i], 5, 3)
        assert n == n_alignments(5, 3)
        assert math.isclose(loss.tolist()[i], -math.log(p), rel_tol=1e-9), \
            "HINT: a token keeps t, a blank keeps u, and the last step is a blank at (T, U)."


def test_padding_does_not_change_the_loss():
    m, enc, pred, y = setup(b=1, t=6, u=4)
    full = lattice_loss(*dense_lattice(m.joiner, enc[:, :4], pred[:, :3], y[:, :2], 0), torch.tensor([4]), torch.tensor([2]))
    padded = lattice_loss(*dense_lattice(m.joiner, enc, pred, y, 0), torch.tensor([4]), torch.tensor([2]))
    assert math.isclose(float(full[0]), float(padded[0]), rel_tol=1e-9), "HINT: finish at the true (T, U) of each utterance."


def test_gradients_are_posteriors():
    m, enc, pred, y = setup()
    bl, tl = (x.detach().requires_grad_() for x in dense_lattice(m.joiner, enc, pred, y, 0))
    lattice_loss(bl, tl, torch.tensor([5, 5]), torch.tensor([3, 3])).sum().backward()
    assert torch.allclose(-bl.grad.sum(2), torch.ones(2, 5, dtype=torch.double)), "HINT: each path has one blank per frame."
    assert torch.allclose(-tl.grad.sum(1), torch.ones(2, 3, dtype=torch.double)), "HINT: each path emits each token once."


def test_simple_lattice_is_the_additive_joiner():
    m, enc, pred, y = setup(v=7)
    am, lm = m.simple_am(enc).detach(), m.simple_lm(pred).detach()
    want = dense_lattice(lambda a, b: a + b, am, lm, y, 0)
    got = simple_lattice(am, lm, y, 0)
    assert all(torch.allclose(a, b) for a, b in zip(got, want)), "HINT: normalise over V at every (t, u)."
    big_am, big_lm = torch.randn(1, 50, 400), torch.randn(1, 41, 400)
    with PeakMemory() as mem:
        simple_lattice(big_am, big_lm, torch.ones(1, 40, dtype=torch.long), 0)
    assert mem.peak < joint_bytes(1, 50, 41, 400) / 4, "HINT: a (T, U + 1, V) tensor was built. Use a matrix product."


def test_tiled_matches_dense_with_less_memory():
    m, enc, pred, y = setup(b=1, t=40, u=20, v=50)
    grads, peaks = [], []
    for f in (dense_lattice, lambda *a: tiled_lattice(*a, frames_per_tile=4)):
        e = enc.clone().requires_grad_()
        m.zero_grad()
        with PeakMemory() as mem:
            loss = lattice_loss(*f(m.joiner, e, pred, y, 0), torch.tensor([40]), torch.tensor([20])).sum()
            loss.backward()
        grads.append((loss.detach(), e.grad))
        peaks.append(mem.peak)
    assert torch.allclose(grads[0][0], grads[1][0]) and torch.allclose(grads[0][1], grads[1][1]), "HINT: tiles split time only."
    assert peaks[1] < 0.25 * peaks[0], (f"HINT: peak {peaks[1]} vs dense {peaks[0]}: V-wide tensors of finished tiles are still alive. "
                                       "They may be stored for backward, or kept by a view.")


def check_rules(starts, t, p, s):
    assert len(starts) == t and starts[0] == 0 and starts[-1] == max(p - s, 0), "HINT: the first and last windows are fixed."
    d = np.diff(starts)
    assert (d >= 0).all() and (d <= max(s - 1, 0)).all(), "HINT: starts never fall, and neighbours share a position."


def test_prune_starts_rules_and_choice():
    rng = np.random.default_rng(0)
    for _ in range(200):
        t, p, s = int(rng.integers(2, 20)), int(rng.integers(1, 9)), int(rng.integers(2, 6))
        if (t - 1) * (s - 1) >= p - s:
            check_rules(prune_starts(rng.random((t, p)) ** 6, s), t, p, s)
    occ = np.zeros((10, 6))
    occ[np.arange(10), [0, 0, 0, 1, 2, 2, 3, 4, 5, 5]] = 1
    starts = prune_starts(occ, 3)
    kept = sum(occ[t, a:a + 3].sum() for t, a in enumerate(starts))
    assert kept == 10, f"HINT: a legal choice keeps all occupancy here; yours keeps {kept} of 10."


def test_prune_starts_rejects_impossible_windows():
    with pytest.raises(ValueError):
        prune_starts(np.ones((8, 4)), 1)
    with pytest.raises(ValueError):
        prune_starts(np.ones((3, 9)), 2)
    assert (prune_starts(np.ones((3, 4)), 9) == 0).all(), "HINT: a window wider than U + 1 keeps everything."


def test_pruned_loss():
    m, enc, pred, y = setup(b=1, t=6, u=4, v=6)
    t, u = torch.tensor([6]), torch.tensor([4])
    dense = float(lattice_loss(*dense_lattice(m.joiner, enc, pred, y, 0), t, u)[0])
    seen = []

    def joiner(a, b):
        seen.append(b.shape[-2])
        return m.joiner(a, b)
    losses = []
    for s in (5, 3, 2):
        starts = torch.tensor(prune_starts(np.ones((6, 5)), s))[None]
        bl, tl = pruned_lattice(joiner, enc, pred, y, starts, s, 0)
        assert (bl > NEG / 2).sum() == 6 * s, "HINT: exactly s_range positions per frame are inside the window."
        losses.append(float(lattice_loss(bl, tl, t, u)[0]))
    assert seen == [5, 3, 2], f"HINT: the joiner saw {seen} positions per frame, not s_range."
    assert math.isclose(losses[0], dense, rel_tol=1e-9), "HINT: a full window must give the dense loss."
    assert dense < losses[1] < losses[2] < 1e3, "HINT: pruning removes paths, so the loss can only go up, and must stay finite."


def test_no_path_is_infinite():
    bl, tl = torch.zeros(1, 3, 3), torch.full((1, 3, 2), NEG)
    assert math.isinf(float(lattice_loss(bl, tl, torch.tensor([3]), torch.tensor([2]))[0])), "HINT: turn values near NEG into inf."
