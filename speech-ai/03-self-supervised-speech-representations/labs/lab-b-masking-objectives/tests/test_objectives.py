import math

import pytest
import torch
from objectives import (bestrq_labels, cluster_loss, code_usage, contrastive_loss, diversity_loss, perplexity,
                        sample_negatives)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


def unit(cosine):
    return [cosine, math.sqrt(1 - cosine ** 2)]


@pytest.mark.parametrize("kappa, step0", [(0.1, 0.1755), (1.0, 1.1525)])
def test_contrastive_worked_example(kappa, step0):
    # Lesson 3.4: cosines 0.8 to the target and 0.5, 0.3, 0.6 to the distractors, seen from step 0.
    targets = 3.0 * torch.tensor([unit(c) for c in (0.8, 0.5, 0.3, 0.6)])
    context = torch.tensor([[2.0, 0.0]] * 4)
    negatives = torch.tensor([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
    # All four steps share one candidate set, so the loss of step t is step0 + (0.8 - cos_t) / kappa.
    want = step0 + sum(0.8 - c for c in (0.8, 0.5, 0.3, 0.6)) / 4 / kappa
    got = float(contrastive_loss(context, targets, negatives, kappa))
    assert got == pytest.approx(want, abs=1e-3), \
        "HINT: cosine ignores vector length; divide by kappa; the true target belongs in the denominator."


def test_contrastive_ignores_negatives_identical_to_the_target():
    targets = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    context = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    got = contrastive_loss(context, targets, torch.tensor([[1, 2], [0, 2], [0, 1]]), 1.0)
    e = math.e
    want = (2 * -math.log(e / (e + 1)) - math.log(e / (e + 2))) / 3
    assert float(got) == pytest.approx(want, abs=1e-5), \
        "HINT: steps 0 and 1 have the same code. No context can tell them apart, so remove such a candidate."


def test_contrastive_all_negatives_identical_is_zero_and_finite():
    same = torch.ones(3, 4)
    got = contrastive_loss(torch.randn(3, 4, generator=gen()), same, torch.tensor([[1], [2], [0]]), 0.1)
    assert float(got) == pytest.approx(0, abs=1e-6), "HINT: with one candidate left the task is trivial. That is collapse."


def test_contrastive_is_near_chance_for_uninformative_wide_vectors():
    c, q = torch.randn(1500, 768, generator=gen(1)), torch.randn(1500, 768, generator=gen(2))
    got = float(contrastive_loss(c, q, sample_negatives(1500, 100, gen(3)), 0.1))
    assert abs(got / math.log(101) - 1) < 0.05, f"HINT: with K = 100 there are 101 candidates. Got {got:.3f}"


def test_contrastive_gradient_reaches_context_and_targets():
    c, q = (torch.randn(6, 4, generator=gen(s), requires_grad=True) for s in (4, 5))
    contrastive_loss(c, q, sample_negatives(6, 3, gen(6)), 0.1).backward()
    assert c.grad.abs().sum() > 0 and q.grad.abs().sum() > 0, "HINT: the codebook learns through this loss too."


def test_negatives_are_uniform_over_the_other_steps():
    idx = sample_negatives(5, 20000, gen(7))
    assert idx.shape == (5, 20000), "HINT: one row of K indices per masked step."
    for t in range(5):
        share = torch.bincount(idx[t], minlength=5) / 20000
        assert share[t] == 0, f"HINT: row {t} contains the step itself. That is the positive."
        others = torch.cat([share[:t], share[t + 1:]])
        assert (others - 0.25).abs().max() < 0.02, f"HINT: some step is favoured in row {t}: {share.tolist()}"
    with pytest.raises(ValueError):
        sample_negatives(1, 5, gen())


def usage_logits(entries_per_group, V=320):
    """One frame per entry; every frame is certain, and the first m entries of each group are used equally."""
    frames = max(entries_per_group)
    logits = torch.full((frames, len(entries_per_group), V), -1e4)
    for g, m in enumerate(entries_per_group):
        logits[torch.arange(frames), g, torch.arange(frames) % m] = 0.0
    return logits


@pytest.mark.parametrize("used, perp, loss", [((320, 320), 640, 0.0), ((10, 10), 20, 0.96875), ((320, 32), 352, 0.45)])
def test_perplexity_and_diversity(used, perp, loss):
    logits = usage_logits(used)
    assert float(perplexity(logits)) == pytest.approx(perp, rel=1e-4), \
        "HINT: average the distributions over the batch before the entropy; add the groups; 0 * log 0 is 0."
    assert float(diversity_loss(logits)) == pytest.approx(loss, abs=1e-4), "HINT: normalize by all G * V entries."


def test_diversity_gradient_spreads_usage():
    logits = torch.zeros(4, 1, 6)
    logits[..., 0] = 2.0
    logits.requires_grad_()
    diversity_loss(logits).backward()
    assert (logits.grad[..., 0] > 0).all() and (logits.grad[..., 1:] < 0).all(), \
        "HINT: a descent step on this loss must make the popular entry less popular."


def test_cluster_loss():
    labels = torch.tensor([0, 1])
    got = cluster_loss(torch.tensor([[5.0, 0.0], [0.0, 0.2]]), torch.tensor([[1.0, 0.0], [0.0, 9.0], [-2.0, 0.0]]), labels, 1.0)
    rows = torch.tensor([[1.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    assert float(got) == pytest.approx(float(-rows.log_softmax(-1)[[0, 1], [0, 1]].mean()), abs=1e-5), \
        "HINT: the length of a context vector or of an embedding must not matter."
    c, e = torch.randn(1500, 768, generator=gen(8)), torch.randn(500, 768, generator=gen(9))
    value = float(cluster_loss(c, e, torch.randint(0, 500, (1500,), generator=gen(10))))
    assert abs(value / math.log(500) - 1) < 0.05, f"HINT: 500 clusters start near ln 500. Got {value:.3f}"


def test_bestrq_worked_example():
    A = torch.tensor([[1.0, 0, 1], [0, 1, -1]])
    book = torch.tensor([[1.0, 0], [0, 1], [-1, 1]])
    x = torch.tensor([[2, 1, 0.5], [0, 2, 0]])
    assert bestrq_labels(x, A, book, normalize=False).tolist() == [0, 1], "HINT: Lesson 3.5, Worked Example 1."
    scaled = book * torch.tensor([[0.01], [50.0], [3.0]])
    assert bestrq_labels(x, A, scaled, normalize=False).tolist() == [0, 1], \
        "HINT: only the direction of a codeword counts."


def test_bestrq_normalization_removes_offset_and_scale():
    A, book = torch.randn(8, 20, generator=gen(11)), torch.randn(64, 8, generator=gen(12))
    x = torch.randn(300, 20, generator=gen(13))
    moved = x * torch.linspace(0.5, 4, 20) + torch.linspace(-9, 9, 20)
    a, b = bestrq_labels(x, A, book), bestrq_labels(moved, A, book)
    assert (a == b).float().mean() > 0.99, "HINT: statistics are per input dimension, over the frames."
    raw = bestrq_labels(moved, A, book, normalize=False)
    assert (raw != b).float().mean() > 0.3, "HINT: with normalize=False the offset must still be there."
    constant = x.clone()
    constant[:, 3] = 7.0
    dropped = x.clone()
    dropped[:, 3] = 0.0
    assert (bestrq_labels(constant, A, book) == bestrq_labels(dropped, A, book)).all(), \
        "HINT: a constant input dimension has zero variance; it must become 0, not NaN."


def test_code_usage():
    used, perp = code_usage(torch.tensor([3, 3, 3, 3]), 10)
    assert (used, perp) == (1, pytest.approx(1.0)), "HINT: one code means perplexity 1."
    used, perp = code_usage(torch.tensor([0, 1, 2, 2]), 10)
    assert used == 3 and perp == pytest.approx(math.exp(0.5 * math.log(4) + 0.5 * math.log(2))), \
        "HINT: exp of the entropy of the histogram, in nats."


def test_perplexity_averages_probabilities_not_logits():
    logits = torch.tensor([[[4.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]]])
    first = math.exp(4) / (math.exp(4) + 2)
    top, rest = (first + 1 / 3) / 2, ((1 - first) / 2 + 1 / 3) / 2
    want = math.exp(-top * math.log(top) - 2 * rest * math.log(rest))
    assert float(perplexity(logits)) == pytest.approx(want, abs=1e-4), \
        "HINT: p-bar is the mean of the softmax outputs of all frames."
