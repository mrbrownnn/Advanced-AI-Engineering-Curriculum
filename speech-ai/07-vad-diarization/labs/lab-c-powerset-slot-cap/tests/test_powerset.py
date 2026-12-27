"""Classes, targets, and permutation-invariant losses."""
import math

import pytest
import torch

from powerset import (class_matrix, decode_multilabel, decode_powerset, keep_most_talkative, pit_bce,
                      pit_powerset, powerset_classes, to_classes)

HPERM = "HINT: slot names are arbitrary. One assignment holds for the whole chunk."


def activity(seed, b=4, t=30, k=3):
    return (torch.rand(b, t, k, generator=torch.Generator().manual_seed(seed)) < 0.45).float()


def test_class_list():
    assert powerset_classes(3, 2) == [(), (0,), (1,), (2,), (0, 1), (0, 2), (1, 2)], "HINT: Lesson 7.5, step 2."
    c = powerset_classes(4, 2)
    assert len(c) == 11 and c[5] == (0, 1) and len(powerset_classes(16, 2)) == 137, "HINT: sum the binomials."
    assert class_matrix([(), (1,), (0, 2)], 3).tolist() == [[0, 0, 0], [0, 1, 0], [1, 0, 1]]


def test_targets_round_trip_when_overlap_fits():
    y = activity(0)
    assert torch.equal(class_matrix(powerset_classes(3, 3), 3)[to_classes(y, 3)], y), "HINT: with m = K nothing is capped."


def test_targets_keep_the_most_talkative():
    y = torch.tensor([[[1, 1, 1], [0, 1, 1], [0, 0, 1], [1, 0, 0], [0, 0, 0], [0, 1, 0]]]).float()   # talk 2, 3, 3
    assert to_classes(y, 2)[0].tolist() == [6, 6, 3, 1, 0, 2], "HINT: slots 1 and 2 talk more than slot 0 in this chunk."
    tie = torch.ones(1, 2, 3)
    assert to_classes(tie, 2)[0].tolist() == [4, 4] and to_classes(tie, 1)[0].tolist() == [1, 1], "HINT: lower slot on a tie."


def test_keep_most_talkative():
    y = torch.zeros(1, 5, 4)
    for slot, n in enumerate((2, 4, 1, 3)):
        y[0, :n, slot] = 1
    assert keep_most_talkative(y, 2)[0].sum(0).tolist() == [4, 3], "HINT: slots 1 and 3, in their original order."
    assert keep_most_talkative(y, 3)[0].sum(0).tolist() == [2, 4, 3], "HINT: keep the original order."
    assert keep_most_talkative(y, 6)[0].sum(0).tolist() == [2, 4, 1, 3, 0, 0], "HINT: pad with silence."


def test_pit_bce_worked_example():
    y = torch.tensor([[[1, 0], [1, 1], [0, 1]]]).float()
    p = torch.tensor([[[0.1, 0.8], [0.2, 0.9], [0.9, 0.2]]])
    assert pit_bce(torch.logit(p), y).item() == pytest.approx(0.395, abs=1e-3), "HINT: Lesson 7.5's example. 1.590 means no search."


def test_assignment_is_per_chunk():
    y = torch.tensor([[[1, 0]] * 4 + [[0, 1]] * 4]).float()
    swapped = torch.tensor([[[9.0, -9.0]] * 8])          # right in the first half, swapped in the second
    assert pit_bce(swapped, y).item() == pytest.approx(4.5, abs=0.01), HPERM
    logits = torch.full((1, 8, 4), -9.0)
    logits[:, :, 1] = 9.0
    assert pit_powerset(logits, y, 2).item() == pytest.approx(9.0, abs=0.01), HPERM
    both = torch.cat([y, y[:, :, [1, 0]]])               # two chunks may use different assignments
    good = torch.where(torch.cat([y, y]) > 0.5, 9.0, -9.0)
    assert pit_bce(good, both).item() < 0.01, "HINT: take the minimum inside each chunk, before the mean over chunks."


@pytest.mark.parametrize("m", [1, 2, 3])
def test_losses_ignore_speaker_order(m):
    y = activity(1)
    y[:, :9, 0], y[:, :5, 1] = 1, 0                      # different talk times, so capping has no ties
    g = torch.Generator().manual_seed(3)
    a, b = torch.randn(4, 30, 3, generator=g), torch.randn(4, 30, len(powerset_classes(3, m)), generator=g)
    for p in ([1, 2, 0], [2, 1, 0], [0, 2, 1]):
        if len({tuple(r) for r in y.sum(1).tolist()}) and all(len(set(r)) == 3 for r in y.sum(1).tolist()):
            assert pit_powerset(b, y[:, :, p], m).item() == pytest.approx(pit_powerset(b, y, m).item(), abs=1e-5), HPERM
        assert pit_bce(a, y[:, :, p]).item() == pytest.approx(pit_bce(a, y).item(), abs=1e-5), HPERM


def test_powerset_loss_value():
    y = activity(2)
    flat = pit_powerset(torch.zeros(4, 30, 7), y, 2)
    assert flat.item() == pytest.approx(math.log(7), abs=1e-5), "HINT: equal logits give the log of the class count."
    perfect = torch.nn.functional.one_hot(to_classes(y[:, :, [2, 0, 1]], 3), 8) * 30.0
    assert pit_powerset(perfect, y, 3).item() < 1e-4, "HINT: a permuted perfect answer costs nothing. Map pairs, not only singles."


def test_decoders():
    logits = torch.tensor([[[0.0, 2.0, -2.0]]])
    assert decode_multilabel(logits, 0.5).tolist() == [[[True, True, False]]]
    assert decode_multilabel(logits, 0.9).tolist() == [[[False, False, False]]], "HINT: apply the sigmoid first."
    eye = torch.eye(7)[None] * 5
    assert torch.equal(decode_powerset(eye, 3, 2)[0].float(), class_matrix(powerset_classes(3, 2), 3))
