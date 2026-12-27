"""Metrics on cases that can be checked by hand."""
import pytest
import torch

from metrics import clip_score, diversity, edge_f1


def test_clip_score():
    img, txt = torch.tensor([[3.0, 4.0], [0.0, 2.0], [1.0, 0.0]]), torch.tensor([[10.0, 0.0], [0.0, 0.1], [-1.0, 0.0]])
    assert clip_score(img, txt).tolist() == pytest.approx([60.0, 100.0, 0.0]), \
        "HINT: a longer vector is not better aligned, and the opposite direction scores 0."


def line(col, size=8):
    e = torch.zeros(1, 1, size, size)
    e[..., col] = 1
    return e


def test_edge_f1():
    empty = torch.zeros(1, 1, 8, 8)
    assert float(edge_f1(line(3), line(3))) == 1
    assert float(edge_f1(line(4), line(3))) == 1 and float(edge_f1(line(4), line(3), tol=0)) == 0, \
        "HINT: one pixel of offset is inside tol=1."
    assert float(edge_f1(line(5), line(3))) == 0, "HINT: two pixels of offset are outside tol=1."
    both = torch.maximum(line(0), line(6))
    assert float(edge_f1(both, line(0))) == pytest.approx(2 / 3), "HINT: extra edges cost precision only."
    assert float(edge_f1(line(0), both)) == pytest.approx(2 / 3), "HINT: missing edges cost recall only."
    assert float(edge_f1(torch.ones(1, 1, 8, 8), line(3))) < 0.6, \
        "HINT: an image full of edges must not score well. Dilate for the match, count the original pixels."
    assert [float(edge_f1(empty, empty)), float(edge_f1(empty, line(3))), float(edge_f1(line(3), empty))] == [1, 0, 0], \
        "HINT: the contract defines the empty cases."


def test_diversity():
    x = torch.tensor([[0.0, 0.0], [3.0, 4.0], [0.0, 0.0]])
    assert diversity(x) == pytest.approx(10 / 3), "HINT: three images make three pairs."
    assert diversity(torch.ones(5, 4)) == 0
