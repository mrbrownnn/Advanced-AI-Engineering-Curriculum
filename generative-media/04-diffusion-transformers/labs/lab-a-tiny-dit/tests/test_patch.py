"""Lesson GM4.1: tokens and patches."""
import pytest
import torch
from hypothesis import given, settings
from hypothesis import strategies as st

from patch import num_tokens, patchify, unpatchify


def test_token_counts_from_the_lesson():
    got = [num_tokens(32, 8), num_tokens(32, 4), num_tokens(32, 2), num_tokens(64, 2), num_tokens(128, 2)]
    assert got == [16, 64, 256, 1024, 4096], f"got {got}. HINT: redo the worked example of Lesson GM4.1."


def test_uneven_patch_is_rejected():
    for call in (lambda: num_tokens(32, 3), lambda: patchify(torch.zeros(1, 1, 8, 6), 4)):
        with pytest.raises(ValueError):
            call()
            pytest.fail("HINT: a patch size that does not divide the grid must raise ValueError, not crop.")


@settings(max_examples=25, deadline=None)
@given(p=st.sampled_from([1, 2, 4]), h=st.integers(1, 4), w=st.integers(1, 4), c=st.integers(1, 5))
def test_round_trip_is_exact(p, h, w, c):
    x = torch.arange(2 * c * h * p * w * p).reshape(2, c, h * p, w * p).float()
    tokens = patchify(x, p)
    assert tokens.shape == (2, h * w, p * p * c), "HINT: shape must be (batch, patches, p*p*C)."
    assert torch.equal(unpatchify(tokens, p, h * p, w * p), x), \
        "HINT: unpatchify must undo the axis order as well as the shape. Try a grid that is not square."


def test_each_token_is_one_square_patch():
    rows, cols = torch.meshgrid(torch.arange(6), torch.arange(8), indexing="ij")
    tokens = patchify(torch.stack([rows, cols])[None].float(), 2)[0]
    for n, token in enumerate(tokens):
        r, c = divmod(n, 4)
        pixels = [tuple(v) for v in token.reshape(4, 2).int().tolist()]
        square = {(2 * r + i, 2 * c + j) for i in range(2) for j in range(2)}
        assert set(pixels) == square, \
            f"token {n} holds pixels {pixels}. HINT: a reshape can round-trip and still scramble patches. " \
            "Print the (row, col) contents of one token."
        assert pixels == sorted(square), "HINT: inside a token, rows come first, then columns, then channels."
