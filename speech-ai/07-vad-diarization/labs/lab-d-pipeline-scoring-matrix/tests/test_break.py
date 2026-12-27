"""BREAK: starter/bugged_long_file.py runs and returns believable numbers. Needs your scoring.py."""
import pytest

from bugged_long_file import blocks, score_long_file
from scoring import score

HINT = ("HINT: a block scorer is an optimization, so it must agree with the whole-file scorer. Compare the four "
        "components one by one. Which one moves, and which quantity in its definition belongs to the file?")
REF = [(20 * i, 20 * i + 18, "AB"[i % 2]) for i in range(12)] + [(100, 104, "C"), (190, 197, "C")]
STEADY = [(a + 0.3, b, {"A": "0", "B": "1", "C": "2"}[n]) for a, b, n in REF]
DRIFT = [(a, b, n if a < 120 else {"0": "1", "1": "0", "2": "2"}[n]) for a, b, n in STEADY]


def test_blocks_cover_the_uem_once():
    assert list(blocks([(0, 150), (200, 230)], 60)) == [(0, 60), (60, 120), (120, 150), (200, 230)]


@pytest.mark.parametrize("name,hyp", [("steady", STEADY), ("drift", DRIFT)])
@pytest.mark.parametrize("options", [{}, {"collar": 0.5}, {"skip_overlap": True}])
def test_long_file_scorer_agrees_with_the_exact_one(name, hyp, options):
    want = score(REF, hyp, [(0, 240)], **options)
    for block in (30.0, 60.0, 1000.0):
        got = score_long_file(REF, hyp, [(0, 240)], block=block, **options)
        for key in want:
            assert got[key] == pytest.approx(want[key]), f"{name}, block {block:.0f} s, {options}: {key} {got[key]:.3f}, whole file {want[key]:.3f}. {HINT}"
