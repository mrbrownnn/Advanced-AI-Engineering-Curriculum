"""Localisation on simulated jobs whose guilty stages are known."""
import pytest

from measure import decode_boundaries, extension_boundaries, localize
from pipeline import Job

HINT = ("HINT: hold two stages fixed and switch the third. An aligned spike in the full output names a "
        "place, not a cause.")
SHARED = dict(frames=153, fc=45, fo=9)      # extension boundaries 45, 81, 117

CASES = {
    "clean": (Job(), set()),
    "chunks": (Job(frames=97, fc=97, chunk=3), {"decode chunk"}),
    "tiles": (Job(tile=8), {"decode tile"}),
    "chunks on still content": (Job(content="still", chunk=3), set()),
    "flicker": (Job(flicker=0.004), {"denoiser"}),
    "flicker, long clip, clean path": (Job(frames=169, flicker=0.004), {"denoiser"}),
    "8bit path": (Job(path="8bit", **SHARED), {"extension"}),
    "8bit path, cross-fade": (Job(path="8bit", blend=True, **SHARED), {"extension"}),
    "bad path that one call never uses": (Job(path="8bit"), set()),
    "8bit path, a boundary at almost every frame": (Job(fc=6, fo=5, path="8bit"), {"extension"}),
    "chunk seams on the extension boundaries": (Job(chunk=3, **SHARED), {"decode chunk"}),
    "both on the same boundaries": (Job(chunk=3, path="8bit", **SHARED), {"decode chunk", "extension"}),
    "chunks hidden in flicker": (Job(frames=97, fc=97, chunk=3, flicker=0.02), {"decode chunk", "denoiser"}),
    "everything": (Job(chunk=5, tile=8, path="low_contrast", flicker=0.004, **SHARED),
                   {"decode chunk", "decode tile", "denoiser", "extension"}),
}


def test_the_shared_case_really_shares_boundaries():
    assert set(extension_boundaries(**SHARED)) <= set(decode_boundaries(SHARED["frames"], 3)), \
        "HINT: compute both lists in pixel frames. The first latent frame is special."


@pytest.mark.parametrize("name", CASES)
def test_guilty_stages(name):
    job, want = CASES[name]
    got = localize(job)
    assert got == want, f"{name}: you named {sorted(got) or 'nothing'}. {HINT}"
