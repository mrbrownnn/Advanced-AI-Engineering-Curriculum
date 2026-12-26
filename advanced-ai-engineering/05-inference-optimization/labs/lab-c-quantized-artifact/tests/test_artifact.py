"""Bytes, manifest, and the artifact as the runtime sees it."""
import numpy as np
import pytest

from artifact import (MANIFEST_FIELDS, account, build, effective_bits, manifest_gaps, payload_bytes,
                      write_artifact)
from quantize import fit_group_scales
from runtime import is_supported, linear

HB = "HINT: divide the bytes by the logical weight count. Which byte category is missing?"


def weights(rows=16, cols=64, seed=0):
    return np.random.default_rng(seed).normal(size=(rows, cols)).astype(np.float32)


def test_lesson_53_sizes():
    assert payload_bytes(8 * 10**9, 4) == 4e9, HB
    assert effective_bits(4, 32, 128) == 4.25, HB
    assert payload_bytes(7 * 10**9, 4) == 3.5e9 and effective_bits(4, 20, 64) == 4.3125, HB
    assert 8e9 * effective_bits(4, 32, 128) / 8 == 4.25e9, HB


@pytest.mark.parametrize("bits,cols,group,want", [
    (4, 64, 32, dict(payload=512, padding=0, metadata=64, total=576)),
    (4, 63, 32, dict(payload=504, padding=8, metadata=64, total=576)),
    (4, 64, 24, dict(payload=512, padding=0, metadata=96, total=608)),
    (8, 64, 64, dict(payload=1024, padding=0, metadata=32, total=1056)),
])
def test_ledger_adds_up_to_real_tensors(bits, cols, group, want):
    art = build(weights(cols=cols), bits, group)
    got = account(art)
    assert {k: got[k] for k in want} == want, HB
    assert got["total"] == art.codes.nbytes + art.scales.nbytes, HB
    assert got["effective_bits"] == pytest.approx(8 * want["total"] / (16 * cols)), HB


def test_file_is_larger_than_the_tensors(tmp_path):
    art = build(weights(), 4, 32)
    size = write_artifact(art, tmp_path / "a.bin")
    assert size == (tmp_path / "a.bin").stat().st_size > account(art)["total"], HB


@pytest.mark.parametrize("bits,group", [(4, 32), (4, 24), (8, 128)])
def test_reconstruction_error_is_bounded_by_the_stored_scale(bits, group):
    w = weights(cols=65, seed=3)
    art = build(w, bits, group)
    back = linear(art, np.eye(65, dtype=np.float32)).T
    s = np.repeat(art.scales.astype(np.float32), group, axis=1)[:, :65]
    assert (np.abs(back - w) <= s * 0.51).all(), \
        "HINT: the maximum maps to the largest code, so nothing should clip; only rounding error remains."
    np.testing.assert_array_equal(art.scales, fit_group_scales(w, bits, group))


def test_codes_are_chosen_for_the_stored_scale():
    w = weights(rows=64, cols=512, seed=4) * 0.01
    art = build(w, 8, 512)
    s = art.scales.astype(np.float64)
    best = np.clip(np.rint(w.astype(np.float64) / s), -128, 127)
    assert (art.codes == best).mean() > 0.9999, \
        "HINT: the runtime only has the float16 scale. Were the codes chosen for a different one?"


def test_supported_and_fallback_paths_agree_but_run_different_operators():
    w, x = weights(rows=128, cols=96), weights(rows=5, cols=96, seed=9)
    for group in (32, 24):
        art, log = build(w, 4, group), []
        y = linear(art, x, log)
        worst = art.scales.max() * 0.51 * np.abs(x).sum(axis=1).max()   # every weight off by half a step
        assert np.abs(y - x @ w.T).max() < worst, "HINT: is the output even close to the float32 result?"
        assert any(op.endswith("_full") for op in log) != is_supported(art), \
            "HINT: the operator log tells you which path ran. The file name does not."


def test_manifest_gaps():
    full = {f: "x" for f in MANIFEST_FIELDS}
    assert manifest_gaps(full) == [], "HINT: every field is present."
    holes = {**full, "calibration": "  ", "packing": None, "runtime_kernel": "unknown"}
    del holes["encoding"]
    assert manifest_gaps(holes) == ["encoding", "calibration", "packing"], \
        "HINT: 'unknown' is an answer; a blank is not. Keep the order of MANIFEST_FIELDS."
