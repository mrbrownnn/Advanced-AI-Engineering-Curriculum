"""The guard statistics and rules. compute_stats needs integrated_lufs from your LAB C."""
import math
from dataclasses import replace

import numpy as np
import pytest

from corpus import FAULTS, FS, clean_clip, convert, store
from guard import Contract, Stats, bandwidth_hz, compute_stats, first_divergence, hole_fraction, stage_yields, violations
from signals import lowpass, tone

GOOD = Stats(1.0, 0.5, -26.0, 0.0, -25.0, 8000.0, 0.0)
NOISE = 0.01 * np.random.default_rng(0).standard_normal(3 * FS)


@pytest.mark.parametrize("cutoff", [3000, 5000])
def test_bandwidth_of_filtered_noise(cutoff):
    got = bandwidth_hz(store(lowpass(NOISE, FS, cutoff, 1023)), FS)
    assert cutoff - 100 < got < cutoff + 400, f"{got} Hz. HINT: the last bin above the threshold, in Hz."
    assert bandwidth_hz(NOISE, FS) == 8000 and bandwidth_hz(NOISE, 48000) == 24000, "HINT: bins scale with the rate."


def test_bandwidth_is_about_the_file_not_the_loudest_part():
    x = 0.3 * tone(300, FS, 3.0) + 0.003 * NOISE
    assert bandwidth_hz(store(x + 0.03 * NOISE), FS) > 7900, \
        "HINT: quiet full-band noise is still a full band. The threshold is absolute, not relative to the peak."
    assert bandwidth_hz(np.zeros(FS), FS) == 0, "HINT: silence has no band."
    burst = np.zeros(4 * FS)
    burst[:2000] = NOISE[:2000]
    assert bandwidth_hz(burst, FS) == 8000, "HINT: average power over frames, not dB values."


def test_hole_fraction():
    assert hole_fraction(np.zeros(FS)) == 1 and hole_fraction(NOISE) < 0.01, "HINT: count empty cells."
    half = np.concatenate([NOISE[:FS], np.zeros(FS)])
    assert hole_fraction(half) == pytest.approx(0.5, abs=0.02), "HINT: a share over bins and frames."


def test_stats_of_a_known_array():
    x = tone(1000, FS, 2.0, 1.2)
    x = np.clip(x, -1, 32767 / 32768)
    s = compute_stats(x, FS, 4.0)
    assert s.duration_ratio == 0.5, "HINT: len(x) / rate over the header duration."
    assert s.peak == 1.0 and s.rms_dbfs == pytest.approx(20 * math.log10(np.sqrt(np.mean(x ** 2)))), "HINT: contract."
    rails = np.mean(np.abs(1.2 * np.sin(2 * np.pi * np.arange(16) / 16)) > 1)
    assert s.clipped_fraction == pytest.approx(rails, abs=0.01), "HINT: count both rails. They are not symmetric."
    assert compute_stats(np.zeros(FS), FS, 1.0).rms_dbfs == -200, "HINT: apply the floor."


def test_rules_one_at_a_time():
    c = Contract()
    assert violations(GOOD, c) == [], "HINT: a conformant clip breaks nothing."
    for change, name in [({"duration_ratio": 0.98}, "duration"), ({"duration_ratio": 2.0}, "duration"),
                         ({"peak": 1.01}, "peak"), ({"clipped_fraction": 0.001}, "clipping"),
                         ({"lufs": -math.inf}, "level"), ({"lufs": -10.0}, "level"),
                         ({"bandwidth_hz": 4000.0}, "bandwidth")]:
        assert violations(replace(GOOD, **change), c) == [name], f"HINT: {change} breaks exactly one rule."
    edge = replace(GOOD, peak=1.0, lufs=-33.0, bandwidth_hz=7000.0, clipped_fraction=1e-4)
    assert violations(edge, c) == [], "HINT: a value at the limit passes."
    holes = replace(GOOD, hole_fraction=0.9, peak=9.0)
    assert violations(holes, c) == ["peak"], "HINT: the hole rule is off by default."
    assert violations(holes, Contract(max_hole_fraction=0.05)) == ["peak", "holes"], "HINT: keep the order."


def test_faults_break_the_rule_that_explains_them():
    c, rng = clean_clip(np.random.default_rng(3)), np.random.default_rng(4)
    want = {"wrong declared rate": "duration", "interleaved stereo": "duration", "missing /32768": "peak",
            "antiphase downmix": "level", "8 kHz upsampled": "bandwidth"}
    for fault, rule in want.items():
        bad = FAULTS[fault](c, rng)
        got = violations(compute_stats(bad.x, bad.rate, bad.header_seconds), Contract())
        assert rule in got, f"{fault} gave {got}. HINT: Lesson 1.4 and 1.1: which statistic must move?"


def test_first_divergence():
    a = [("scale", lambda x: x / 2), ("mix", lambda x: x + 1), ("level", lambda x: x / np.abs(x).max())]
    x = np.linspace(-0.5, 0.5, 11)
    assert first_divergence(a, a, x) is None, "HINT: identical pipelines do not diverge."
    b = [a[0], ("mix", lambda x: x + 1.5), a[2]]
    stage, size = first_divergence(a, b, x)
    assert stage == "mix" and size == pytest.approx(0.5), "HINT: compare after every stage, not at the end."
    assert first_divergence(a, [a[0], ("mix", lambda x: x[:-1]), a[2]], x) == ("mix", math.inf), "HINT: shapes first."
    quiet = [a[0], ("mix", lambda x: x + 1 + 1e-6), a[2]]
    assert first_divergence(a, quiet, x) is None and first_divergence(a, quiet, x, 1e-7)[0] == "mix", \
        "HINT: use the tolerance."
    late = [("scale", lambda x: x), ("mix", lambda x: x * 0 + 1), a[2]]
    assert first_divergence(a, late, x)[0] == "scale", "HINT: report the earliest stage."
    clipped = [a[0], ("mix", lambda x: np.clip(x, -0.25, 0.25) + 1), a[2]]
    assert first_divergence(a, clipped, x) is None, "HINT: each stage receives the previous stage's output, not x."
    with pytest.raises(ValueError):
        first_divergence(a, a[:2], x)


def test_yields():
    y = stage_yields([598.87, 340.54, 176.22])
    assert [round(v, 4) for v in y] == [0.5686, 0.5175, 0.2943], "HINT: Lesson 1.6, Emilia Table 2."


def test_converter_is_sane():
    assert np.abs(convert(tone(500, 48000, 0.5), 48000, FS)[200:-200] - tone(500, FS, 0.5)[200:-200]).max() < 1e-3
