import pytest
import torch
from convstack import DOC_KERNELS, KERNELS, STRIDES, ConvStack
from frontend import (audit, centre_ms, closed_form, frame_count, frame_span, frame_trace, rate_drift_ms,
                      receptive_field)


def test_trace_for_one_second():
    assert frame_trace(16000, KERNELS, STRIDES) == [16000, 3199, 1599, 799, 399, 199, 99, 49], \
        "HINT: apply one layer at a time and keep every length."


def test_worked_lengths():
    want = {400: 1, 4800: 14, 8000: 24, 16100: 50, 32000: 99, 480000: 1499, 9600000: 29999}
    got = {n: frame_count(n, KERNELS, STRIDES) for n in want}
    assert got == want, f"HINT: compare with Lesson 3.2; n / 320 is not the count. Got {got}"


@pytest.mark.parametrize("n", [0, 1, 9, 10, 12, 100, 320, 399])
def test_short_audio_gives_no_frame_and_no_negative_count(n):
    trace = frame_trace(n, KERNELS, STRIDES)
    assert len(trace) == 8 and min(trace) >= 0 and trace[-1] == 0, \
        f"HINT: {n} samples are below the receptive field. A layer without input has no output. Got {trace}"


def test_receptive_fields():
    assert receptive_field(KERNELS, STRIDES) == (400, 320), "HINT: Lesson 3.2 lists r and J after every layer."
    assert receptive_field(DOC_KERNELS, STRIDES) == (640, 320), "HINT: the last kernel steps are 160 samples wide."
    assert receptive_field(KERNELS, (4,) + STRIDES[1:]) == (322, 256), "HINT: use the jump before the layer."


def test_unequal_lists_are_rejected():
    with pytest.raises(ValueError):
        frame_trace(16000, KERNELS, STRIDES[:-1])


@pytest.mark.parametrize("ks, ss", [(KERNELS, STRIDES), (DOC_KERNELS, STRIDES), ((4, 5, 2), (3, 2, 2))])
def test_closed_form_equals_the_recursion(ks, ss):
    r, j = receptive_field(ks, ss)
    bad = [n for n in range(0, 5000) if closed_form(n, r, j) != frame_count(n, ks, ss)]
    assert not bad, f"HINT: the two disagree first at n = {bad[0]}. Look below and exactly at the receptive field."


@pytest.mark.parametrize("ks", [KERNELS, DOC_KERNELS])
def test_counts_match_a_real_convolution_stack(ks):
    model = ConvStack(ks, STRIDES, channels=2)
    for n in (640, 719, 960, 961, 16000, 16100):
        assert frame_count(n, ks, STRIDES) == model(torch.zeros(1, n)).shape[1], \
            f"HINT: the framework is the judge. n = {n}"


def test_frame_span_is_what_the_frame_really_sees():
    model, n, i = ConvStack(channels=4, seed=1), 4000, 3
    wave = torch.randn(1, n, generator=torch.Generator().manual_seed(0)).requires_grad_()
    model(wave)[0, i].sum().backward()
    seen = wave.grad[0].nonzero().flatten()
    start, end = frame_span(i, *receptive_field(KERNELS, STRIDES))
    assert (start, end) == (int(seen[0]), int(seen[-1]) + 1), \
        f"HINT: the gradient reaches samples {int(seen[0])}..{int(seen[-1])}; you return [{start}, {end})."


def test_centre_and_drift():
    assert centre_ms(10, 400, 320) == pytest.approx(212.5), "HINT: frame 10 is centred at sample 3400."
    assert centre_ms(0, 400, 320) == pytest.approx(12.5), "HINT: the first frame is not centred at 0."
    assert rate_drift_ms(50, 320, 49) == pytest.approx(20.408, abs=1e-3), "HINT: about one frame late per second."
    assert rate_drift_ms(50, 320, 50) == pytest.approx(0), "HINT: 50 frames per second is the exact rate here."
    assert rate_drift_ms(50, 320, 51) < 0, "HINT: positive means late, so a rate that is too high is negative."


def test_audit_reproduces_the_lesson_count():
    a = audit(KERNELS, DOC_KERNELS, STRIDES, range(400, 48000))
    assert (a["lengths"], a["mismatches"]) == (47600, 35760), f"HINT: Lesson 3.2 counts 35,760 of 47,600. Got {a}"
    assert a["first_mismatch"] == 400 and a["whole_second"] == (2, 0), \
        f"HINT: why did whole-second test clips never show it? Got {a}"
    assert a["other"] == (47598, 35760), "HINT: the two groups must add up to the totals."
    assert a["actual"] == (400, 320) and a["claimed"] == (640, 320), "HINT: the first argument is the real model."


def test_audit_of_equal_kernels_is_clean():
    a = audit(KERNELS, KERNELS, STRIDES, [16100, 400])
    assert a["mismatches"] == 0 and a["first_mismatch"] is None, "HINT: report None when nothing differs."
