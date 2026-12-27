import numpy as np
import pytest
import torch
from finetune import ctc_frames_needed, greedy_decode, load_problems, paired_bootstrap, tensor_report
from toy_ctc import load_for_finetuning


def test_ctc_frames_needed():
    assert ctc_frames_needed([1, 2, 3]) == 3, "HINT: one frame per label is enough without repeats."
    assert ctc_frames_needed([5, 5, 5, 2, 2]) == 8, "HINT: each adjacent repeat needs one blank."
    assert ctc_frames_needed(list(range(1, 17)) + [1, 1, 2, 2]) == 22, "HINT: Lesson 3.7: 20 characters, 2 repeated pairs."
    assert ctc_frames_needed([]) == 0, "HINT: an empty transcript needs nothing."


def test_ctc_frames_needed_agrees_with_the_loss():
    for labels in ([1, 1, 2], [3, 4, 5], [2, 2, 2]):
        need = ctc_frames_needed(labels)
        for frames, possible in ((need, True), (need - 1, False)):
            loss = torch.nn.functional.ctc_loss(torch.zeros(frames, 1, 6).log_softmax(-1), torch.tensor([labels]),
                                                torch.tensor([frames]), torch.tensor([len(labels)]))
            assert bool(torch.isfinite(loss)) == possible, f"HINT: {labels} in {frames} frames: the loss is {float(loss)}"


def test_greedy_decode():
    def path(ids):
        return torch.eye(4)[ids]
    assert greedy_decode(path([1, 1, 0, 1, 2, 2, 0, 0])) == [1, 1, 2], "HINT: a blank between equal labels keeps both."
    assert greedy_decode(path([0, 0])) == [], "HINT: only blanks means an empty transcript."
    assert greedy_decode(path([3, 3, 3])) == [3], "HINT: a repeat without a blank is one symbol."


def test_tensor_report():
    r = tensor_report(torch.tensor([1.0, float("nan"), -2.0, float("inf"), float("-inf")]))
    assert r == {"min": -2.0, "max": 1.0, "nan": 1, "inf": 2}, f"HINT: extremes describe finite values only. Got {r}"
    assert tensor_report(torch.tensor([float("nan")])) == {"min": None, "max": None, "nan": 1, "inf": 0}, \
        "HINT: no finite value, no extremes."


def test_load_problems():
    clean, missing = load_for_finetuning("toy-cluster")
    assert load_problems(missing, clean.state_dict()) == [], "HINT: a complete checkpoint must pass."
    for fixed in (False, True):
        encoder, missing = load_for_finetuning("toy-cluster", has_mask_vector=False, fixed_library=fixed)
        assert load_problems(missing, encoder.state_dict()) == ["masked_spec_embed"], \
            "HINT: a missing key is a stop, also when the new values look fine."
    state = {"b": torch.tensor([0.0, float("inf")]), "a": torch.tensor([-5000.0]), "ok": torch.tensor([1.0])}
    assert load_problems([], state) == ["a", "b"], "HINT: check both signs, NaN and inf, and sort the names."


def test_bootstrap_point_estimate_and_direction():
    d, low, high = paired_bootstrap([2, 4, 6], [1, 1, 1], [10, 10, 40], np.random.default_rng(0))
    assert d == pytest.approx(9 / 60) and low <= d <= high, "HINT: a corpus rate: all edits over all symbols, A minus B."


def test_bootstrap_is_paired():
    hard = np.arange(100) % 10
    d, low, high = paired_bootstrap(hard + 1, hard, np.full(100, 10), np.random.default_rng(1))
    assert (d, low, high) == pytest.approx((0.1, 0.1, 0.1)), \
        "HINT: A is worse by one edit on every utterance. Paired draws leave no uncertainty; separate draws do."


def test_bootstrap_width():
    rng = np.random.default_rng(2)
    diff = rng.integers(-2, 3, 400)
    _, low, high = paired_bootstrap(diff + 3, np.full(400, 3), np.full(400, 10), np.random.default_rng(3), draws=4000)
    want = 2 * 1.96 * diff.std() / 10 / 20
    assert high - low == pytest.approx(want, rel=0.1), "HINT: resample all utterances; use the 2.5% and 97.5% quantiles."


def test_bootstrap_resamples_the_denominator():
    lengths = np.array([10, 20, 30, 100] * 25)
    got = paired_bootstrap(lengths // 5, lengths // 10, lengths, np.random.default_rng(4))
    assert got == pytest.approx((0.1, 0.1, 0.1)), \
        "HINT: every utterance has the same difference in rate. Only a denominator from the same draw keeps it constant."
