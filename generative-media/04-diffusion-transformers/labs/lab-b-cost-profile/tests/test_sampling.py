"""Guidance: same values, different number of samples through the model."""
import torch

from sampling import guided_eps

NULL = 1000


class Recorder:
    """A model whose output depends on x, t and y. Records the batch size of each call."""

    def __init__(self):
        self.calls = []

    def __call__(self, x, t, y):
        assert len(x) == len(t) == len(y), "HINT: double x, t and y together."
        self.calls.append(len(x))
        return x * (1 + y[:, None, None, None]) + t[:, None, None, None]


def run(scale, batched):
    g = torch.Generator().manual_seed(0)
    x, t, y = torch.randn(3, 4, 2, 2, generator=g), torch.tensor([1., 2, 3]), torch.tensor([5, 6, 7])
    model = Recorder()
    return guided_eps(model, x, t, y, NULL, scale, batched), model.calls, (x, t, y)


def test_both_paths_give_the_guided_value():
    for batched in (True, False):
        out, calls, (x, t, y) = run(4.0, batched)
        label = 1 + NULL + 4.0 * (y - NULL)
        want = x * label[:, None, None, None] + t[:, None, None, None]
        assert torch.allclose(out, want, rtol=1e-4), \
            f"batched={batched}. HINT: start from the null branch and move towards the condition."
        assert calls == ([6] if batched else [3, 3]), f"calls {calls}. HINT: same samples in total, one call or two."


def test_scale_one_pays_for_one_branch():
    for batched in (True, False):
        out, calls, (x, t, y) = run(1.0, batched)
        assert torch.allclose(out, Recorder()(x, t, y)), "HINT: at scale 1 the result is the conditional output."
        assert calls == [3], f"calls {calls}. HINT: do not pay for a branch that cancels."


def test_scale_zero_is_unconditional():
    out, _, (x, t, y) = run(0.0, True)
    assert torch.allclose(out, Recorder()(x, t, torch.full_like(y, NULL))), "HINT: scale 0 leaves only the null branch."
