"""Request cost and the sampling loop. Fake denoisers make every call visible."""
import pytest
import torch

from nets import ABAR, NULL, CallLog, Denoiser
from pipeline import cfg, generate, request_cost, schedule, steps_run

HCOST = "HINT: E counts rows given to the denoiser, F counts calls. List the schedule indices that run."
HCALL = "HINT: compare your recorded calls with request_cost for the same options."


class Spy(torch.nn.Module):
    """Records its inputs. The prediction depends on the prompt and, if present, on the control map."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def forward(self, x, t, prompt, control=None, control_scale=1.0):
        self.calls.append({"x": x.clone(), "t": t.clone(), "prompt": prompt.clone(), "control": control,
                           "scale": control_scale})
        out = 0.1 * x + 0.05 * (prompt.float() + 1).view(-1, 1, 1, 1)
        return out if control is None else out + control_scale * 0.01 * control


def noise(n=3, seed=0):
    return torch.randn(n, 1, 8, 8, generator=torch.Generator().manual_seed(seed))


PROMPT = torch.tensor([0, 1, 2])


def test_guidance_formula():
    u, c = torch.tensor(0.2), torch.tensor(0.5)
    got = [float(cfg(u, c, w)) for w in (0.0, 1.0, 7.5)]
    assert got == pytest.approx([0.2, 0.5, 2.45]), "HINT: extrapolate from the unconditional prediction."


def test_steps_run_follows_diffusers():
    got = [steps_run(30, 0.6), steps_run(2, 0.5), steps_run(4, 0.2), steps_run(30, 1.0), steps_run(30, 0.0)]
    assert got == [18, 1, 0, 30, 0], "HINT: Lesson GM6.1 gives the rule. It truncates."
    assert steps_run(30, 0.99) == 29, "HINT: a step that does not fit completely does not run."
    for bad in (-0.1, 1.2):
        with pytest.raises(ValueError):
            steps_run(30, bad)


@pytest.mark.parametrize("steps, w, kw, want", [
    (30, 7.5, {}, (60, 30)), (30, 7.5, {"batched": False}, (60, 60)), (30, 1.0, {}, (30, 30)),
    (30, 7.5, {"strength": 0.6}, (36, 18)), (30, 1.0, {"strength": 0.6}, (18, 18)),
    (30, 7.5, {"guided": (8, 20)}, (42, 30)), (30, 7.5, {"guided": (8, 20), "batched": False}, (42, 42)),
    (4, 7.5, {"strength": 0.2}, (0, 0)), (30, 1.0, {"guided": (8, 20)}, (30, 30)),
    (30, 0.0, {}, (30, 30))])
def test_request_cost(steps, w, kw, want):
    assert request_cost(steps, w, **kw) == want, HCOST


def test_interval_counts_only_steps_that_run():
    assert request_cost(30, 5.0, strength=0.6, guided=(8, 20)) == (18 + 8, 18), \
        "HINT: at strength 0.6 the loop starts at schedule index 12. Which guided indices are already gone?"


@pytest.mark.parametrize("kw", [
    {}, {"batched": False}, {"guided": (2, 5)}, {"guided": (2, 5), "batched": False},
    {"init": True, "strength": 0.6}, {"init": True, "strength": 0.6, "guided": (2, 6)}])
@pytest.mark.parametrize("w", [1.0, 4.0])
def test_recorded_calls_match_the_prediction(kw, w):
    kw, spy, x = dict(kw), Spy(), noise()
    if kw.get("init"):
        kw["init"] = torch.zeros_like(x)
    with CallLog(spy) as log:
        generate(spy, x, PROMPT, steps=10, w=w, **kw)
    kw.pop("init", None)
    e, f = request_cost(10, w, **kw)
    assert (sum(log.batches), len(log.batches)) == (3 * e, f), HCALL


def test_batched_and_separate_branches_give_the_same_image():
    x, model = noise(), Denoiser().eval()
    x = torch.nn.functional.interpolate(x, scale_factor=2)
    a, b = (generate(model, x, PROMPT, steps=5, w=4.0, batched=flag) for flag in (True, False))
    assert torch.allclose(a, b, atol=1e-4), "HINT: after the split, which half belongs to the prompt?"


def test_guidance_moves_away_from_the_other_branch():
    class Constant(torch.nn.Module):
        def forward(self, x, t, prompt):
            return torch.where(prompt == NULL, 1.0, 2.0).view(-1, 1, 1, 1).expand_as(x)
    x = torch.zeros(3, 1, 8, 8)
    got = generate(Constant(), x, PROMPT, steps=1, w=3.0)
    t = schedule(1)[0]
    want = -(1 - ABAR[t]).sqrt() * 4.0 / ABAR[t].sqrt()                   # 1 + 3 * (2 - 1) = 4
    assert torch.allclose(got, want.expand_as(got), rtol=1e-4), "HINT: check the order of the two branches."


def test_negative_prompt():
    x, neg = noise(), torch.tensor([3, 3, 3])
    plain, negative = (generate(Spy(), x, PROMPT, steps=6, w=4.0, negative=n) for n in (None, neg))
    assert not torch.allclose(plain, negative), "HINT: the negative prompt replaces the empty prompt."
    spy = Spy()
    off = [generate(spy, x, PROMPT, steps=6, w=1.0, negative=n) for n in (None, neg)]
    assert torch.equal(*off), "HINT: at w = 1 the second branch has no weight."
    assert len(spy.calls) == 12 and not any((c["prompt"] == 3).any() for c in spy.calls), \
        "HINT: a branch with no weight should not be computed."


def test_image_to_image_starts_at_the_right_noise_level():
    x, init, spy = noise(), torch.full((3, 1, 8, 8), 0.5), Spy()
    generate(spy, x, PROMPT, steps=10, strength=0.3, init=init)
    t = schedule(10)[7]
    first = spy.calls[0]
    assert int(first["t"][0]) == t, "HINT: strength 0.3 of 10 steps keeps the LAST three."
    want = ABAR[t].sqrt() * init + (1 - ABAR[t]).sqrt() * x
    assert torch.allclose(first["x"], want), "HINT: noise level and first timestep must agree."


def test_no_step_runs_and_bad_requests():
    x, init = noise(), torch.full((3, 1, 8, 8), 0.5)
    out = generate(Spy(), x, PROMPT, steps=4, strength=0.2, init=init)
    assert torch.equal(out, init) and out is not init, "HINT: zero steps means the init image comes back."
    with pytest.raises(ValueError):
        generate(Spy(), x, PROMPT, steps=4, strength=0.5)
    with pytest.raises(ValueError):
        generate(Spy(), x, PROMPT, steps=4, control=torch.zeros(3, 1, 4, 4))
    with pytest.raises(ValueError):                     # this one would broadcast without complaint
        generate(Spy(), x, PROMPT, steps=4, control=torch.zeros(1, 1, 8, 8))


@pytest.mark.parametrize("batched", [True, False])
def test_every_branch_gets_the_control_map(batched):
    x, spy, control = noise(), Spy(), noise(seed=5)
    generate(spy, x, PROMPT, steps=2, w=3.0, control=control, control_scale=0.7, batched=batched)
    for call in spy.calls:
        assert call["control"] is not None and call["scale"] == 0.7, "HINT: no branch may lose its control map."
        for row in range(len(call["x"])):
            assert torch.equal(call["control"][row], control[row % 3]), "HINT: row k needs the map of image k."
