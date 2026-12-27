"""How the files in fixtures/ were made. You do not need to run this (about 10 minutes on one CPU core).

    LAB_IMPL=solution python _shared/train_fixtures.py [encoder] [base] [base-clean] [control] [student] [features]

encoder   joint image/prompt encoder, contrastive loss on clean synthetic images
base      the "full" denoiser, noise prediction, empty prompt for 15% of the images,
          and wrong captions for some (see noisy_captions). base-clean has only right captions.
control   a control branch on the frozen base, edge maps as hints (uses Lab A's control.py)
student   a 4-step model: each step learns to land where the full model lands after several
          guided steps. Prompts disc, square, and cross only; ring is never distilled.
features  16-d encoder features of generated images for Lab B
"""
import copy
import pathlib
import sys
import time

import torch
import torch.nn.functional as F

SHARED = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(SHARED))
import labkit  # noqa: E402

labkit.use_impl(SHARED.parent / "lab-a-control-surfaces")
from control import ControlledDenoiser  # noqa: E402
from nets import ABAR, FIXTURES, NULL, T, Denoiser, JointEncoder, load, save  # noqa: E402
from pipeline import cfg, ddim_step, generate, schedule  # noqa: E402
from shapes import SIZE, edge_map, make_images  # noqa: E402

torch.set_num_threads(1)
GUIDANCE, STEPS, STUDENT_STEPS, B = 3.0, 28, 4, 64


def fit(name, params, loss_fn, steps, lr=2e-3):
    params = list(params)
    opt = torch.optim.Adam(params, lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, lr / 50)
    start, running = time.perf_counter(), 0.0
    for i in range(steps):
        loss = loss_fn(i)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        running = loss.item() if i == 0 else 0.98 * running + 0.02 * loss.item()
        if i % 500 == 0 or i == steps - 1:
            print(f"{name} {i} loss {running:.4f} ({time.perf_counter() - start:.0f}s)", flush=True)


def batch(i, salt):
    prompt = torch.randint(NULL, (B,))
    return prompt, make_images(prompt, 10_000_000 * salt + i)


def noisy_captions(prompt):
    """Web captions are often wrong. Here 30% are replaced by a random shape (which may be the right one)."""
    return torch.where(torch.rand(len(prompt)) < 0.3, torch.randint(NULL, prompt.shape), prompt)


def noise_loss(model, x0, prompt, **kw):
    t, noise = torch.randint(T, (B,)), torch.randn(B, 1, SIZE, SIZE)
    a = ABAR[t].view(-1, 1, 1, 1)
    prompt = torch.where(torch.rand(B) < 0.15, NULL, prompt)
    return F.mse_loss(model(a.sqrt() * x0 + (1 - a).sqrt() * noise, t, prompt, **kw), noise)


def train_encoder():
    enc = JointEncoder()

    def loss(i):
        prompt, x = batch(i, 1)
        x = x + 0.1 * torch.rand(B, 1, 1, 1) * torch.randn_like(x)
        img = F.normalize(enc.embed_images(x), dim=1)
        txt = F.normalize(enc.embed_prompts(torch.arange(NULL)), dim=1)
        return F.cross_entropy(img @ txt.T / 0.1, prompt)
    fit("encoder", enc.parameters(), loss, 1500)
    save(enc, "encoder")


def train_base(name="base", captions=noisy_captions):
    net = Denoiser()

    def loss(i):
        prompt, x = batch(i, 2)
        return noise_loss(net, x, captions(prompt))
    fit(name, net.parameters(), loss, 4000)
    save(net, name)


def train_control():
    net = ControlledDenoiser(load(Denoiser(), "base"))

    def loss(i):
        prompt, x = batch(i, 3)
        return noise_loss(net, x, noisy_captions(prompt), control=edge_map(x))
    fit("control", [p for p in net.parameters() if p.requires_grad], loss, 1500, 1e-3)
    branch = torch.nn.Module()
    branch.copy, branch.hint, branch.zero_in, branch.zero_out = net.copy, net.hint, net.zero_in, net.zero_out
    save(branch, "control")


def train_student():
    teacher = load(Denoiser(), "base")
    ts, jump = schedule(STEPS), STEPS // STUDENT_STEPS
    count, xs = 2048, []
    prompt = torch.randint(3, (count,))
    x = torch.randn(count, 1, SIZE, SIZE)
    with torch.no_grad():
        for i, t in enumerate(ts):
            if i % jump == 0:
                xs.append(x)
            out = []
            for xb, pb in zip(x.split(512), prompt.split(512)):
                tb = torch.full((len(xb),), t)
                out.append(cfg(teacher(xb, tb, torch.full_like(pb, NULL)), teacher(xb, tb, pb), GUIDANCE))
            x = ddim_step(x, torch.cat(out), t, ts[i + 1] if i + 1 < STEPS else None)
    xs.append(x)
    student = copy.deepcopy(teacher)
    grid = schedule(STUDENT_STEPS)
    assert grid == ts[::jump], (grid, ts[::jump])

    def loss(i):
        k, pick = torch.randint(STUDENT_STEPS, (1,)).item(), torch.randint(count, (B,))
        eps = student(xs[k][pick], torch.full((B,), grid[k]), prompt[pick])
        t_next = grid[k + 1] if k + 1 < STUDENT_STEPS else None
        return F.mse_loss(ddim_step(xs[k][pick], eps, grid[k], t_next), xs[k + 1][pick])
    fit("student", student.parameters(), loss, 1500, 1e-3)
    save(student, "student")


def make_features():
    full, student, enc = load(Denoiser(), "base"), load(Denoiser(), "student"), load(JointEncoder(), "encoder")
    out = {}
    for name, model, steps, w, count in [
            ("full-28-cfg", full, STEPS, GUIDANCE, 4000), ("distilled-4", student, 4, 1.0, 4000),
            ("full-28", full, STEPS, 1.0, 2000), ("full-8-cfg", full, 8, GUIDANCE, 2000),
            ("full-4-cfg", full, 4, GUIDANCE, 2000)]:
        prompt = torch.arange(count) % NULL
        noise = torch.randn(count, 1, SIZE, SIZE, generator=torch.Generator().manual_seed(len(out) + 77))
        images = torch.cat([generate(model, n, p, steps=steps, w=w).clamp(-1, 1)
                            for n, p in zip(noise.split(500), prompt.split(500))])
        out[name] = enc.features(images).detach().half()
        print(name, "done", flush=True)
    torch.save(out, FIXTURES / "features.pt")


if __name__ == "__main__":
    jobs = {"encoder": train_encoder, "base": train_base,
            "base-clean": lambda: train_base("base-clean", lambda p: p), "control": train_control,
            "student": train_student, "features": make_features}
    for job in sys.argv[1:] or jobs:
        torch.manual_seed(0)
        jobs[job]()
