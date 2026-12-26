"""Optional GPU extension: a real Triton kernel against eager and torch.compile.

Not executed by the author. Treat every line as unverified until your own run records
an environment. Block size is passed at launch, so each new value compiles again.

    python experiments/gpu_triton.py --out /path/to/output
"""
# REQUIRES: GPU
import argparse
import json
import os
import pathlib
import tempfile
import time

os.environ["TRITON_CACHE_DIR"] = tempfile.mkdtemp()   # empty cache, so first calls really compile

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import triton  # noqa: E402
import triton.language as tl  # noqa: E402

BIAS, PAIRS, INNER = 0.5, 20, 50


@triton.jit
def bias_silu(x_ptr, y_ptr, b, n, BLOCK: tl.constexpr):
    pid = tl.program_id(axis=0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    t = tl.load(x_ptr + offsets, mask=mask) + b
    tl.store(y_ptr + offsets, t / (1.0 + tl.exp(-t)), mask=mask)


def fused(x, y, block):
    n = x.numel()
    return bias_silu[(triton.cdiv(n, block),)](x, y, BIAS, n, BLOCK=block)


def timed_us(fn, inner=INNER):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(inner):
        fn()
    torch.cuda.synchronize()     # launches are asynchronous
    return (time.perf_counter() - t0) * 1e6 / inner


ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--out", required=True)
out = pathlib.Path(ap.parse_args().out) / time.strftime("triton-%Y%m%dT%H%M%S")
out.mkdir(parents=True)
torch.manual_seed(5)
rows = [{"env": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "triton": triton.__version__}}]
compiled = torch.compile(lambda x: F.silu(x + BIAS))
for n in (100, 4096, 4097, 1_000_000, 16_000_001):
    x = torch.randn(n, device="cuda")
    y = torch.empty_like(x)
    want = F.silu(x + BIAS)
    arms = {"eager": lambda: F.silu(x + BIAS),
            "inplace": lambda: F.silu(torch.add(x, BIAS, out=y), inplace=True),
            "torch_compile": lambda: compiled(x)}
    arms.update({f"triton_{b}": (lambda b=b: fused(x, y, b)) for b in (128, 1024, 8192)})
    first, warm = {}, {a: [] for a in arms}
    for a, fn in arms.items():
        first[a] = timed_us(fn, inner=1)
        got = fn()
        err = (got if torch.is_tensor(got) else y) - want
        assert err.abs().max().item() < 1e-5, f"{a} is wrong at n={n}"
    names = list(arms)
    for _ in range(PAIRS):
        for i in torch.randperm(len(names)).tolist():
            warm[names[i]].append(timed_us(arms[names[i]]))
    rows.append({"n": n, "first_call_us": first, "warm_us": warm})
    print(n, {a: round(sorted(v)[len(v) // 2], 2) for a, v in warm.items()})
launched = fused(x, y, 1024)
for kind, code in (getattr(launched, "asm", None) or {}).items():     # generated-code artifact, if exposed
    if isinstance(code, str):
        (out / f"bias_silu-1024.{kind}").write_text(code)
(out / "raw.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
print("wrote", out)
