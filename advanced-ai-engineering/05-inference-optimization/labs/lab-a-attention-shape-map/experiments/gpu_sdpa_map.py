"""Optional GPU extension: PyTorch attention backends over a shape map.

Not executed by the author. Treat every line as unverified until your own run records
an environment. A backend that rejects a shape or a GPU is a result: the row says so.

    python experiments/gpu_sdpa_map.py --out /path/to/output
"""
# REQUIRES: GPU
import argparse
import json
import pathlib
import statistics
import time

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

SHAPES = [  # batch, q heads, kv heads, Nq, Nk, d
    (1, 8, 8, 1, 2048, 64), (1, 8, 8, 64, 64, 64), (1, 8, 8, 1024, 1024, 64),
    (1, 8, 2, 1024, 1024, 64), (4, 8, 8, 2048, 2048, 64), (1, 8, 8, 1024, 1024, 60)]
TRACE = {1, 2, 4}      # shape indexes that also get a profiler trace
BACKENDS = {"math": SDPBackend.MATH, "mem_efficient": SDPBackend.EFFICIENT_ATTENTION,
            "flash": SDPBackend.FLASH_ATTENTION}
TOLERANCE = 5e-3       # absolute, fp16 against a float32 math reference


def call(q, k, v, backend):
    with sdpa_kernel(backend):
        return F.scaled_dot_product_attention(q, k, v)


def timed_ms(fn, inner=20):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(inner):
        fn()
    torch.cuda.synchronize()     # GPU calls return early: wait before reading the clock
    return (time.perf_counter() - t0) * 1e3 / inner


ap = argparse.ArgumentParser(description=__doc__)
ap.add_argument("--out", required=True)
out = pathlib.Path(ap.parse_args().out) / time.strftime("sdpa-%Y%m%dT%H%M%S")
out.mkdir(parents=True)          # a new directory every run
torch.manual_seed(5)
rows = [{"env": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda}}]
for index, (b, h, kvh, nq, nk, d) in enumerate(SHAPES):
    q = torch.randn(b, h, nq, d, device="cuda", dtype=torch.float16)
    k = torch.randn(b, kvh, nk, d, device="cuda", dtype=torch.float16).repeat_interleave(h // kvh, 1)
    v = torch.randn(b, kvh, nk, d, device="cuda", dtype=torch.float16).repeat_interleave(h // kvh, 1)
    want = call(q.float(), k.float(), v.float(), SDPBackend.MATH)
    for name, backend in BACKENDS.items():
        row = {"shape": [b, h, kvh, nq, nk, d], "backend": name}
        try:
            row["first_call_ms"] = timed_ms(lambda: call(q, k, v, backend), inner=1)
            torch.cuda.reset_peak_memory_stats()
            base = torch.cuda.memory_allocated()
            got = call(q, k, v, backend)
            row["extra_peak_bytes"] = torch.cuda.max_memory_allocated() - base
            row["max_abs_error"] = (got.float() - want).abs().max().item()
            row["within_tolerance"] = row["max_abs_error"] <= TOLERANCE
            row["warm_ms"] = [timed_ms(lambda: call(q, k, v, backend)) for _ in range(10)]
            row["warm_median_ms"] = statistics.median(row["warm_ms"])
            if index in TRACE:
                with torch.profiler.profile() as prof:
                    call(q, k, v, backend)
                    torch.cuda.synchronize()
                prof.export_chrome_trace(str(out / f"trace-{index}-{name}.json"))
        except RuntimeError as err:
            row["unsupported"] = str(err).splitlines()[0]
        rows.append(row)
        print({k_: v_ for k_, v_ in row.items() if k_ != "warm_ms"})
(out / "raw.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
print("wrote", out)
