"""LAB C experiment: prefix layout and gaps, then semantic threshold and shift.

Writes results/<stamp>-caches/{raw.jsonl,result.yaml}. Everything is simulated.
    python experiments/run_caches.py
    LAB_IMPL=solution python experiments/run_caches.py
"""
import json
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from accounting import feasible, run_cache, summarize  # noqa: E402
from bugged_semantic_cache import SemanticCache  # noqa: E402
from prefix_cache import PrefixCache, cost_factor, poisson_hit_share  # noqa: E402
from traffic import (MS_PER_PROCESSED_TOKEN, MS_PER_READ_TOKEN, READ_MULT,  # noqa: E402
                     TTFT_BASE_MS, WRITE_MULT, prefix_requests, queries)

cfg = json.loads((LAB / "fixtures" / "config.json").read_text())
rows = []


def prefix_case(name, layout, ttl=300.0, **kw):
    reqs = prefix_requests(layout, 2000, **kw)
    cache = PrefixCache(ttl_s=ttl)
    used = [cache.access(r.prompt, r.breakpoint, r.at_s) for r in reqs]
    read, write = sum(u.read for u in used), sum(u.write for u in used)
    uncached = sum(u.uncached for u in used)
    total = read + write + uncached
    cacheable = sum(r.breakpoint for r in reqs)
    ttft = [TTFT_BASE_MS + MS_PER_PROCESSED_TOKEN * (u.write + u.uncached)
            + MS_PER_READ_TOKEN * u.read for u in used]
    row = {"part": "prefix", "case": name, "read_tokens": read, "write_tokens": write,
           "hit_share": read / cacheable,
           "input_cost_vs_uncached": (WRITE_MULT * write + READ_MULT * read + uncached) / total,
           "mean_ttft_ms": sum(ttft) / len(ttft)}
    rows.append(row)
    print(f"{name:30s} hit={row['hit_share']:.3f} cost={row['input_cost_vs_uncached']:.3f} "
          f"ttft={row['mean_ttft_ms']:.0f}ms")


for layout in ("dynamic_first", "stable_first"):
    prefix_case(f"{layout}/per_request", layout)
    for period in (60, 3600, 86400):
        prefix_case(f"{layout}/field_every_{period}s", layout, field_period_s=period)
for gap in (60, 300, 600, 1800):
    prefix_case(f"stable_first/gap_{gap}s", "stable_first", mean_gap_s=gap)
    h = poisson_hit_share(gap, 300)
    print(f"{'':30s} model hit={h:.3f} factor={cost_factor(h, WRITE_MULT, READ_MULT):.3f}")
prefix_case("stable_first/short_512", "stable_first", stable_len=512)

for share in (0.2, 0.7):
    traffic = queries(cfg["queries"], cfg["seed"], paired_share=share)
    for ttl in (150, 300, cfg["ttl_s"]):
        for threshold in (None, 0.92, 0.89, 0.85, 0.80, 0.70):
            # None = no semantic cache: nothing matches and no lookup is paid.
            cache = SemanticCache(2.0 if threshold is None else threshold, ttl)
            s = summarize(run_cache(cache, traffic), 0.0 if threshold is None else cfg["lookup_usd"],
                          cfg["generate_usd"])
            row = {"part": "semantic", "paired_share": share, "ttl_s": ttl,
                   "threshold": threshold, **s, "feasible": feasible(s, cfg["success_floor"])}
            rows.append(row)
            print(f"paired={share} ttl={ttl:4} thr={'off ' if threshold is None else f'{threshold:.2f}'} "
                  f"hit={s['hit_share']:.3f} success={s['success']:.3f} "
                  f"lcb={s['success_interval'][0]:.3f} hit_ok={s['hits']['success'] or 0:.3f} "
                  f"miss_ok={s['misses']['success'] or 0:.3f} stale={s['stale_hits']} "
                  f"wrong={s['wrong_intent_hits']} cps={s['cost_per_success']:.6f} ok={row['feasible']}")

path = labkit.write_run(LAB, "caches", rows, {
    "question": "Does a dynamic field before the stable prefix collapse exact-cache hits, and "
                "what does a semantic cache cost in correctness?",
    "workload": {"configuration": cfg},
    "aggregated_metrics": {"prefix": {r["case"]: round(r["hit_share"], 4)
                                      for r in rows if r["part"] == "prefix"}},
    "known_limitations": ["simulated cache, embeddings and latency", "synthetic prices"],
})
print(f"wrote {len(rows)} rows to {path}")
