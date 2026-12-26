"""Lab D experiment 2: disaggregated against colocated, same four replicas. Simulated.

    python experiments/run_fleet.py

Both sides are tuned on seed 1 (chunk size; prefill:decode split) and compared on seeds 2 and 3.
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from disagg import DisaggConfig, simulate_disagg  # noqa: E402
from transfer_model import link_utilization, transfer_bytes  # noqa: E402
from workload import goodput, make_trace, mean_parts, simulate_colocated  # noqa: E402

REPLICAS, WINDOW, CHUNKS = 4, 60.0, (64, 128, 256, 512, 1024, 2048)
PROMPTS = {"long": (8000, (2, 3.5, 5, 6.5)), "short": (500, (20, 50, 80))}
# (TTFT s, TPOT s)
SLOS = {"strict TPOT": {"long": (2.0, 0.020), "short": (2.0, 0.020)},
        "tight TTFT": {"long": (1.0, 0.100), "short": (0.15, 0.100)}}
LINKS = (10e9, 40e9, 160e9)
rows, summary = [], {}


def score(outcomes, slo):
    return goodput(outcomes, *slo, WINDOW)


print("SIMULATED. Goodput in requests/s, mean of seeds 2 and 3. Configurations were chosen on seed 1")
for prompt, (tokens, rates) in PROMPTS.items():
    for rate in rates:
        traces = {s: make_trace(rate, WINDOW, tokens, s) for s in (1, 2, 3)}
        coloc = {c: {s: simulate_colocated(t, REPLICAS, c) for s, t in traces.items()} for c in CHUNKS}
        split = {(b, p): {s: simulate_disagg(t, DisaggConfig(p, REPLICAS - p, b)) for s, t in traces.items()}
                 for b in LINKS for p in (1, 2, 3)}
        for slo_name, slo in SLOS.items():
            slo = slo[prompt]
            c = max(CHUNKS, key=lambda c: score(coloc[c][1], slo))
            base = [score(coloc[c][s], slo) for s in (2, 3)]
            text = f"{prompt:5s} {rate:4} req/s {slo_name}: colocated {sum(base) / 2:5.2f} (chunk {c:4d})"
            for b in LINKS:
                p = max((1, 2, 3), key=lambda p: score(split[b, p][1], slo))
                got = [score(split[b, p][s], slo) for s in (2, 3)]
                use = link_utilization(rate, transfer_bytes(327_680, tokens), b)
                row = {"prompt": prompt, "rate": rate, "slo": slo_name, "ttft_slo_s": slo[0], "tpot_slo_s": slo[1],
                       "bandwidth": b, "colocated": base, "chunk": c, "disagg": got, "prefill_replicas": p,
                       "offered_link_load": use, "parts_ms": mean_parts(split[b, p][2])}
                rows.append(row)
                summary[f"{prompt},{rate}/s,{slo_name},{b / 1e9:.0f}GB/s"] = {
                    "colocated": round(sum(base) / 2, 2), "disagg": round(sum(got) / 2, 2), "chunk": c,
                    "split": f"{p}:{REPLICAS - p}", "link_load": round(use, 2)}
                text += f" | {b / 1e9:.0f} GB/s {sum(got) / 2:5.2f} ({p}:{REPLICAS - p}, link {use:.2f})"
            print(text)
print("TTFT parts (ms), long prompts at 3.5 req/s, strict TPOT, seed 2:")
for r in rows:
    if (r["prompt"], r["rate"], r["slo"]) == ("long", 3.5, "strict TPOT"):
        print(f"  {r['bandwidth'] / 1e9:4.0f} GB/s: {r['parts_ms']}")
path = labkit.write_run(LAB, "fleet", rows, {
    "question": "For which prompt length, SLO and link does disaggregation raise goodput?",
    "workload": {"evidence": "SIMULATED", "replicas": REPLICAS, "window_s": WINDOW, "layerwise": True},
    "aggregated_metrics": summary,
    "known_limitations": ["simulated; step times and links are assumed", "one shared link", "round-robin placement",
                          "the grid of chunk sizes and splits is coarse"]})
print(f"wrote {len(rows)} rows to {path}")
