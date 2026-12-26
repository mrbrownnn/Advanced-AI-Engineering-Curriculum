"""Lab C experiment 3: when does compute hide the block exchange? Simulated.

    python experiments/run_context.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from context_ring import compute_ms, exchange_ms, simulate_context_ring  # noqa: E402

# One layer. 4,096 bytes of KV per token and layer is the Lesson 20.1 model (327,680 / 80).
BYTES, PAIRS_PER_S, SETUP_MS = 4096, 5e10, 0.05      # assumed
rows, summary = [], {}
print("SIMULATED, one attention layer. Efficiency = one-rank time / (ranks * elapsed)")
for bandwidth in (10e9, 50e9, 200e9):
    for tokens in (1024, 8192, 32768, 131072):
        for n in (2, 8, 32):
            block = tokens // n
            c, x = compute_ms(block, PAIRS_PER_S), exchange_ms(block, BYTES, bandwidth, SETUP_MS)
            got = simulate_context_ring(n, lambda r, k: c, x)
            single = compute_ms(tokens, PAIRS_PER_S)
            row = {"bandwidth": bandwidth, "tokens": tokens, "ranks": n, "block": block, "compute_ms": c, "exchange_ms": x,
                   "elapsed_ms": got["elapsed_ms"], "stall_ms": max(got["stall_ms"]), "speedup": single / got["elapsed_ms"],
                   "efficiency": single / got["elapsed_ms"] / n}
            rows.append(row)
            summary[f"B={bandwidth / 1e9:.0f}GB/s,tokens={tokens},n={n}"] = {k: round(row[k], 3) for k in ("speedup", "efficiency", "stall_ms")}
            print(f"  {bandwidth / 1e9:4.0f} GB/s {tokens:6d} tokens on {n:2d} ranks: compute {c:7.3f} ms, exchange {x:6.3f} ms, "
                  f"stall {row['stall_ms']:7.2f} ms, speedup {row['speedup']:6.2f} ({row['efficiency']:.0%})")
path = labkit.write_run(LAB, "context", rows, {
    "question": "For which block size and link does overlap hide the exchange?",
    "workload": {"evidence": "SIMULATED", "kv_bytes_per_token_layer": BYTES, "pairs_per_s": PAIRS_PER_S, "setup_ms": SETUP_MS},
    "aggregated_metrics": summary,
    "known_limitations": ["assumed compute rate and links", "every rank attends to every block; a causal mask halves the work and unbalances it",
                          "attention only: no MLP work in a round"]})
print(f"wrote {len(rows)} rows to {path}")
