# LAB B — Dense versus MoE Topology Simulator

**Hardware**: CPU
**Effort**: 3.5h

Spec: [README §06 LAB B](../../README.md#06-engineering-labs) (Lesson 24.4).

## Situation

A sparse model computes with 9 of 257 experts per token, so it looks cheap. But the experts live
on other GPUs, and some of those GPUs are in other nodes. Your team wants to know at which
network speed the saving disappears, whether limiting each token to a few nodes is enough, and
what happens when one expert becomes popular. You will build the routing, the byte counting and
the step model, then run them on a declared cluster.

**Everything here is a simulation.** The parameter counts are those of the DeepSeek-V3 manifest.
Every bandwidth, FLOP rate and popularity curve is an assumed input in `fixtures/cluster.py`.
No result is a measurement of DeepSeek-V3 or of any GPU.

## PREDICT gate

Commit `report.md` sections 1-2 before you run anything in `experiments/`. `threshold_bandwidth`
in `starter/traffic.py` is the tool for your prediction, so you may write and test that first.

## What to build

1. `starter/routing.py`: top-k selection restricted to a few nodes per token.
2. `starter/traffic.py`: copies on the slow and the fast tier, with and without deduplication,
   the time they take, Gamma, and the payload screen of Lesson 24.4.
3. `starter/step.py`: expert compute time, the step time with and without overlap, and the
   binding term.

Provided, read them: `fixtures/cluster.py` (cluster, sizes, popularity, serving) and
`experiments/simulate.py` (joins your parts).

The step has four terms per MoE layer: `base` (attention, KV reads and the shared expert, all
local), `expert` (the slowest expert device), `inter` and `intra` (the two network tiers). The
shared expert is local here, so 8 copies per token travel. The Lesson 24.4 screen counts 9.

## BREAK

1. **Hot expert.** `run_hot_experts.py` raises the skew. Watch Gamma, the binding term and TPOT at
   node limit 2. Decide whether node-limited routing alone is sufficient.
2. **Planted bug.** `starter/bugged_rebalance.py` adds redundant copies of hot experts. It runs,
   its placement is legal, and it reports a Gamma close to 1. The devices disagree. Find
   the cause by measurement and fix the file in place. `tests/test_break.py` stays red until you
   do. It does not need your other code, but `run_hot_experts.py` does.
3. Run `run_hot_experts.py` again with the fixed file and compare the two sets of results.

## Coverage of the spec

| §06 item | Here | Left for a real system |
|---|---|---|
| Bandwidth, node limit, tokens per GPU, nodes, overlap | experiment 1 | measured collectives, latency, kernel launch |
| Skew, Gamma, redundant copies | experiment 2 | production expert traces; popularity that drifts |
| Dense candidate | step bound only, no tensor-parallel traffic | a profiled dense replica |
| Overlap | perfect overlap, so a best case | the runtime's real schedule |
| Routing quality | not modeled | a node limit changes which experts run, so it must pass the quality gate |

## Run

```bash
cd 24-model-system-codesign/labs/lab-b-moe-topology
python -m pytest tests -q
python experiments/run_topology.py        # writes results/<stamp>-topology/
python experiments/run_hot_experts.py     # writes results/<stamp>-hot-experts/
```

## Submit

`report.md`, your `starter/` with the repaired `bugged_rebalance.py`, and the `results/` directories you cite.
