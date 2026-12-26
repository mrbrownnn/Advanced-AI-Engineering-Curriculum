"""Lab B: tokens and fact recall per context regime, then writer conflicts. SIMULATION.

    python experiments/run_regimes.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from conventions import MODES, conflict_rate, write_document  # noqa: E402
from regimes import REGIMES, recall, remove_all_tools, run_regime, verifiability  # noqa: E402
from transcript import Message, make_traces  # noqa: E402

SEEDS = 50
SHAPES = {  # task tokens, reasoning, tool output, final
    "heavy workers": (2000, 2000, 3450, 400),
    "light workers": (2000, 100, 300, 200),
}


def main():
    rows = []
    for shape, (s0, reasoning, tool, final) in SHAPES.items():
        task = Message("user", "task", s0, "research question")
        for m in (2, 4, 8):
            for summary in (100, 300):
                print(f"\n{shape}, m={m}, summary={summary}\n  regime        input tokens  recall")
                for regime in REGIMES:
                    tokens, rec, per_call = 0, 0.0, []
                    for seed in range(SEEDS):
                        traces, facts = make_traces(seed, m, reasoning, tool, final)
                        run = run_regime(regime, task, traces, facts=facts,
                                         summary_tokens=summary, seed=seed)
                        tokens += run.input_tokens
                        rec += recall(run.final_view, facts)
                        per_call = run.calls
                    row = {"part": "regimes", "shape": shape, "m": m, "summary": summary,
                           "regime": regime, "input_tokens": tokens / SEEDS,
                           "recall": rec / SEEDS, "calls_seed49": per_call}
                    rows.append(row)
                    print(f"  {regime:13s} {tokens / SEEDS:12.0f}  {rec / SEEDS:.3f}")

    print("\nBREAK: tool filter before the citation step")
    cited_ok = {"forwarded": 0.0, "filtered": 0.0}
    for seed in range(SEEDS):
        traces, facts = make_traces(seed, report_prob=0.5)
        view = run_regime("forward_all", Message("user", "task", 2000, "q"), traces).final_view
        cited = [f for f in facts if any(f in m.text for m in remove_all_tools(view))]
        cited_ok["forwarded"] += verifiability(view, cited) / SEEDS
        cited_ok["filtered"] += verifiability(remove_all_tools(view), cited) / SEEDS
    print(f"  verifiable citations: {cited_ok}")
    rows.append({"part": "filter", **cited_ok})

    task = Message("user", "task", 500, "write the API spec")
    print("\nconflict rate (documents with any conflict)\n  writers bias adherence " + " ".join(MODES))
    for n in (2, 4, 8):
        for bias in (0.6, 0.9, 1.0):
            for adherence in (1.0, 0.9):
                rates = {mode: conflict_rate(mode, task, n, 400, bias, adherence) for mode in MODES}
                tokens = {mode: write_document(mode, task, n, 0, bias)[1] for mode in MODES}
                rows.append({"part": "conflicts", "writers": n, "bias": bias,
                             "adherence": adherence, "rates": rates, "input_tokens": tokens})
                print(f"  {n:<7} {bias:<4} {adherence:<9} " +
                      " ".join(f"{rates[mode]:.3f}" for mode in MODES))

    path = labkit.write_run(LAB, "regimes", rows, {
        "question": "What does each context regime cost in input tokens and keep in facts?",
        "workload": {"seeds": SEEDS, "shapes": SHAPES, "conflict_trials": 400},
        "known_limitations": ["scripted traces, summarizer and writers; recall is string presence, "
                              "not whether a model uses the fact"]})
    print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
