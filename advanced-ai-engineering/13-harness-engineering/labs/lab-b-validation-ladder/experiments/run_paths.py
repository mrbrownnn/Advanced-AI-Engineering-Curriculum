"""Four structured-output paths over every schema feature, stage by stage. Simulation."""
import pathlib
import random
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import constrained as cd  # noqa: E402
import ladder  # noqa: E402
import schema as js  # noqa: E402
import toy_model as tm  # noqa: E402

PATHS = {"prompt_only": None, "post_hoc_repair": None, "constrained_narrow": cd.NARROW, "constrained_wide": cd.WIDE}
N, SEEDS = 100, (1, 2, 3)


def main():
    cases = tm.load_cases(LAB / "fixtures" / "cases.json")
    rows, compiler = [], cd.Compiler()
    for name, case in cases.items():
        universe = [x["text"] for x in case["candidates"]]
        checks = tm.checks_for(case)
        for path, backend in PATHS.items():
            grammar, rejected, compile_ms, cached_ms, ignored = None, None, 0.0, 0.0, []
            if backend is not None:
                t0 = time.perf_counter()
                try:
                    grammar = compiler.compile(case["schema"], universe, backend)
                    ignored = sorted(grammar.ignored)
                except (cd.EmptyLanguage, js.UnsupportedKeyword) as exc:
                    rejected = type(exc).__name__
                compile_ms = (time.perf_counter() - t0) * 1000
                if grammar is not None:
                    t0 = time.perf_counter()
                    compiler.compile(case["schema"], universe, backend)
                    cached_ms = (time.perf_counter() - t0) * 1000
            for profile in ("large", "small"):
                model = tm.ToyModel(case, profile)
                for seed in SEEDS:
                    for max_tokens in (12, 200):
                        row = {"case": name, "feature": case["feature"], "path": path, "profile": profile,
                               "seed": seed, "max_tokens": max_tokens, "rejected": rejected, "ignored": ignored,
                               "compile_ms": compile_ms, "cached_ms": cached_ms, "n": 0 if rejected else N, "tokens": 0, "truncated": 0,
                               "refused": 0, "parse": 0, "schema": 0, "accepted": 0, "decode_ms": 0.0}
                        rng = random.Random(seed)
                        t0 = time.perf_counter()
                        for _ in range(row["n"]):
                            out = cd.generate(model, rng, grammar, max_tokens)
                            text = ladder.repair(out.text) if path == "post_hoc_repair" else out.text
                            r = ladder.run_ladder(text, case["schema"], **checks)
                            row["tokens"] += out.tokens
                            row["truncated"] += out.finish == "length"
                            row["refused"] += out.text.startswith("I cannot")
                            row["parse"] += r["stages"]["parse"] == "pass"
                            row["schema"] += r["stages"]["schema"] == "pass"
                            row["accepted"] += r["first_failure"] is None and out.finish == "eos"
                        row["decode_ms"] = (time.perf_counter() - t0) * 1000
                        rows.append(row)
    summary = {}
    skipped = sorted({r["case"] for r in rows if r["rejected"]})
    print("rejected before dispatch under a grammar (left out of the table):", skipped)
    print(f"{'path (200 tokens, both profiles)':34} {'parse':>6} {'schema':>7} {'accepted':>9}")
    for path in PATHS:
        sel = [r for r in rows if r["path"] == path and r["max_tokens"] == 200 and r["case"] not in skipped]
        n = sum(r["n"] for r in sel)
        agg = {k: sum(r[k] for r in sel) / n for k in ("parse", "schema", "accepted", "refused")}
        agg["schema_semantic_gap"] = agg["schema"] - agg["accepted"]
        summary[path] = agg
        print(f"{path:34} {agg['parse']:6.3f} {agg['schema']:7.3f} {agg['accepted']:9.3f}")
    print("cache hits:", compiler.hits)
    print("wrote", labkit.write_run(LAB, "paths", rows, {
        "question": "Do structural constraints remove semantic failures?", "aggregated_metrics": summary,
        "known_limitations": ["toy model with hand-set error weights", "cases differ between paths when a path rejects"]}))


if __name__ == "__main__":
    main()
