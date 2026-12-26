"""Chunk-test report, per-event trace, fault matrix and attempt tree. Simulated clock."""
import itertools
import math
import pathlib
import random
import sys
from dataclasses import asdict

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import bugged_gateway  # noqa: E402
import recovery as rv  # noqa: E402
import stream  # noqa: E402
import wire  # noqa: E402

SEED, RANDOM_N, RETRY_AFTER = 13, 5000, 3000


def signature(r):
    return r.terminal, tuple((i, c.call_id, str(c.arguments)) for i, c in sorted(r.calls.items()))


def check(args):
    if set(args) != {"city"}:
        return "parse_schema"
    return "ok" if args["city"] == "Đà Nẵng" else "semantic"


def family(name, data, cut_sets, mode, want):
    n = bad = 0
    for cuts in cut_sets:
        n += 1
        try:
            bad += signature(stream.assemble(wire.split(data, cuts))) != want
        except Exception:
            bad += 1
    print(f"  {name:28} {mode:10} {n:>8} partitions, {bad} disagreements")
    return {"kind": "chunking", "family": name, "mode": mode, "partitions": n, "disagreements": bad}


def main():
    data = wire.encode(wire.two_calls())
    want = signature(stream.assemble([data]))
    gaps = range(1, len(data))
    rng = random.Random(SEED)
    small = wire.encode(wire.numbered([("refusal", {"reason": "Đ"})]))
    tail = len(small) - 12
    print(f"chunking report (seed {SEED}, large stream {len(data)} bytes)")
    rows = [
        family("last 12 bytes of an event", small,
               ([tail] + [tail + i + 1 for i in range(11) if m >> i & 1] for m in range(2 ** 11)),
               "exhaustive", signature(stream.assemble([small]))),
        family("single cuts", data, ([i] for i in gaps), "exhaustive", want),
        family("double cuts", data, itertools.combinations(gaps, 2), "exhaustive", want),
        family("one byte per chunk", data, [list(gaps)], "exhaustive", want),
        family("random", data, (sorted(rng.sample(gaps, rng.randint(2, 60))) for _ in range(RANDOM_N)),
               "sampled", want)]
    print(f"  all partitions of the large stream: 2^{len(data) - 1}; double cuts: {math.comb(len(data) - 1, 2)}")

    assembler = stream.Assembler()
    for e in wire.two_calls():
        assembler.apply(e)
        r = assembler.result()
        rows.append({"kind": "trace", "event": e.id, "type": e.type, "terminal_if_closed_now": r.terminal,
                     "calls": {i: [c.state, c.arguments_text] for i, c in r.calls.items()}})

    print(f"\n{'fault':14} {'status':13} {'attempts':>8} {'end_ms':>7} {'tokens':>6} {'gateway end_ms':>14}")
    scripts = {f: [f, "ok"] for f in wire.FAULTS}
    scripts |= {f"{f} (always)": [f] for f in wire.FAULTS if f != "ok"}
    scripts["429,429,hang"] = ["rate_limit", "rate_limit", "hang"]
    all_tokens = accepted_tokens = roots = attempts = accepted = 0
    for name, script in scripts.items():
        results = {}
        for label, drive in (("harness", rv.run_with_recovery), ("gateway", bugged_gateway.handle)):
            clock = wire.SimClock()
            target = rv.Target("primary", wire.ScriptedProvider(script, retry_after_ms=RETRY_AFTER))
            out = drive([target], clock, check)
            results[label] = (out, clock.now)
            rows.append({"kind": "tree", "driver": label, "scenario": name, "status": out.status,
                         "end_ms": clock.now, "attempts": [asdict(a) for a in out.attempts],
                         "unsafe_success": out.status == "accepted" and out.value != {"city": "Đà Nẵng"}})
        out, end = results["harness"]
        tokens = sum(a.tokens for a in out.attempts)
        roots, attempts = roots + 1, attempts + len(out.attempts)
        all_tokens += tokens
        if out.status == "accepted":
            accepted, accepted_tokens = accepted + 1, accepted_tokens + out.attempts[-1].tokens
        print(f"{name:14.14} {out.status:13} {len(out.attempts):8} {end:7.0f} {tokens:6} {results['gateway'][1]:14.0f}")
    summary = {"A": attempts / roots, "A_tok": all_tokens / accepted_tokens, "roots": roots,
               "zero_accepted_roots": roots - accepted,
               "layered_2_3_2": [rv.layered_dispatches((2, 3, 2)), rv.layered_dispatches((2, 3, 2), rv.Ledger(4))]}
    print(summary)
    print("wrote", labkit.write_run(LAB, "chaos", rows, {
        "question": "Is assembly chunk-invariant, and does recovery stay inside its budget?",
        "workload": {"seed": SEED, "random_partitions": RANDOM_N, "retry_after_ms": RETRY_AFTER},
        "aggregated_metrics": summary, "known_limitations": ["scripted faults, simulated clock"]}))


if __name__ == "__main__":
    main()
