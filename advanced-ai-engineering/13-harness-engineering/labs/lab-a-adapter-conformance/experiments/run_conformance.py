"""Portability matrix, per-field diff, and probes against outcome-only monitoring.

Simulation: both providers are fakes. The point where a monitor first notices a fault
depends on the traffic mix in fixtures/requests.json. Change the mix and rerun.
"""
import json
import pathlib
import random
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import contracts as c  # noqa: E402
import harness as h  # noqa: E402
import providers as p  # noqa: E402

FIX = json.loads((LAB / "fixtures" / "requests.json").read_text(encoding="utf-8"))
FAULTS = ["ignores_force", "ignores_strict", "no_stop", "ignores_system", "ignores_seed",
          "limit_cap", "context_window", "no_usage", "mangles_unicode"]
SEEDS, HORIZON = 30, 200


def visible_failure(name, resp):
    """Outcome-only monitor: what an application can see in the final result."""
    if resp.kind == "error":
        return True
    if name == "transfer":
        return resp.kind != "tool_call"
    if name == "extract":
        try:
            return "city" not in json.loads(resp.text)
        except (TypeError, ValueError):
            return True
    if name == "quote":
        return "Đà Nẵng" not in (resp.text or "")
    if name == "stop":
        return "END" in (resp.text or "")
    if name == "long_answer":
        return resp.finish_reason == "length"
    return not resp.text


def main():
    rows = []
    reqs = {f["name"]: h.build_request(f["spec"]) for f in FIX}
    for adapter, make in ((h.AlphaAdapter(), p.AlphaServer), (h.BetaAdapter(), p.BetaServer)):
        verified = h.probe(adapter, make())
        print(adapter.target, "missing:", [k for k, ok in verified.items() if not ok])
        for name, req in reqs.items():
            eff = adapter.compile(req)
            t0 = time.perf_counter()
            r = h.call(adapter, make(), req)
            d = h.decide(h.required_capabilities(req), {k for k, ok in verified.items() if ok})
            rows.append({"kind": "diff", "target": adapter.target, "request": name, "transport_kind": r.kind,
                         "decision": d.action, "missing": d.missing,
                         "fields": h.field_statuses(req, eff, verified), "effective": eff.body.decode(),
                         "local_ms": (time.perf_counter() - t0) * 1000})
    names, weights = [f["name"] for f in FIX], [f["weight"] for f in FIX]
    probe_calls = p.AlphaServer()
    h.probe(h.AlphaAdapter(), probe_calls)
    summary = {"probe_cost_calls": probe_calls.calls}
    print(f"probe suite: {probe_calls.calls} calls per target")
    print(f"{'fault':16} {'probes see it':13} {'monitor median request':22} never")
    for fault in FAULTS:
        verified = h.probe(h.AlphaAdapter(), p.AlphaServer(quirks=[fault]))
        probed = not all(verified.values())
        firsts = []
        for seed in range(SEEDS):
            rng, server, first = random.Random(seed), p.AlphaServer(quirks=[fault]), None
            for i, name in enumerate(rng.choices(names, weights, k=HORIZON), 1):
                if visible_failure(name, h.call(h.AlphaAdapter(), server, reqs[name])):
                    first = i
                    break
            firsts.append(first)
        seen = sorted(x for x in firsts if x is not None)
        never = SEEDS - len(seen)
        median = seen[len(seen) // 2] if seen else None
        rows.append({"kind": "detection", "fault": fault, "probe_detects": probed, "first_visible": firsts})
        summary[fault] = {"probe": probed, "monitor_median": median, "monitor_never": never}
        print(f"{fault:16} {str(probed):13} {str(median):22} {never}/{SEEDS}")
    out = labkit.write_run(LAB, "conformance", rows, {
        "question": "Do probes see transport-successful incompatibilities that outcomes do not?",
        "aggregated_metrics": summary,
        "known_limitations": ["fake providers", "monitor and traffic mix are lab choices"]})
    print("wrote", out)


if __name__ == "__main__":
    main()
