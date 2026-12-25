"""Probes against end-outcome monitoring, one change at a time. Simulation."""
import json
import pathlib
import random
import statistics
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import pipeline as pl  # noqa: E402
import replay as rp  # noqa: E402

SEEDS, PROBE_EVERY, AFTER, WARMUP, NOISE = 40, 50, 600, 100, 0.02


def median(xs):
    seen = [x for x in xs if x is not None]
    return statistics.median(seen) if seen else None


def main():
    probes = [pl.make_request(**p) for p in json.loads((LAB / "fixtures" / "probes.json").read_text())]
    base = [rp.manifest(pl.run(p)) for p in probes]
    base_terms = [m["terminal"] for m in base]
    rows, summary = [], {}
    print(f"{'change':15} {'probe: found':12} {'delay':>5} {'monitor: found':>14} {'delay':>5} "
          f"{'harm P/M':>11} {'boundary':>10} canary")
    for change, (_, truth) in pl.CHANGES.items():
        current = [rp.manifest(pl.run(p, change)) for p in probes]
        boundary = rp.localize(base, current)
        decision = rp.canary_decision(boundary, [m["terminal"] for m in current], base_terms)
        cells = []
        for seed in range(SEEDS):
            rng = random.Random(seed)
            onset = WARMUP + rng.randrange(PROBE_EVERY)
            monitor = rp.OutcomeMonitor()
            probe_at = next((t for t in range(0, onset + AFTER, PROBE_EVERY) if t >= onset), None)
            probe_delay = probe_at - onset if boundary else None
            monitor_delay, false_alerts, harm = None, 0, []
            for i, req in enumerate(pl.traffic(rng, onset + AFTER)):
                transient = rng.random() < NOISE
                rec = pl.run(req, change if i >= onset else None, rng, transient)
                alert = monitor.observe(rec["terminal"])
                if i >= onset:
                    harm.append(pl.user_harmed(req, rec) and not transient)
                    if alert and monitor_delay is None:
                        monitor_delay = i - onset
                elif alert:
                    false_alerts += 1
            cell = {"change": change, "seed": seed, "probe_delay": probe_delay, "monitor_delay": monitor_delay,
                    "harm_before_probe": sum(harm[: AFTER if probe_delay is None else probe_delay]),
                    "harm_before_monitor": sum(harm[: AFTER if monitor_delay is None else monitor_delay]),
                    "false_alerts_before_onset": false_alerts}
            cells.append(cell)
        rows += cells
        found = sum(c["monitor_delay"] is not None for c in cells)
        s = {"truth_boundary": truth, "probe_boundary": boundary, "canary": decision,
             "probe_found": boundary is not None, "probe_delay_median": median([c["probe_delay"] for c in cells]),
             "monitor_found": found, "monitor_delay_median": median([c["monitor_delay"] for c in cells]),
             "harm_before_probe": statistics.mean(c["harm_before_probe"] for c in cells),
             "harm_before_monitor": statistics.mean(c["harm_before_monitor"] for c in cells),
             "attribution_correct": boundary == truth}
        summary[change] = s
        harm_pair = f"{s['harm_before_probe']:.1f}/{s['harm_before_monitor']:.1f}"
        print(f"{change:15} {str(s['probe_found']):12} {str(s['probe_delay_median']):>5} {found:>11}/{SEEDS} "
              f"{str(s['monitor_delay_median']):>5} {harm_pair:>11} {str(boundary):>10} {decision}")
    rng = random.Random(0)
    records = [pl.run(r, "dialect", rng, rng.random() < NOISE) for r in pl.traffic(rng, 1000)]
    amp = rp.amplification([r["attempts"] for r in records])
    summary["amplification_under_dialect_drift"] = amp
    summary["probe_overhead"] = len(probes) / PROBE_EVERY
    print("amplification (dialect drift, 1000 roots):", amp)
    print(f"probe overhead: {len(probes)} probe calls per {PROBE_EVERY} requests")
    rows.append({"example_manifest": rp.manifest(records[0])})
    print("wrote", labkit.write_run(LAB, "drift", rows, {
        "question": "Do manifests plus probes localize drift before outcome monitoring?",
        "workload": {"seeds": SEEDS, "probe_every": PROBE_EVERY, "noise": NOISE},
        "aggregated_metrics": summary,
        "known_limitations": ["seeded drifts", "probe delay is set by the probe period", "noise-free probes"]}))


if __name__ == "__main__":
    main()
