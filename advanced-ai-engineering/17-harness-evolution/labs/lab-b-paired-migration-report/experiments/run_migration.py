"""Release records over seeded synthetic migrations: row vs block, slice vs global."""
from __future__ import annotations

import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import blocks  # noqa: E402
import data  # noqa: E402
import release  # noqa: E402

REPS = 40
CONTRACT = {"block": "user_id", "tau_global": 0.02, "confidence": 0.95,
            "tau_slices": {"faq": 0.04, "code": 0.04, "structured_refund": 0.02}}


def with_refund_effect(effect):
    return {**data.DEFAULT_SLICES, "structured_refund": (0.15, 0.90, effect)}


def main():
    rows = []
    for effect in (0.0, -0.03, -0.08, -0.20):
        for users, repeats in ((300, 1), (300, 5), (1200, 1)):
            holds = false_row = false_block = 0
            decisions = {"RELEASE": 0, "HOLD": 0, "INCONCLUSIVE": 0}
            for seed in range(REPS):
                log = data.generate(seed, n_users=users, repeats=repeats,
                                    slices=with_refund_effect(effect))
                rep = release.release_report(log, CONTRACT)
                g = rep["gates"]
                decisions[rep["decision"]] += 1
                critical = [g[s]["state"] for s in CONTRACT["tau_slices"]]
                holds += "refuted" in critical and g["global"]["state"] != "refuted"
                # How often does each analysis exclude the known truth on the refund slice?
                sub = [r for r in log if r["slice"] == "structured_refund"]
                truth = effect  # configured effect (clipping at 0 and 1 shifts it slightly)
                _, lo, hi = blocks.mean_interval([p["d"] for p in blocks.paired_rows(sub)])
                false_row += not lo <= truth <= hi
                _, lo, hi = blocks.mean_interval(blocks.block_effects(sub, "user_id"))
                false_block += not lo <= truth <= hi
            rows.append({"kind": "scenario", "refund_effect": effect, "users": users,
                         "repeats": repeats, "hypothesis_held": holds / REPS,
                         "row_interval_misses_truth": false_row / REPS,
                         "block_interval_misses_truth": false_block / REPS,
                         "decisions": decisions})
            print(rows[-1])

    variants = {"carried_over": 0.0, "bulleted": -0.04, "xml_tags": 0.02}
    accs = {}
    for name, shift in variants.items():
        log = data.generate(5, n_users=600, variant_shift=shift)
        new = [r["passed"] for r in log if r["arm"] == "new"]
        accs[name] = sum(new) / len(new)
    rows.append({"kind": "format_spread", "new_accuracy": accs,
                 "spread": max(accs.values()) - min(accs.values())})
    print(rows[-1])

    log = data.generate(0, n_users=300)
    eff = blocks.block_effects(log, "user_id")
    mean = sum(eff) / len(eff)
    sd = (sum((e - mean) ** 2 for e in eff) / (len(eff) - 1)) ** 0.5
    rows.append({"kind": "planning", "pilot_sd": sd,
                 "blocks_needed_if_true_effect_zero": release.required_blocks(0.0, sd, CONTRACT["tau_global"])})
    print(rows[-1])
    out = labkit.write_run(LAB, "migration", rows, {
        "question": "Does a critical slice refute while the global gate does not?",
        "workload": {"replications": REPS, "contract": CONTRACT, "synthetic": True},
        "known_limitations": ["synthetic pass/fail generator; effects chosen by the experimenter"],
    })
    print("wrote", out)


if __name__ == "__main__":
    main()
