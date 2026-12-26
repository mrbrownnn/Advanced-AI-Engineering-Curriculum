"""Lab A: four arms at matched measured budgets, on independent and chain tasks. SIMULATION.

    python experiments/run_arms.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from arms import run_debate, run_orchestrator, run_sas_matched, run_sas_native  # noqa: E402
from metrics import paired_diff, summarize  # noqa: E402
from world import Setup, Task, World  # noqa: E402

TASKS = 400
LEVELS = (0.3, 0.55, 0.8)         # target native single-agent success
LOADS = (0.2, 0.8)                # how much a long context hurts
BUDGETS = (30_000, 60_000, 150_000)  # total tokens per task; debate needs the large one
AGENTS = (1, 3, 5)


def skill_for(level: float, load: float, chain: bool) -> float:
    """Find the skill at which the native agent succeeds about `level` of the time."""
    low, high = -5.0, 10.0
    for _ in range(18):
        mid = (low + high) / 2
        w = World(Setup(skill=mid, load_penalty=load), seed=99)  # calibration seed, not test seed
        rate = sum(run_sas_native(w, Task(i, chain)).success for i in range(300)) / 300
        low, high = (mid, high) if rate < level else (low, mid)
    return mid


def main():
    rows = []
    print("task        level load budget arm          n  success tokens   d_native d_matched [95%]")
    for chain in (False, True):
        tasks = [Task(i, chain) for i in range(TASKS)]
        for level in LEVELS:
            for load in LOADS:
                w = World(Setup(skill=skill_for(level, load, chain), load_penalty=load))
                native = [run_sas_native(w, t) for t in tasks]
                for budget in BUDGETS:
                    for n in AGENTS:
                        for arm, run in (("orchestrator", run_orchestrator), ("debate", run_debate)):
                            try:
                                mas = [run(w, t, n, budget) for t in tasks]
                            except ValueError:
                                continue  # this design cannot even read its input at this budget
                            target = round(sum(o.tokens for o in mas) / len(mas))
                            matched = [run_sas_matched(w, t, target) for t in tasks]
                            ok = [o.success for o in mas]
                            dn = paired_diff(ok, [o.success for o in native])
                            dm = paired_diff(ok, [o.success for o in matched])
                            row = {"task": "chain" if chain else "independent", "level": level,
                                   "load": load, "budget": budget, "arm": arm, "n": n,
                                   "mas": summarize(mas), "matched": summarize(matched),
                                   "native": summarize(native), "minus_native": dn, "minus_matched": dm}
                            rows.append(row)
                            print(f"{row['task']:11s} {level:<5} {load:<4} {budget:<6} {arm:12s} {n}  "
                                  f"{row['mas']['success']:.3f}   {target:<8d} {dn[0]:+.3f}   "
                                  f"{dm[0]:+.3f} [{dm[1]:+.3f}, {dm[2]:+.3f}]")

    # BREAK: a three-agent debate against a single agent "given the same budget" while the
    # service silently caps thinking per call. Matching on requested tokens looks fair on paper.
    w = World(Setup(skill=skill_for(0.55, 0.2, False), load_penalty=0.2, thinking_cap=1500))
    tasks = [Task(i, False) for i in range(TASKS)]
    mas = [run_debate(w, t, 3, 85_800) for t in tasks]
    target = round(sum(o.tokens for o in mas) / TASKS)
    requested = [run_sas_native(w, t, target - 11_300) for t in tasks]
    measured = [run_sas_matched(w, t, target) for t in tasks]
    ok = [o.success for o in mas]
    cap = {"mas": summarize(mas), "matched_on_requested": summarize(requested),
           "matched_on_measured": summarize(measured),
           "gain_vs_requested": paired_diff(ok, [o.success for o in requested]),
           "gain_vs_measured": paired_diff(ok, [o.success for o in measured])}
    for name in ("matched_on_requested", "matched_on_measured"):
        s = cap[name]
        print(f"{name}: requested {s['requested_tokens_per_task']:.0f}, measured "
              f"{s['tokens_per_task']:.0f}, success {s['success']:.3f}")
    print(f"MAS gain: vs requested-matched {cap['gain_vs_requested'][0]:+.3f}, "
          f"vs measured-matched {cap['gain_vs_measured'][0]:+.3f}")
    rows.append({"break": "thinking_cap", **cap})

    path = labkit.write_run(LAB, "arms", rows, {
        "question": "Does the multi-agent gain survive a measured budget match, by task type?",
        "workload": {"tasks_per_cell": TASKS, "levels": LEVELS, "loads": LOADS,
                     "budgets": BUDGETS, "agents": AGENTS},
        "confidence": {"method": "paired normal interval over tasks", "confidence_level": 0.95,
                       "intervals": {}},
        "known_limitations": ["scripted solver; effects follow from its declared parameters",
                              "one seed; many cells, so some intervals exclude zero by chance"]})
    print(f"wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    main()
