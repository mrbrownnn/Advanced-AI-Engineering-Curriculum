"""Lab A BREAK: requirements on starter/bugged_deletion.py. Red until you repair it."""
import random

from bugged_deletion import affected_records

HINT = "HINT: run your audit on the survivors of plans of growing size. When does it stop being empty?"


def test_plan_leaves_no_survivor_with_a_deleted_ancestor():
    rng = random.Random(0)
    for n in (3, 30, 120):
        parents = {"src": [], "other": []}
        for i in range(1, n + 1):
            parents[f"syn{i}"] = [rng.choice(["other", "src"] + [f"syn{j}" for j in range(1, i)][-3:])]
        gone = affected_records(parents, ["src"])
        left = {r: ps for r, ps in parents.items() if r not in gone}
        leaked = sum(any(p in gone for p in ps) for ps in left.values())
        assert leaked == 0, f"{leaked} kept records have a deleted parent (n={n}). {HINT}"
        assert all(r == "src" or any(p in gone for p in parents[r]) for r in gone), \
            "HINT: do not solve it by deleting records that have no deleted ancestor."
