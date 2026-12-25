"""Lab A, part 1: which unpinned input breaks replay, and does deletion converge?

    python experiments/run_replay.py
"""
import pathlib
import random
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(LAB.parent / "_shared"), str(LAB / "fixtures")]
import labkit  # noqa: E402

labkit.use_impl(LAB)
import release as R  # noqa: E402
from world import S1, S1_CORRECTED, S2, HostedParaphraser, MutableSource, synth_rows  # noqa: E402

store, gen = R.SnapshotStore(), HostedParaphraser()
upstream = MutableSource("db://support/s1", S1)
bulk = [{"id": f"b{i:04d}", "version": 1, "text": f"Answer number {i % 700}{'!' if i % 3 == 0 else ''}"} for i in range(2000)]
src = {"s1": store.put(upstream.read()), "s2": store.put(S2), "bulk": store.put(bulk),
       "syn": store.put(synth_rows(gen, [("s1/r3", S1[2]["text"])]))}
base = R.build_release(store, src)
upstream.overwrite(S1_CORRECTED)       # the owner edits the live table after the release

shuffled = bulk[:]
random.Random(0).shuffle(shuffled)
builds = {
    "all inputs pinned": lambda: R.replay(store, base.manifest),
    "source order reversed": lambda: R.build_release(store, dict(reversed(src.items()))),
    "rows shuffled inside a source": lambda: R.build_release(store, {**src, "bulk": store.put(shuffled)}),
    "source read again from its URI": lambda: R.build_release(store, {**src, "s1": store.put(upstream.read())}),
    "normalizer upgraded": lambda: R.build_release(store, src, "norm-v2"),
    "generator called again": lambda: R.build_release(
        store, {**src, "syn": store.put(synth_rows(gen, [("s1/r3", S1[2]["text"])]))}),
}
rows = []
print(f"{'rebuild':34s} bytes count order   ms")
for name, build in builds.items():
    t = time.perf_counter()
    out = build()
    ms = 1000 * (time.perf_counter() - t)
    row = {"part": "replay", "rebuild": name, "ms": round(ms, 2),
           "bytes_equal": out.manifest["output_sha256"] == base.manifest["output_sha256"],
           "count_equal": out.manifest["count"] == base.manifest["count"],
           "order_equal": [r["id"] for r in out.rows] == [r["id"] for r in base.rows]}
    rows.append(row)
    print(f"{name:34s} {row['bytes_equal']!s:5} {row['count_equal']!s:5} {row['order_equal']!s:5} {ms:6.1f}")

# Deletion on a deeper lineage: synthetic records derived from synthetic records.
rng = random.Random(1)
syn = []
for i in range(1, 301):
    parent = rng.choice(["s1/r1", "s1/r2", "s1/r3"] + [r["id"] for r in syn[-5:]])
    syn.append({"id": f"syn{i}", "version": 1, "text": f"synthetic text {i}", "parents": [parent], "generator": gen.revision})
deep = R.build_release(store, {"s1": src["s1"], "s2": src["s2"], "syn": store.put(syn)})
parents = {k: v["parents"] for k, v in deep.ledger.items()}
released, manifest, passes = deep, deep.manifest, 0
while True:
    left = R.surviving_descendants(released.ids(), parents, {"s1/r3"})
    rows.append({"part": "deletion", "pass": passes, "released": len(released.ids()), "survivors": len(left)})
    print(f"deletion pass {passes}: released={len(released.ids())} survivors with a deleted ancestor={len(left)}")
    if not left or passes == 10:
        break
    released = R.delete(store, manifest, ["s1/r3"])
    manifest, passes = released.manifest, passes + 1

path = labkit.write_run(LAB, "replay", rows, {
    "question": "Which undeclared input changes a rebuilt release, and in how many passes does a deletion converge?",
    "workload": {"configuration": "2000 synthetic rows; 300-record synthetic lineage, seed 1"},
    "aggregated_metrics": {"replay": [r for r in rows if r["part"] == "replay"], "deletion_passes": passes},
    "known_limitations": ["in-memory store", "the snapshot store itself still holds the deleted bytes"],
})
print(f"wrote {path}")
