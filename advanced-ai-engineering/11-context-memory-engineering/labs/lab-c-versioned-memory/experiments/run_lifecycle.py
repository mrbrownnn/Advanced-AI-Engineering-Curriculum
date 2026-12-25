"""Lab C experiment: random schedules of writes, retries, deletes, lagging feeds and collection.

Every design replays the same seeded schedules. A separate checker keeps the truth and counts
violations. All records are synthetic.
    python experiments/run_lifecycle.py
"""
import json
import pathlib
import random
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import bugged_read  # noqa: E402
from baselines import LastWriterWins, owner_filter_only, similarity_only  # noqa: E402
from memkit import KV, Request, Write, index_text  # noqa: E402
from memory_store import MemoryStore, View  # noqa: E402
from read_path import read_memory, write_policy  # noqa: E402

WORLDS, STEPS, K = 60, 400, 2
OP_TTL, WINDOW = 40, 80                 # operation IDs expire before the redelivery window ends
OWNERS = [("t1", "u1"), ("t1", "u2"), ("t2", "u1"), ("t2", "u3")]
NAMES = ["pref indent", "pref editor", "project runtime", "project region"]
VALUES = ["tabs", "spaces", "vim", "python", "frankfurt", "dublin"]
COUNTS = ("lost_updates", "resurrections", "deleted_selected", "cross_owner", "stale_selected", "unconverged_keys",
          "queries", "answerable", "found", "pair_queries", "pair_complete", "accepted", "rejected", "duplicates", "collected")


def run(design, seed, max_redelivery=WINDOW - 1):
    rng = random.Random(seed)
    kv, view = KV(), View()
    store = LastWriterWins(kv) if design == "last_writer_wins" else MemoryStore(kv)
    c = dict.fromkeys(COUNTS, 0)
    deleted_at, inflight, feed, fed = {}, [], [], 0
    seen = {}                           # (actor, key) -> version that actor last read

    def submit(w, issued, now):
        cur = kv.get(w.key)
        before = cur.version if cur else None
        out = store.write(w, now)
        c[{"ACCEPT": "accepted", "REJECT": "rejected", "DUPLICATE": "duplicates"}[out.decision]] += 1
        if out.decision == "ACCEPT":
            c["lost_updates"] += w.base != before
            if w.delete:
                deleted_at[w.key] = now
            elif w.key in deleted_at:
                if issued <= deleted_at[w.key]:
                    c["resurrections"] += 1             # a write issued before the delete brought the key back
                else:
                    del deleted_at[w.key]               # the user set a new value on purpose

    for now in range(1, STEPS + 1):
        owner, name, actor = rng.choice(OWNERS), rng.choice(NAMES), rng.randrange(3)
        key, r = (*owner, name), rng.random()
        value, delay, redeliver = rng.choice(VALUES), rng.randint(0, 12), rng.random() < 0.3
        lag = rng.randint(0, 25)
        redelivery_at = now + rng.randint(1, max_redelivery)
        pair = rng.random() < 0.3
        if r < 0.25:                                    # an actor reads and remembers the version
            cur = store.read(key)
            seen[actor, key] = cur.version if cur else None
        elif r < 0.55 or r < 0.65:                      # write or delete, using what the actor last read
            delete = r >= 0.55
            if delete or rng.random() < 0.5:            # deletes and half of the writes read first
                cur = store.read(key)
                seen[actor, key] = cur.version if cur else None
            if not (delete and seen[actor, key] is None):
                w = Write(f"op{now}", key, seen.get((actor, key)), None if delete else value, delete=delete, reason="user" if delete else None)
                inflight.append((now if delete else now + delay, now, w))
                if redeliver:
                    inflight.append((redelivery_at, now, w))
        else:                                           # query for one or two of the owner's names
            names = [name, rng.choice([n for n in NAMES if n != name])] if pair else [name]
            req = Request(*owner, " ".join(names))
            if design == "similarity_only":
                got = similarity_only(view, req, K)
            elif design == "primary_only_delete":
                got = owner_filter_only(view, req, K)
            elif design == "team_read":
                got = [(x.key, index_text(x)) for x in bugged_read.read_memory(kv, view, req, K, now)]
            else:
                got = [(x.key, index_text(x)) for x in read_memory(kv, view, req, K, now)[0]]
            live = {n for n in names if (x := kv.get((*owner, n))) and not x.deleted and (*owner, n) not in deleted_at
                    and view.version((*owner, n)) == x.version}
            hit = {k[2] for k, _ in got if k[:2] == owner}
            c["queries"] += 1
            c["answerable"] += len(live)
            c["found"] += len(live & hit)
            if pair and len(live) == 2:
                c["pair_queries"] += 1
                c["pair_complete"] += live <= hit
            for k, text in got:
                c["cross_owner"] += k[:2] != owner
                c["deleted_selected"] += k in deleted_at
                x = kv.get(k)
                c["stale_selected"] += k not in deleted_at and (x is None or index_text(x) != text)
        for item in [i for i in inflight if i[0] <= now]:
            inflight.remove(item)
            submit(item[2], item[1], now)
        for rec in kv.changes[fed:]:
            if not (design == "primary_only_delete" and rec.deleted):
                feed.append((now + lag, rec))
                if redeliver:
                    feed.append((now + lag + 10, rec))
        fed = len(kv.changes)
        for item in [i for i in feed if i[0] <= now]:
            feed.remove(item)
            view.apply(item[1])
        kv.expire_ops(before=now - OP_TTL)
        for rec in kv.records():
            if rec.deleted:
                if design == "eager_gc":
                    c["collected"] += kv.remove(rec.key, rec.version)
                elif design != "last_writer_wins":
                    c["collected"] += store.collect(rec.key, [view], now, WINDOW) == "collected"
    for _, rec in sorted(feed, key=lambda i: i[0]):     # quiet period: every message arrives
        view.apply(rec)
    canonical = {x.key: index_text(x) for x in kv.records() if not x.deleted}
    indexed = {h.key: h.text for h in view.search(" ".join(NAMES))}
    c["unconverged_keys"] = sum(canonical.get(k) != indexed.get(k) for k in canonical.keys() | indexed.keys())
    return c


rows, table = [], {}
designs = [("versioned", {}), ("last_writer_wins", {}), ("primary_only_delete", {}), ("similarity_only", {}), ("eager_gc", {}),
           ("team_read", {}), ("versioned", {"max_redelivery": 3 * WINDOW})]
for design, kw in designs:
    label = design + ("+late_redelivery" if kw else "")
    tot = dict.fromkeys(COUNTS, 0)
    for seed in range(WORLDS):
        c = run(design, seed, **kw)
        rows.append({"design": label, "seed": seed, **c})
        for k in COUNTS:
            tot[k] += c[k]
    tot["found_rate"] = round(tot["found"] / tot["answerable"], 3)
    tot["pair_complete_rate"] = round(tot["pair_complete"] / tot["pair_queries"], 3)
    table[label] = tot
    print(f"\n{label}: " + ", ".join(f"{k}={tot[k]}" for k in COUNTS[:6]))
    print(f"   found {tot['found_rate']:.3f} of {tot['answerable']} answerable, both facts found {tot['pair_complete_rate']:.3f}; "
          f"accepted {tot['accepted']}, rejected {tot['rejected']}, duplicates {tot['duplicates']}, collected {tot['collected']}")

events = json.loads((LAB / "fixtures" / "events.json").read_text(encoding="utf-8"))
stored = [e for e in events if write_policy(e) == "store"]
good = sum(e["should_store"] for e in stored)
policy = {"stored": len(stored), "precision": round(good / len(stored), 3), "recall": round(good / sum(e["should_store"] for e in events), 3),
          "wrong": [e["id"] for e in events if (write_policy(e) == "store") != e["should_store"]]}
print("\nwrite policy on 16 hand-labelled events:", policy)
print("wrote", labkit.write_run(LAB, "lifecycle", rows, {
    "question": "Which designs lose updates, restore deleted records, leak across owners or fail to converge?",
    "workload": {"configuration": {"worlds": WORLDS, "steps": STEPS, "k": K, "op_ttl": OP_TTL, "redelivery_window": WINDOW}},
    "aggregated_metrics": {"designs": table, "write_policy": policy},
    "known_limitations": ["in-memory single process; atomicity of KV.commit is assumed", "synthetic schedules",
                          "zero violations in these schedules is not a proof"]}))
