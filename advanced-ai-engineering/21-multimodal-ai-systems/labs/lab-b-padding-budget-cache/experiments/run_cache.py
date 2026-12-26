"""Count stale hits across a processor-config change, for two key schemes.

    python experiments/run_cache.py
"""
import hashlib
import json
import pathlib
import random
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from cache_keys import encoder_key  # noqa: E402

COUNTS = {1003520: 1222, 12845056: 2691}
contract = json.loads((LAB / "fixtures" / "contract.json").read_text())
new = {**contract, "processor_config": {**contract["processor_config"], "max_pixels": 12845056},
       "output_shape": [2691, 16]}
schemes = {"bytes_only": lambda m, c: hashlib.sha256(m).hexdigest(), "full_contract": encoder_key}

rows, summary = [], []
for name, key_fn in schemes.items():
    rng, store, hits, stale = random.Random(7), {}, 0, 0
    for i in range(400):
        live = contract if i < 200 else new
        media = f"img{rng.randrange(60)}".encode()
        expected = COUNTS[live["processor_config"]["max_pixels"]]
        key = key_fn(media, live)
        hit = key in store
        got = store.setdefault(key, expected)
        hits += hit
        stale += hit and got != expected
        rows.append({"scheme": name, "i": i, "hit": hit, "got": got, "expected": expected})
    summary.append({"scheme": name, "hit_rate": hits / 400, "stale_hits": stale})
    print(summary[-1])

path = labkit.write_run(LAB, "cache", rows, {
    "question": "Does a bytes-only encoder cache serve stale representations after a processor change?",
    "workload": {"requests": 400, "change_at": 200, "distinct_images": 60},
    "aggregated_metrics": {"schemes": summary},
    "known_limitations": ["in-memory simulation; embeds modelled by their count only"],
})
print(f"wrote {len(rows)} rows to {path}")
