"""Lab A: recompute each contract, compare it with the headline and with code tensors.

The tensors come from sim_codec.SimCodec: real shapes, meaningless values.

    python experiments/run_audit.py
"""
import hashlib
import json
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from codec_cards import CARDS  # noqa: E402
from contract import audit_headline, check_codes, frames_for, from_card, levels_for_bandwidth  # noqa: E402
from sim_codec import SimCodec  # noqa: E402

rows, manifests, findings = [], {}, {}
rng = np.random.default_rng(0)
for name, card in CARDS.items():
    codec = SimCodec(card)
    for levels in sorted({2, card.served_levels, card.trained_levels}):
        c = from_card(card, levels)
        for seconds in (1, 10, 10.003):
            n = int(seconds * card.sample_rate)
            shape = codec.encode(rng.normal(size=n), levels).shape
            rows.append({"codec": name, "levels": levels, "seconds": seconds, "samples": n, "shape": list(shape),
                         "padded_frames": frames_for(c, n), "floor_frames": n // c.hop,
                         "tokens": shape[1] * shape[2], "problems": check_codes(c, shape, n)})
    c = from_card(card)
    body = {"codec": name, "sha": card.sha, "sample_rate": card.sample_rate, "hop": c.hop, "levels": c.levels,
            "trained_levels": c.trained_levels, "codebook_size": c.codebook_size, "quantizer": card.quantizer,
            "causal": card.causal, "frame_rate_hz": float(c.frame_rate), "frame_ms": c.frame_ms,
            "nominal_bps": c.nominal_bps, "tokens_per_s": c.token_rate}
    body["manifest_sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()[:16]
    manifests[name], findings[name] = body, audit_headline(card, c)
    print(f"{name:14s} r={body['frame_rate_hz']:.4f} Hz  frame={c.frame_ms:.2f} ms  Q={c.levels}  "
          f"B={c.nominal_bps:.2f} bps  T={c.token_rate:.1f} tok/s  manifest {body['manifest_sha256']}")
    for field, f in findings[name].items():
        print(f"    headline {field} = {f['headline']} but code gives {f['recomputed']:.4f} ({f['rel_error']:.2%} off)")

requests = {}
for name in CARDS:
    for kbps in (1.1, 1.5, 5, 6):
        c = from_card(CARDS[name])
        try:
            got = levels_for_bandwidth(c, kbps)
            requests[f"{name} @ {kbps} kbps"] = {"levels": got, "actual_bps": from_card(CARDS[name], got).nominal_bps}
        except ValueError as err:
            requests[f"{name} @ {kbps} kbps"] = {"error": str(err)}
for key, value in requests.items():
    print(f"request {key:26s} -> {value}")
for r in rows:
    if r["padded_frames"] != r["floor_frames"]:
        print(f"{r['codec']:14s} {r['seconds']:>6} s, Q={r['levels']:2d}: shape {r['shape']}, floor(N/H) says {r['floor_frames']}")

path = labkit.write_run(LAB, "audit", rows, {
    "question": "Which headline numbers differ from the values recomputed from the code?",
    "workload": {"configuration": "three codec cards from the README, simulated code tensors"},
    "aggregated_metrics": {"manifests": manifests, "headline_differences": findings, "bandwidth_requests": requests},
    "known_limitations": ["card values were copied from the README, not read from a checkout",
                          "tensors come from a stand-in codec that pads at every stage"]})
print(f"wrote {len(rows)} rows to {path}")
