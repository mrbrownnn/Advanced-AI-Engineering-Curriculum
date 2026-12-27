"""Lab B experiment 1: decode chunks and tiles, with no denoiser at all. Simulation.

    python experiments/run_decode.py
"""
import pathlib
import sys
import time

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from measure import column_diff, decode_boundaries, frame_diff, spike_ratio, tile_boundaries  # noqa: E402
from pipeline import Job, scene, vae_only  # noqa: E402

FRAMES = 193
rows, summary = [], {}
for content in ("passing", "still"):
    clean, _, mask = scene(content, FRAMES)
    for chunk in (None, 2, 3, 4, 8, 16):
        for tile in (None, 8):
            start = time.perf_counter()
            video = vae_only(Job(frames=FRAMES, content=content, chunk=chunk, tile=tile))
            ms = (time.perf_counter() - start) * 1e3
            curve, columns = frame_diff(video, mask), column_diff(video, clean, mask)
            seams = decode_boundaries(FRAMES, chunk)
            key = f"{content}, chunk {chunk}, tile {tile}"
            summary[key] = {
                "boundaries": len(seams), "spike_ratio": spike_ratio(curve, seams),
                "mean_step_at_boundary": float(curve[seams].mean()) if seams else 0.0,
                "boundaries_with_a_step": int((curve[seams] > 1e-6).sum()) if seams else 0,
                "largest_step_elsewhere": float(np.delete(curve, seams).max()),
                "column_spike_ratio": spike_ratio(columns, tile_boundaries(video.shape[2], tile)), "wall_ms": ms}
            rows += [{"content": content, "chunk": chunk, "tile": tile, "frame": t, "diff": float(d),
                      "boundary": t in seams} for t, d in enumerate(curve)]
for key, s in summary.items():
    print(f"{key:32s} boundaries {s['boundaries']:3d}, with a step {s['boundaries_with_a_step']:3d}  spike ratio {s['spike_ratio']:6.1f}  step {s['mean_step_at_boundary']:.4f}  "
          f"largest elsewhere {s['largest_step_elsewhere']:.1e}  column ratio {s['column_spike_ratio']:6.1f}  {s['wall_ms']:.1f} ms")
path = labkit.write_run(LAB, "decode", rows, {
    "question": "Do frame-difference spikes sit on the computed decode boundaries?",
    "workload": {"configuration": f"{FRAMES} synthetic frames through toy_vae, no denoiser"},
    "aggregated_metrics": summary,
    "known_limitations": ["toy autoencoder; per-chunk normalisation is the only seam mechanism in it",
                          "nan means there is no boundary of that kind"]})
print(f"wrote {len(rows)} rows to {path}")
