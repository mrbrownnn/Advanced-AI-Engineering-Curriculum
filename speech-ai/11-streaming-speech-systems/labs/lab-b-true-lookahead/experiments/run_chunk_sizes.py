"""Lab B experiment 2: train with dynamic chunks, then decode inside and outside the trained range.

    python experiments/run_chunk_sizes.py
"""
import pathlib
import statistics as st
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from toy_task import evaluate, train  # noqa: E402

MAX_CHUNK, SEEDS = 8, (0, 1)
MODELS = {"dynamic chunk <= 8": (False, False), "dynamic chunk <= 8 or full": (True, False),
          "dynamic chunk <= 8, dynamic left": (False, True)}
CONFIGS = [(c, -1) for c in (1, 2, 4, 8, 16, 32, 0)] + [(4, 2), (4, 1), (4, 0)]
rows, cells = [], {}
for name, (full, dynamic_left) in MODELS.items():
    models = [train(MAX_CHUNK, full, dynamic_left, seed=s) for s in SEEDS]
    for chunk, left in CONFIGS:
        fer, ter, pos = zip(*(evaluate(m, chunk, left) for m in models))
        rows += [{"model": name, "chunk": chunk, "left": left, "seed": s, "frame_error": f,
                  "token_error": st.mean(t), "frame_error_by_position": p}
                 for s, f, t, p in zip(SEEDS, fer, ter, pos)]
        ters = [st.mean(t) for t in ter]
        cells[f"{name} / chunk {chunk or 'full'} / left {left}"] = {"token_error": st.mean(ters), "by_seed": ters,
                                                                  "frame_error": st.mean(fer)}
        print(f"{name:34s} chunk {str(chunk or 'full'):4s} left {left:2d}: frame error {st.mean(fer):.3f}  "
              f"token error {st.mean(ters):.3f}  (seeds {', '.join(f'{t:.3f}' for t in ters)})")
path = labkit.write_run(LAB, "chunk-sizes", rows, {
    "question": "What does decoding outside the trained chunk and history range cost?",
    "workload": {"configuration": f"toy symbol task, 2-layer encoder, 300 steps, max_chunk {MAX_CHUNK}, "
                                  "100 test sequences"},
    "aggregated_metrics": cells,
    "known_limitations": ["synthetic frames; token error rate is not a speech WER", "two training seeds"]})
print(f"wrote {len(rows)} rows to {path}")
