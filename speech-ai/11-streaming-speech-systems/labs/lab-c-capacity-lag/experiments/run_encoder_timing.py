"""Lab C experiment 2: REAL wall time of a small encoder on your CPU, padded and not padded.

    python experiments/run_encoder_timing.py

The network has random weights. Only its cost matters. Numbers change with your machine and with
what else runs on it, so report the ratio and the spread, not one time.
"""
import pathlib
import statistics as st
import sys
import time

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import torch  # noqa: E402

from capacity import max_streams, stream_rtf  # noqa: E402

torch.set_num_threads(1)
torch.manual_seed(0)
FRAMES_PER_S, WINDOW_S, REPEATS = 50, 30, 7
layer = torch.nn.TransformerEncoderLayer(96, 4, 384, batch_first=True)
encoder = torch.nn.TransformerEncoder(layer, 2, enable_nested_tensor=False).eval()
rows, cells = [], {}
with torch.no_grad():
    encoder(torch.randn(1, WINDOW_S * FRAMES_PER_S, 96))          # warm-up, not recorded
    for buffer_s in (2, 5, 15, 29):
        x = torch.randn(1, buffer_s * FRAMES_PER_S, 96)
        padded = torch.zeros(1, WINDOW_S * FRAMES_PER_S, 96)
        padded[:, :x.shape[1]] = x
        for name, inp in (("as is", x), ("padded to 30 s", padded)):
            times = []
            for _ in range(REPEATS):
                start = time.perf_counter()
                encoder(inp)
                times.append(time.perf_counter() - start)
            rows += [{"buffer_s": buffer_s, "input": name, "repeat": i, "seconds": t} for i, t in enumerate(times)]
            te = st.median(times)
            cells[f"{buffer_s} s / {name}"] = {"median_s": te, "min_s": min(times), "max_s": max(times),
                                               "streams_encoder_only": max_streams(stream_rtf(te, 0.0, 1.0))}
            print(f"buffer {buffer_s:2d} s, {name:14s}: t_e {1000 * te:7.1f} ms  [{1000 * min(times):.1f}, "
                  f"{1000 * max(times):.1f}]  N_max at C=1 s, encoder only: {max_streams(stream_rtf(te, 0.0, 1.0))}")
path = labkit.write_run(LAB, "encoder-timing", rows, {
    "question": "How wrong is t_e when it is measured on a short unpadded input?",
    "workload": {"configuration": "2-layer transformer encoder, width 96, 50 frames per second, 1 thread"},
    "aggregated_metrics": cells,
    "confidence": {"method": "median, minimum and maximum of repeats", "confidence_level": None, "intervals": {}},
    "known_limitations": ["random toy network on a shared CPU; not a speech model"]})
print(f"wrote {len(rows)} rows to {path}")
