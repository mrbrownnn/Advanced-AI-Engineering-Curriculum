"""Lab A: predicted lengths against real operators, then the hop-mismatch BREAK.

    python experiments/run_accounting.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
import torch  # noqa: E402

from accounting import end_difference, frame_count, istft_length, side_padding, stack_problems, trace  # noqa: E402
from configs import CONFIGS, STACK_240, STACK_240_ODD, STACK_256  # noqa: E402
from measure import (fourier_head_length, frame_path, peak_hz, stft, upsampler_lengths,  # noqa: E402
                     waveform_path)

rows, wrong_frames, wrong_out = [], 0, {}
for cfg in CONFIGS:
    for seconds in (0.5, 1.0, 3.0, 10.0):
        n = int(seconds * cfg.sample_rate)
        for rule in ("manual", "center"):
            predicted = frame_count(n, cfg.n_fft, cfg.hop, side_padding(rule, cfg.n_fft, cfg.hop))
            frames = stft(torch.zeros(n), cfg, rule).shape[-1]
            wrong_frames += predicted != frames
            if cfg.rates:
                outputs = {"stack": upsampler_lengths(cfg.rates, cfg.kernels, frames)}
                assert outputs["stack"] == trace(cfg.rates, cfg.kernels, frames)
            else:
                outputs = {f"istft {t}": [frames, fourier_head_length(cfg, frames, t)] for t in ("same", "center")}
                assert all(v[-1] == istft_length(frames, cfg.hop, k.split()[1]) for k, v in outputs.items())
            for head, lengths in outputs.items():
                off = lengths[-1] - cfg.hop * frames
                key = f"{cfg.name} / {head}"
                wrong_out[key] = wrong_out.get(key, 0) + (off != 0)
                rows.append({"kind": "length", "config": cfg.name, "head": head, "padding": rule, "n": n,
                             "frames_formula": predicted, "frames_torch": frames, "lengths": lengths,
                             "output_minus_hop_times_frames": off, "output_minus_input": lengths[-1] - n,
                             "end_difference_formula": end_difference(n, predicted, cfg.hop)})
print(f"frame-count formula wrong in {wrong_frames} of {len(CONFIGS) * 8} cases")
for key, count in wrong_out.items():
    print(f"{key:36s} output != hop x frames in {count} of 8 cases")
for r in rows:
    if r["n"] in (220500, 240000):
        print(f"  {r['config']:18s} {r['head']:13s} pad={r['padding']:6s} N={r['n']} frames={r['frames_torch']} "
              f"output={r['lengths'][-1]} output-N={r['output_minus_input']:+d}")

# BREAK: frames were made with hop 256; the stack emits something else.
FS, FRAMES, TONE = 22050, 861, 10.0          # a 10 Hz tone fits below half the frame rate (43 Hz)
t_frame = np.arange(FRAMES) * 256 / FS
breaks = {}
for stack in (STACK_256, STACK_240, STACK_240_ODD):
    wave = waveform_path(stack.rates, stack.kernels, np.sin(2 * np.pi * TONE * t_frame))
    osc = frame_path(stack.rates, np.full(FRAMES, 220.0), FS)
    breaks[stack.name] = {
        "problems": stack_problems(stack.rates, stack.kernels, 256), "samples": len(wave), "seconds": len(wave) / FS,
        "tone_in_waveform_path_ratio": peak_hz(wave, FS) / TONE, "tone_in_frame_value_path_ratio": peak_hz(osc, FS) / 220.0,
        "both_paths_ratio_if_played_at_24k": 24000 / FS}
    rows.append({"kind": "break", "stack": stack.name, **breaks[stack.name]})
    b = breaks[stack.name]
    print(f"{stack.name:32s} {b['samples']} samples, {b['seconds']:.3f} s, pitch x{b['tone_in_waveform_path_ratio']:.4f} "
          f"(waveform path), x{b['tone_in_frame_value_path_ratio']:.4f} (pitch read from frame) {b['problems']}")

path = labkit.write_run(LAB, "accounting", rows, {
    "question": "Do operator lengths equal the frame formula and hop x frames for every padding rule?",
    "workload": {"configuration": "zeros of 0.5, 1, 3 and 10 s; fixed-weight upsampling stacks"},
    "aggregated_metrics": {"frame_formula_mismatches": wrong_frames, "output_mismatches": wrong_out, "break": breaks},
    "known_limitations": ["no trained network; lengths and tone frequencies only"]})
print(f"wrote {len(rows)} rows to {path}")
