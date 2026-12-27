"""Lab C: a scripted conversation against echo, noise and interruptions, one setting at a time.

All sound is synthetic. The room is an assumed impulse response, not a measured one.

    python experiments/run_barge_in.py
"""
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from controller import BargeInConfig  # noqa: E402
from heard import false_stops_per_minute  # noqa: E402
from scene import SCRIPT, Room, make_script  # noqa: E402
from session import run_session  # noqa: E402

SCRIPT_RUN = make_script(2, seed=1)
BASE = BargeInConfig()
CELLS = {
    "no AEC, 200 ms": dict(config=BASE, aec=False),
    "no AEC, 500 ms": dict(config=BargeInConfig(500), aec=False),
    "AEC, 200 ms": dict(config=BASE),
    "AEC, 500 ms": dict(config=BargeInConfig(500)),
    "AEC, 200 ms + 2 words": dict(config=BargeInConfig(200, min_words=2)),
    "AEC, 200 ms, no flush": dict(config=BASE, flush=False),
    "AEC, 200 ms, no resume": dict(config=BargeInConfig(resume=False)),
    "BREAK reference 60 ms late": dict(config=BASE, room=Room(delay_ms=60)),
    "BREAK no double-talk rule": dict(config=BASE, double_talk_ratio=None),
    "BREAK loud speaker, gain 1.5": dict(config=BASE, room=Room(gain=1.5)),
}
rows, out = [], {}
for name, kwargs in CELLS.items():
    logs = run_session(SCRIPT_RUN, **kwargs)
    stops = [log.stop for log in logs if log.stop]
    agent_ms = sum(log.played_ms for log in logs)
    real = sum("interrupt" in log.label for log in logs)
    cell = {"false_stops_per_min": false_stops_per_minute(sum(log.false_stops for log in logs), agent_ms),
            "false_stops_by_situation": {k: sum(log.false_stops for log in logs if log.label == k) for k in SCRIPT},
            "no_interruption_and_completed": sum(log.completed for log in logs if "interrupt" not in log.label),
            "replies_without_interruption": len(logs) - real,
            "agent_audio_s": agent_ms / 1000, "real_interruptions": real, "stopped_correctly": len(stops),
            "missed": sum(log.missed for log in logs),
            "mean_stop_ms": {k: sum(s[k] for s in stops) / len(stops) for k in stops[0]} if stops else None,
            "history_error_words": [log.heard_by_history - log.heard_on_recording for log in logs],
            "orphan_ms": sum(log.orphan_ms for log in logs)}
    out[name] = cell
    rows += [{"cell": name, **vars(log)} for log in logs]
    stop = cell["mean_stop_ms"]
    print(f"{name:29s} false stops/min {cell['false_stops_per_min']:6.1f}  completed "
          f"{cell['no_interruption_and_completed']}/{cell['replies_without_interruption']}  real stops "
          f"{len(stops)}/{real}  L_stop " + ("  -" if stop is None else
          f"{stop['total']:.0f} = {stop['detect']:.0f}+{stop['cancel']:.0f}+{stop['flush']:.0f}")
          + f"  history error {sum(map(abs, cell['history_error_words']))} words  orphan {cell['orphan_ms']:.0f} ms")
    print(" " * 30, {k: v for k, v in cell["false_stops_by_situation"].items() if v})
path = labkit.write_run(LAB, "barge-in", rows, {
    "question": "What do AEC, a minimum duration and a word guard buy, and what do they cost in L_stop?",
    "workload": {"configuration": f"{len(SCRIPT_RUN)} synthetic replies per cell, {len(SCRIPT)} situations"},
    "aggregated_metrics": out,
    "known_limitations": ["synthetic voices, noises and room", "transcription is simulated: one word per 300 ms",
                          "few replies per cell: read the counts, not the third digit"]})
print(f"wrote {len(rows)} rows to {path}")
