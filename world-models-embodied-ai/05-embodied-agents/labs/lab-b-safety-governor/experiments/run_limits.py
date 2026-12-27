"""Lab B experiment 2: a person walks in, and the policy goes silent. Simulated distances.

    python experiments/run_limits.py
"""
import math
import pathlib
import sys

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from arena import DT, Command, Scene, walk_in  # noqa: E402
from governor import Governor  # noqa: E402
from limits import separation, speed_limit, stopping_distance, watchdog_limit  # noqa: E402

DETECT, MARGIN, ACCEL, REACTION = 1.0, 0.2, 2.0, 0.1       # the Lesson WM5.3 example
OPEN = dict(low=-50, high=50, obstacle=(0, 40), v_max=10.0, a_max=ACCEL, person_range=DETECT)

rows, person, silence = [], {}, {}
limits = {"static limit": speed_limit(REACTION, ACCEL, DETECT, MARGIN),
          "shared limit for 1.0 m/s": speed_limit(REACTION, ACCEL, DETECT, MARGIN, 1.0),
          "shared limit for 1.6 m/s": speed_limit(REACTION, ACCEL, DETECT, MARGIN, 1.6)}
for name, v in limits.items():
    for v_h in (0.0, 0.5, 1.0, 1.6, 2.0):
        gap = walk_in(Governor(Scene(**OPEN)), v, v_h, REACTION)
        predicted = DETECT - separation(v, REACTION, ACCEL, v_h)
        rows.append({"part": "person", "limit": name, "robot": v, "person": v_h, "gap_m": gap, "predicted_m": predicted})
        person[f"{name} / person {v_h}"] = gap
        note = "contact" if gap <= 0 else "margin used" if gap < MARGIN - 0.03 else "ok"
        print(f"{name:26s} robot {v:.3f} m/s, person {v_h:.1f} m/s: gap at standstill {gap:6.3f} m "
              f"(formula {predicted:6.3f})  {note}")

for v in (0.5, 1.0, 1.5):
    derived = watchdog_limit(v, ACCEL, DETECT, MARGIN, other_delays=2 * DT)
    for name, age in (("derived", derived), ("0.5 s", 0.5), ("2 s", 2.0)):
        g = Governor(Scene(**OPEN, max_age=age))
        pos, vel, tick = (0.0, 0.0), (v, 0.0), 0
        g.submit(Command((30.0, 0.0), v, 0.0), pos, 0.0)       # the last command, then silence
        while math.hypot(*vel) > 1e-9:
            vel = g.step(pos, vel, tick * DT).velocity
            pos = (pos[0] + vel[0] * DT, 0.0)
            tick += 1
        ok = pos[0] <= DETECT - MARGIN + 1e-9
        rows.append({"part": "silence", "robot": v, "watchdog": name, "max_age_s": age, "distance_m": pos[0]})
        silence[f"{v} m/s / {name}"] = {"max_age_s": age, "distance_m": pos[0], "within_budget": ok}
        print(f"silence at {v} m/s, watchdog {name:8s} ({age:.3f} s): {pos[0]:.3f} m to standstill, "
              f"formula {stopping_distance(v, age, ACCEL):.3f}, budget {DETECT - MARGIN:.1f}  {'ok' if ok else 'TOO FAR'}")
path = labkit.write_run(LAB, "limits", rows, {
    "question": "Do the derived speed limit and watchdog limit keep the margin?",
    "workload": {"configuration": f"D={DETECT} m, margin={MARGIN} m, a_max={ACCEL} m/s^2, reaction={REACTION} s"},
    "aggregated_metrics": {"speeds": limits, "gap_at_standstill": person, "silence": silence},
    "known_limitations": ["one axis, head-on, constant walking speed", "illustrative values, not from a standard"]})
print(f"wrote {len(rows)} rows to {path}")
