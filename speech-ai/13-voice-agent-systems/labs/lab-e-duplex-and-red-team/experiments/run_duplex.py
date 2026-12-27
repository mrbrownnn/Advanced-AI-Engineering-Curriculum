"""Lab E experiment 1: latency against corrections, and what a ring context forgets.

Both agents are timing models. The cascade uses the budget of Lesson 13.1; the full-duplex one uses
80 ms frames and 160 ms from decision to sound. No speech model runs here.

    python experiments/run_duplex.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from duplex import RingContext, Talker, answer, theoretical_latency_ms  # noqa: E402

rng = np.random.default_rng(1)
calls = []
for i in range(600):                 # one third plain, one third with a pause, one third corrected
    a, b, pause = rng.uniform(600, 1500), rng.uniform(400, 900), float(rng.lognormal(np.log(400), 0.6))
    calls.append([((0, a, "Rome"),), ((0, a, "Rome"), (a + pause, a + pause + b, None)),
                  ((0, a, "Rome"), (a + pause, a + pause + b, "Milan"))][i % 3])
sound = theoretical_latency_ms(80, [0] + [1] * 7)
TALKERS = {f"full-duplex, waits {w} ms": Talker(w, sound, 80) for w in (80, 160, 320, 480, 960)}
TALKERS |= {"cascade 250 + 840": Talker(250, 840), "cascade 500 + 940": Talker(500, 940),
            "cascade 250 + 150 (a very fast one)": Talker(250, 150)}
rows, out = [], {}
for name, talker in TALKERS.items():
    answers = [answer(c, talker) for c in calls]
    fixes = [(c, a) for c, a in zip(calls, answers) if c[-1][2] == "Milan"]
    out[name] = {"silence_plus_pipeline_ms": answer(calls[0], talker).latency_ms,
                 "correction_pass_at_1": float(np.mean([a.value == "Milan" for _, a in fixes])),
                 "interruptions": float(np.mean([a.latency_ms < 0 for a in answers])),
                 "withdrawn": sum(a.withdrawn for a in answers)}
    rows += [{"talker": name, "call": i, **vars(a)} for i, a in enumerate(answers)]
    s = out[name]
    print(f"{name:36s} response {s['silence_plus_pipeline_ms']:5.0f} ms  correction pass@1 "
          f"{s['correction_pass_at_1']:.3f}  interrupts {s['interruptions']:.3f}  withdrawn {s['withdrawn']}")

print("\nlong call: 40 facts in the first minute, 12.5 steps/s, ring of 3000 steps; the cascade keeps text")
STEP_S, DIM, FACTS = 0.08, 64, 40
unit = lambda n: (lambda x: x / np.linalg.norm(x, axis=1, keepdims=True))(rng.normal(size=(n, DIM)))  # noqa: E731
keys, values = unit(FACTS), unit(FACTS)
said_at = np.sort(rng.choice(int(60 / STEP_S), FACTS, replace=False))
ring, history, recall = RingContext(3000, DIM), {}, {}
ask = {int(s / STEP_S): s for s in (60, 120, 180, 240, 255, 270, 285, 300, 360)}
noise_k, noise_v, fact = unit(max(ask) + 1), unit(max(ask) + 1), dict(zip(said_at.tolist(), range(FACTS)))
for step in range(max(ask) + 1):
    if step in ask:
        got = [int(np.argmax(values @ ring.read(k))) == i and float(values[i] @ ring.read(k)) > 0.5
               for i, k in enumerate(keys)]
        recall[ask[step]] = {"ring": float(np.mean(got)), "cascade": len(history) / FACTS}
        print(f"  asked at {ask[step]:3d} s: ring {recall[ask[step]]['ring']:.2f}  text history {recall[ask[step]]['cascade']:.2f}")
    i = fact.get(step)
    ring.write(noise_k[step] if i is None else keys[i], noise_v[step] if i is None else values[i])
    if i is not None:
        history[i] = True
path = labkit.write_run(LAB, "duplex", rows, {
    "question": "Is it the architecture or the wait that loses corrections, and when does a ring context forget?",
    "workload": {"configuration": f"{len(calls)} scripted calls; {FACTS} facts in the first minute of one long call"},
    "aggregated_metrics": {"talkers": out, "recall_by_time_of_question_s": recall},
    "known_limitations": ["timing models, no speech model", "the user never overlaps the agent",
                          "text history assumes that the prompt never exceeds the LLM context"]})
print(f"wrote {len(rows)} rows to {path}")
