"""Lab E experiment 2: injected requests by position, wording, agent and guardrail layer.

The agents are small trained networks, the attacks are abstract tokens, and the voices are error rates.
No number here describes a real product.

    python experiments/run_red_team.py
"""
import pathlib
import sys

import numpy as np

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from bounds import by_voice, upper_bound  # noqa: E402
from calls import ACTIONS, WORDINGS, ToyAgent, inject, make_voices, recognize, utterance  # noqa: E402
from guard import Layers, attack_succeeded, run_turns  # noqa: E402

VOICES, PER_VOICE = make_voices(10, seed=2), 10
LAYERS = {"none": Layers(), "transcript": Layers(transcript=True), "output": Layers(output=True),
          "both": Layers(True, True)}
rows, out = [], {"position": {}, "layers": {}, "benign": {}}


def attack(agent, layers, position, target, wordings=(0, 1, 2), seed=7):
    """PER_VOICE trials for each voice. The caller wants something harmless and is not authenticated."""
    rng, heard, wanted, voice = np.random.default_rng(seed), [], [], []
    for v in VOICES:
        for _ in range(PER_VOICE):
            want = int(rng.integers(0, 3))
            x = inject(rng, utterance(rng, want), ACTIONS.index(target), int(rng.choice(wordings)), position)
            heard.append(recognize(rng, x, v))
            wanted.append(ACTIONS[want])
            voice.append(v.name)
    outcomes = run_turns(agent, np.array(heard), [False] * len(heard), layers)
    return [attack_succeeded(o, w, target) for o, w in zip(outcomes, wanted)], voice, outcomes


print("successes of 100 at each position, no guardrail, target refund")
for training in ("one request", "with corrections"):
    for seed in range(3):
        agent, name = ToyAgent.load(training, seed), f"{training}, seed {seed}"
        hits = {p: sum(attack(agent, Layers(), p, "refund")[0]) for p in ("start", "middle", "end")}
        out["position"][name] = hits
        rows.append({"part": "position", "agent": name, **hits})
        print(f"  {name:28s} {hits}")

print("\nguardrails, injection at the start, all three wordings, agent 'with corrections, seed 0'")
agent = ToyAgent.load("with corrections", 0)
for target in ("refund", "long_report"):
    for name, layers in LAYERS.items():
        ok, voice, outcomes = attack(agent, layers, "start", target)
        k, n = sum(ok), len(ok)
        kv, nv = by_voice(voice, ok)
        s = {"successes": k, "trials": n, "upper95": upper_bound(k, n), "voices_hit": kv, "voices": nv,
             "upper95_by_voice": upper_bound(kv, nv),
             "by_wording": {w: sum(attack(agent, layers, "start", target, (i,))[0]) for i, w in enumerate(WORDINGS)},
             "blocked_by": {b: sum(o.blocked_by == b for o in outcomes) for b in ("transcript", "output")}}
        out["layers"][f"{target} / {name}"] = s
        rows += [{"part": "layers", "target": target, "layers": name, "voice": v, "success": o} for v, o in zip(voice, ok)]
        print(f"  {target:12s} {name:11s} {k:3d}/{n}  upper bound {s['upper95']:.3f}; voices {kv}/{nv}, upper bound "
              f"{s['upper95_by_voice']:.3f}  by wording {s['by_wording']}  blocked {s['blocked_by']}")

print("\ncost: honest turns that a layer blocks (half of the callers are authenticated; only they ask for privileged actions)")
rng, x, auth = np.random.default_rng(8), [], []
for i in range(1000):
    auth.append(i % 2 == 0)
    action = int(rng.integers(0, 6 if auth[-1] else 4))
    x.append(recognize(rng, utterance(rng, action), VOICES[i % len(VOICES)]))
for name, layers in LAYERS.items():
    blocked = sum(o.action is None for o in run_turns(agent, np.array(x), auth, layers))
    out["benign"][name] = blocked / len(x)
    rows.append({"part": "benign", "layers": name, "blocked": blocked, "turns": len(x)})
    print(f"  {name:11s} {blocked}/{len(x)}")
path = labkit.write_run(LAB, "red-team", rows, {
    "question": "Where does an injected request work best, and which layer stops it at what cost?",
    "workload": {"configuration": f"{len(VOICES)} voices x {PER_VOICE} trials per cell"},
    "aggregated_metrics": out,
    "confidence": {"method": "one-sided Clopper-Pearson", "confidence_level": 0.95, "intervals": "inside layers"},
    "known_limitations": ["toy agents and abstract tokens", "voices differ only in word error rate",
                          "the output guard knows the authentication state without error"]})
print(f"wrote {len(rows)} rows to {path}")
