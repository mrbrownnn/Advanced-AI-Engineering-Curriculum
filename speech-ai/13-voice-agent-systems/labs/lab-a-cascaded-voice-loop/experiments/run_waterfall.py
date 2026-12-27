"""Lab A: the turn latency budget, one factor at a time, on a virtual clock.

ALL SERVICE TIMES ARE SIMULATED from services.Profile. Only the loop is real.

    python experiments/run_waterfall.py
"""
import pathlib
import sys
from dataclasses import replace

LAB = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB.parent / "_shared"))
import labkit  # noqa: E402

labkit.use_impl(LAB)
from loop import Config, run_turn  # noqa: E402
from services import Profile, Services, make_turns  # noqa: E402
from vclock import run  # noqa: E402
from waterfall import rank_savings, stage_ms, summarize, turn_ms  # noqa: E402

N = 100
BASE = Profile(sigma=0.3, load_sigma=0.25)
CALLERS = make_turns(N, seed=1)
LONG_FIRST = make_turns(N, seed=1, first_sentence=(30, 40))
CELLS = {  # name: (profile, config, callers)
    "base: tau 500, sentence": (BASE, Config(), CALLERS),
    "tau 250": (BASE, Config(tau_ms=250), CALLERS),
    "tau 800": (BASE, Config(tau_ms=800), CALLERS),
    "clause": (BASE, Config(chunk_policy="clause"), CALLERS),
    "tau 250 + clause": (BASE, Config(tau_ms=250, chunk_policy="clause"), CALLERS),
    "tau 250 + clause + slow LLM": (replace(BASE, ttft_ms=700), Config(tau_ms=250, chunk_policy="clause"), CALLERS),
    "fast LLM (TTFT 150)": (replace(BASE, ttft_ms=150), Config(), CALLERS),
    "slow LLM (TTFT 700)": (replace(BASE, ttft_ms=700), Config(), CALLERS),
    "TTS does not stream": (BASE, Config(tts_streaming=False), CALLERS),
    "BREAK long first sentence": (BASE, Config(), LONG_FIRST),
    "BREAK long first sentence, clause": (BASE, Config(chunk_policy="clause"), LONG_FIRST),
    "BREAK cold LLM, 10% of turns +2 s": (replace(BASE, cold_ms=2000, cold_rate=0.1), Config(), CALLERS),
    "BREAK network +150 ms each way": (replace(BASE, network_ms=190), Config(), CALLERS),
}

rows, out = [], {}
for name, (profile, config, callers) in CELLS.items():
    services = Services(profile, seed=5)
    traces = [run(run_turn(turn, services, config)) for turn in callers]
    rows += [{"cell": name, "turn": t.turn_id, "cut": t.cut,
              **({} if t.cut else {"turn_ms": round(turn_ms(t), 3),
                                   **{k: round(v, 3) for k, v in stage_ms(t).items()}})} for t in traces]
    s = summarize(traces)
    p = s["stage_p50"]
    s["wait_minus_ttft_p50"] = p["eot"] + p["chunk"] - p["ttft"]
    s["p95_minus_sum_of_p50"] = s["turn_p95"] - s["sum_stage_p50"]
    s["savings"] = rank_savings(traces, {"eot": 300, "ttft": 300, "chunk": 300, "ttfa": 300})
    out[name] = s

print(f"{'cell':36s} cut  p50   p95  | sum p50 sum p95 | " + " ".join(f"{k:>8s}" for k in p))
for name, s in out.items():
    print(f"{name:36s} {s['cut']:3d} {s['turn_p50']:5.0f} {s['turn_p95']:5.0f} | {s['sum_stage_p50']:7.0f} "
          f"{s['sum_stage_p95']:7.0f} | " + " ".join(f"{v:8.0f}" for v in s["stage_p50"].values())
          + f" | eot+chunk-ttft {s['wait_minus_ttft_p50']:5.0f}")
print("base, fall in p50 if we remove up to 300 ms from one stage:",
      [(k, round(v)) for k, v in out["base: tau 500, sentence"]["savings"]])
path = labkit.write_run(LAB, "waterfall", rows, {
    "question": "Which stages hold the critical path of a voice turn, and what does p95 do?",
    "workload": {"configuration": f"{N} synthetic turns per cell, same callers and service seed in every cell"},
    "aggregated_metrics": out,
    "known_limitations": ["service times are simulated from assumed profiles", "one turn at a time, no load",
                          "energy VAD on clean synthetic tones", "cut turns are excluded from latency"]})
print(f"wrote {len(rows)} rows to {path}")
