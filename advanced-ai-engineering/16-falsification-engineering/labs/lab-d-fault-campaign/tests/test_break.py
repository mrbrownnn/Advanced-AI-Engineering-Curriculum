"""BREAK: the replay harness gives believable numbers that cannot all be trusted."""
import math

import bugged_replay as br

# Lesson 16.5: median 80 ms, sigma 0.5 on the log scale, timeout 100 ms.
TRUE_P = 0.5 * math.erfc(math.log(100 / 80) / 0.5 / math.sqrt(2))
HINT = ("HINT: the interval assumes independent trials. Measure what you actually got "
        "from many replays before trusting it.")


def test_interval_built_on_replays_covers_the_truth():
    from scipy.stats import beta

    covered = 0
    for case_seed in range(60):
        rows = br.race_replay(400, case_seed)
        k = sum(r["reproduced"] for r in rows)
        lo, hi = beta.ppf(0.025, k, 400 - k + 1), beta.ppf(0.975, k + 1, 400 - k)
        covered += lo <= TRUE_P <= hi
    assert covered >= 51, f"a 95% interval covered the known rate in only {covered}/60 campaigns. {HINT}"


def test_replays_stay_reproducible():
    a, b = br.race_replay(50, 163), br.race_replay(50, 163)
    assert a == b and len(a) == 50, "HINT: keep every row and keep it replayable."
    assert br.replay_once(a[7]["seed"]) == a[7], "HINT: one run must be re-executable from its row."
    assert [r["latency_ms"] for r in br.race_replay(20, 1)] != [r["latency_ms"] for r in br.race_replay(20, 2)]
