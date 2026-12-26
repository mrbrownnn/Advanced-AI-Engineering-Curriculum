"""Stays red until bugged_pipeline.py is fixed."""
import math

from bugged_pipeline import run_batch
from config import Config

N = 8000


def test_independent_verifier_matches_the_independence_prediction():
    cfg = Config(k=10, p=0.85, v=0.7, verifier="different_context", rho_diff=0.0)
    traces, _ = run_batch(cfg, range(N))
    expected = (1 - (1 - cfg.p) * (1 - cfg.v)) ** cfg.k
    got = sum(t.success for t in traces) / N
    assert abs(got - expected) <= 4 * math.sqrt(expected * (1 - expected) / N), (
        "HINT: with zero correlation a gap from the formula is a harness fault, not a finding")
