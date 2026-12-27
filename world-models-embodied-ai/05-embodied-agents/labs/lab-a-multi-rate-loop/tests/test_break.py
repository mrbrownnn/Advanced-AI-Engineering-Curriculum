"""Red until the fleet stream is repaired."""
import pytest

from bugged_stream import FleetStream
from sim import run
from world import Config


@pytest.mark.parametrize("cfg", [
    Config(duration_s=8), Config(duration_s=8, chunk_len=60, infer_ms=100, lead_ms=150),
    Config(duration_s=12, spike_prob=0.3, spike_factor=4.0, max_age_s=0.6),
])
def test_the_dashboard_agrees_with_the_event_log(cfg):
    log = run(cfg, FleetStream)
    t_obs = {i: t for i, t, _ in log.chunks}
    moved = [(t, c) for t, c in log.applied if c.status in ("run", "hold")]
    assert moved
    worst = max(abs(c.age_s - (t - t_obs[c.chunk_id])) for t, c in moved)
    assert worst < 1e-6, (f"HINT: a reported age is off by {worst:.2f} s. Rebuild the age of each applied command "
                          "from log.chunks and log.applied, then plot both against time.")
    oldest = max(t - t_obs[c.chunk_id] for t, c in moved)
    assert oldest <= cfg.max_age_s + 1e-6, f"HINT: the robot moved on a command {oldest:.2f} s old."
