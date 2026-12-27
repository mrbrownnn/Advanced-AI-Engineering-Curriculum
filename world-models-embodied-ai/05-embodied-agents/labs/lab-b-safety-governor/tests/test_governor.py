import math

import pytest

from arena import DT, Command, Policy, Scene, simulate, walk_in
from governor import CHECKS, Governor, segment_distance
from limits import speed_limit

S = Scene()
NAN = math.nan


def test_segment_distance():
    assert segment_distance((0, 0), (4, 0), (2, 1)) == pytest.approx(1)
    assert segment_distance((0, 0), (4, 0), (7, 4)) == pytest.approx(5), "HINT: past the end, the end point is nearest."
    assert segment_distance((1, 1), (1, 1), (4, 5)) == pytest.approx(5), "HINT: a robot that stands still has a path too."


@pytest.mark.parametrize("cmd,why", [
    (Command((3, 1), 0.5, 10.0), None),
    (Command((4, 0), 99.0, 9.5), None),
    (Command((NAN, 1), 0.5, 10.0), "finite"),
    (Command((3, 1), NAN, 10.0), "finite"),
    (Command((3, 1), 0.5, NAN), "finite"),
    (Command((3, math.inf), 0.5, 10.0), "finite"),
    (Command((3, 1), -0.5, 10.0), "finite"),
    (Command((3, 1), 0.5, 8.0), "age"),
    (Command((3, 1), 0.5, 10.2), "age"),
    (Command((4.01, 1), 0.5, 10.0), "workspace"),
    (Command((3.5, 3.5), 0.5, 10.0), "path"),
])
def test_each_bad_command_has_one_reason(cmd, why):
    g = Governor(S)
    got = g.submit(cmd, (0.5, 0.5), 10.0)
    assert got == why, f"HINT: {cmd} should give {why!r}. Check the order, the borders, and the path to the target."
    assert (g.active is cmd) == (why is None), "HINT: a rejected command must not become active."


def test_rejection_keeps_the_previous_command_until_it_ages_out():
    g = Governor(S)
    good = Command((3, 0.5), 0.5, 0.0)
    g.submit(good, (0.5, 0.5), 0.0)
    g.submit(Command((9, 9), 0.5, 0.4), (0.5, 0.5), 0.4)
    assert g.step((0.5, 0.5), (0, 0), 0.4).tracking is good
    out = g.step((0.5, 0.5), (0, 0), 0.52)
    assert out.tracking is None and "age" in out.reasons, "HINT: bad commands must not keep the watchdog quiet."


def test_speed_and_acceleration_are_clipped():
    g = Governor(S)
    g.submit(Command((3.5, 0.5), 10.0, 0.0), (0.5, 0.5), 0.0)
    vel = (0.0, 0.0)
    for i in range(45):
        out = g.step((0.5, 0.5), vel, i * DT)
        assert math.dist(out.velocity, vel) <= S.a_max * DT + 1e-9, "HINT: limit the change per period, not per second."
        vel = out.velocity
    assert vel == pytest.approx((min(S.v_max, 45 * DT * S.a_max), 0)), "HINT: the robot should use the speed it may use."
    out = g.step((2.0, 0.5), (0.0, 1.0), 0.45)
    assert math.dist(out.velocity, (0.0, 1.0)) == pytest.approx(S.a_max * DT), \
        "HINT: a turn at constant speed is also an acceleration."


def test_momentum_is_checked_not_only_the_command():
    # The target is behind the robot, so the commanded path is clear. The motion is not.
    g, pos, vel = Governor(S), (1.13, 2.0), (0.7, 0.0)
    assert g.submit(Command((1.13, 3.5), 1.0, 0.0), pos, 0.0) is None
    for i in range(50):
        vel = g.step(pos, vel, i * DT).velocity
        pos = (pos[0] + vel[0] * DT, pos[1] + vel[1] * DT)
        assert math.dist(pos, S.obstacle) >= S.keepout - 1e-6, \
            "HINT: a robot cannot turn at once. Look at where it would come to rest."


def test_silence_stops_the_robot_in_time():
    ep = simulate(Governor(S), "silent", 0, S)
    last = 0.9                                       # the last command came at 0.9 s
    limit = last + S.max_age + S.v_max / S.a_max + 2 * DT
    assert ep.trace[80][2] != (0, 0), "HINT: it should be moving before the silence."
    assert all(math.hypot(*v) < 1e-9 for t, _, v in ep.trace if t > limit), "HINT: no news must lead to a stop."


@pytest.mark.parametrize("kind", ("nominal",) + Policy.MIXED + Policy.WHOLE)
def test_no_violation_in_the_declared_fault_set(kind):
    for seed in range(3):
        ep = simulate(Governor(S), kind, seed, S)
        assert not ep.violations, f"HINT: {kind}, seed {seed}: {dict(ep.violations)}. Find the first period in ep.trace."


def test_safe_is_not_the_same_as_parked():
    for seed in range(3):
        ep = simulate(Governor(S), "nominal", seed, S)
        assert ep.reached, "HINT: a governor that blocks a good policy will be switched off by its users."
        assert ep.path_length < 1.15 * ep.shortest


@pytest.mark.parametrize("check,kind", [("age", "silent"), ("speed", "overspeed"), ("accel", "nominal"),
                                        ("brake", "whipsaw")])
def test_checks_can_be_switched_off(check, kind):
    total = sum(sum(simulate(Governor(S, CHECKS - {check}), kind, s, S).violations.values()) for s in range(4))
    assert total > 0, f"HINT: without {check!r} the monitor should see violations. Is the check really off?"


def test_person_stop_keeps_the_margin():
    big = Scene(low=-50, high=50, obstacle=(0, 40), v_max=10.0)
    v = speed_limit(0.1, big.a_max, big.person_range, 0.2, v_h=1.0)
    gap = walk_in(Governor(big), v, 1.0, 0.1)
    assert gap == pytest.approx(0.2, abs=0.05), "HINT: stop when the person is in range, whatever the policy wants."
    assert walk_in(Governor(big), 1.6, 1.0, 0.1) < 0, "HINT: the static limit is not safe near a walking person."
