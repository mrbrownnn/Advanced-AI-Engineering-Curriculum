"""Frame and rate: the same numbers, different motion."""
import numpy as np
import pytest

from dataset import load
from replay import commands, gain_offset, integrate, rotation, to_hand_frame

QUARTER = rotation([0, 0, np.pi / 2])


def rows(*r):
    return np.array([list(x) + [0.0] * (7 - len(x)) for x in r])


def test_base_and_hand_deltas_differ():
    a = rows([1, 0, 0])
    assert np.allclose(integrate(a, QUARTER, "base")[0][-1], [1, 0, 0]), "HINT: base deltas ignore the hand's pose."
    assert np.allclose(integrate(a, QUARTER, "hand")[0][-1], [0, 1, 0]), \
        "HINT: the hand is turned a quarter to the left, so its x axis is the base y axis."
    with pytest.raises(ValueError):
        integrate(a, QUARTER, "camera")


def test_hand_delta_uses_the_pose_before_the_step():
    path, r = integrate(rows([1, 0, 0, 0, 0, np.pi / 2], [1, 0, 0]), np.eye(3), "hand")
    assert path.shape == (3, 3) and np.allclose(path[1], [1, 0, 0]), "HINT: move first, then turn."
    assert np.allclose(path[2], [1, 1, 0]) and np.allclose(r, QUARTER), "HINT: the second step follows the new axes."


def test_turns_compose_on_the_right_side():
    a = rows([0, 0, 0, np.pi / 2, 0, 0])
    roll = rotation([np.pi / 2, 0, 0])
    assert np.allclose(integrate(a, QUARTER, "base")[1], roll @ QUARTER), "HINT: matrix order for a turn about base axes."
    assert np.allclose(integrate(a, QUARTER, "hand")[1], QUARTER @ roll), "HINT: matrix order for a turn about hand axes."


def test_converted_actions_make_the_same_motion():
    e = load("arm_a", 1, 1).held_out[0]
    before = e.actions.copy()
    b_path, b_rot = integrate(e.actions, e.start_rotation, "base")
    hand = to_hand_frame(e.actions, e.start_rotation)
    h_path, h_rot = integrate(hand, e.start_rotation, "hand")
    assert np.allclose(b_path, h_path) and np.allclose(b_rot, h_rot), \
        "HINT: both the shift and the turn need the hand rotation at that step."
    assert (hand[:, 6] == e.actions[:, 6]).all() and (e.actions == before).all(), \
        "HINT: leave the gripper and the input array alone."


def test_rate_mismatch_worked_example():
    a = rows(*[[0.01]] * 10)                       # 2 s recorded at 5 Hz
    def reach(c):
        return integrate(c, np.eye(3), "base")[0][-1][0]
    assert reach(commands(a, 5, 5)) == pytest.approx(0.10), "HINT: equal rates change nothing."
    fast = commands(a, 5, 15)
    assert len(fast) == 30 and reach(fast) == pytest.approx(0.30), "HINT: Lesson WM4.1: 2 s at 15 Hz is 30 commands."
    assert reach(commands(a, 5, 15, keep_speed=True)) == pytest.approx(0.10), "HINT: keep delta * f constant."


def test_commands_follow_recorded_time_and_spare_the_gripper():
    a = np.arange(1.0, 5.0)[:, None] * np.ones(7)
    assert commands(a, 10, 30)[:, 0].tolist() == [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4], \
        "HINT: each recorded row holds until the next one starts."
    assert commands(a, 10, 5)[:, 0].tolist() == [1, 3], "HINT: a slower controller skips rows."
    c = commands(a, 10, 5, keep_speed=True)
    assert c[:, 0].tolist() == [2, 6] and c[:, 6].tolist() == [1, 3], "HINT: the gripper value is not a displacement."
    assert a[0, 0] == 1, "HINT: do not change the input array."


def test_gain_and_offset():
    x = np.random.default_rng(0).normal(3, 1, (200, 2))
    gain, offset = gain_offset(x, x * [2.0, -0.5] + [0.1, 7.0])
    assert np.allclose(gain, [2, -0.5]) and np.allclose(offset, [0.1, 7]), "HINT: the data do not have mean zero."
