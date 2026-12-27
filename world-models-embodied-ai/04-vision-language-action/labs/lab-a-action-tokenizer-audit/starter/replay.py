"""Turn action rows into hand motion, under a stated frame and rate (Lesson WM4.1)."""
from __future__ import annotations

import numpy as np


def rotation(rpy) -> np.ndarray:
    """Provided. Matrix Rz(yaw) Ry(pitch) Rx(roll)."""
    (cr, cp, cy), (sr, sp, sy) = np.cos(rpy), np.sin(rpy)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def roll_pitch_yaw(r: np.ndarray) -> np.ndarray:
    """Provided. Inverse of rotation() for |pitch| < 90 degrees."""
    return np.array([np.arctan2(r[2, 1], r[2, 2]), -np.arcsin(np.clip(r[2, 0], -1, 1)),
                     np.arctan2(r[1, 0], r[0, 0])])


def integrate(actions: np.ndarray, start_rotation: np.ndarray, frame: str) -> tuple[np.ndarray, np.ndarray]:
    """Apply the 6 motion values of each row in order. Start at position 0 with `start_rotation`.

    Returns (positions of shape (T + 1, 3) in base coordinates, final 3x3 rotation).
    A rotation matrix here maps hand coordinates to base coordinates.
    frame "base": the deltas are written along the base axes, and the turn is about them.
    frame "hand": the deltas are written along the hand axes as they are BEFORE this step.
    Any other name raises ValueError. The gripper value moves nothing.
    """
    raise NotImplementedError("HINT: on which side of the current rotation does a turn about the base axes go? And about the hand's own axes?")


def to_hand_frame(actions: np.ndarray, start_rotation: np.ndarray) -> np.ndarray:
    """Rewrite base-frame rows so that integrate(..., "hand") makes the same motion.

    Returns a new (T, 7) array. The gripper column does not change.
    """
    raise NotImplementedError("HINT: track the hand rotation step by step. A turn changes axes as r.T @ turn @ r.")


def commands(actions: np.ndarray, record_hz: int, execute_hz: int, keep_speed: bool = False) -> np.ndarray:
    """What a controller at `execute_hz` sends during the time the recording lasted.

    Command n is sent at n / execute_hz seconds. It uses the row recorded for that moment (the
    latest one that has started). The result has len(actions) * execute_hz // record_hz rows.
    keep_speed False: rows are sent unchanged, as a deployment that ignores the rate would do.
    keep_speed True: rescale so that the physical speed equals the recorded one.
    Rates are integers in Hz. Use integer arithmetic for the row index.
    """
    raise NotImplementedError("HINT: v = delta * f. Which of the 7 values are deltas?")


def gain_offset(sent: np.ndarray, received: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares fit received = gain * sent + offset, per dimension. Returns (gain, offset), each (D,).

    This is the measurement for Incident WM4.1: replay known actions and see what comes out.
    """
    raise NotImplementedError("HINT: fit a line per column. The slope is covariance over variance.")
