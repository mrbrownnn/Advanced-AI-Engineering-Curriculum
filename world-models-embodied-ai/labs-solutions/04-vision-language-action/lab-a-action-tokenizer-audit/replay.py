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
    if frame not in ("base", "hand"):
        raise ValueError(f"unknown frame {frame!r}")
    p, r = np.zeros(3), np.array(start_rotation, dtype=float)
    path = [p]
    for a in actions:
        turn = rotation(a[3:6])
        if frame == "base":
            p, r = p + a[:3], turn @ r
        else:
            p, r = p + r @ a[:3], r @ turn
        path.append(p)
    return np.array(path), r


def to_hand_frame(actions: np.ndarray, start_rotation: np.ndarray) -> np.ndarray:
    out, r = np.array(actions, dtype=float), np.array(start_rotation, dtype=float)
    for row, a in zip(out, actions):
        turn = rotation(a[3:6])
        row[:3] = r.T @ a[:3]
        row[3:6] = roll_pitch_yaw(r.T @ turn @ r)
        r = turn @ r
    return out


def commands(actions: np.ndarray, record_hz: int, execute_hz: int, keep_speed: bool = False) -> np.ndarray:
    n = len(actions) * execute_hz // record_hz
    out = np.array(actions[np.arange(n) * record_hz // execute_hz], dtype=float)
    if keep_speed:
        out[:, :6] *= record_hz / execute_hz
    return out


def gain_offset(sent: np.ndarray, received: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x, y = sent - sent.mean(axis=0), received - received.mean(axis=0)
    gain = (x * y).sum(axis=0) / (x * x).sum(axis=0)
    return gain, received.mean(axis=0) - gain * sent.mean(axis=0)
