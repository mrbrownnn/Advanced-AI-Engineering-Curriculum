"""Contact forces, the integrator step, and its stability limit (Lesson WM6.1).

One scene is a vertical stack of B point blocks on the ground. Arrays are [N, B]: N
independent environments, block 0 at the bottom. z is height in metres measured so that
z[i] = z[i-1] means block i just touches the block below (block thickness is removed).
Interface i sits between block i and block i-1; interface 0 is block 0 on the ground.
SI units everywhere.
"""
from __future__ import annotations

import math

import numpy as np

G = 9.81


def natural_frequency(k: float, m: float) -> float:
    """rad/s of one mass m on one spring k."""
    return math.sqrt(k / m)


def contact_forces(z, v, k: float, c: float):
    """[N, B] normal force at each interface, in N, always >= 0.

    penetration = how far block i has sunk into what is below it. A touching interface
    pushes with k * penetration + c * (rate of penetration). An open interface pushes
    with 0, and no interface ever pulls. The ground is at height 0 and does not move.
    """
    pen, rate = -z.copy(), -v.copy()
    pen[:, 1:] += z[:, :-1]
    rate[:, 1:] += v[:, :-1]
    return np.where(pen > 0, np.maximum(k * pen + c * rate, 0.0), 0.0)


def substep(z, v, dt: float, masses, k: float, c: float, push=None):
    """One semi-implicit Euler step. Return new (z, v); do not modify the inputs.

    masses is [B]. push is an optional [N, B] external upward force in N, held over the
    step. Interface i pushes block i up and block i-1 down with the same force.
    """
    f = contact_forces(z, v, k, c)
    net = f.copy()
    net[:, :-1] -= f[:, 1:]
    if push is not None:
        net += push
    v = v + (net / masses - G) * dt
    return z + v * dt, v


def stack_lambda(masses, k: float) -> float:
    """Largest squared angular frequency (rad^2/s^2) of the stack with all contacts closed."""
    b = len(masses)
    stiff = np.zeros((b, b))
    for i in range(b):
        stiff[i, i] += k
        if i:
            stiff[i - 1, i - 1] += k
            stiff[i, i - 1] -= k
            stiff[i - 1, i] -= k
    root = 1 / np.sqrt(np.asarray(masses, float))
    return float(np.linalg.eigvalsh(stiff * np.outer(root, root)).max())


def scene_stable_dt(masses, k: float, c: float = 0.0) -> float:
    """Upper limit on dt (s) for the whole resting stack, contact damping included.

    Below it a small disturbance of the resting stack stays bounded, above it it grows.
    With one block and c = 0 this is 2 / omega.
    """
    r = c / k
    return -r + math.sqrt(r * r + 4 / stack_lambda(masses, k))
