"""Contact forces, the integrator step, and its stability limit (Lesson WM6.1). You write the TODOs.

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
    raise NotImplementedError("HINT: Lesson WM6.1 defines omega.")


def contact_forces(z, v, k: float, c: float):
    """[N, B] normal force at each interface, in N, always >= 0.

    penetration = how far block i has sunk into what is below it. A touching interface
    pushes with k * penetration + c * (rate of penetration). An open interface pushes
    with 0, and no interface ever pulls. The ground is at height 0 and does not move.
    """
    raise NotImplementedError("HINT: for each interface ask three things: is it closed, how deep is it, and could the force come out negative?")


def substep(z, v, dt: float, masses, k: float, c: float, push=None):
    """One semi-implicit Euler step. Return new (z, v); do not modify the inputs.

    masses is [B]. push is an optional [N, B] external upward force in N, held over the
    step. Interface i pushes block i up and block i-1 down with the same force.
    """
    raise NotImplementedError("HINT: every contact force acts on two blocks. Then ask which velocity moves the position.")


def stack_lambda(masses, k: float) -> float:
    """Largest squared angular frequency (rad^2/s^2) of the stack with all contacts closed."""
    raise NotImplementedError("HINT: write the forces as -K z for closed contacts. Which blocks feel two springs? Then scale by the masses.")


def scene_stable_dt(masses, k: float, c: float = 0.0) -> float:
    """Upper limit on dt (s) for the whole resting stack, contact damping included.

    Below it a small disturbance of the resting stack stays bounded, above it it grows.
    With one block and c = 0 this is 2 / omega.
    """
    raise NotImplementedError("HINT: for one mode, write the 2x2 update with the damping term in it and ask when an eigenvalue reaches -1.")
