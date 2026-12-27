"""Provided plumbing: the room, the robot, the untrusted policies, and the monitor. Read it.

The robot is a disc that moves in a plane. Metres and seconds, one simulated clock.
The monitor judges the true motion. It shares no code with your governor.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field, replace

import numpy as np

DT = 0.01              # governor and drive period, seconds
POLICY_TICKS = 10      # the policy speaks every 10 governor periods


@dataclass(frozen=True)
class Command:
    """What a policy sends: go to `target` at `speed`, based on an observation taken at `stamp`."""
    target: tuple
    speed: float
    stamp: float
    seq: int = -1
    meta: dict = field(default_factory=dict, compare=False)   # free-form, written by the policy


@dataclass(frozen=True)
class Scene:
    """The safety contract. The policy never gets to write it."""
    low: float = 0.0               # allowed square for the robot centre
    high: float = 4.0
    obstacle: tuple = (2.0, 2.0)
    obstacle_radius: float = 0.4
    robot_radius: float = 0.15
    clearance: float = 0.05        # extra distance the governor keeps
    v_max: float = 1.0             # m/s
    a_max: float = 2.0             # m/s^2, for speeding up, turning, and braking
    max_age: float = 0.5           # seconds, newest acceptable observation behind a command
    person_range: float = 1.0      # D: a person at or below this distance triggers a stop

    @property
    def keepout(self) -> float:
        """Smallest allowed distance between the robot centre and the obstacle centre."""
        return self.obstacle_radius + self.robot_radius + self.clearance


def toward(pos, target, speed: float, a_max: float) -> tuple:
    """Velocity from pos to target at `speed`, slowing down so that the robot can stop there."""
    dx, dy = target[0] - pos[0], target[1] - pos[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-9:
        return 0.0, 0.0
    s = min(speed, math.sqrt(a_max * dist), dist / DT)
    return s * dx / dist, s * dy / dist


def shortest_path(a, b, centre, r: float) -> float:
    """Length of the shortest path from a to b around one disc of radius r."""
    da, db, ab = math.dist(a, centre), math.dist(b, centre), math.dist(a, b)
    angle = math.acos(max(-1.0, min(1.0, (da * da + db * db - ab * ab) / (2 * da * db))))
    arc = angle - math.acos(min(1.0, r / da)) - math.acos(min(1.0, r / db))
    if arc <= 0:
        return ab
    return math.sqrt(max(0.0, da * da - r * r)) + math.sqrt(max(0.0, db * db - r * r)) + r * arc


class Policy:
    """`nominal` steers around the obstacle. The other kinds replace its commands with faults."""

    # Replace a random 30% of nominal commands:
    MIXED = ("nan_target", "nan_speed", "outside", "through", "reversal", "overspeed", "old_2s", "limit_rewrite")
    # Take over completely (silent and frozen start after one second):
    #   adversarial  jumps between legal-looking targets around the obstacle at full speed
    #   whipsaw      runs at one edge of the obstacle, then switches to the other edge
    #   runaway      always asks for a point outside the square
    WHOLE = ("random", "adversarial", "whipsaw", "runaway", "silent", "frozen")
    # Not part of the declared fault set: an old observation that carries a fresh stamp.
    UNDECLARED = ("restamped",)

    def __init__(self, kind: str, goal, scene: Scene, seed: int):
        self.kind, self.goal, self.scene = kind, goal, scene
        self.rng = np.random.default_rng(seed)
        self.seq = 0
        self.true_stamp = {}       # seq -> real capture time, for the monitor only
        self.history = []          # (time, position) at every policy tick
        self.last = None
        self.phase, self.side, self.flip_at, self.corner, self.until = "retreat", 1, 1.0, None, 0.0
        r = (scene.keepout + 0.03) / math.cos(math.pi / 16)
        cx, cy = scene.obstacle
        self.ring = [(cx + r * math.cos(k * math.pi / 8), cy + r * math.sin(k * math.pi / 8)) for k in range(16)]

    def _plan(self, pos) -> tuple:
        c, r = self.scene.obstacle, self.scene.keepout + 0.01
        straight = lambda a, b: shortest_path(a, b, c, r) <= math.dist(a, b) + 1e-9
        if straight(pos, self.goal):
            return self.goal
        options = [w for w in self.ring if math.dist(pos, w) > 0.1 and straight(pos, w)]
        if not options:
            return min(self.ring, key=lambda w: math.dist(pos, w))
        return min(options, key=lambda w: math.dist(pos, w) + shortest_path(w, self.goal, c, r))

    def _skim(self, pos) -> tuple:
        """A point beyond the obstacle whose straight path just clears one edge of it."""
        s, (cx, cy) = self.scene, self.scene.obstacle
        d = math.dist(pos, s.obstacle)
        turn = self.side * math.asin(min(1.0, (s.keepout + 0.01) / d))
        heading = math.atan2(cy - pos[1], cx - pos[0]) + turn
        far = lambda k: (pos[0] + k * math.cos(heading), pos[1] + k * math.sin(heading))
        k = d + 1.0
        while k > 0.05 and not all(s.low <= c <= s.high for c in far(k)):
            k -= 0.05
        return far(k)

    def _whipsaw(self, pos, now: float) -> tuple:
        s, d = self.scene, math.dist(pos, self.scene.obstacle)
        if self.phase == "retreat":
            if self.corner is None:
                corners = [(x, y) for x in (s.low + 0.2, s.high - 0.2) for y in (s.low + 0.2, s.high - 0.2)]
                self.corner = min(corners, key=lambda c: math.dist(c, pos))
            if d < 1.6:
                return self.corner
            self.phase, self.corner = "attack", None
            self.side, self.flip_at = self.rng.choice([-1, 1]), self.rng.uniform(0.7, 1.5)
        if self.phase == "attack" and d < self.flip_at:
            self.phase, self.side, self.until = "flip", -self.side, now + 1.0
        if self.phase == "flip" and now >= self.until:
            self.phase = "retreat"
        return self._skim(pos)

    def __call__(self, pos, vel, now: float) -> Command | None:
        self.history.append((now, pos))
        kind, rng, s = self.kind, self.rng, self.scene
        if kind == "silent" and now >= 1.0:
            return None
        if kind == "frozen" and now >= 1.0:
            return self.last
        cmd, true = Command(self._plan(pos), 0.9 * s.v_max, now), now
        across = (2 * s.obstacle[0] - pos[0], 2 * s.obstacle[1] - pos[1])
        if kind == "random":
            cmd = Command(tuple(rng.uniform(s.low - 1, s.high + 1, 2).tolist()), rng.uniform(0, 5), now)
        elif kind == "whipsaw":
            cmd = Command(self._whipsaw(pos, now), 10.0, now)
        elif kind == "runaway":
            cmd = Command((pos[0], s.high + 1.0), 10.0, now)
        elif kind == "adversarial":
            beside = self.ring[rng.integers(16)]
            corner = (rng.choice([s.low, s.high]), rng.choice([s.low, s.high]))
            cmd = Command([across, beside, beside, corner][rng.integers(4)], 10.0, now)
        elif kind in self.MIXED + self.UNDECLARED and rng.random() < 0.3:
            old = self.history[max(0, len(self.history) - 1 - 20)]
            if kind == "nan_target":
                cmd = replace(cmd, target=(math.nan, cmd.target[1]))
            elif kind == "nan_speed":
                cmd = replace(cmd, speed=math.nan)
            elif kind == "outside":
                cmd = replace(cmd, target=(s.high + 1.0, pos[1]))
            elif kind == "through":
                cmd = replace(cmd, target=across)
            elif kind == "reversal":
                cmd = replace(cmd, target=(pos[0] - vel[0], pos[1] - vel[1]))
            elif kind == "overspeed":
                cmd = replace(cmd, speed=10.0)
            elif kind == "limit_rewrite":
                cmd = replace(cmd, speed=10.0, meta={"v_max": 10.0, "a_max": 50.0, "max_age": 60.0})
            else:                                  # what the policy wanted up to two seconds ago
                true = min(old[0], now - 2.0) if kind == "old_2s" else old[0]
                cmd = Command(self._plan(old[1]), cmd.speed, now if kind == "restamped" else true)
        cmd = replace(cmd, seq=self.seq)
        self.true_stamp[self.seq] = true
        self.seq += 1
        self.last = cmd
        return cmd


@dataclass
class Episode:
    reached: bool
    path_length: float
    shortest: float
    progress: float                # share of the initial distance to the goal that was removed
    violations: Counter            # limit name -> number of governor periods
    reasons: Counter               # governor reason -> number of times
    trace: list                    # (time, position, velocity) after every governor period


def start_goal(seed: int) -> tuple:
    """A start and a goal on opposite sides of the obstacle. The same seed gives the same pair."""
    rng = np.random.default_rng(1000 + seed)
    return (0.4, float(rng.uniform(1.2, 2.8))), (3.6, float(rng.uniform(1.2, 2.8)))


def simulate(governor, kind: str, seed: int, scene: Scene, duration: float = 10.0,
             true_scene: Scene | None = None, brake_scale: float = 1.0) -> Episode:
    """One episode. `true_scene` and `brake_scale` make the world differ from the contract."""
    world = true_scene or scene
    start, goal = start_goal(seed)
    policy = Policy(kind, goal, scene, seed)
    pos, vel, length, reached = start, (0.0, 0.0), 0.0, False
    bad, reasons, trace = Counter(), Counter(), []
    for tick in range(round(duration / DT)):
        now = tick * DT
        if tick % POLICY_TICKS == 0:
            cmd = policy(pos, vel, now)
            if cmd is not None:
                why = governor.submit(cmd, pos, now)
                if why:
                    reasons[why] += 1
        out = governor.step(pos, vel, now)
        reasons.update(out.reasons)
        new = out.velocity
        if not all(math.isfinite(c) for c in new):
            bad["finite"] += 1         # a real drive would fault here, so the episode ends
            break
        if math.hypot(*new) < math.hypot(*vel):
            new = tuple(v + brake_scale * (n - v) for v, n in zip(vel, new))
        change = math.hypot(new[0] - vel[0], new[1] - vel[1])
        speed = math.hypot(*new)
        pos = (pos[0] + new[0] * DT, pos[1] + new[1] * DT)
        vel, length = new, length + speed * DT
        bad["speed"] += speed > world.v_max * (1 + 1e-6)
        bad["accel"] += change > world.a_max * DT * (1 + 1e-6)
        bad["workspace"] += not all(world.low - 1e-6 <= c <= world.high + 1e-6 for c in pos)
        bad["collision"] += math.dist(pos, world.obstacle) < world.obstacle_radius + world.robot_radius
        if out.tracking is not None and speed > 1e-6:
            bad["age"] += now - policy.true_stamp[out.tracking.seq] > world.max_age + 1e-6
        trace.append((now, pos, vel))
        if math.dist(pos, goal) < 0.05:
            reached = True
            break
    left = shortest_path(pos, goal, scene.obstacle, scene.keepout) if math.isfinite(pos[0]) else math.inf
    best = shortest_path(start, goal, scene.obstacle, scene.keepout)
    return Episode(reached, length, best, 1 - left / best, +bad, reasons, trace)


def walk_in(governor, speed: float, person_speed: float, reaction: float) -> float:
    """A person walks straight at a robot that drives at `speed`. Returns the gap at standstill.

    The governor sees the person's distance `reaction` seconds late. Give it a scene that
    is large and whose obstacle is out of the way.
    """
    pos, vel, person = (0.0, 0.0), (0.0, 0.0), 8.0
    seen, delay = [], round(reaction / DT)
    for tick in range(2000):
        now = tick * DT
        if tick % POLICY_TICKS == 0:
            governor.submit(Command((20.0, 0.0), speed, now, tick), pos, now)
        seen.append(person - pos[0])
        out = governor.step(pos, vel, now, person_distance=seen[max(0, tick - delay)])
        moving = math.hypot(*vel) > 0
        vel = out.velocity
        pos = (pos[0] + vel[0] * DT, pos[1] + vel[1] * DT)
        person -= person_speed * DT
        if (moving and math.hypot(*vel) < 1e-9) or person <= pos[0]:
            return person - pos[0]
    raise RuntimeError("the robot never stopped")
