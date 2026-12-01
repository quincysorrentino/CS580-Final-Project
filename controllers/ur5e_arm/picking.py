import itertools
import math
from dataclasses import dataclass

import numpy as np

BELT_SPEED = 0.1
MATCH_RADIUS = 0.05
ARM_SPEED = 0.5
PICK_DURATION = 2.0
SCAN_DT = 0.05

# Reachable |x| on the belt vs y, from IK scans at hover height z=0.75, gripper pointing down.
REACH_Y = (-0.15, 0.0, 0.05, 0.10, 0.15)
REACH_HALF_X = (0.55, 0.40, 0.35, 0.25, 0.0)


@dataclass
class Part:
    id: int
    cls: str
    x: float
    y: float
    t: float

    def at(self, t):
        return self.x + BELT_SPEED * (t - self.t), self.y


def reach_half_x(y):
    return float(np.interp(y, REACH_Y, REACH_HALF_X))


def exit_time(part):
    return part.t + (reach_half_x(part.y) - part.x) / BELT_SPEED


def intercept(part, gripper_xy, now):
    half = reach_half_x(part.y)
    t_last = exit_time(part) - PICK_DURATION
    for i in itertools.count():
        t = now + i * SCAN_DT
        if t > t_last:
            return None
        xy = part.at(t)
        if xy[0] >= -half and math.dist(gripper_xy, xy) / ARM_SPEED <= t - now:
            return t, xy


class Tracker:
    def __init__(self):
        self.parts = []
        self._ids = itertools.count()

    def update(self, det):
        t, xy = det["t"], (det["x"], det["y"])
        same = [p for p in self.parts if p.cls == det["class"]]
        best = min(same, key=lambda p: math.dist(p.at(t), xy), default=None)
        if best and math.dist(best.at(t), xy) <= MATCH_RADIUS:
            best.x, best.y, best.t = *xy, t
        else:
            self.parts.append(Part(next(self._ids), det["class"], *xy, t))

    def remove(self, part):
        self.parts.remove(part)

    def prune(self, now):
        missed = [p for p in self.parts if now > exit_time(p) - PICK_DURATION]
        self.parts = [p for p in self.parts if p not in missed]
        return missed


def _feasible(parts, gripper_xy, now):
    for p in parts:
        hit = intercept(p, gripper_xy, now)
        if hit:
            yield p, *hit


def greedy(parts, gripper_xy, now):
    return min(_feasible(parts, gripper_xy, now),
               key=lambda c: math.dist(gripper_xy, c[0].at(now)), default=None)


def deadline(parts, gripper_xy, now):
    return min(_feasible(parts, gripper_xy, now),
               key=lambda c: exit_time(c[0]), default=None)


STRATEGIES = {"greedy": greedy, "deadline": deadline}
