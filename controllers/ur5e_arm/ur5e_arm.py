"""UR5e controller: pick parts off the conveyor and sort them into bins.

Every simulation step:
  1. Read overhead_vision's detections (Receiver, channel 1) into a
     picking.Tracker, which predicts where each part is as the belt moves it.
  2. When the arm is free, ask the picking strategy (greedy or deadline, see
     picking.py) which part to pick next and where/when to intercept it.
  3. Run that pick one step at a time:
       move over the intercept point at HOVER_Z -> wait for the part ->
       suction on, descend while following the part along the belt until the
       cup grabs it -> lift straight up -> swing to the part's bin ->
       lower, release -> back up -> swing home.

Each kind of part has its own bin (see BIN_XY): bottle -> red,
clock -> green, ball -> blue.

Cartesian moves (approach, descend, lift, lowering into a bin) re-solve IK
every step from the current joint angles. The long swing between the belt
and the bins, which are behind the arm, is done in joint space instead: a
straight Cartesian line there would pass right over the base, where the IK
is singular.

controllerArgs of DEF UR5E (in the world file) picks the mode:
  "greedy" (default) or "deadline"  -> sort with that picking strategy
  "jog"                             -> keyboard jog control for testing IK:
                                       W/S=+x/-x  A/D=-y/+y  R/F=+z/-z
Experiment 2 sets [strategy, condition, picks.csv path] and restarts this 
controller per condition. Each finished pick is appended to picks.csv.
"""

import csv
import json
import math
import os
import random
import sys

import numpy as np

from controller import Robot

from kinematics import (BASE_TRANSLATION, BELT_TOP_Z, JOINT_NAMES, SAFE_TRANSIT_Z, STOWED_POSE,
                        forward_kinematics, solve_ik_world)
from picking import ARM_SPEED, MATCH_RADIUS, STRATEGIES, Tracker

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
HOVER_Z = 0.75            # height to approach parts at (picking.py's reach table is for this z)
HOME_XY = (-0.2, 0.0)     # wait here, over the belt, between picks
DESCEND_SPEED = 0.15      # m/s, lowering onto a part
LIFT_SPEED = 0.4          # m/s, other vertical moves
JOINT_SPEED = 2.0         # rad/s, peak joint speed during belt <-> bin swings
GRASP_TIMEOUT = 0.5       # s at the lowest pick height with no grip -> give up
RELEASE_TIME = 0.5        # s to wait after switching the suction off over a bin
JOINT_LIMIT = 2 * np.pi - 0.1   # stay just inside the UR5e's +/- 2*pi joint range

# Bin centers in the world (DEF BIN_RED / BIN_GREEN / BIN_BLUE in the world file).
BIN_XY = {
    "bottle": (-0.5, -1.05),   # red
    "clock": (0.0, -1.05),     # green
    "ball": (0.5, -1.05),      # blue
}
BIN_DROP_Z = 0.50         # cup height to release at (bins are 0.25 m tall)
BIN_DROP_JITTER = 0.08    # m, max random x/y offset of the release point from the
                          # bin center (bins are 0.4 m wide), so parts spread out
                          # instead of piling up in one spot
drop_rng = random.Random(0)   # fixed seed: same drop spots every run

# Height of each part's top surface above the belt, where the cup touches it.
PART_TOP_ABOVE_BELT = {
    "bottle": 0.088,   # lying on its side, ~4.4 cm radius
    "ball": 0.11,      # collision box is an 11 cm cube
    "clock": 0.021,    # 2 cm rim + face
}
OVERSHOOT = 0.02          # aim this far below the top, so the cup surely touches


def wrap(a):
    """Angles into (-pi, pi]."""
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def nearest_angles(q_ref, q):
    """The angles equivalent to q (mod 2*pi) closest to q_ref, so no joint
    spins a needless full turn -- but folded back a turn if that would leave
    the UR5e's +/- 2*pi joint limits."""
    out = np.asarray(q_ref) + wrap(np.asarray(q) - q_ref)
    return np.where(np.abs(out) > JOINT_LIMIT, out - np.sign(out) * 2 * np.pi, out)


def tool_world(q):
    return forward_kinematics(q)[0:3, 3] + BASE_TRANSLATION


class Arm:
    """Joint motors + suction gripper, remembering the last commanded pose."""

    def __init__(self, robot, timestep):
        self.robot = robot
        self.dt = timestep / 1000.0
        self.motors = [robot.getDevice(name) for name in JOINT_NAMES]
        self.gripper = robot.getDevice("vacuum gripper")
        self.gripper.enablePresence(timestep)
        self.set_q(STOWED_POSE)

    def set_q(self, q):
        self.q = np.asarray(q, dtype=float)
        for motor, angle in zip(self.motors, self.q):
            motor.setPosition(float(angle))
        self.pos = tool_world(self.q)

    def reach(self, p):
        """Send the cup to world point p (pointing down). False if out of reach."""
        q, ok = solve_ik_world(*p, q_guess=self.q)
        if ok:
            self.set_q(nearest_angles(self.q, q))
        return ok

    def ik_from(self, q_seed, p):
        q, ok = solve_ik_world(*p, q_guess=q_seed)
        if not ok:
            raise RuntimeError(f"pose {p} is out of reach")
        return q

    def holding(self):
        return self.gripper.getPresence()


# ----------------------------------------------------------------------------
# Motions. Each is a generator that commands one simulation step per `yield`;
# `yield from` chains them, and their return value says if they succeeded.
# ----------------------------------------------------------------------------
def move_to(arm, goal, speed):
    """Straight line to goal at `speed` m/s. False if it leaves the arm's reach."""
    goal = np.asarray(goal, dtype=float)
    while True:
        delta = goal - arm.pos
        dist = np.linalg.norm(delta)
        step = speed * arm.dt
        if not arm.reach(goal if dist <= step else arm.pos + delta * step / dist):
            return False
        yield
        if dist <= step:
            return True


def swing_to(arm, q_goal):
    """Joint-space move with a smooth (cosine) speed profile, peak JOINT_SPEED."""
    q0 = arm.q.copy()
    d = nearest_angles(q0, q_goal) - q0
    n = max(1, math.ceil(math.pi / 2 * np.abs(d).max() / (JOINT_SPEED * arm.dt)))
    for i in range(1, n + 1):
        arm.set_q(q0 + d * (1 - math.cos(math.pi * i / n)) / 2)
        yield


def wait_until(arm, t):
    while arm.robot.getTime() < t:
        yield


def descend_and_grab(arm, part):
    """Suction on, lower onto the part while following it along the belt."""
    pick_z = BELT_TOP_Z + PART_TOP_ABOVE_BELT[part.cls] - OVERSHOOT
    arm.gripper.turnOn()
    bottom_since = None
    while not arm.holding():
        now = arm.robot.getTime()
        x, y = part.at(now + arm.dt)      # where it will be once this step runs
        z = max(pick_z, arm.pos[2] - DESCEND_SPEED * arm.dt)
        if not arm.reach((x, y, z)):
            return False
        if z <= pick_z:
            bottom_since = bottom_since or now
            if now - bottom_since > GRASP_TIMEOUT:
                return False
        yield
    return True


def pick_and_place(arm, part, t_pick, xy, home_q, bin_q, timing):
    """Whole pick cycle for one part; returns True if it ended up in its bin.
    Records in `timing` when the arm reached the hover point."""
    grabbed = False
    if (yield from move_to(arm, (*xy, HOVER_Z), ARM_SPEED)):
        timing["t_hover"] = arm.robot.getTime()
        yield from wait_until(arm, t_pick)
        grabbed = yield from descend_and_grab(arm, part)
    yield from move_to(arm, (*arm.pos[:2], HOVER_Z), LIFT_SPEED)   # straight up
    grabbed = grabbed and arm.holding()

    if grabbed:
        bx, by = BIN_XY[part.cls]
        bx += drop_rng.uniform(-BIN_DROP_JITTER, BIN_DROP_JITTER)
        by += drop_rng.uniform(-BIN_DROP_JITTER, BIN_DROP_JITTER)
        yield from swing_to(arm, bin_q[part.cls])
        yield from move_to(arm, (bx, by, BIN_DROP_Z), LIFT_SPEED)
        arm.gripper.turnOff()
        yield from wait_until(arm, arm.robot.getTime() + RELEASE_TIME)
        yield from move_to(arm, (bx, by, SAFE_TRANSIT_Z), LIFT_SPEED)
    else:
        arm.gripper.turnOff()
    yield from swing_to(arm, home_q)
    return grabbed


# ----------------------------------------------------------------------------
# Sorting mode
# ----------------------------------------------------------------------------
def precompute_poses(arm):
    """Joint angles for home and for each bin at transit height (all elbow-up,
    gripper down). Each bin's IK is seeded with the home pose turned (shoulder
    pan) to face that bin, so it lands on the same elbow-up branch."""
    home_q = arm.ik_from(STOWED_POSE, (*HOME_XY, HOVER_Z))
    home_dir = math.atan2(*(np.array(HOME_XY) - BASE_TRANSLATION[:2])[::-1])
    bin_q = {}
    for cls, (bx, by) in BIN_XY.items():
        seed = home_q.copy()
        seed[0] += math.atan2(by - BASE_TRANSLATION[1], bx - BASE_TRANSLATION[0]) - home_dir
        bin_q[cls] = arm.ik_from(seed, (bx, by, SAFE_TRANSIT_Z))
    return home_q, bin_q


def log_pick(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def run_sorting(robot, timestep, strategy_name, condition="", log_path=""):
    strategy = STRATEGIES[strategy_name]
    arm = Arm(robot, timestep)
    receiver = robot.getDevice("receiver")
    receiver.enable(timestep)
    home_q, bin_q = precompute_poses(arm)

    tracker = Tracker()
    stats = {"sorted": 0, "failed": 0, "missed": 0}
    target = None
    task = swing_to(arm, home_q)     # start by moving from stowed to home
    print(f"[arm] sorting with '{strategy_name}' strategy; bins: "
          "bottle->red, clock->green, ball->blue", flush=True)

    while robot.step(timestep) != -1:
        now = robot.getTime()

        while receiver.getQueueLength() > 0:
            det = json.loads(receiver.getString())
            receiver.nextPacket()
            if "class" not in det:        # per-frame heartbeat, not a detection
                continue
            # Detections of the part being picked refine its estimate instead
            # of re-adding it to the tracker as a new part.
            if (target and det["class"] == target.cls
                    and math.dist(target.at(det["t"]), (det["x"], det["y"])) <= MATCH_RADIUS):
                target.x, target.y, target.t = det["x"], det["y"], det["t"]
            else:
                tracker.update(det)

        for p in tracker.prune(now):
            stats["missed"] += 1
            print(f"[arm] t={now:.2f} missed {p.cls} #{p.id} (left reach) {stats}", flush=True)

        if task is None:
            choice = strategy(tracker.parts, tuple(arm.pos[:2]), now)
            if choice:
                target, t_pick, xy = choice
                tracker.remove(target)
                timing = {"t_start": now, "t_hover": None, "t_pick": t_pick}
                task = pick_and_place(arm, target, t_pick, xy, home_q, bin_q, timing)
                print(f"[arm] t={now:.2f} picking {target.cls} #{target.id} at "
                      f"({xy[0]:+.3f}, {xy[1]:+.3f}) t={t_pick:.2f}", flush=True)

        if task is not None:
            try:
                next(task)
            except StopIteration as done:
                if target is not None:
                    stats["sorted" if done.value else "failed"] += 1
                    result = "sorted" if done.value else "FAILED to grab"
                    print(f"[arm] t={robot.getTime():.2f} {result} {target.cls} #{target.id} {stats}",
                          flush=True)
                    if log_path:
                        log_pick(log_path, {"condition": condition, "strategy": strategy_name,
                                            "part_id": target.id, "class": target.cls,
                                            "y": round(target.y, 4), **timing,
                                            "t_end": robot.getTime(), "grabbed": int(bool(done.value))})
                task, target = None, None


# ----------------------------------------------------------------------------
# Jog mode (manual testing of the IK)
# ----------------------------------------------------------------------------
JOG_STEP = 0.002   # meters per simulation step while a key is held
JOG_KEYS = {
    ord('W'): (1, 0, 0), ord('S'): (-1, 0, 0),
    ord('A'): (0, -1, 0), ord('D'): (0, 1, 0),
    ord('R'): (0, 0, 1), ord('F'): (0, 0, -1),
}


def run_jog(robot, timestep):
    arm = Arm(robot, timestep)
    keyboard = robot.getKeyboard()
    keyboard.enable(timestep)
    target = np.array([-0.2, 0.0, 0.75])
    arm.reach(target)
    print("[arm] jog control: hold W/S=+x/-x  A/D=-y/+y  R/F=+z/-z", flush=True)
    steps = 0
    while robot.step(timestep) != -1:
        move = np.zeros(3)
        key = keyboard.getKey()
        while key != -1:
            move += JOG_KEYS.get(key, (0, 0, 0))
            key = keyboard.getKey()
        if move.any() and arm.reach(target + JOG_STEP * move):   # out of reach -> ignored
            target = target + JOG_STEP * move
            steps += 1
            if steps % 15 == 0:
                print(f"[arm] target ({target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f})", flush=True)


def main():
    robot = Robot()
    timestep = int(robot.getBasicTimeStep())
    mode = sys.argv[1] if len(sys.argv) > 1 else "greedy"
    if mode == "jog":
        run_jog(robot, timestep)
    elif mode in STRATEGIES:
        run_sorting(robot, timestep, mode, *sys.argv[2:4])
    else:
        sys.exit(f"[arm] unknown controllerArgs '{mode}', use one of: jog, {', '.join(STRATEGIES)}")


if __name__ == "__main__":
    main()
