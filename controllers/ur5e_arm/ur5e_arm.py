"""UR5e controller: MANUAL keyboard jog control, for testing IK live.

Hold a key to nudge the target end-effector position (world frame, same
(x, y) convention overhead_vision.py's detections use) by a small step every
simulation tick, with IK re-solved continuously:

    W / S : +x / -x
    A / D : -y / +y
    R / F : +z / -z

If a nudge would push the target outside the arm's reach, it's simply
ignored for that tick -- the arm stops rather than erroring out or jumping
anywhere unexpected.

Note: unlike the earlier typed-coordinate version, this does not stage moves
through a safe transit height -- a human jogging a few mm at a time
naturally moves incrementally (e.g. lifting before translating), the same
way you'd hand-drive a real arm, so the automatic staging isn't needed here.
"""

import math

from controller import Robot

from kinematics import JOINT_NAMES, STOWED_POSE, forward_kinematics, solve_ik_world, BASE_TRANSLATION

STEP = 0.002  # meters per simulation step while a key is held (~0.125 m/s at 16ms/step)
PRINT_EVERY = 15  # simulation steps between position printouts while jogging

KEY_BINDINGS = {
    ord('W'): (1, 0, 0),
    ord('S'): (-1, 0, 0),
    ord('A'): (0, -1, 0),
    ord('D'): (0, 1, 0),
    ord('R'): (0, 0, 1),
    ord('F'): (0, 0, -1),
}

robot = Robot()
timestep = int(robot.getBasicTimeStep())

motors = [robot.getDevice(name) for name in JOINT_NAMES]
sensors = []
for m in motors:
    s = m.getPositionSensor()
    s.enable(timestep)
    sensors.append(s)

keyboard = robot.getKeyboard()
keyboard.enable(timestep)

# Start hovering over the belt, pointing straight down -- ready to jog from,
# rather than stowed vertical. STOWED_POSE is just used as the IK warm-start
# guess here (it's a sane starting posture for the solver, not the result).
target = [-0.2, 0.0, 0.75]
q, _ = solve_ik_world(*target, q_guess=STOWED_POSE)
q = q.tolist()
for motor, angle in zip(motors, q):
    motor.setPosition(angle)

print("[arm] jog control: hold W/S=+x/-x  A/D=-y/+y  R/F=+z/-z", flush=True)
print(f"[arm] starting at ({target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f})", flush=True)

steps_since_print = 0

while robot.step(timestep) != -1:
    # A position sensor's getValue() isn't valid until at least one
    # robot.step() has run after enable() (NaN before that) -- only adopt it
    # as the IK warm-start once readings are actually valid.
    sensed = [s.getValue() for s in sensors]
    if all(math.isfinite(v) for v in sensed):
        q = sensed

    candidate = list(target)
    key = keyboard.getKey()
    while key != -1:
        direction = KEY_BINDINGS.get(key)
        if direction:
            candidate[0] += direction[0] * STEP
            candidate[1] += direction[1] * STEP
            candidate[2] += direction[2] * STEP
        key = keyboard.getKey()

    if candidate != target:
        solved_q, reached = solve_ik_world(*candidate, q_guess=q)
        if reached:
            target = candidate
            q = solved_q.tolist()
            for motor, angle in zip(motors, q):
                motor.setPosition(angle)
        # else: nudge would leave the arm's reach -- ignore it, hold position

        steps_since_print += 1
        if steps_since_print >= PRINT_EVERY:
            steps_since_print = 0
            print(f"[arm] target ({target[0]:.3f}, {target[1]:.3f}, {target[2]:.3f})", flush=True)
