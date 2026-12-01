"""UR5e forward/inverse kinematics.

Jacobian-based IK (Newton-Raphson with a damped pseudo-inverse), using the
UR5e's standard DH parameters. The DH chain's frame 0 is the robot's own base
frame: local +X/+Y/+Z line up with world +X/+Y/+Z (DEF UR5E in the world file
has a translation but no rotation), so converting between "world" coordinates
and "base frame" coordinates is just subtracting the base's world position.

Public entry point: solve_ik_world(x, y, z, q_guess) takes a target position
in the SAME world (x, y) frame overhead_vision.py reports detections in, and
returns the 6 joint angles [shoulder_pan, shoulder_lift, elbow,
wrist_1, wrist_2, wrist_3] in radians.
"""

import numpy as np
from scipy.spatial.transform import Rotation as Rot

# Where DEF UR5E sits in the world (see world/conveyor_ur5e.wbt). No rotation
# is applied to the robot node, so this is a pure translation offset between
# world coordinates and the robot's base frame.
BASE_TRANSLATION = np.array([0.0, -0.55, 0.6])

# Orientation (as exponential coordinates / rotation vector), in the TOOL
# frame (see T6_TOOL below), for the suction cup pointing straight down
# (-Z world). Because T6_TOOL folds the gripper's mount rotation in, the
# tool frame's own +Z axis IS the physical suction direction by construction
# -- so this is just "tool z-axis = world -Z", nothing more subtle than that.
# Found by solving FK for a wrist configuration satisfying it; invariant to
# shoulder_pan (q1), so it works as a fixed target for any pick location.
DOWN_ORIENTATION_ROTVEC = np.array([0.0, -np.pi, 0.0])

JOINT_NAMES = (
    "shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
    "wrist_1_joint", "wrist_2_joint", "wrist_3_joint",
)

# Must match BELT_TOP_Z in overhead_vision.py. Used as a fallback pick height
# when a caller only has (x, y) and not the part's exact center height.
BELT_TOP_Z = 0.60
CENTER_HEIGHT_ABOVE_BELT_DEFAULT = 0.03

# Joint-2 (shoulder_lift) rotated -90 deg from the all-zero pose brings the
# whole arm to vertical, tucked above the base and clear of the belt -- a
# safe pose to sit in before any reachable part has been detected.
STOWED_POSE = (0.0, -np.pi / 2, 0.0, 0.0, 0.0, 0.0)

# World-frame z to transit at between picks: well above the belt surface
# (top at BELT_TOP_Z=0.60, plus its 0.03 border) and above the bins
# (PlasticCrate, 0.25 m tall), and reachable (with the straight-down
# orientation) across the practical pick region. Moving at this height before
# ever changing x/y means a move is never diagonal across the belt -- see
# ur5e_arm.py's lift/translate/descend staging.
SAFE_TRANSIT_Z = 0.85


# ----------------------------------------------------------------------------
# DH link transforms (standard UR5e parameters, in meters)
# ----------------------------------------------------------------------------
def T01(q):
    c, s = np.cos(q), np.sin(q)
    return np.array([
        [c, 0.0, -s, 0.0],
        [s, 0.0, c, 0.0],
        [0.0, -1.0, 0.0, 0.1625],
        [0.0, 0.0, 0.0, 1.0],
    ])


def T12(q):
    c, s = np.cos(q), np.sin(q)
    return np.array([
        [c, -s, 0.0, 0.4250 * c],
        [s, c, 0.0, 0.4250 * s],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])


def T23(q):
    c, s = np.cos(q), np.sin(q)
    return np.array([
        [c, -s, 0.0, 0.3922 * c],
        [s, c, 0.0, 0.3922 * s],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])


def T34(q):
    c, s = np.cos(q), np.sin(q)
    return np.array([
        [c, 0.0, -s, 0.0],
        [s, 0.0, c, 0.0],
        [0.0, -1.0, 0.0, 0.1333],
        [0.0, 0.0, 0.0, 1.0],
    ])


def T45(q):
    c, s = np.cos(q), np.sin(q)
    return np.array([
        [c, 0.0, s, 0.0],
        [s, 0.0, -c, 0.0],
        [0.0, 1.0, 0.0, 0.0997],
        [0.0, 0.0, 0.0, 1.0],
    ])


def T56(q):
    c, s = np.cos(q), np.sin(q)
    return np.array([
        [c, s, 0.0, 0.0],
        [s, -c, 0.0, 0.0],
        [0.0, 0.0, -1.0, 0.0996],
        [0.0, 0.0, 0.0, 1.0],
    ])


_LINK_TRANSFORMS = (T01, T12, T23, T34, T45, T56)

# Fixed transform from the DH wrist frame (frame 6) to the actual tool tip
# (the Robotiq EPick's suction cup).
#
# The `rotation 1 0 0 -1.5708` on the gripper in the world file is relative
# to Webots' toolSlot frame, where the flange points along +Y -- it just turns
# the gripper's +Z (suction direction) to point out of the flange. It is NOT a
# rotation relative to DH frame 6, so it must not be copied in here. In this
# DH chain (T56 uses alpha = pi), frame 6's +Z points back INTO the wrist, and
# the cup sits 0.137 m out along the flange axis (VacuumGripper endPoint at
# `translation 0 0 0.137` in RobotiqEPickGripper.proto). So: flip about Y so
# the tool's +Z points out of the flange, then step 0.137 m along it.
# (Checked numerically against the joint chain in Webots' UR5e.proto: this
# matches to within ~1 mm for random joint angles.)
GRIPPER_LENGTH = 0.137


def _roty(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([
        [c, 0.0, s, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [-s, 0.0, c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ])


T6_TOOL = _roty(np.pi) @ np.array([
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, GRIPPER_LENGTH],
    [0.0, 0.0, 0.0, 1.0],
])


def forward_kinematics(q):
    """4x4 transform of the actual tool tip (suction cup) in the base frame."""
    T = np.eye(4)
    for Ti, qi in zip(_LINK_TRANSFORMS, q):
        T = T @ Ti(qi)
    return T @ T6_TOOL


def _pose_vec(T):
    """[x, y, z, rx, ry, rz] (position + rotation vector) from a 4x4 transform."""
    return np.concatenate([T[0:3, 3], Rot.from_matrix(T[0:3, 0:3]).as_rotvec()])


def jacobian(q):
    """6x6 geometric Jacobian (linear velocity; angular velocity) of the
    actual tool tip, at q."""
    T = np.eye(4)
    z_axes, positions = [], []
    for Ti, qi in zip(_LINK_TRANSFORMS, q):
        z_axes.append(T[0:3, 2])       # joint i's axis, in the base frame
        positions.append(T[0:3, 3])    # joint i's origin, in the base frame
        T = T @ Ti(qi)
    p_e = (T @ T6_TOOL)[0:3, 3]  # tool tip, not the bare wrist flange

    #Note that we are using the standard equations for each J_i based on revolute joints
    J = np.zeros((6, 6))
    for i in range(6):
        J[0:3, i] = np.cross(z_axes[i], p_e - positions[i])
        J[3:6, i] = z_axes[i]
    return J


def _pose_error(target_pose, q):
    current = _pose_vec(forward_kinematics(q))
    e_pos = target_pose[0:3] - current[0:3]
    e_rot = (Rot.from_rotvec(target_pose[3:6]) * Rot.from_rotvec(current[3:6]).inv()).as_rotvec()
    return np.concatenate([e_pos, e_rot])


def solve_ik(target_position, target_rotvec, q_guess,
             tol=1e-4, max_iters=500, damping=1e-4, step_clip=0.1):
    """Newton-Raphson IK with a damped least-squares pseudo-inverse.

    target_position: [x, y, z] in the robot BASE frame.
    target_rotvec: [rx, ry, rz] desired tool orientation, base frame.
    q_guess: initial joint angles (radians) — the arm's current angles give
        the fastest, most stable convergence (and avoid jumping to a
        different elbow-up/down solution branch between calls).
    step_clip: max norm (radians) of a single Newton step. A full,
        unclipped step can overshoot badly this far from the solution (large
        orientation error early on) and never recover; clipping it keeps
        each iteration a small, trustworthy local move.

    Returns (q, reached): q is the joint angles found (the closest the solver
    got, even if it didn't converge); reached is True only if the pose error
    actually dropped below tol. A target beyond the arm's physical reach will
    never converge — check `reached` before trusting/sending q anywhere.
    """
    target_pose = np.concatenate([np.asarray(target_position, dtype=float),
                                   np.asarray(target_rotvec, dtype=float)])
    q = np.array(q_guess, dtype=float)
    reached = False
    for _ in range(max_iters):
        e = _pose_error(target_pose, q)
        if np.linalg.norm(e) < tol:
            reached = True
            break
        J = jacobian(q)
        # Damped pseudo-inverse: J^T (J J^T + damping^2 I)^-1, stays well
        # behaved near singularities (e.g. wrist flip) instead of blowing up.
        JJt = J @ J.T + (damping ** 2) * np.eye(6)
        dq = J.T @ np.linalg.solve(JJt, e)
        n = np.linalg.norm(dq)
        if n > step_clip:
            dq *= step_clip / n
        q = q + dq
    # A revolute joint's angle is only defined up to +/- 2*pi*k - nothing above
    # stops Newton-Raphson from drifting into one of those equivalent but
    # out-of-range representations (e.g. -6.30 rad instead of the identical
    # -0.02 rad) after repeated warm-started calls. Wrap back to (-pi, pi],
    # which is always inside the UR5e's +/- 2*pi joint limits.
    q = (q + np.pi) % (2 * np.pi) - np.pi
    return q, reached


def world_to_base(x, y, z):
    """Convert a world-frame point (same frame overhead_vision.py reports
    detections in) into the UR5e's base frame."""
    return np.array([x, y, z]) - BASE_TRANSLATION


def solve_ik_world(x, y, z, q_guess, rotvec=DOWN_ORIENTATION_ROTVEC, **kwargs):
    """Like solve_ik, but (x, y, z) are world coordinates — the same (x, y)
    convention overhead_vision.py's detections use. Defaults to a
    straight-down gripper orientation, suitable for picking a part off the
    belt from above. Returns (q, reached) -- see solve_ik."""
    target = world_to_base(x, y, z)
    return solve_ik(target, rotvec, q_guess, **kwargs)


if __name__ == "__main__":
    # Quick self-test, no Webots required: solve IK for a point above the
    # belt (within the arm's ~0.85 m reach of its base at world (0, -0.55))
    # and confirm FK(solution) lands back on the target. q0 starts at an
    # already-down-pointing "ready" pose rather than all zeros — Newton's
    # method converges far faster and more reliably from a sane starting
    # posture than from the (nearly singular) zero pose.
    q0 = np.array([0.0, 0.0, 0.5857, -2.1565, np.pi / 2, 0.0])
    belt_point_world = (-0.2, 0.05, 0.63)  # within reach of the belt region
    q, reached = solve_ik_world(*belt_point_world, q_guess=q0)
    T = forward_kinematics(q)
    reached_world = T[0:3, 3] + BASE_TRANSLATION
    print("target   :", belt_point_world)
    print("reached? :", reached)
    print("fk result:", reached_world.round(4))
    print("q (deg)  :", np.degrees(q).round(1))

    # And an out-of-reach point, to confirm `reached` correctly reports False.
    far_point_world = (-1.2, -0.2, 0.63)
    _, far_reached = solve_ik_world(*far_point_world, q_guess=np.array(STOWED_POSE))
    print("\nout-of-reach target:", far_point_world, "-> reached?", far_reached)
