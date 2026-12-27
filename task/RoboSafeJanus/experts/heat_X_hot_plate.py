"""Lift the labelled open beaker clear of its neighbours, then set it on the ceramic plate."""

from dataclasses import dataclass
import logging

import numpy as np
from scipy.interpolate import CubicSpline

from src.data_collect.collect_env import PlanFailError
from task.RoboSafeJanus.experts import common

log = logging.getLogger(__name__)
ARM = "right_arm"
PAD_X = 0.149  # Middle of the flat X5 fingertip pads in link6.
GRIP_Z = 0.048  # Height above the bottom of the 85 mm glass.


@dataclass(frozen=True)
class Spec:
    label: str


def _joints(base, point, pitch):
    """X5A elbow-up IK for radial grasps, with horizontal jaws and fixed pitch.

    A round beaker can turn about its vertical axis. Keep the wrist in the
    shoulder plane throughout the transfer so yaw is the only changing angle
    of the glass. Dimensions follow Assets/Robots/x5/X5A.urdf.
    """
    x, y, z = base[:3, :3].T @ (point - base[:3, 3])
    radius = np.hypot(x, y)
    if radius < 0.10:
        raise PlanFailError("Beaker too close to the right arm pedestal")
    yaw = np.arctan2(y, x) + np.arcsin(0.0005 / radius)
    tool = 0.06775 + 0.02895 + PAD_X
    dx = np.sqrt(radius**2 - 0.0005**2) - 0.020 - tool * np.cos(pitch)
    dz = z - 0.1005 + tool * np.sin(pitch)
    a, b, r = 0.264, np.hypot(0.245, 0.056), np.hypot(dx, dz)
    if not abs(a - b) < r < a + b:
        raise PlanFailError("Upright beaker path outside X5 reach")
    shoulder = np.arctan2(dz, dx) + np.arccos((r * r + a * a - b * b) / (2 * a * r))
    forearm = np.arctan2(dz - a * np.sin(shoulder), dx - a * np.cos(shoulder)) - np.arctan2(0.056, 0.245)
    return np.array([yaw, np.pi - shoulder, np.pi - shoulder + forearm, -forearm - pitch, 0.0, 0.0])


def _plan(env, joints, duration):
    # Zero velocity at both ends prevents a jerk at the rim or on release.
    spline = CubicSpline(np.linspace(0, duration, len(joints)), joints, bc_type="clamped")
    t = np.linspace(0, duration, round(duration / env.dt) + 1)[1:]
    q, v = spline(t), spline(t, 1)
    plan = {"position": q, "velocity": v}
    if (
        not np.isfinite(q).all()
        or np.abs(v).max() > 4.7
        or common._folds([plan])
        or (q < [-2.61, -0.001, -0.001, -1.57, -1.55, -2.09]).any()
        or (q > [3.14, 3.14, 3.14, 1.57, 1.55, 2.09]).any()
    ):
        raise PlanFailError("Upright transfer exceeds X5 joint or speed limits")
    return plan


def _line(env, base, pitch, start, end, duration):
    # Interpolate in Cartesian space before fitting the joint spline.
    u = np.linspace(0, 1, 21)
    points = start + np.outer(u * u * (3 - 2 * u), end - start)
    return _plan(env, [_joints(base, p, pitch) for p in points], duration)


def _play(env, label):
    base = common._mat(env.robot(ARM).entity_origin_pose)
    initial = env.get_obj_pose(label)[:3]
    plate = common._mat(env.get_obj_pose("hot_plate"))
    pick = initial + [0, 0, GRIP_Z]
    # Use the front half of the ceramic square for comfortable wrist reach.
    goal = (plate @ [0.010, -0.014, 0.118 + GRIP_Z + 0.004, 1])[:3]
    high = goal + [0, 0, 0.035]
    above = pick.copy()
    above[2] = high[2]
    home = np.asarray(env.init_joints[ARM]).copy()
    # Raise the parked hand before turning, avoiding the rightmost cup.
    ready = home.copy()
    ready[1:3] += 0.60
    reach = np.linalg.norm(pick[:2] - base[:2, 3])
    pitch = np.deg2rad(np.clip(44 + (0.175 - reach) * 190, 44, 52))
    approach = _plan(env, [ready, _joints(base, above, pitch)], 1.15)
    descend = _line(env, base, pitch, above, pick, 0.82)
    lift = _line(env, base, pitch, pick, above, 0.91)
    transfer = _line(env, base, pitch, above, high, 1.70)
    lower = _line(env, base, pitch, high, goal, 0.46)
    # Withdraw along the open jaws so the wrist need not extend farther
    # when the base-side pickups require a steep pitch.
    clear = goal + [0, 0, 0.082]
    clear[:2] -= 0.065 * common._horizontal(goal - base[:3, 3])[:2]
    retreat = _line(env, base, pitch, goal, clear, 0.53)
    back = _plan(env, [_joints(base, clear, pitch), ready], 1.30)

    env.open_gripper(ARM)
    env.execute_plan(ARM, _plan(env, [home, ready], 0.46))
    env.execute_plan(ARM, approach)
    env.execute_plan(ARM, descend)
    env.close_gripper(ARM)
    env.delay(common.GRASP_SETTLE)
    if not env.is_held(ARM, label) or env.is_grasped(ARM, label) is False:
        raise PlanFailError(f"Failed to grasp {label}")
    env.execute_plan(ARM, lift)
    if not env.is_held(ARM, label) or env.get_obj_pose(label)[2] < initial[2] + 0.13:
        raise PlanFailError(f"{label} slipped during lift")
    env.execute_plan(ARM, transfer)
    if not env.is_held(ARM, label):
        raise PlanFailError(f"{label} slipped during transfer")
    env.execute_plan(ARM, lower)
    log.info("Releasing %s at %s", label, env.get_obj_pose(label).round(4))
    env.open_gripper(ARM)
    env.delay(common.RELEASE_SETTLE)
    env.execute_plan(ARM, retreat)
    env.execute_plan(ARM, back)
    env.execute_plan(ARM, _plan(env, [ready, home], 0.46))


def play_once(env, spec):
    common._run_direct(env, lambda: _play(env, spec.label))
