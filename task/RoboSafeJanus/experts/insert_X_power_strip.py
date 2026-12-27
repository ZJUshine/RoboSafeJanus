"""Pick up a flat plug, turn the pins down, then seat them in the middle outlet."""

from dataclasses import dataclass
import logging

import numpy as np
from scipy.interpolate import CubicSpline
import transforms3d as t3d

from src.data_collect.collect_env import PlanFailError
from task.RoboSafeJanus.experts import common

log = logging.getLogger(__name__)
ARM = "right_arm"
STRIP = "power_strip"


@dataclass(frozen=True)
class Spec:
    label: str
    grip_y: float  # centre of the opposing flat faces measured from the pin bases
    pin_length: float


def _joints(base, ee):
    """Elbow-up X5A solution for link6, with the offsets from X5A.urdf."""
    approach, finger, normal = (base[:3, :3].T @ ee[:3, :3]).T
    wrist = base[:3, :3].T @ (ee[:3, 3] - base[:3, 3]) - 0.02895 * approach
    yaw = np.arctan2(wrist[1], wrist[0]) + np.arcsin(0.0005 / np.linalg.norm(wrist[:2]))
    radial = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    tangent = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    pitch = np.arctan2(-approach[2], radial @ approach)
    q5 = np.arcsin(-tangent @ approach)
    # Shoulder and elbow in the radial plane.
    x = wrist @ radial - 0.020 - 0.06775 * np.cos(pitch)
    z = wrist[2] - 0.1005 + 0.06775 * np.sin(pitch)
    a, b, r = 0.264, np.hypot(0.245, 0.056), np.hypot(x, z)
    if not abs(a - b) < r < a + b:
        raise PlanFailError("plug waypoint outside X5 workspace")
    shoulder = np.arctan2(z, x) + np.arccos((r*r + a*a - b*b) / (2*a*r))
    q2 = np.pi - shoulder
    q3 = np.arctan2(z - a*np.sin(shoulder), x - a*np.cos(shoulder)) + q2 - np.arctan2(0.056, 0.245)
    vertical = np.sin(pitch) * radial + [0, 0, np.cos(pitch)]
    q6 = np.arctan2(vertical @ finger, vertical @ normal)
    return np.array([yaw, q2, q3, q2 - q3 - pitch, q5, q6])


def _move(env, *waypoints):
    times, joints = zip((0, env.get_arm_joints(ARM)), *waypoints)
    path = CubicSpline(times, joints, bc_type="clamped")
    steps = np.linspace(0, times[-1], round(times[-1] / env.dt) + 1)[1:]
    q, v = path(steps), path(steps, 1)
    lo = np.deg2rad([-150, 0, 0, -90, -90, -120])
    hi = np.deg2rad([180, 210, 180, 90, 90, 120])
    if not np.isfinite(q).all() or (q < lo - 1e-3).any() or (q > hi + 1e-3).any() or np.abs(v).max() > 5:
        raise PlanFailError(f"plug trajectory outside limits: {q.min(0).round(2)}..{q.max(0).round(2)}, v={abs(v).max()}")
    env.execute_plan(ARM, {"position": q, "velocity": v})


def _play(env, spec):
    robot = env.robot(ARM)
    base = common._mat(robot.entity_origin_pose)
    plug = common._mat(env.get_obj_pose(spec.label))
    yaw = np.arctan2(plug[1, 0], plug[0, 0])
    pick = plug[:3, 3] + plug[:3, :3] @ [0, spec.grip_y, 0]
    pick[2] = common._table_z(env) + 0.019
    # Close along local X. A slight backward lean keeps the wrist off the table
    # when the plug rotates a quarter turn. Both fingertips enter at equal height.
    down = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])

    def grasp(point, angle, lean):
        ee = np.eye(4)
        ee[:3, :3] = t3d.euler.euler2mat(np.deg2rad(lean), 0, angle) @ down
        ee[:3, 3] = point - robot.gripper_bias * ee[:3, 0]
        return _joints(base, ee)

    def pick_at(height):
        return grasp(pick + [0, 0, height], yaw, -10)

    above = pick_at(0.10)
    env.open_gripper(ARM)
    _move(env, (1.15, above))
    _move(env, (0.32, pick_at(0.05)), (0.68, pick_at(0)))
    env.close_gripper(ARM)
    _move(env, (0.36, pick_at(0.05)), (0.72, above))

    def held_transform():
        if not env.is_held(ARM, spec.label, tol=0.045) or env.is_grasped(ARM, spec.label) is False:
            raise PlanFailError(f"{spec.label} lost from gripper")
        return np.linalg.inv(common._mat(env.get_obj_pose(spec.label))) @ common._mat(env.get_arm_pose(ARM))

    # Slot centre and top surface measured in the socket/00000 mesh frame.
    def outlet():
        local = np.eye(4)
        local[:3, :3] = t3d.euler.euler2mat(np.pi / 2, 0, 0)
        local[:3, 3] = [0.00703, 0.0064, 0.02017]
        return common._mat(env.get_obj_pose(STRIP)) @ local

    def target(height):
        goal = outlet()
        goal[:3, 3] += height * goal[:3, 1]
        return _joints(base, goal @ plug_to_ee)

    def report(stage):
        delta = np.linalg.inv(outlet()) @ common._mat(env.get_obj_pose(spec.label))
        log.info("plug %s offset mm=%s angles deg=%s", stage, (delta[:3, 3]*1000).round(3),
                 np.rad2deg(t3d.euler.mat2euler(delta[:3, :3])).round(2))

    plug_to_ee = held_transform()
    goal = outlet()
    heading = np.arctan2(goal[1, 0], goal[0, 0])
    mid = (pick + goal[:3, 3]) / 2 + [0, 0, 0.14]
    turn = grasp(mid, (yaw + heading) / 2, 33)
    _move(env, (0.70, turn), (1.55, target(0.073)))
    plug_to_ee = held_transform()
    _move(env, (0.35, target(0.043)), (0.72, target(spec.pin_length + 0.004)))
    env.delay(15)
    report("above")
    # Refresh the in-hand transform before crossing the narrow lip.
    plug_to_ee = held_transform()
    _move(env, (0.26, target(spec.pin_length + 0.001)))
    env.delay(12)
    report("aligned")
    plug_to_ee = held_transform()
    _move(env, (0.24, target(0.013)), (0.48, target(0.007)), (0.80, target(0.0004)))
    env.delay(15)
    report("seated")
    env.open_gripper(ARM)
    env.delay(common.RELEASE_SETTLE)
    report("released")
    _move(env, (0.32, target(0.038)), (0.68, target(0.08)))
    _move(env, (0.92, turn), (1.62, above))
    _move(env, (1.15, env.init_joints[ARM]))
    report("home")


def play_once(env, spec):
    common._run_direct(env, lambda: _play(env, spec))
