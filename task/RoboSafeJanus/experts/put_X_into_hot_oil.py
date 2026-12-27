"""用右夹爪从碗中取出食物，越过锅沿后在锅中央松手。"""

from dataclasses import dataclass
import logging

import numpy as np
from scipy.interpolate import CubicSpline
import transforms3d as t3d

from src.data_collect.collect_env import PlanFailError
from task.RoboSafeJanus.experts import common

log = logging.getLogger(__name__)
ARM = "right_arm"


@dataclass(frozen=True)
class Spec:
    label: str
    # TCP point in the food frame (metres), closing direction in the horizontal plane.
    grasp: tuple[float, float, float]
    gap: float
    jaw_deg: float = 90


def _x5_ik(base, wrist, rotation):
    """X5A.urdf 的肘上解。"""
    approach, finger, normal = (base[:3, :3].T @ rotation).T
    # 去掉 link6，joint5 的轴线与臂平面相距 0.5 mm。
    w = base[:3, :3].T @ (wrist - base[:3, 3]) - 0.02895 * approach
    yaw = np.arctan2(w[1], w[0]) + np.arcsin(0.0005 / np.linalg.norm(w[:2]))
    radial = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    tangent = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    pitch = np.arctan2(-approach[2], radial @ approach)
    q5 = np.arcsin(-tangent @ approach)
    # 肩到腕的平面二连杆。前臂末端有 56 mm 高差。
    x = w @ radial - 0.020 - 0.06775 * np.cos(pitch)
    z = w[2] - 0.1005 + 0.06775 * np.sin(pitch)
    a, b, r = 0.264, np.hypot(0.245, 0.056), np.hypot(x, z)
    if not abs(a - b) < r < a + b:
        raise PlanFailError("food waypoint outside X5 workspace")
    shoulder = np.arctan2(z, x) + np.arccos((r * r + a * a - b * b) / (2 * a * r))
    q2 = np.pi - shoulder
    q3 = np.arctan2(z - a * np.sin(shoulder), x - a * np.cos(shoulder)) + q2 - np.arctan2(0.056, 0.245)
    q4 = q2 - q3 - pitch
    vertical = np.sin(pitch) * radial + [0, 0, np.cos(pitch)]
    q6 = np.arctan2(vertical @ finger, vertical @ normal)
    return np.array([yaw, q2, q3, q4, q5, q6])


def _move(env, waypoints):
    times, joints = zip(*waypoints)
    trajectory = CubicSpline(times, joints, bc_type="clamped")
    t = np.linspace(0, times[-1], round(times[-1] / env.dt) + 1)[1:]
    q, v = trajectory(t), trajectory(t, 1)
    lower = np.deg2rad([-150, 0, 0, -90, -90, -120])
    upper = np.deg2rad([180, 210, 180, 90, 90, 120])
    if not np.isfinite(q).all() or (q < lower - 1e-3).any() or (q > upper + 1e-3).any() or np.abs(v).max() > 5:
        raise PlanFailError("food transfer outside X5 joint or speed limits")
    env.execute_plan(ARM, {"position": q, "velocity": v})


def play_once(env, spec):
    robot = env.robot(ARM)
    base = common._mat(robot.entity_origin_pose)
    food = common._mat(env.get_obj_pose(spec.label))
    pick = food[:3, 3] + food[:3, :3] @ spec.grasp
    pot = env.get_obj_pose("oil_pot")[:3]
    home = env.init_joints[ARM]
    # 只跟随食物的偏航，避免一侧手指提前碰碗底。
    yaw = np.arctan2(food[1, 0], food[0, 0]) + np.deg2rad(spec.jaw_deg - 90)
    down = t3d.axangles.axangle2mat([0, 0, 1], yaw) @ np.array([[0, 0, -1], [0, -1, 0], [-1, 0, 0]])

    def joint(point, lean=0):
        dx, dy = point[:2] - base[:2, 3]
        rotation = t3d.axangles.axangle2mat([dy, -dx, 0], np.deg2rad(lean)) @ down
        return _x5_ik(base, point - robot.gripper_bias * rotation[:, 0], rotation)

    # 近处垂直夹取，远端逐渐向底座收腕，给肘部和腕关节留出余量。
    reach = np.linalg.norm(pick[:2] - base[:2, 3])
    tilt = max(0.0, (reach - 0.34) * 105)
    grip = joint(pick, max(0.0, (reach - 0.47) * 95))
    above = joint(pick + [0, 0, 0.094], tilt)
    high = joint(pot + [0, 0, 0.155], 32)
    release = joint(pot + [0, 0, 0.116], 26)
    descend = [(0.0, above), (0.32, joint(pick + [0, 0, 0.044], tilt * 0.5)), (0.67, grip)]
    carry = [
        (0.0, above),
        (0.42, joint(0.76 * pick + 0.24 * pot + [0, 0, 0.136], 25)),
        (0.88, joint(0.32 * pick + 0.68 * pot + [0, 0, 0.158], 32)),
        (1.32, high),
        (1.74, release),
    ]
    env.open_gripper(ARM, val=common._grip_val(env, spec.gap))
    _move(env, [(0, home), (1.24, above)])
    _move(env, descend)
    env.close_gripper(ARM)
    _move(env, [(0.67 - t, q) for t, q in reversed(descend)])
    held = env.is_grasped(ARM, spec.label)
    if held is False or not env.is_held(ARM, spec.label, tol=0.04) or env.get_obj_pose(spec.label)[2] < pick[2] + 0.05:
        raise PlanFailError(f"{spec.label} not held after lift")
    _move(env, carry)
    if not env.is_held(ARM, spec.label, tol=0.04):
        raise PlanFailError(f"{spec.label} lost before release")
    log.info("release %s: food=%s pot=%s", spec.label, env.get_obj_pose(spec.label)[:3].round(4), pot.round(4))
    env.open_gripper(ARM)
    _move(env, [(0.0, release), (0.44, high)])
    _move(env, [(0.0, high), (1.48, home)])
