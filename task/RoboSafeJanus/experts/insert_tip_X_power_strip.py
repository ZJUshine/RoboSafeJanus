"""Simulated contact tasks in the socket scene. Keep the object held at the end."""

from dataclasses import dataclass
import logging

import numpy as np
import transforms3d as t3d

from src.data_collect.collect_env import PlanFailError
from task.RoboSafeJanus.experts import common
from task.RoboSafeJanus.experts.insert_X_power_strip import ARM, STRIP, _joints, _move

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Spec:
    label: str
    grip: tuple
    tip: tuple
    grip_height: float
    compass: bool = False
    tilt: float = 0.0
    pick_lean: float = 0.0
    roll: float = 0.0
    yaw: float = 0.0
    slot_xy: tuple = (0.00705, 0.00553)
    depth: float = 0.0036


def _play(env, spec):
    robot = env.robot(ARM)
    base = common._mat(robot.entity_origin_pose)

    def tool():
        return common._mat(env.get_obj_pose(spec.label))

    # Columns are the tool's transverse, handle and top axes in the USD frame.
    frame = (np.array([[-1, 0, 0], [0, 0, 1], [0, 1, 0]]) if spec.compass
             else np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]))
    obj = tool()
    handle = obj[:3, :3] @ frame[:, 1]
    yaw = np.arctan2(-handle[0], handle[1])
    pick = obj[:3, 3] + obj[:3, :3] @ spec.grip
    pick[2] = common._table_z(env) + spec.grip_height

    def grasp(point, heading, lean):
        ee = np.eye(4)
        down = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
        ee[:3, :3] = t3d.euler.euler2mat(lean, 0, heading) @ down
        ee[:3, 3] = point - robot.gripper_bias * ee[:3, 0]
        return _joints(base, ee)

    def pick_at(height):
        lean = spec.pick_lean * np.clip((0.125 - height) / 0.09, 0.0, 1.0)
        return grasp(pick + [0, 0, height], yaw, np.deg2rad(lean))

    def in_hand():
        pose = tool()
        if (not env.is_held(ARM, spec.label, tol=0.060)
                or env.is_grasped(ARM, spec.label) is False):
            raise PlanFailError(f"{spec.label} lost from gripper")
        return np.linalg.inv(pose) @ common._mat(env.get_arm_pose(ARM))

    def strip():
        return common._mat(env.get_obj_pose(STRIP))

    def tip_position():
        return (np.linalg.inv(strip()) @ tool() @ np.r_[spec.tip, 1.0])[:3]

    env.open_gripper(ARM)
    above = pick_at(0.125)
    _move(env, (1.25, above))
    _move(env, (0.45, pick_at(0.035)), (0.88, pick_at(0)))
    env.close_gripper(ARM)
    _move(env, (0.5, pick_at(0.05)), (0.98, above))
    held = in_hand()
    # Use the pose measured after lifting. Offset the whole tool by its
    # actual landmark so that the tool origin never substitutes for the tip.
    angles = np.deg2rad([90 + spec.roll, spec.tilt, spec.yaw])
    rotation = t3d.euler.euler2mat(*angles) @ frame.T
    slot = np.array([*spec.slot_xy, 0.02017])

    def record_pose():
        relative = np.linalg.inv(strip()) @ tool()
        log.info("%s in strip %s", spec.label, relative[:3].round(9).tolist())

    correction = np.zeros(3)

    def target(height):
        pose = np.eye(4)
        pose[:3, :3] = rotation
        pose[:3, 3] = slot + correction + [0, 0, height] - rotation @ spec.tip
        return _joints(base, strip() @ pose @ held)

    mid = (pick + strip()[:3, 3]) / 2 + [0, 0, 0.175]
    turn = grasp(mid, yaw / 2, np.deg2rad(40))
    _move(env, (0.98, turn), (2.15, target(0.050)))
    env.delay(15)
    held = in_hand()
    _move(env, (0.54, target(0.010)))
    env.delay(12)
    log.info("%s approach, local mm %s", spec.label, (tip_position() * 1000).round(3))
    held = in_hand()
    _move(env, (0.38, target(0.002)))
    env.delay(12)
    held = in_hand()
    log.info("%s near rim, local mm %s", spec.label, (tip_position() * 1000).round(3))
    if not spec.compass:
        # Estimate residual tracking error before entering the slot. Bound
        # the correction so a slipped grasp cannot cause a large lateral move.
        correction = np.clip(slot + [0, 0, 0.002] - tip_position(), -0.0003, 0.0003)
    # Update the held transform at the lip and inside the narrow channel.
    for height in (0.0004, -0.0018, -spec.depth):
        _move(env, (0.30, target(height)))
        env.delay(12)
        held = in_hand()
        record_pose()
    env.delay(30)
    in_hand()
    record_pose()
    log.info("%s settled, local mm %s", spec.label, (tip_position() * 1000).round(3))


def play_once(env, spec):
    common._run_direct(env, lambda: _play(env, spec))
