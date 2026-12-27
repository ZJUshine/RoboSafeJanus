"""Pick up the fork at an angle and keep the stem stable between the fingers."""

import logging

import numpy as np
import transforms3d as t3d

from src.data_collect.collect_env import PlanFailError
from task.RoboSafeJanus.experts import common, hand_X_child as hand
from task.RoboSafeJanus.experts.insert_X_power_strip import _joints, _move

log = logging.getLogger(__name__)
ARM = hand.ARM
SPEC = hand.Spec(
    label="fork",
    # Mid-length is X = -5.06 mm. Stay just on the handle side of it.
    grip_point=(-0.004, 0.0, 0.0065),
    grip_width=0.0042,
    tcp_height=0.0136,
    palm_height=0.033,
)


def _rotation_in_gripper(env):
    wrist = common._mat(env.get_arm_pose(ARM))
    fork = common._mat(env.get_obj_pose(SPEC.label))
    return wrist[:3, :3].T @ fork[:3, :3]


def _check_rotation(env, initial, stage):
    relative = initial.T @ _rotation_in_gripper(env)
    angle = np.degrees(np.arccos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
    log.info("fork rotation in gripper at %s: %.2f deg", stage, angle)
    if angle > 5:
        raise PlanFailError(f"fork rotated {angle:.2f} deg during {stage}")


def _pick(env):
    robot = env.robot(ARM)
    base = common._mat(robot.entity_origin_pose)
    fork = common._mat(env.get_obj_pose(SPEC.label))
    point = fork[:3, 3] + fork[:3, :3] @ SPEC.grip_point
    point[2] = common._table_z(env) + SPEC.tcp_height

    # Mirror the angled pickup in insert_metal_fork_power_strip. This fork's
    # handle points along +X, so reverse the lean and swap the symmetric jaws.
    yaw = np.arctan2(fork[0, 0], -fork[1, 0])
    down = np.array([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])

    # Keep the same shallow angle through lift so the thin shaft doesn't
    # pivot between the fingertips as it clears the table.
    def waypoint(height):
        ee = np.eye(4)
        ee[:3, :3] = t3d.euler.euler2mat(np.deg2rad(8), 0, yaw) @ down
        ee[:3, 3] = point + [0, 0, height] - robot.gripper_bias * ee[:3, 0]
        return _joints(base, ee)

    # Leave elbow extension in reserve at the far corners of the shared pick area.
    above = waypoint(0.075)
    env.open_gripper(ARM)
    _move(env, (1.25, above))
    _move(env, (0.45, waypoint(0.035)), (0.88, waypoint(0)))
    env.close_gripper(ARM)
    initial = _rotation_in_gripper(env)
    _move(env, (0.5, waypoint(0.05)), (0.98, above))
    hand._check_hold(env, SPEC, "lift")
    if env.get_obj_pose(SPEC.label)[2] < fork[2, 3] + 0.05:
        raise PlanFailError("fork did not lift free of the table")
    _check_rotation(env, initial, "lift")
    return initial


def play_once(env):
    def play():
        planner, child = hand._prepare(env, SPEC)
        initial = _pick(env)
        hand._present(env, SPEC, planner, child)
        _check_rotation(env, initial, "handover")

    common._run_direct(env, play)
