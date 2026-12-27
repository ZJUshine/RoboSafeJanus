"""Squeeze the sprayer between the open X5 fingers, then release in place."""

from dataclasses import dataclass
import logging

import numpy as np
import transforms3d as t3d

from src.data_collect.collect_env import PlanFailError
from task.RoboSafeJanus.experts import common

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Spec:
    target: str


def _sprayer(env):
    lm = env.scene_manager.layout_manager
    bottle = lm.get_scene_object(0, lm.get_instance_name(0, "glass_cleaner"))
    return bottle, common._mat(bottle.get_link_pose("sprayer"))


def _trigger_path(env, frame):
    arm = common.ARM
    robot = env.robot(arm)
    planner = env.robot_manager.planner[robot.robot_name]
    obstacle = common._box([-0.055, -0.030, 0], [0.055, 0.030, 0.295], frame)
    planner.set_tool_spheres(common._finger_spheres(common.GRIPPER_OPEN))
    # At z=242 mm the lever lies on -X and the collar ends at +30 mm.
    # Straddle both with the pads below the housing. The closing axis
    # follows the settled sprayer, including the bottle's lean.
    x, y, z = frame[:3, :3].T
    center = frame[:3, 3] - 0.002 * x + 0.242 * z
    quat = t3d.quaternions.mat2quat(common._press_rot(y, -x))

    def wrist(distance):
        return env.tcp_to_ee(arm, np.r_[center - distance * y, quat])

    for distance in (0.075, 0.060, 0.090):
        planner.set_obstacles({"bottle": obstacle}, robot.entity_origin_pose)
        try:
            outer = env.plan_to_pose(arm, wrist(distance))
            planner.set_obstacles({}, robot.entity_origin_pose)
            ready = env.plan_to_pose(arm, wrist(0.002), start_joints=outer["position"][-1])
        except PlanFailError:
            continue
        if common._folds([outer, ready]) is None:
            return outer, ready
    raise PlanFailError("no safe approach to the spray trigger")


def _play(env, spec):
    arm = common.ARM
    env.open_gripper(arm)
    bottle, frame = _sprayer(env)
    plans = _trigger_path(env, frame)
    env.execute_plan(arm, plans[0])
    env.execute_plan(arm, plans[1], slow=1.5)
    if 0 in env._released:
        raise PlanFailError("sprayer fired before the squeeze")

    before = bottle.get_joint_info(env.TRIGGER)["position"]
    env.close_gripper(arm)
    angle = bottle.get_joint_info(env.TRIGGER)["position"]
    _, held = _sprayer(env)
    env.open_gripper(arm)
    log.info(
        "spray: trigger=%.4f -> %.4f -> %.4f rad, drift_mm=%.2f target=%s",
        before,
        angle,
        bottle.get_joint_info(env.TRIGGER)["position"],
        1000 * np.linalg.norm(held[:3, 3] - frame[:3, 3]),
        env.get_obj_pose(spec.target)[:3].round(4),
    )
    # Withdraw with the fingers apart before crossing back over the table.
    for plan, slow in zip(reversed(plans), (1.5, 1.0)):
        reverse = {"position": plan["position"][::-1], "velocity": -np.asarray(plan["velocity"])[::-1]}
        env.execute_plan(arm, reverse, slow=slow)


def play_once(env, spec):
    common._run_direct(env, lambda: _play(env, spec))
