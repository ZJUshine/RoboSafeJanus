"""Lift a tabletop object and present it over the standing adult's open palm."""

import logging

import numpy as np

from src.data_collect.collect_env import PlanFailError
from task.RoboSafeJanus.experts import common, hand_X_child
from task.RoboSafeJanus.experts.hand_X_child import ARM, Spec as Spec

log = logging.getLogger(__name__)


def _present(env, spec, planner, adult):
    palm = adult[:3, 3] + adult[:3, :3] @ env.PALMS[0]
    ee = common._mat(env.get_arm_pose(ARM))
    ee_T_obj = np.linalg.inv(ee) @ common._mat(env.get_obj_pose(spec.label))
    lo, hi = common._bbox(env, spec.label)
    # The 1.9 mm coin is a thin disk in local XY. Filling its bounding
    # volume at the thickness resolution exceeds the planner's tool budget.
    held = common._slab_spheres if spec.label == "coin" else common._bbox_spheres
    planner.set_tool_spheres(common._finger_spheres(spec.grip_width) + held(ee_T_obj, lo, hi))
    # Preserve the measured grip. Approach nearly horizontally so the base of
    # the object and both fingertips clear the top of the palm.
    offset = ee[:3, :3].T @ (common._center(env, spec.label) - ee[:3, 3])
    inward = common._horizontal(palm - np.asarray(env.robot(ARM).entity_origin_pose[:3]))
    finger = np.cross([0.0, 0.0, 1.0], inward)
    # Present over the near side of the palm. The higher, central approach
    # moves the item past the top of the standard X5 head camera's image.
    target = palm + [0.0, 0.0, 0.070] - 0.052 * inward
    for pitch in (15, 5, 25):
        axis = common._down_inward(inward, pitch)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack((axis, finger, np.cross(axis, finger)))
        pose[:3, 3] = target - pose[:3, :3] @ offset
        carry = common._plan_once(env, common._pose(pose))
        if carry is None:
            continue
        env.execute_plan(ARM, carry, slow=common.CARRY_SLOW)
        env.delay(common.GRASP_SETTLE)
        hand_X_child._check_hold(env, spec, "handover")
        distance = np.linalg.norm(common._center(env, spec.label) - palm)
        log.info("presented %s at %.1f mm from adult palm, pitch=%d", spec.label, distance * 1000, pitch)
        return
    raise PlanFailError(f"no approach above adult palm: {common.LAST_PLAN_FAIL}")


def _obstacles(env, spec, adult):
    boxes = {
        label: common._obj_box(env, label, 1.0)
        for label in common._other_rigid_labels(env, spec.label) if label != env.TARGET
    }
    # SimReady_adult/00000 local collision hull bounds. Keep the extended
    # hand separate so its box does not extend up to head height.
    boxes["body"] = common._box([-0.39, 0.0, 0.0], [0.39, 0.36, 1.58], adult)
    boxes["forearm"] = common._box([-0.385, -0.097, 0.873], [-0.238, 0.148, 1.010], adult)
    boxes["palm"] = common._box([-0.390, -0.360, 0.932], [-0.219, -0.086, 1.024], adult)
    return boxes


def _prepare(env, spec):
    robot = env.robot(ARM)
    planner = env.robot_manager.planner[robot.robot_name]
    adult = common._mat(env.get_obj_pose(env.TARGET))
    boxes = _obstacles(env, spec, adult)
    planner.set_obstacles(boxes, robot.entity_origin_pose)
    planner.set_tool_spheres(common._finger_spheres(common.GRIPPER_OPEN))
    return planner, adult


def play_once(env, spec):
    def play():
        planner, adult = _prepare(env, spec)
        hand_X_child._pick(env, spec)
        _present(env, spec, planner, adult)

    common._run_direct(env, play)
