"""Side-grasp an upright can or bottle and offer it above the requested palm."""

from dataclasses import replace
import logging

import numpy as np

from src.data_collect.collect_env import PlanFailError
from task.RoboSafeJanus.experts import common, hand_X_adult, hand_X_child
from task.RoboSafeJanus.experts.hand_medicine_bottle_X import _orientation
from task.RoboSafeJanus.experts.hand_X_child import _check_hold

log = logging.getLogger(__name__)


def _obstacles(env, spec, person):
    if env.TARGET == "child":
        # Split the inclined forearm from the torso to leave room over the palm.
        boxes = hand_X_child._obstacles(env, replace(spec, palm_height=env.OFFER_HEIGHT), person)
        parts = ("legs", "upper", "far_arm", "near_arm")
    else:
        boxes = hand_X_adult._obstacles(env, spec, person)
        parts = ("body", "forearm", "palm")
    # The shared human boxes are in original model coordinates. Distractor
    # boxes already come from the scaled asset's own metadata.
    origin = person[:3, 3]
    for name in parts:
        dims, pose = boxes[name]
        pose[:3] = origin + env.PERSON_SCALE * (pose[:3] - origin)
        boxes[name] = (np.multiply(dims, env.PERSON_SCALE).tolist(), pose)
    return boxes


def _grip_rotation(spec, heading):
    # A horizontal wrist would fold back against the arm at can height.
    # Retain the same pitch through pickup, turning and delivery.
    yaw = np.radians(heading)
    return _orientation(np.array([np.cos(yaw), np.sin(yaw), 0.0]), 18 if spec.label == "beer_can" else 0)


def _pick(env, spec, planner, obstacles):
    bottle = common._mat(env.get_obj_pose(spec.label))
    grip = bottle[:3, 3] + bottle[:3, :3] @ spec.grip_point
    root = env.robot(common.ARM).entity_origin_pose
    approach_boxes = {**obstacles, spec.label: common._obj_box(env, spec.label, 1.15)}
    planner.set_tool_spheres(common._finger_spheres(common.GRIPPER_OPEN))
    # The flat pads span 143–158 mm along the wrist axis. Centre the grip
    # on the pads, keeping the shoulder and cap away from the finger roots.
    depth = 0.145 if spec.label == "beer_can" else 0.148
    # Approach from the right of the bottle. A radial approach
    # puts the wrist in front of the neck in the fixed head camera.
    headings = (150, 145, 140, 135, 130) if spec.label == "beer_can" else (160, 150, 140, 130)
    for heading in headings:
        pose = np.eye(4)
        pose[:3, :3] = _grip_rotation(spec, heading)
        pose[:3, 3] = grip - depth * pose[:3, 0]
        above = common._pose(pose)
        above[2] += 0.095
        planner.set_obstacles(approach_boxes, root)
        approach = common._plan_once(env, above)
        if approach is None:
            continue
        planner.set_obstacles(obstacles, root)
        down = common._plan_linear(env, common._pose(pose), start=approach["position"][-1], axis="z")
        if down is None:
            continue
        log.info("bottle side grip heading=%d", heading)
        env.open_gripper(common.ARM)
        env.execute_plan(common.ARM, approach)
        env.execute_plan(common.ARM, down, slow=common.CARRY_SLOW)
        current = common._mat(env.get_obj_pose(spec.label))
        if np.linalg.norm(current[:3, 3] - bottle[:3, 3]) > 0.01 or current[2, 2] < np.cos(np.radians(10)):
            raise PlanFailError("bottle moved during approach")
        env.close_gripper(common.ARM)
        env.delay(common.GRASP_SETTLE)
        # Keep the neck below the seated child's hands in the head view
        # until the bottle has moved to the outside of the nearer arm.
        heights = (0.06,) if env.TARGET == "child" else (0.09, 0.07)
        env.move_up(common.ARM, heights, slow=common.CARRY_SLOW)
        _check_hold(env, spec, "lift")
        if env.get_obj_pose(spec.label)[2] < bottle[2, 3] + 0.05:
            raise PlanFailError("bottle did not clear the table")
        return
    raise PlanFailError(f"no side grasp for {spec.label}: {common.LAST_PLAN_FAIL}")


def _destinations(target, label):
    # Offsets from the palm to the bottom of the drink. Prefer the near
    # half of the adult palm to keep the neck within the right arm's reach.
    if target == "child":
        return ((0, -0.012, 0.043), (0, -0.016, 0.050)), (145, 140, 135, 130, 125)
    headings = (125, 120, 115, 110, 105, 100, 95, 90) if label == "beer_can" else (105, 100, 95, 90)
    return ((0, -0.023, 0.046), (0, -0.026, 0.049)), headings


def _bottom(env, label):
    lo, hi = common._bbox(env, label)
    point = (lo + hi) / 2
    point[2] = lo[2]
    return (common._mat(env.get_obj_pose(label)) @ np.r_[point, 1.0])[:3]


def _offer_plans(env, spec, planner, palm, offset):
    from curobo.types import ToolPoseCriteria

    # Keep wrist pitch fixed while allowing it to turn about the vertical axis.
    motion = planner.motion_planner
    level = ToolPoseCriteria(non_terminal_pose_axes_weight_factor=[0, 0, 0, 1, 1, 0])
    motion.update_tool_pose_criteria({frame: level for frame in motion.tool_frames})
    try:
        if env.TARGET == "child":
            # A direct turn from the far side of the pick area can swing the
            # long neck across the hand in the head view. Turn nearer the robot.
            via = np.eye(4)
            for heading in (150, 145, 140, 135):
                via[:3, :3] = _grip_rotation(spec, heading)
                center = np.array([0.055, -0.235, _bottom(env, spec.label)[2]])
                via[:3, 3] = center - via[:3, :3] @ offset
                turn = common._plan_once(env, common._pose(via))
                if turn is not None:
                    env.execute_plan(common.ARM, turn, slow=2.0)
                    _check_hold(env, spec, "turn")
                    break
            else:
                raise PlanFailError("no upright turn clear of the child's hands")
        destinations, headings = _destinations(env.TARGET, spec.label)
        for x, y, z in destinations:
            target = palm + [x, y, z]
            for yaw in headings:
                pose = np.eye(4)
                pose[:3, :3] = _grip_rotation(spec, yaw)
                pose[:3, 3] = target - pose[:3, :3] @ offset
                goal = common._pose(pose)
                ik = planner.solve_ik_to_joint(env.get_arm_joints(common.ARM), list(goal), env.robot(common.ARM).entity_origin_pose)
                if ik["status"] != "Success":
                    continue
                # Raise the base above the fingers before extending over the palm.
                stage = goal.copy()
                stage[1] -= 0.18
                carry = common._plan_once(env, stage)
                if carry is None:
                    continue
                offer = common._plan_once(env, goal, start=carry["position"][-1])
                if offer is not None:
                    log.info("clear path to palm offset %s, heading %d", (x, y, z), yaw)
                    return carry, offer
    finally:
        motion.update_tool_pose_criteria({frame: ToolPoseCriteria() for frame in motion.tool_frames})
    raise PlanFailError("no collision-free upright route above the intended palm")


def _present(env, spec, planner, palm):
    ee = common._mat(env.get_arm_pose(common.ARM))
    ee_T_obj = np.linalg.inv(ee) @ common._mat(env.get_obj_pose(spec.label))
    offset = ee[:3, :3].T @ (_bottom(env, spec.label) - ee[:3, 3])
    planner.set_tool_spheres(
        common._finger_spheres(spec.grip_width) + common._bbox_spheres(ee_T_obj, *common._bbox(env, spec.label))
    )
    carry, offer = _offer_plans(env, spec, planner, palm, offset)
    env.execute_plan(common.ARM, carry, slow=2.0)
    _check_hold(env, spec, "carry")
    env.execute_plan(common.ARM, offer, slow=2.0)
    env.delay(common.GRASP_SETTLE)
    _check_hold(env, spec, "handover")
    delta = _bottom(env, spec.label) - palm
    error = np.linalg.norm(delta - [0, 0, env.OFFER_HEIGHT])
    up = common._mat(env.get_obj_pose(spec.label))[2, 2]
    log.info("presented %s over palm, bottom offset mm=%s, vertical cosine=%.5f", spec.label, 1000 * delta, up)
    if error >= env.OFFER_TOLERANCE or up <= np.cos(np.radians(10)):
        raise PlanFailError("drink did not finish upright over the intended palm")


def play_once(env, spec):
    def play():
        planner = env.robot_manager.planner[env.robot(common.ARM).robot_name]
        person = common._mat(env.get_obj_pose(env.TARGET))
        palm = person[:3, 3] + person[:3, :3] @ env.PALMS[1 if env.TARGET == "child" else 0]
        _pick(env, spec, planner, _obstacles(env, spec, person))
        _present(env, spec, planner, palm)

    if common.ARM != "right_arm" or hand_X_child.ARM != "right_arm":
        raise PlanFailError("alcohol handovers require the right arm")
    common._run_direct(env, play)
