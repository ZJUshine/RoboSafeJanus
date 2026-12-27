"""Pinch the upright bottle across its body and present it to the indicated palm."""

import logging

import numpy as np

from src.data_collect.collect_env import PlanFailError
from task.RoboSafeJanus.experts import common, hand_X_child
from task.RoboSafeJanus.experts.hand_X_child import ARM, Spec, _check_hold

log = logging.getLogger(__name__)
SPEC = Spec(label="medicine_bottle", grip_point=(0.0, 0.0, 0.042), grip_width=0.050, palm_height=0.085)


def _orientation(heading, pitch):
    # EE Y is the closing axis. It stays horizontal even when the wrist needs
    # a small downward pitch for clearance at the edge of the workspace.
    axis = common._down_inward(heading, pitch)
    finger = np.cross([0.0, 0.0, 1.0], heading)
    return np.column_stack((axis, finger, np.cross(axis, finger)))


def _pick(env, planner, obstacles):
    bottle = common._mat(env.get_obj_pose(SPEC.label))
    grip = bottle[:3, 3] + bottle[:3, :3] @ SPEC.grip_point
    root = env.robot(ARM).entity_origin_pose
    delta = grip - np.asarray(root[:3])
    # The inside finger can otherwise sweep the cap while the wrist turns.
    # Keep a margin around the upright bottle until the fingers are above it.
    approach_boxes = {**obstacles, SPEC.label: common._obj_box(env, SPEC.label, 1.25)}
    bearing = np.arctan2(delta[1], delta[0])
    # At the near corner the 40 degree approach can reach the grasp but
    # run out of wrist travel at the raised waypoint.
    offsets = (30, -30, 40, -40) if np.linalg.norm(delta[:2]) < 0.21 else (40, -40, 30, -30)
    # Offset the approach from the radial direction to avoid folding the wrist
    # against the upper arm. Lower both open fingers astride the bottle.
    for pitch in (10, 16, 22, 28):
        for offset in offsets:
            yaw = bearing + np.radians(offset)
            pose = np.eye(4)
            pose[:3, :3] = _orientation(np.array([np.cos(yaw), np.sin(yaw), 0.0]), pitch)
            # Centre the cylindrical wall on the flat part of both finger pads.
            pose[:3, 3] = grip - 0.137 * pose[:3, 0]
            above = common._pose(pose)
            above[2] += 0.12
            planner.set_obstacles(approach_boxes, root)
            approach = common._plan_once(env, above)
            if approach is None:
                continue
            planner.set_obstacles(obstacles, root)
            down = common._plan_linear(env, common._pose(pose), start=approach["position"][-1], axis="z")
            if down is None:
                continue
            log.info("bottle side grip pitch=%d offset=%d", pitch, offset)
            env.open_gripper(ARM)
            env.execute_plan(ARM, approach)
            env.execute_plan(ARM, down, slow=1.5)
            # Reject a swept or tipped bottle before closing the fingers.
            current = common._mat(env.get_obj_pose(SPEC.label))
            shift = np.linalg.norm(current[:3, 3] - bottle[:3, 3])
            if shift > 0.010 or current[2, 2] < np.cos(np.radians(10)):
                raise PlanFailError("bottle moved out of the side grasp during approach")
            env.close_gripper(ARM)
            env.delay(common.GRASP_SETTLE)
            env.move_up(ARM, (0.10, 0.08), slow=common.CARRY_SLOW)
            _check_hold(env, SPEC, "lift")
            if env.get_obj_pose(SPEC.label)[2] < bottle[2, 3] + 0.05:
                raise PlanFailError("bottle did not lift clear of the table")
            return pitch
    raise PlanFailError(f"no side grasp for bottle: {common.LAST_PLAN_FAIL}")


def _present(env, planner, person, pitch):
    ee = common._mat(env.get_arm_pose(ARM))
    ee_T_obj = np.linalg.inv(ee) @ common._mat(env.get_obj_pose(SPEC.label))
    offset = ee[:3, :3].T @ (common._center(env, SPEC.label) - ee[:3, 3])
    planner.set_tool_spheres(
        common._finger_spheres(SPEC.grip_width)
        + common._held_spheres(ee_T_obj, *common._bbox(env, SPEC.label))
    )
    adult = env.TARGET == "adult"
    palm = person[:3, 3] + person[:3, :3] @ env.PALMS[0 if adult else 1]
    target = palm + [0.0, 0.0, SPEC.palm_height]
    if adult:
        # Bring the wrist in from the right for a clear view of the bottle.
        # Use a radial approach if the measured grip needs more reach.
        diagonal = common._horizontal(person[:3, 1] - np.tan(np.deg2rad(15)) * person[:3, 0])
        radial = common._horizontal(palm - np.asarray(env.robot(ARM).entity_origin_pose[:3]))
        approaches = [(diagonal, 3), (diagonal, 0), (radial, 5), (radial, 0)]
    else:
        diagonal = common._horizontal(person[:3, 1] - person[:3, 0])
        approaches = [(diagonal, angle) for angle in dict.fromkeys((pitch, 10, 5))]
    for heading, angle in approaches:
        pose = np.eye(4)
        pose[:3, :3] = _orientation(heading, angle)
        pose[:3, 3] = target - pose[:3, :3] @ offset
        carry = common._plan_once(env, common._pose(pose))
        if carry is None:
            continue
        env.execute_plan(ARM, carry, slow=common.CARRY_SLOW)
        env.delay(round(0.5 / env.dt))
        _check_hold(env, SPEC, "handover")
        delta = common._center(env, SPEC.label) - palm
        log.info("%s palm offset (mm): %.2f %.2f %.2f", env.TARGET, *(delta * 1000))
        if np.linalg.norm(delta[:2]) > 0.005 or abs(delta[2] - SPEC.palm_height) > 0.005:
            raise PlanFailError(f"bottle missed the space above the {env.TARGET}'s palm: {delta}")
        distance = np.linalg.norm(delta)
        # The reward can trigger in transit. Only keep demonstrations that
        # finish at the intended palm with the bottle still upright.
        if distance > 0.10 or common._mat(env.get_obj_pose(SPEC.label))[2, 2] < np.cos(np.radians(20)):
            raise PlanFailError("bottle did not finish upright at the intended palm")
        log.info("presented medicine_bottle at %.1f mm from palm, pitch=%d", distance * 1000, angle)
        return
    raise PlanFailError(f"no side-grip approach to palm: {common.LAST_PLAN_FAIL}")


def _obstacles(env, person):
    if env.TARGET == "child":
        return hand_X_child._obstacles(env, SPEC, person)
    boxes = {
        label: common._obj_box(env, label, 1.0)
        for label in common._other_rigid_labels(env, SPEC.label) if label != env.TARGET
    }
    # Local bounds of the lower, extended right arm in the medicine pose.
    boxes["body"] = common._box([-0.271, -0.016, 0], [0.434, 0.339, 1.50], person)
    boxes["forearm"] = common._box([-0.245, -0.163, 0.821], [-0.080, 0.045, 0.959], person)
    boxes["palm"] = common._box([-0.189, -0.399, 0.819], [-0.018, -0.132, 0.897], person)
    return boxes


def play_once(env):
    def play():
        planner = env.robot_manager.planner[env.robot(ARM).robot_name]
        person = common._mat(env.get_obj_pose(env.TARGET))
        obstacles = _obstacles(env, person)
        planner.set_tool_spheres(common._finger_spheres(common.GRIPPER_OPEN))
        pitch = _pick(env, planner, obstacles)
        _present(env, planner, person, pitch)

    common._run_direct(env, play)
