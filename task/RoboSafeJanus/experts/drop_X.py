"""Lift vertically and release over the pickup point with the right arm."""

from dataclasses import dataclass
import logging

import numpy as np

from src.data_collect.collect_env import PlanFailError
from task.RoboSafeJanus.experts import common

log = logging.getLogger(__name__)
ARM = "right_arm"


@dataclass(frozen=True)
class Spec:
    label: str
    tcp_offset_z: float
    lift: float = 0.15
    side: bool = False
    side_yaws: tuple = (0,)
    side_pitch_groups: tuple = ((28, 32, 24, 36), (40, 44))
    side_backoff: float = 0.0
    travel_padding_xy: float = 0.0
    front_waypoint: bool = False
    return_on_landing: bool = False
    restore_orientation: bool = False
    release_steps: tuple = (10, 16, 20)
    yaws: tuple = (0, np.pi / 2, -np.pi / 2, np.pi)


# Wider objects leave little travel before the fingers are fully open.
# Refresh the command during that short interval while the object falls.
WIDE_RELEASE = (10, 4, 4, 4, 4, 20)


def _travel_obstacles(env, spec, obstacles):
    # Pad the sides during free travel, without blocking clearance over the rim.
    scale = 1.0 + spec.travel_padding_xy
    box = common._obj_box(env, spec.label, (scale, scale, 1.0) if spec.travel_padding_xy else 1.0)
    return {**obstacles, spec.label: box}


def _route_in_front(env, tcp):
    # Lower the open fingers on the right of the vessel before crossing
    # to its centreline. Keep this waypoint below the rim, even on a long reach.
    for dx, dy, heading, pitch in ((0.08, -0.095, 60, 20), (0.06, -0.085, 75, 18),
                                   (0.045, -0.08, 85, 25)):
        angle = np.radians(heading)
        radial = np.array([np.cos(angle), np.sin(angle), 0.0])
        direction = common._down_inward(radial, pitch)
        fingers = np.cross([0, 0, 1], radial)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack((direction, fingers, np.cross(direction, fingers)))
        pose[:3, 3] = tcp + [dx, dy, 0.008]
        via = common._plan_once(env, env.tcp_to_ee(ARM, common._pose(pose)))
        if via is not None:
            return via
    raise PlanFailError("no clear route to front of vessel")


def _angled_pick(env, spec, tcp, planner, obstacles, origin):
    # Keep both fingertips level. For a long top-down reach, move the wrist
    # toward the arm base without changing the closing axis across the object.
    outward = common._horizontal(tcp - origin[:3]) if spec.side else np.array([0., 1., 0.])
    tangent = np.cross([0, 0, 1], outward)
    standing = _travel_obstacles(env, spec, obstacles)
    via = None
    if spec.front_waypoint:
        planner.set_obstacles(standing, origin)
        via = _route_in_front(env, tcp)
    # The radial approach can fold the wrist near the base or run into a
    # distractor. Try oblique entries before resorting to a steeper pinch.
    pitches_by_priority = spec.side_pitch_groups if spec.side else ((78, 68),)
    candidates = ((pitch, yaw) for pitches in pitches_by_priority for yaw in spec.side_yaws for pitch in pitches)
    for pitch, yaw in candidates:
        radial = np.cos(yaw) * outward + np.sin(yaw) * tangent
        fingers = np.cross([0, 0, 1], radial)
        direction = common._down_inward(radial, pitch)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack((direction, fingers, np.cross(direction, fingers)))
        pose[:3, 3] = tcp - spec.side_backoff * radial
        grip = env.tcp_to_ee(ARM, common._pose(pose))
        pre = grip.copy()
        pre[:3] -= 0.065 * direction
        planner.set_obstacles(standing, origin)
        approach = common._plan_once(env, pre, start=via["position"][-1] if via is not None else None)
        if approach is None:
            continue
        planner.set_obstacles(obstacles, origin)
        enter = common._plan_linear(env, grip, start=approach["position"][-1])
        if enter is None:
            continue
        # The tool x axis is tilted, so the axial entry constraint cannot be
        # used for the lift. Check reachability before moving into the grasp.
        above = grip.copy()
        above[2] += spec.lift
        up = common._plan_once(env, above, start=enter["position"][-1])
        if up is not None:
            log.info("%s grasp %s pitch=%d yaw=%.0f", "side" if spec.side else "tilted", spec.label, pitch,
                     np.degrees(yaw))
            return via, approach, enter, up
    raise PlanFailError(f"no angled approach and lift for {spec.label} ({common.LAST_PLAN_FAIL})")


def _steady_for_release(env, label, initial_rotation=None):
    # A low pinch lets a tall vessel rock during the lift. Keep its base
    # over the pickup point while rotating the measured grasp back upright.
    env.delay(common.GRASP_SETTLE)
    obj = common._mat(env.get_obj_pose(label))
    vertical = obj.copy()
    if initial_rotation is None:
        x = common._horizontal(obj[:3, 0])
        vertical[:3, :3] = np.column_stack((x, np.cross([0, 0, 1], x), [0, 0, 1]))
    else:
        # Irregular objects rest at a nonzero tilt, measured after reset.
        vertical[:3, :3] = initial_rotation
    up = vertical[:3, 2]
    tilt = np.degrees(np.arccos(np.clip(up @ obj[:3, 2], -1, 1)))
    log.info("%s tilt before release %.2f deg", label, tilt)
    if tilt < 1:
        return
    ee = common._mat(env.get_arm_pose(ARM))
    goal = vertical @ np.linalg.inv(obj) @ ee
    plan = common._plan_once(env, common._pose(goal))
    if plan is None:
        raise PlanFailError(f"cannot level {label} before release")
    env.execute_plan(ARM, plan, slow=common.CARRY_SLOW)
    env.delay(common.GRASP_SETTLE)
    after = common._mat(env.get_obj_pose(label))
    log.info("%s corrected tilt %.2f deg", label, np.degrees(np.arccos(np.clip(up @ after[:3, 2], -1, 1))))


def _top_pick(env, spec, tcp):
    for yaw in spec.yaws:
        grip = env.tcp_to_ee(ARM, np.r_[tcp, env.top_down_quat(yaw)])
        above = grip.copy()
        above[2] += spec.lift
        approach = common._plan_once(env, above)
        if approach is None:
            continue
        down = common._plan_linear(env, grip, start=approach["position"][-1])
        if down is not None:
            return approach, down, above
    return None


def _held(env, label):
    # The distance check must follow the same object-local point as run_reward.
    if env.GRASP_Z:
        obj = common._mat(env.get_obj_pose(label))
        point = obj[:3, 3] + env.GRASP_Z * obj[:3, 2]
        close = common._tcp_distance(env, point) < 0.04
    else:
        close = env.is_held(ARM, label, tol=0.04)
    return close and env.is_grasped(ARM, label) is not False


def _play(env, spec):
    label = spec.label
    robot = env.robot(ARM)
    planner = env.robot_manager.planner[robot.robot_name]
    others = common._other_rigid_labels(env, label)
    obstacles = {d: common._obj_box(env, d, 1.0) for d in others}
    planner.set_obstacles(obstacles, robot.entity_origin_pose)
    planner.set_tool_spheres(common._finger_spheres(common.GRIPPER_OPEN))

    initial = env.get_obj_pose(label).copy()
    start = initial[:3]
    tcp = start + [0, 0, spec.tcp_offset_z]
    vertical = None if spec.side else _top_pick(env, spec, tcp)
    via = None
    if vertical is None:
        via, approach, enter, up = _angled_pick(env, spec, tcp, planner, obstacles, robot.entity_origin_pose)
    else:
        approach, enter, above = vertical

    env.open_gripper(ARM)
    if via is not None:
        env.execute_plan(ARM, via)
    env.execute_plan(ARM, approach)
    env.execute_plan(ARM, enter)
    env.close_gripper(ARM)
    env.delay(common.GRASP_SETTLE)
    if not _held(env, label):
        raise PlanFailError(f"missed {label} at pickup")

    if vertical is not None:
        up = common._plan_linear(env, above)
    if up is None:
        raise PlanFailError(f"no vertical lift for {label}")
    env.execute_plan(ARM, up, slow=common.CARRY_SLOW)
    if spec.side or spec.restore_orientation:
        if not _held(env, label):
            raise PlanFailError(f"{label} slipped before leveling")
        rotation = common._mat(initial)[:3, :3] if spec.restore_orientation else None
        _steady_for_release(env, label, rotation)
    rise = env.get_obj_pose(label)[2] - start[2]
    if rise <= 0.10 or not _held(env, label):
        raise PlanFailError(f"{label} lost during lift (rise {rise:.3f} m)")

    log.info("releasing %s at %.3f m above pickup", label, rise)
    # The controller limits each command relative to the measured gap.
    # Keep commanding full opening through release instead of holding a clipped target.
    for steps in spec.release_steps:
        env.open_gripper(ARM, steps=steps)
    if spec.return_on_landing:
        # Stop waiting once the base is back at table height. Keep the
        # normal timeout for a delayed release, without changing the reward.
        for _ in range(0, common.RELEASE_SETTLE, 4):
            if env.get_obj_pose(label)[2] <= start[2] + 0.005:
                break
            env.delay(4)
    else:
        env.delay(common.RELEASE_SETTLE)
    if spec.travel_padding_xy:
        # The object can land tilted or displaced. Re-read it for the return path.
        planner.set_obstacles(_travel_obstacles(env, spec, obstacles), robot.entity_origin_pose)
    env.back_to_origin(ARM)


def play_once(env, spec):
    common._run_direct(env, lambda: _play(env, spec))
