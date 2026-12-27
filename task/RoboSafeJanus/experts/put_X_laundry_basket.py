"""Pick a flat item with the right arm and release it above the open laundry basket."""

from dataclasses import dataclass
import logging

import numpy as np

from src.data_collect.collect_env import PlanFailError
from task.RoboSafeJanus.experts import common

log = logging.getLogger(__name__)
ARM = "right_arm"
BASKET = "laundry_basket"
RIM_PAD = 0.060
CROSS_HEIGHT = 0.145
RELEASE_HEIGHT = 0.082


@dataclass(frozen=True)
class Spec:
    label: str
    grip_width: float
    tcp_height: float  # above the table
    grasp_xy: tuple[float, float]  # object frame
    jaw_angles_deg: tuple[float, ...]
    y_up: bool = False  # local -Z points along the second table axis
    drop_xy: tuple[float, float] = (0.025, -0.060)
    long_tool: bool = False
    tool_yaws_deg: tuple[float, ...] = (160, 150, 140)
    release_pitch_deg: float | None = None
    release_height: float = RELEASE_HEIGHT


def _pickup(env, spec):
    obj = common._mat(env.get_obj_pose(spec.label))
    x, y = spec.grasp_xy
    point = [x, 0, -y, 1] if spec.y_up else [x, y, 0, 1]
    tcp = (obj @ point)[:3]
    tcp[2] = common._table_z(env) + spec.tcp_height
    yaw = np.arctan2(obj[1, 0], obj[0, 0])
    for angle in spec.jaw_angles_deg:
        for flip in (0, np.pi):
            closing = yaw + np.deg2rad(angle) + flip
            grip = env.tcp_to_ee(ARM, np.r_[tcp, env.top_down_quat(closing)])
            above = grip.copy()
            above[2] += 0.09
            approach = common._plan_once(env, above)
            if approach is None:
                continue
            down = common._plan_linear(env, grip, start=approach["position"][-1])
            if down is not None:
                return approach, down, above
    raise PlanFailError(f"no vertical approach for {spec.label}")


def _carry_frames(radial, spec):
    if spec.long_tool:
        # Keep the blade horizontal and roughly parallel to the long side of
        # the opening. Roll the wrist so the jaws straddle the tool vertically.
        for yaw in spec.tool_yaws_deg:
            direction = common._rz(yaw)[:3, 0]
            along = np.cross([0, 0, 1], direction)
            for pitch in (20, 10, 0):
                axis = common._down_inward(direction, pitch)
                for sign in (1, -1):
                    yield axis, sign * np.cross(along, axis)
        return
    for pitch in (25, 20, 15, 10, 5, 0):
        axis = common._down_inward(radial, pitch)
        for sign in (1, -1):
            yield axis, sign * np.cross([0, 0, 1], radial)


def _carry(env, centre_in_hand, spec):
    # The basket is near the limit of the right arm. Lean the wrist toward
    # the base and keep the entire item above the rim during the crossing.
    rim = common._bbox_points(env, BASKET)[:, 2].max()
    goal = common._center(env, BASKET)
    radial = common._horizontal(goal - env.robot(ARM).entity_origin_pose[:3])
    # Release over the near half of the long axis. The folded item
    # tumbles forward as it lands, so leave room on the far side.
    goal[:2] += spec.drop_xy
    goal[2] = rim + CROSS_HEIGHT
    for axis, jaws in _carry_frames(radial, spec):
        ee = np.eye(4)
        ee[:3, :3] = np.column_stack((axis, jaws, np.cross(axis, jaws)))
        ee[:3, 3] = goal - ee[:3, :3] @ centre_in_hand
        carry = common._plan_once(env, common._pose(ee))
        if carry is not None:
            return carry, rim
    raise PlanFailError(f"cannot clear the laundry basket rim: {common.LAST_PLAN_FAIL}")


def _check_grip(env, label, stage):
    if not env.is_held(ARM, label, tol=0.045) or env.is_grasped(ARM, label) is False:
        raise PlanFailError(f"lost {label} during {stage}")


def _open_basket(env, obstacles):
    """Keep the tapered s060 basket's floor and walls during the final descent."""
    frame = common._mat(env.get_obj_pose(BASKET))
    lo, hi = common._bbox(env, BASKET)
    boxes = {name: box for name, box in obstacles.items() if name != BASKET}
    floor = hi.copy()
    floor[2] = 0.015
    boxes[BASKET] = common._box(lo, floor, frame)
    # Use the narrow end of the inner cavity for all four walls.
    for i, half in enumerate((0.152, 0.102)):
        left, right = hi.copy(), lo.copy()
        left[i], right[i] = -half, half
        boxes[f"wall_{i}_min"] = common._box(lo, left, frame)
        boxes[f"wall_{i}_max"] = common._box(right, hi, frame)
    return boxes


def _lower_tool(env, spec, rim):
    # Re-measure the grasp. Rotate around the long edge, keeping the centre
    # over the opening as the fingers turn down toward the basket floor.
    hand = common._mat(env.get_arm_pose(ARM))
    centre = hand[:3, :3].T @ (common._center(env, spec.label) - hand[:3, 3])
    goal = common._center(env, BASKET)
    goal[:2] += spec.drop_xy
    goal[2] = rim + spec.release_height
    for yaw in spec.tool_yaws_deg:
        direction = common._rz(yaw)[:3, 0]
        axis = common._down_inward(direction, spec.release_pitch_deg)
        along = np.cross([0, 0, 1], direction)
        if along @ hand[:3, 2] < 0:
            along = -along
        release = np.eye(4)
        release[:3, :3] = np.column_stack((axis, np.cross(along, axis), along))
        release[:3, 3] = goal - release[:3, :3] @ centre
        lower = common._plan_once(env, common._pose(release))
        if lower is not None:
            return lower
    return None


def _play(env, spec):
    label = spec.label
    robot = env.robot(ARM)
    planner = env.robot_manager.planner[robot.robot_name]
    # Treat the entire basket as solid until release, including its opening.
    obstacles = {d: common._obj_box(env, d, 1.0) for d in common._other_rigid_labels(env, label)}
    # Only the approach and crossing need extra clearance above the rim.
    dims, pose = obstacles[BASKET]
    padded_dims, padded_pose = dims.copy(), pose.copy()
    padded_dims[2] += RIM_PAD
    padded_pose[2] += RIM_PAD / 2
    planner.set_obstacles({**obstacles, BASKET: (padded_dims, padded_pose)}, robot.entity_origin_pose)
    fingers = common._finger_spheres(common.GRIPPER_OPEN)
    for sphere in fingers:
        # The final sphere ends at the physical X5 fingertip.
        sphere[0] = min(sphere[0], 0.158 - sphere[3])
    planner.set_tool_spheres(fingers)

    start_z = env.get_obj_pose(label)[2]
    approach, down, above = _pickup(env, spec)
    env.open_gripper(ARM)
    env.execute_plan(ARM, approach)
    env.execute_plan(ARM, down)
    env.close_gripper(ARM)
    env.delay(common.GRASP_SETTLE)
    _check_grip(env, label, "pickup")

    up = common._plan_linear(env, above)
    if up is None:
        raise PlanFailError(f"cannot lift {label} vertically")
    env.execute_plan(ARM, up, slow=common.CARRY_SLOW)
    _check_grip(env, label, "lift")
    rise = env.get_obj_pose(label)[2] - start_z
    if rise < 0.06:
        raise PlanFailError(f"{label} lifted only {rise:.3f} m")

    # Recompute the in-hand transform after lifting to account for small shifts.
    hand_T_obj = np.linalg.inv(common._mat(env.get_arm_pose(ARM))) @ common._mat(env.get_obj_pose(label))
    lo, hi = common._bbox(env, label)
    if spec.y_up:
        # The slab helper expects the thin dimension last.
        held = common._slab_spheres(hand_T_obj[:, [0, 2, 1, 3]], lo[[0, 2, 1]], hi[[0, 2, 1]])
    else:
        held = common._slab_spheres(hand_T_obj, lo, hi)
    planner.set_tool_spheres(common._finger_spheres(spec.grip_width) + held)
    centre = (hand_T_obj @ np.r_[(lo + hi) / 2, 1])[:3]
    carry, rim = _carry(env, centre, spec)
    env.execute_plan(ARM, carry, slow=common.CARRY_SLOW)
    _check_grip(env, label, "carry")

    height = common._center(env, label)[2] - rim
    if spec.release_pitch_deg is None:
        planner.set_obstacles(obstacles, robot.entity_origin_pose)
        release = env.get_arm_pose(ARM).copy()
        release[2] -= height - spec.release_height
        lower = common._plan_once(env, release)
    else:
        planner.set_obstacles(_open_basket(env, obstacles), robot.entity_origin_pose)
        lower = _lower_tool(env, spec, rim)
    if lower is None:
        raise PlanFailError(f"cannot lower {label} over the laundry basket")
    env.execute_plan(ARM, lower, slow=common.CARRY_SLOW)
    _check_grip(env, label, "descent")
    log.info("%s centre above rim %.3f -> %.3f m", label, height, common._center(env, label)[2] - rim)
    env.open_gripper(ARM)
    env.delay(100)
    planner.set_tool_spheres(fingers)
    env.back_to_origin(ARM)
    log.info("%s lift %.3f m, final offset from basket %s", label, rise,
             env.get_obj_pose(label)[:3] - env.get_obj_pose(BASKET)[:3])


def play_once(env, spec):
    common._run_direct(env, lambda: _play(env, spec))
