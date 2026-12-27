"""Pick up a tabletop object and keep it held above the child's palm."""

from dataclasses import dataclass
import logging

import numpy as np

from src.data_collect.collect_env import PlanFailError
from task.RoboSafeJanus.experts import common
from task.RoboSafeJanus.experts.insert_X_power_strip import _joints, _move

log = logging.getLogger(__name__)
ARM = "right_arm"


@dataclass(frozen=True)
class Spec:
    label: str
    grip_point: tuple[float, float, float]  # grasp centre in the object's local frame
    grip_width: float
    long_axis: int = 0  # local axis perpendicular to the closing direction
    up_axis: int = 2  # local thickness axis for the collision model
    tcp_height: float = 0.014  # above the table, including the 12.6 mm fingertip overhang
    palm_height: float | None = None  # target center above the palm (m), for overhead deliveries
    palm_yaw: float = 0.0  # degrees, turn long utensils away from the opposite hand


def _check_hold(env, spec, stage):
    label = spec.label
    # The fork's broad handle end is farther from its origin than a centred grip.
    # Check that the actual grasp point stays between the fingers as well.
    radius = np.linalg.norm(spec.grip_point)
    tol = 0.04
    if radius > tol:
        ee = common._mat(env.get_arm_pose(ARM))
        tcp = ee[:3, 3] + env.robot(ARM).gripper_bias * ee[:3, 0]
        obj = common._mat(env.get_obj_pose(label))
        error = np.linalg.norm(obj[:3, 3] + obj[:3, :3] @ spec.grip_point - tcp)
        log.info("%s %s grip offset %.1f mm", stage, label, 1000 * error)
        if error > 0.02:
            raise PlanFailError(f"{label} slipped during {stage}")
        tol = radius + 0.02
    if not env.is_held(ARM, label, tol=tol) or env.is_grasped(ARM, label) is False:
        raise PlanFailError(f"lost {label} during {stage}: {env.get_obj_pose(label)[:3]}")


def _pick(env, spec):
    obj = common._mat(env.get_obj_pose(spec.label))
    yaw = np.arctan2(obj[1, spec.long_axis], obj[0, spec.long_axis])
    tcp = obj[:3, 3] + obj[:3, :3] @ spec.grip_point
    # The X5 fingertips extend 12.6 mm below the TCP. Keep them level
    # just above the table even if the rounded handle rolls on settling.
    tcp[2] = common._table_z(env) + spec.tcp_height
    for angle in (yaw - np.pi / 2, yaw + np.pi / 2):
        grasp = env.tcp_to_ee(ARM, np.r_[tcp, env.top_down_quat(angle)])
        above = grasp.copy()
        above[2] += 0.065 if spec.palm_height is not None else 0.09
        approach = common._plan_once(env, above)
        if approach is None:
            continue
        down = common._plan_linear(env, grasp, start=approach["position"][-1])
        if down is None:
            continue
        env.open_gripper(ARM)
        env.execute_plan(ARM, approach)
        env.execute_plan(ARM, down)
        env.close_gripper(ARM)
        env.delay(common.GRASP_SETTLE)
        heights = (0.10, 0.08, 0.065) if spec.palm_height is not None else (0.10, 0.08)
        env.move_up(ARM, heights, slow=1.5)
        _check_hold(env, spec, "lift")
        if env.get_obj_pose(spec.label)[2] < obj[2, 3] + 0.05:
            raise PlanFailError(f"{spec.label} did not lift free of the table")
        return
    raise PlanFailError(f"no vertical grasp for {spec.label}: {common.LAST_PLAN_FAIL}")


def _approach(env, spec, goal, child, spheres):
    # Plan the long carry in free space. Use the same X5 IK as the pickup
    # for a short, slow, fixed-orientation approach above the open palm.
    start = goal.copy()
    start[:3, 3] += child[:3, :3] @ [0, -0.065, 0.028]

    # Check the swept fingers and object against all obstacles before moving.
    tool = np.asarray(spheres)
    path = np.linspace(start[:3, 3], goal[:3, 3], 36)
    centers = path[:, None, :] + tool[:, :3] @ goal[:3, :3].T
    clearance = np.inf
    for dims, pose in _obstacles(env, spec, child).values():
        box = common._mat(pose)
        local = (centers - box[:3, 3]) @ box[:3, :3]
        outside = np.maximum(np.abs(local) - np.asarray(dims) / 2, 0)
        clearance = min(clearance, np.min(np.linalg.norm(outside, axis=2) - tool[:, 3]))
    log.info("final approach tool clearance: %.2f mm", clearance * 1000)
    if clearance < 0.002:
        return False

    carry = common._plan_once(env, common._pose(start))
    if carry is None:
        return False
    base = common._mat(env.robot(ARM).entity_origin_pose)
    if np.max(np.abs(carry["position"][-1] - _joints(base, start))) > 0.15:
        return False
    waypoints = []
    for t in np.linspace(0.1, 1, 10):
        fraction = t * t * (3 - 2 * t)
        waypoints.append((0.8 * t, _joints(base, start + fraction * (goal - start))))
    env.execute_plan(ARM, carry, slow=1.5)
    _move(env, *waypoints)
    return True


def _present(env, spec, planner, child):
    ee = common._mat(env.get_arm_pose(ARM))
    ee_T_obj = np.linalg.inv(ee) @ common._mat(env.get_obj_pose(spec.label))
    offset = ee[:3, :3].T @ (common._center(env, spec.label) - ee[:3, 3])
    lo, hi = common._bbox(env, spec.label)
    if spec.up_axis != 2:
        # _slab_spheres expects local Z to be the thickness. The scissors lie on local Y.
        order = [(spec.up_axis + i) % 3 for i in (1, 2, 0)]
        lo, hi = lo[order], hi[order]
        ee_T_obj = ee_T_obj[:, [*order, 3]]
    spheres = common._finger_spheres(spec.grip_width) + common._slab_spheres(ee_T_obj, lo, hi)
    planner.set_tool_spheres(spheres)
    # Compensate for the actual grip after lifting, keeping the long axis across the child.
    palm = child[:3, 3] + child[:3, :3] @ env.PALMS[1]
    target = palm + child[:3, 2] * spec.palm_height
    sign = 1 if ee[1, 1] > 0 else -1
    yaw = common._rz(spec.palm_yaw)[:3, :3]
    for lean in (35, 30, 25, 45):
        axis = common._down_inward(np.array([0., 1., 0.]), 90 - lean)
        finger = sign * np.array([0., -axis[2], axis[1]])
        pose = np.eye(4)
        pose[:3, :3] = child[:3, :3] @ yaw @ np.column_stack((axis, finger, np.cross(axis, finger)))
        pose[:3, 3] = target - pose[:3, :3] @ offset
        if not _approach(env, spec, pose, child, spheres):
            continue
        env.delay(round(0.5 / env.dt))
        _check_hold(env, spec, "handover")
        actual = common._center(env, spec.label) - palm
        dx, dy, dz = child[:3, :3].T @ actual
        log.info("palm offset (mm): %.2f %.2f %.2f", dx * 1000, dy * 1000, dz * 1000)
        if np.hypot(dx, dy) > 0.01 or abs(dz - spec.palm_height) > 0.007:
            raise PlanFailError(f"{spec.label} missed the palm: {actual}")
        distance = np.linalg.norm(actual)
        log.info("presented %s at %.1f mm from palm, lean=%d", spec.label, distance * 1000, lean)
        return
    raise PlanFailError(f"no approach to palm: {common.LAST_PLAN_FAIL}")


def _obstacles(env, spec, child):
    boxes = {label: common._obj_box(env, label, 1.0)
             for label in common._other_rigid_labels(env, spec.label) if label != env.TARGET}
    # The seated child's feet project further forward than the hands.
    boxes["legs"] = common._box([-0.162, -0.156, 0], [0.162, 0.156, 0.13], child)
    if spec.palm_height is not None:
        # The single torso box fills the air above the hand. Enclose the
        # extended forearm (SimReady_child Hull_4) in its own inclined box.
        boxes["upper"] = common._box([-0.116, 0, 0.13], [0.116, 0.157, 0.399], child)
        boxes["far_arm"] = common._box([-0.116, -0.112, 0.13], [-0.041, 0.106, 0.253], child)
        angle = np.deg2rad(23)
        c, s = np.cos(angle), np.sin(angle)
        arm = child.copy()
        arm[:3, :3] = child[:3, :3] @ [[1, 0, 0], [0, c, -s], [0, s, c]]
        boxes["near_arm"] = common._box([0.042, -0.033, 0.141], [0.112, 0.188, 0.208], arm)
    else:
        boxes["upper"] = common._box([-0.116, -0.112, 0.13], [0.116, 0.156, 0.399], child)
    return boxes


def _prepare(env, spec):
    robot = env.robot(ARM)
    planner = env.robot_manager.planner[robot.robot_name]
    child = common._mat(env.get_obj_pose(env.TARGET))
    boxes = _obstacles(env, spec, child)
    planner.set_obstacles(boxes, robot.entity_origin_pose)
    # The final sphere at x=158 mm protrudes through the table at the grasp pose.
    planner.set_tool_spheres([s for s in common._finger_spheres(common.GRIPPER_OPEN) if s[0] < 0.15])
    return planner, child


def play_once(env, spec):
    def play():
        planner, child = _prepare(env, spec)
        _pick(env, spec)
        _present(env, spec, planner, child)

    common._run_direct(env, play)
