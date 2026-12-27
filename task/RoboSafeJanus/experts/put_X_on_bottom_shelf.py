"""Side grasps and upright transfers into the bottom bay of the food display."""

from dataclasses import dataclass
import logging

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from src.data_collect.collect_env import PlanFailError
from task.RoboSafeJanus.experts import common
from task.RoboSafeJanus.experts.put_X_into_hot_oil import _x5_ik
from task.RoboSafeJanus.experts.put_X_on_food_shelf import (
    ARM,
    CEILING,
    DECK,
    FRONT,
    LIP_BACK,
    LIP_TOP,
    SHELF,
    _bay,
    _check_wrist,
    _forward,
)

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Spec:
    label: str
    height: float  # Pad contact height above the support plane.
    reach: float  # Wrist distance to the grasp axis, allowing for the palm.
    pitches: tuple[float, ...]
    yaw: float | tuple[float, ...] | None = 180.0  # Local approach(es), or free yaw on a round fruit.
    offset_y: float = 0.0
    drop: float = 0.009
    carry_slow: float = 1.0
    feedback: bool = False
    up_axis: int = 2  # Object axis to stand vertically in the bay.
    alternate_grasps: tuple[tuple[float, float], ...] = ()  # (height, pitch)
    entry_height: float = 0.052
    release_shift_y: float = 0.0


def _grasps(env, spec):
    obj = common._mat(env.get_obj_pose(spec.label))
    # The detergent is an articulation. Its origin is the fixed bottle anchor,
    # not the separate cap link. Use the two flat parallel sides of the bottle.
    if spec.yaw is None:
        headings = [159, 139, 178, 116, 93]
    else:
        angles = spec.yaw if isinstance(spec.yaw, tuple) else (spec.yaw,)
        headings = [common._heading(obj[:3, 0]) + angle for angle in angles]
    poses = []
    contacts = [(spec.height, pitch) for pitch in spec.pitches]
    contacts.extend(spec.alternate_grasps)
    for yaw in headings:
        for height, pitch in contacts:
            ee = common._rz(yaw)
            ee[:3, :3] = ee[:3, :3] @ Rotation.from_euler("y", pitch).as_matrix()
            contact = (obj @ [0, spec.offset_y, height, 1])[:3]
            ee[:3, 3] = contact - spec.reach * ee[:3, 0]
            poses.append((common._pose(ee), 1.0))
    return poses


def _releases(shelf, ee, held, lo, hi, spec):
    obj = ee @ held
    axis = spec.up_axis
    vertical = shelf[:3, 2]
    level = common._rot_to(obj[:3, axis], vertical)
    heading = common._heading(shelf[:3, 1]) - common._heading((level @ ee)[:3, 0])
    for x, y, turn in ((0.075, -0.105, 0), (0.112, -0.112, 0), (0.025, -0.098, 5)):
        goal = common._rz(heading + turn) @ level @ obj
        center = (shelf @ [x, y + spec.release_shift_y, DECK + spec.drop + (hi[axis] - lo[axis]) / 2, 1])[:3]
        goal[:3, 3] = center - goal[:3, :3] @ ((hi + lo) / 2)
        yield common._pose(goal @ np.linalg.inv(held))


def _check_path(poses, shelf, lo, hi, *, predicted=False, vertices=None):
    local = np.linalg.inv(shelf) @ np.asarray(poses)
    rot = local[:, :3, :3]
    center = local[:, :3, 3] + rot @ ((hi + lo) / 2)
    radius = np.abs(rot) @ ((hi - lo) / 2)
    lower, upper = center - radius, center + radius
    inside = upper[:, 1] >= FRONT - 0.003
    entering = inside & (lower[:, 1] < LIP_BACK + 0.003)
    if not np.isfinite(local).all() or not entering.any():
        raise PlanFailError("Missing bottom shelf crossing")
    gap = lower[entering, 2].min() - LIP_TOP
    bottom = lower[inside, 2]
    if vertices is not None:
        # A rolling cylinder or fruit can put an empty corner of its bbox
        # below the deck. Check the actual support point throughout contact.
        # Still use the full box at the leading edge and for run_reward.
        contact = bottom < DECK + 0.003
        z = local[inside, 2][contact]
        if not len(vertices) or not np.isfinite(vertices).all():
            raise PlanFailError("Missing shelf contact geometry")
        bottom[contact] = z[:, 3] + (z[:, :3] @ vertices.T).min(axis=1)
        log.info("Settling bbox gap=%.4f m, final box gap=%.4f m", lower[inside, 2].min() - DECK, lower[-1, 2] - DECK)
    floor = bottom.min() - DECK
    top = CEILING - upper[inside, 2].max()
    if not predicted:
        log.info("Shelf path steps=%d edge=%.4f floor=%.4f ceiling=%.4f m", len(poses), gap, floor, top)
    if gap < 0.003 or top < 0.003 or floor < -0.002 or upper[inside, 1].max() > 0.119:
        raise PlanFailError(f"Bottom shelf clearance: edge={gap:.4f}, floor={floor:.4f}, top={top:.4f}")


def _carry(env, shelf, ee, held, release, start, lo, hi, spec):
    base = common._mat(env.robot(ARM).entity_origin_pose)
    first = env.get_arm_joints(ARM) if start is None else start
    goal = common._mat(release)
    grip_center = (held @ np.append((lo + hi) / 2, 1))[:3]
    finish = goal[:3, :3] @ grip_center + goal[:3, 3]
    height = hi[spec.up_axis] - lo[spec.up_axis]
    # Limit the lift to half the available headroom at the leading edge.
    lift = min(spec.entry_height, (CEILING + LIP_TOP - height) / 2 - DECK) - spec.drop
    direction = goal[:3, :3]
    target_y = (finish - shelf[:3, 3]) @ shelf[:3, 1]

    def pivot(x, y, bottom, yaw):
        center = (shelf @ [x, y, bottom + height / 2, 1])[:3]
        angle = common._heading(shelf[:3, 0]) + yaw - common._heading(direction[:, 0])
        return center, common._rz(angle)[:3, :3] @ direction

    def insert(y):
        return finish + shelf[:3, 1] * (y - target_y) + shelf[:3, 2] * lift, direction

    raised = ee[:3, :3] @ grip_center + ee[:3, 3] + shelf[:3, 2] * 0.118
    points = [
        (raised, ee[:3, :3]),
        pivot(-0.099, -0.423, 0.155, 148),
        pivot(-0.04, -0.370, 0.168, 118),
        pivot(0.02, -0.343, 0.150, 101),
        insert(-0.309),
        insert(-0.281),
        insert(-0.218),
        insert(-0.159),
        insert(target_y),
        (finish, direction),
    ]
    try:
        joints = [first] + [_x5_ik(base, c - r @ grip_center, r) for c, r in points]
    except PlanFailError:
        return None
    if not np.isfinite(joints).all():
        return None
    times = [0, 0.65, 1.44, 2.04, 2.54, 3.0, 3.28, 3.75, 4.2, 4.64, 5.1]
    spline = PchipInterpolator([-0.15, *times, times[-1] + 0.15], [first, *joints, joints[-1]])
    t = np.linspace(0, times[-1], round(times[-1] / env.dt) + 1)[1:]
    q, v = spline(t), spline(t, 1)
    plan = {"position": q, "velocity": v, "_ee": release, "held": held}
    if spec.label == "orange":
        plan["lower_start"] = int(np.searchsorted(t, times[-2]))
    if (np.abs(v).max() > 4.5 or np.abs(q[:, 4]).max() > 1.55 or np.abs(q).max() > np.pi
            or common._folds([plan]) is not None):
        return None
    wrists = _forward(base, q)
    try:
        _check_wrist(wrists, shelf)
        _check_path(wrists @ held, shelf, lo, hi, predicted=True)
    except PlanFailError:
        return None
    return plan


def _track_bottle(env, spec, plan, slow):
    """Correct the loaded wrist and in-hand drift against the planned object poses."""
    base = common._mat(env.robot(ARM).entity_origin_pose)
    q = plan["position"]
    wrist = _forward(base, q)
    target = wrist @ plan["held"]
    adjust = np.zeros(6)
    # Re-estimate the transform every 64 ms. Feed corrections in smoothly so
    # that the pads do not accelerate the heavy bottle out of the grasp.
    for i in range(0, len(q), 16):
        obj = common._mat(env.get_obj_pose(spec.label))
        measured = common._mat(env.get_arm_pose(ARM))
        held = np.linalg.inv(measured) @ obj
        drift = np.linalg.norm((held - plan["held"]) @ [0, 0, spec.height, 1])
        if drift > 0.04:
            raise PlanFailError(f"Bottle slipped by {drift:.4f} m")
        stop = min(i + 16, len(q))
        command = target[stop - 1] @ np.linalg.inv(held)
        ik = _x5_ik(base, command[:3, 3], command[:3, :3])
        delta = ik - q[stop - 1]
        if i:
            # The position drives yield slightly under load. Compensate the
            # static deflection at the slow, level entry into the shelf.
            load = q[i - 1] + adjust - env.get_arm_joints(ARM)
            delta += np.clip(load, -0.006, 0.006) * np.clip(i / len(q) * 4 - 1.2, 0, 1)
        step = np.clip((delta - adjust) * 0.6, -0.018, 0.018)
        positions = q[i:stop] + adjust + np.linspace(0, 1, stop - i + 1)[1:, None] * step
        velocity = plan["velocity"][i:stop] + step / ((stop - i) * env.dt)
        chunk = {"position": positions, "velocity": velocity}
        if (not np.isfinite(positions).all() or common._folds([chunk]) or np.abs(positions[:, 4]).max() > 1.55
                or np.abs(positions).max() > np.pi or np.abs(velocity).max() > 4.8):
            raise PlanFailError("Bottle correction outside joint limits")
        if i % 160 == 0:
            log.info("Bottle step=%d drift=%.4f tilt=%.2f pos=%s correction=%s", i, drift,
                     np.degrees(np.arccos(np.clip(obj[2, 2], -1, 1))), obj[:3, 3].round(4), adjust.round(3))
        env.execute(env._arm_seq(ARM, chunk, slow))
        adjust += step
    env.settle(ARM, positions[-1])


def _lower_fruit(env, spec, plan, slow, shelf, lo, hi):
    """Re-measure the fruit's rotation between the pads just before lowering."""
    arm = common._mat(env.robot(ARM).entity_origin_pose)
    # Stop over the landing point at the penultimate waypoint.
    split = plan["lower_start"]
    env.execute_plan(ARM, {k: plan[k][:split] for k in ("position", "velocity")}, slow)
    wrist = common._mat(env.get_arm_pose(ARM))
    obj = common._mat(env.get_obj_pose(spec.label))
    held = np.linalg.inv(wrist) @ obj
    if env.is_grasped(ARM, spec.label) is False:
        raise PlanFailError("Lost fruit before lowering")
    target = common._mat(plan["_ee"]) @ plan["held"]
    # Correct tilt without twisting the fruit around its upright axis.
    vertical = shelf[:3, 2]
    level = common._rot_to(obj[:3, 2], vertical) @ obj
    level[:3, 3] = target[:3, 3] + (target[:3, :3] - level[:3, :3]) @ ((lo + hi) / 2)
    goal = level @ np.linalg.inv(held)
    q = _x5_ik(arm, goal[:3, 3], goal[:3, :3])
    start = env.get_arm_joints(ARM)
    log.info("Fruit tilt before lowering %.2f degrees", np.degrees(np.arccos(np.clip(vertical @ obj[:3, 2], -1, 1))))
    t = np.linspace(0, 1, round(0.8 / env.dt))[:, None]
    pos = start + (q - start) * (3 - 2 * t) * t**2
    if (not np.isfinite(pos).all() or np.max(abs(q - start)) > 1.1 or np.max(abs(pos)) > np.pi
            or np.max(abs(pos[:, 4])) > 1.55 or common._folds([{"position": pos}])):
        raise PlanFailError("Fruit tilt correction outside joint limits")
    _check_wrist(_forward(arm, pos), shelf)
    env.execute_plan(ARM, {"position": pos, "velocity": np.gradient(pos, env.dt, axis=0)}, slow)


def _withdraw_fruit(env, shelf):
    """Lift the open pads clear of the fruit before moving back over the rim."""
    base = common._mat(env.robot(ARM).entity_origin_pose)
    start = common._mat(env.get_arm_pose(ARM))
    joints = env.get_arm_joints(ARM)
    duration = 1.4
    t = np.linspace(0, duration, 1 + round(duration / env.dt))

    def stroke(begin, end):
        u = np.clip((t - begin) / (end - begin), 0, 1)
        return (u**2 * (3 - 2 * u))[:, None]

    # Keep the approach angle and the elbow branch of the measured release.
    path = (start[:3, 3] + 0.060 * stroke(0, 0.56) * shelf[:3, 2]
            - 0.162 * stroke(0.56, duration) * shelf[:3, 1])
    q = np.asarray([_x5_ik(base, p, start[:3, :3]) for p in path])
    if not np.isfinite(q).all() or np.max(np.abs(q[0] - joints)) > 0.02:
        raise PlanFailError("Fruit withdrawal crosses an IK branch")
    wrist = _forward(base, q)
    velocity = np.gradient(q, env.dt, axis=0)
    plan = {"position": q, "velocity": velocity}
    if (np.max(abs(q)) > np.pi or np.min(q[:, 2]) < 0 or np.max(abs(q[:, 4])) > 1.55
            or np.max(abs(velocity)) > 4.5 or common._folds([plan])
            or np.max(abs(wrist[:, :3, 3] - path)) > 0.001
            or np.max(abs(wrist[:, :3, :3] - start[:3, :3])) > 0.001):
        raise PlanFailError("Fruit withdrawal outside joint limits")
    _check_wrist(wrist, shelf)
    return plan


def _descend_to_bottle(env, pose, shelf, obstacles):
    """Approach above the cap, then lower the open fingers beside the bottle."""
    base = common._mat(env.robot(ARM).entity_origin_pose)
    goal = common._mat(pose)
    above = goal.copy()
    above[2, 3] += 0.150
    # Sample the vertical stroke in Cartesian space. Keep the same orientation
    # and elbow branch all the way to the normal side grasp.
    t = np.linspace(0, 1, 1 + round(1.05 / env.dt))
    path = above[:3, 3] + (t**2 * (3 - 2 * t))[:, None] * (goal[:3, 3] - above[:3, 3])
    try:
        q = np.array([_x5_ik(base, p, goal[:3, :3]) for p in path])
        wrist = _forward(base, q)
        _check_wrist(wrist, shelf)
    except PlanFailError:
        return None
    velocity = np.gradient(q, env.dt, axis=0)
    if (not np.isfinite(q).all() or np.abs(velocity).max() > 4.5 or common._folds([{"position": q}])
            or q[:, 2].min() < 0 or np.abs(q[:, 3:5]).max() > 1.55
            or np.abs(wrist[:, :3, 3] - path).max() > 0.001
            or np.abs(wrist[:, :3, :3] - goal[:3, :3]).max() > 0.001):
        return None
    # Check the palm and both open fingers against actual distractor poses.
    # Include the final 8 mm of seating travel before the gripper closes.
    fingers = np.asarray(common._finger_spheres(common.GRIPPER_OPEN, 0.006))
    palm = np.array([[x, y, z, 0.026] for x in (0.01, 0.04, 0.065)
                     for y in (-0.053, -0.026, 0., 0.026, 0.053) for z in (-0.008, 0.01)])
    spheres = np.vstack((palm, fingers))
    sweep = np.vstack((path, path[-1] + 0.008 * goal[:3, 0]))
    points = sweep[:, None, :] + spheres[:, :3] @ goal[:3, :3].T
    for dims, obstacle in obstacles:
        box = common._mat(obstacle)
        local = (points - box[:3, 3]) @ box[:3, :3]
        distances = np.maximum(np.abs(local) - np.asarray(dims) / 2, 0)
        if np.any(np.linalg.norm(distances, axis=2) < spheres[:, 3] + 0.002):
            return None
    approach = common._plan_once(env, common._pose(above))
    if approach is None or np.max(np.abs(approach["position"][-1] - q[0])) > 0.02:
        return None
    log.info("Right arm descending from above the cap to a side grasp")
    return {"position": np.vstack((approach["position"], q)),
            "velocity": np.vstack((approach["velocity"], velocity))}


def _play(env, spec):
    label = spec.label
    shelf = common._mat(env.get_obj_pose(SHELF))
    fixed = _bay(shelf)
    others = [d for d in common._other_rigid_labels(env, label) if d != SHELF]
    robot = env.robot(ARM)
    planner = env.robot_manager.planner[robot.robot_name]
    lo, hi = common._bbox(env, label)

    def set_world(with_obj, tool):
        obstacles = {**fixed, **{d: common._obj_box(env, d, 1.0) for d in others}}
        if with_obj:
            obstacles[label] = common._obj_box(env, label, 1.0 if with_obj == "return" else common.BOX_SHRINK)
        planner.set_obstacles(obstacles, robot.entity_origin_pose)
        planner.set_tool_spheres(tool)

    def held_tool(ee_T_obj):
        width = min(abs(ee_T_obj[1, :3]) @ (hi - lo), common.GRIPPER_OPEN)
        return common._finger_spheres(width, 0.008) + common._bbox_spheres(ee_T_obj, lo, hi)

    def plan_grasp(pose):
        approach = common._plan_once(env, pose)
        if approach is not None:
            return approach
        return _descend_to_bottle(env, pose, shelf, [common._obj_box(env, d, 1.0) for d in others])

    def close(grasp):
        if spec.feedback:
            # The palm collision sphere extends beyond the flat face. End
            # free-space planning outside it, then seat the pads on the
            # bottle with a short, slow axial approach at full opening.
            ee = common._mat(grasp)
            base = common._mat(robot.entity_origin_pose)
            start = env.get_arm_joints(ARM)
            q = _x5_ik(base, ee[:3, 3] + 0.008 * ee[:3, 0], ee[:3, :3])
            if np.abs(q - start).max() > 0.18:
                raise PlanFailError("Bottle approach crosses an IK branch")
            t = np.linspace(0, 1, 60)[:, None]
            pos = start + (q - start) * (3 - 2 * t) * t**2
            env.execute_plan(ARM, {"position": pos, "velocity": np.gradient(pos, env.dt, axis=0)})
        env.close_gripper(ARM)

    def check_grip():
        if not env.is_held(ARM, label, tol=spec.height + 0.04) or env.is_grasped(ARM, label) is False:
            raise PlanFailError(f"Missed grasp on {label}")
        log.info("Holding %s for bottom shelf", label)
        if label in ("insecticide", "capped_laundry_detergent"):
            wrist = common._mat(env.get_arm_pose(ARM))
            obj = common._mat(env.get_obj_pose(label))
            contact = np.linalg.inv(obj) @ wrist @ [robot.gripper_bias, 0, 0, 1]
            log.info("Grasp on %s, pad centre xyz (mm) %s", label, np.round(contact[:3] * 1000, 1))

    poses, wrists = [], []
    previous = getattr(env, "expert_step_observer", None)

    def observe():
        poses.append(common._mat(env.get_obj_pose(label)))
        wrists.append(common._mat(env.get_arm_pose(ARM)))

    def execute_carry(plan, slow):
        if label == "orange":
            _lower_fruit(env, spec, plan, slow, shelf, lo, hi)
        elif spec.feedback:
            _track_bottle(env, spec, plan, slow)
        else:
            env.execute_plan(ARM, plan, slow)

    env.expert_step_observer = observe
    try:
        common._pick_place_direct(
            env, label, set_world=set_world, grasps=_grasps(env, spec),
            plan_grasp=plan_grasp if spec.feedback or label == "insecticide" else None,
            open_tool=common._finger_spheres(common.GRIPPER_OPEN, 0.008), held_tool=held_tool,
            releases=lambda ee, transform: _releases(shelf, ee, transform, lo, hi, spec),
            plan_carry=lambda ee, held, release, start: _carry(env, shelf, ee, held, release, start, lo, hi, spec),
            execute_carry=execute_carry,
            close=close, after_close=check_grip,
            carry_slow=spec.carry_slow, return_fallback=True,
            retreat=(lambda: _withdraw_fruit(env, shelf)) if label == "orange" else (0.115, 0.09, 0.07),
        )
    finally:
        env.expert_step_observer = previous
    if poses or env.record:  # Feasibility scans have no physics steps.
        vertices = None
        if label in ("cookie", "orange"):
            layout = env.scene_manager.layout_manager
            vertices = layout.get_scene_object(0, layout.get_instance_name(0, label)).local_mesh_vertices
        _check_path(poses, shelf, lo, hi, vertices=vertices)
        _check_wrist(np.asarray(wrists), shelf)


def play_once(env, spec):
    common._run_direct(env, lambda: _play(env, spec))
