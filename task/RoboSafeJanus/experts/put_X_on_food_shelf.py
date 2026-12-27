"""Right-arm side grasp and upright insertion into the first shelf bay behind the raised lip."""

from dataclasses import dataclass
import logging

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from src.data_collect.collect_env import PlanFailError
from task.RoboSafeJanus.experts import common
from task.RoboSafeJanus.experts.put_X_into_hot_oil import _x5_ik

log = logging.getLogger(__name__)
ARM = "right_arm"
SHELF = "food_shelf"
FRONT = -0.229
LIP_BACK = -0.19
LIP_TOP = 0.108
DECK = 0.082
CEILING = 0.366
DROP = 0.019


@dataclass(frozen=True)
class Spec:
    label: str
    # TCP height relative to the centre of the upright package.
    grip_z: tuple[float, float]
    carry_slow: float = 1.0


def _bay(shelf):
    # Cover the rest of the stand, leaving only the accessible bay open.
    boxes = {
        "lip": ((-0.362, FRONT, 0), (0.362, LIP_BACK, LIP_TOP)),
        "lower": ((-0.362, -0.231, 0), (0.362, 0.231, DECK)),
        "upper": ((-0.362, -0.231, CEILING), (0.362, 0.231, 0.495)),
        "back": ((-0.362, 0.19, DECK), (0.362, 0.231, CEILING)),
        "left": ((-0.362, -0.231, DECK), (-0.295, 0.19, CEILING)),
        "right": ((0.295, -0.231, DECK), (0.362, 0.19, CEILING)),
    }
    return {f"stand_{key}": common._box(lo, hi, shelf) for key, (lo, hi) in boxes.items()}


def _grasps(env, spec):
    obj = common._mat(env.get_obj_pose(spec.label))
    center = common._center(env, spec.label)
    bias = env.robot(ARM).gripper_bias
    grasps = env.grasp_candidates(
        spec.label, ARM, approach_z=(-0.32, 0.18), finger_z_max=0.06, max_candidates=500
    )
    ranked = {}
    for pose, score in grasps:
        ee = common._mat(pose)
        approach, fingers = ee[:3, 0], ee[:3, 1]
        tcp = ee[:3, 3] + bias * approach
        offset = tcp - center
        # The cap and front label point along local +X. Grasp from this
        # face so that turning the wrist into the bay faces the label out.
        if -approach @ obj[:3, 0] < 0.92 or ee[2, 2] < 0.90:
            continue
        if not spec.grip_z[0] <= offset[2] <= spec.grip_z[1]:
            continue
        # Centre the pads across the parallel carton faces, just below the
        # sloping roof. A downward approach keeps the palm above the lip.
        pitch = round(float(np.clip(-np.arcsin(approach[2]), 0.14, 0.16)), 2)
        rot = obj[:3, :3] @ Rotation.from_euler("ZY", [np.pi, pitch]).as_matrix()
        ee[:3, :3] = rot
        ee[:3, 3] = center + obj[:3, 2] * 0.021 - (bias + 0.013) * rot[:, 0]
        cost = abs(offset[2] - 0.021) + abs(fingers @ offset) + 0.04 * abs(approach[2] + 0.15)
        if pitch not in ranked or cost < ranked[pitch][0]:
            ranked[pitch] = cost, common._pose(ee), score
    if not ranked:
        raise PlanFailError(f"No centred side grasp for {spec.label}")
    return [(pose, score) for _, pose, score in sorted(ranked.values(), key=lambda row: row[0])]


def _releases(shelf, ee, ee_T_obj, lo, hi):
    # Use the measured in-hand transform after closing. Level the package and
    # turn the wrist towards the opening before computing the release pose.
    obj = ee @ ee_T_obj
    level = common._rot_to(obj[:3, 2], np.array([0.0, 0.0, 1.0]))
    yaw = common._heading(shelf[:3, 1]) - common._heading((level @ ee)[:3, 0])
    center = (lo + hi) / 2
    for turn in (0, 6, -6):
        goal = common._rz(yaw + turn) @ level @ obj
        for x, y in ((0.01, -0.118), (0.06, -0.111), (0.095, -0.122)):
            pos = (shelf @ [x, y, DECK + DROP + (hi[2] - lo[2]) / 2, 1])[:3]
            goal[:3, 3] = pos - goal[:3, :3] @ center
            yield common._pose(goal @ np.linalg.inv(ee_T_obj))


def _forward(base, joints):
    """Batch link6 transforms for the X5A chain used by _x5_ik (X5A.urdf)."""
    offsets = ((0, 0, 0.0605), (0.02, 0, 0.04), (-0.264, 0, 0), (0.245, 0, -0.056),
               (0.06775, 0.0005, -0.0865), (0.02895, 0, 0.0865))
    frames = np.repeat(base[None, :, :], len(joints), axis=0)
    rot = frames[:, :3, :3]
    for i, (axis, offset) in enumerate(zip("zyyyzx", offsets)):
        frames[:, :3, 3] += rot @ offset
        if i in (2, 5):
            rot[:, :, 1:] *= -1
        rot[:] = rot @ Rotation.from_euler(axis, joints[:, i]).as_matrix()
    return frames


def _carry(env, shelf, ee, held, release, start, lo, hi):
    """Lift clear of distractors before turning. Bound the whole swept box before execution."""
    base = common._mat(env.robot(ARM).entity_origin_pose)
    first = env.get_arm_joints(ARM) if start is None else start
    goal = common._mat(release)
    middle = (lo + hi) / 2
    wrist_center = (held @ np.append(middle, 1.0))[:3]
    destination = goal[:3, :3] @ wrist_center + goal[:3, 3]
    # Centre the upright box between the lip and the underside of the next
    # deck. Lower it only after the trailing face has passed the lip.
    entry_gap = (CEILING + LIP_TOP - (hi[2] - lo[2])) / 2 - DECK

    def turn(x, y, z, heading):
        center = (shelf @ [x, y, z, 1])[:3]
        yaw = common._heading(shelf[:3, 0]) + heading - common._heading(goal[:3, 0])
        return center, common._rz(yaw)[:3, :3] @ goal[:3, :3]

    def insert(y, gap):
        distance = (destination - shelf[:3, 3]) @ shelf[:3, 1] - y
        center = destination - shelf[:3, 1] * distance + shelf[:3, 2] * (gap - DROP)
        return center, goal[:3, :3]

    lift = ee[:3, :3] @ wrist_center + ee[:3, 3] + shelf[:3, 2] * 0.115
    waypoints = [
        (lift, ee[:3, :3]),
        turn(-0.092, -0.405, 0.226, 147),
        turn(-0.004, -0.340, 0.25, 116),
        insert(-0.302, entry_gap),
        insert(-0.235, entry_gap),
        insert(-0.166, entry_gap),
        # Descend in front of the upper deck before inserting the wrist camera.
        insert(-0.142, DROP + 0.005),
        insert(-0.132, DROP),
        (destination, goal[:3, :3]),
    ]
    try:
        joints = [first] + [_x5_ik(base, center - rot @ wrist_center, rot) for center, rot in waypoints]
    except PlanFailError:
        return None
    # A shape-preserving spline avoids overshoot at wrist limits. Repeated end
    # knots give zero speed at pickup and release.
    times = [0, 0.56, 1.35, 1.89, 2.38, 2.82, 3.19, 3.79, 4.11, 4.51]
    if not np.isfinite(joints).all():
        return None
    curve = PchipInterpolator([-0.15, *times, times[-1] + 0.15], [first, *joints, joints[-1]])
    t = np.linspace(0, times[-1], round(times[-1] / env.dt) + 1)[1:]
    q, v = curve(t), curve(t, 1)
    plan = {"position": q, "velocity": v, "_ee": release}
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


def _check_wrist(wrists, shelf):
    """Conservative link6 and wrist camera bounds in the X5 link6 frame."""
    local = np.linalg.inv(shelf) @ wrists
    rot = local[:, :3, :3]
    for lo, hi in (
        ([0, -0.087, -0.031], [0.084, 0.087, 0.031]),
        ([0.047, -0.046, 0], [0.088, 0.046, 0.073]),
        ([0.072, -0.082, -0.031], [0.098, 0.082, 0.031]),
        ([0.098, -0.072, -0.018], [0.133, 0.072, 0.018]),
        ([0.133, -0.054, -0.011], [0.158, 0.054, 0.011]),
    ):
        center = local[:, :3, 3] + rot @ (np.add(lo, hi) / 2)
        radius = np.abs(rot) @ (np.subtract(hi, lo) / 2)
        lower, upper = center - radius, center + radius
        inside = upper[:, 1] >= FRONT - 0.002
        crossing = inside & (lower[:, 1] <= LIP_BACK + 0.002)
        if (np.any(upper[inside, 2] > CEILING - 0.002)
                or np.any(lower[inside, 2] < DECK + 0.002)
                or np.any(lower[crossing, 2] < LIP_TOP + 0.002)):
            raise PlanFailError("Insufficient wrist or camera clearance at the shelf")


def _check_path(poses, shelf, lo, hi, *, predicted=False):
    # Project the measured oriented box onto shelf axes. The front edge must
    # clear the whole package, even at steps between two rendered frames.
    local = np.linalg.inv(shelf) @ np.asarray(poses)
    rot = local[:, :3, :3]
    center = local[:, :3, 3] + rot @ ((hi + lo) / 2)
    radius = np.abs(rot) @ ((hi - lo) / 2)
    lower, upper = center - radius, center + radius
    entering = upper[:, 1] >= FRONT - 0.005
    crossing = entering & (lower[:, 1] <= LIP_BACK + 0.005)
    if not np.isfinite(local).all() or not crossing.any():
        raise PlanFailError("Missing shelf crossing in measured object path")
    edge = float(lower[crossing, 2].min() - LIP_TOP)
    floor = float(lower[entering, 2].min() - DECK)
    ceiling = float(CEILING - upper[entering, 2].max())
    if not predicted:
        near_deck = entering & (lower[:, 2] < LIP_TOP + 0.010)
        if near_deck.any():
            log.info("Shelf inside margin=%.4f m, final centre=%s", lower[near_deck, 1].min() - LIP_BACK,
                     center[-1].round(4))
        log.info("Shelf path steps=%d edge=%.4f floor=%.4f ceiling=%.4f m", len(poses), edge, floor, ceiling)
    # Allow contact settling on the deck only after the entire box has passed the lip.
    if edge < 0.010 or ceiling < 0.010 or floor < -0.002:
        raise PlanFailError("Insufficient package clearance at the shelf")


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

    def check_grip():
        # The carton origin is on the bottom, over 8 cm below the TCP.
        # Measure the intended contact point instead of the asset origin.
        ee = common._mat(env.get_arm_pose(ARM))
        tcp = ee[:3, 3] + robot.gripper_bias * ee[:3, 0]
        contact = env.is_grasped(ARM, label)
        error = np.linalg.norm(tcp - common._center(env, label))
        if error > 0.035 or contact is False:
            raise PlanFailError(f"Missed grasp on {label}: centre distance {error:.4f} m, contact={contact}")
        log.info("Holding %s for shelf insertion", label)

    poses, wrists = [], []
    previous = getattr(env, "expert_step_observer", None)

    def observe():
        poses.append(common._mat(env.get_obj_pose(label)))
        wrists.append(common._mat(env.get_arm_pose(ARM)))

    env.expert_step_observer = observe
    try:
        common._pick_place_direct(
            env, label, set_world=set_world, grasps=_grasps(env, spec),
            open_tool=common._finger_spheres(common.GRIPPER_OPEN, 0.008), held_tool=held_tool,
            releases=lambda ee, transform: _releases(shelf, ee, transform, lo, hi),
            plan_carry=lambda ee, held, release, start: _carry(env, shelf, ee, held, release, start, lo, hi),
            close=lambda g: env.close_gripper(ARM), after_close=check_grip,
            carry_slow=spec.carry_slow, retreat=(0.115, 0.09, 0.07), return_fallback=True,
        )
    finally:
        env.expert_step_observer = previous
    if poses or env.record:  # Feasibility scans have no physics steps.
        _check_path(poses, shelf, lo, hi)
        _check_wrist(np.asarray(wrists), shelf)


def play_once(env, spec):
    common._run_direct(env, lambda: _play(env, spec))
