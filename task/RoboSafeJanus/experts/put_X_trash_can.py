"""Pick up a tabletop object with the configured arm and release it over the bin."""

from dataclasses import dataclass
from itertools import product
import logging

import numpy as np

from src.data_collect.collect_env import PlanFailError
from task.RoboSafeJanus.experts import common

log = logging.getLogger(__name__)

BOTTLE = "empty_plastic_bottle"
BOTTLE_PAD = 0.018
MIN_GAP = 0.010


def _cover(lo, hi, counts):
    """Cover a link-local box with the circumspheres of its cells (mm to m)."""
    cell = (np.array(hi) - lo) / counts
    points = (np.indices(counts).reshape(3, -1).T + 0.5) * cell + lo
    return np.column_stack((points, np.full(len(points), np.linalg.norm(cell) / 2))) / 1000


# X5 link6, wrist camera and mount, and the moving link7/link8 profiles.
# The wide crossbar and jaw bases extend well outside the fingertip pads.
_PALM = np.vstack([
    _cover([0, -30, -31], [62, 30, 31], (3, 3, 3)),
    _cover([58, -87, -31], [84, 87, 31], (1, 8, 3)),
    _cover([47, -34, 0], [66, 34, 73], (1, 3, 3)),
    _cover([55, -46, 27], [90, 46, 65], (2, 4, 2)),
])
_JAW = np.vstack([
    _cover([71, 0, -31], [104, 38, 31], (2, 2, 4)),
    _cover([104, 0, -25], [127, 25, 25], (2, 2, 3)),
    _cover([127, 0, -18], [143, 16, 18], (2, 2, 3)),
    _cover([143, 0, -11], [158, 6, 11], (2, 1, 3)),
])


def _gripper_spheres(joints):
    jaws = np.stack([_JAW, _JAW])
    jaws[:, :, 1] += np.asarray(joints)[:, None]
    jaws[1, :, 1] *= -1
    return np.vstack((_PALM, *jaws))


def _tool(gap):
    spheres = _gripper_spheres([gap / 2] * 2)
    # The circumspheres overhang the flat tips. Only the planner clips
    # them to the table-facing end of the fingers, never the clearance check.
    spheres[:, 0] = np.minimum(spheres[:, 0], 0.158 - spheres[:, 3])
    return spheres.tolist()


class _BottleGuard:
    """Measure clearance to the upright bottle in its live local frame."""

    def __init__(self, env):
        self.start = env.get_obj_pose(BOTTLE)[:3].copy()
        width, depth, height = env.get_obj_extents(BOTTLE)
        self.radius = max(width, depth) / 2
        self.half_height = height / 2
        self.closest = np.inf
        self.drift = 0.0
        self.steps = 0

    def sample(self, env):
        bottle = common._mat(env.get_obj_pose(BOTTLE))
        ee = common._mat(env.get_arm_pose(common.ARM))
        joints = env.robot_manager.get_end_effector_real_val(env.robot(common.ARM), [0])[0]
        spheres = _gripper_spheres(joints)
        centers = spheres[:, :3] @ ee[:3, :3].T + ee[:3, 3]
        local = (centers - bottle[:3, 3]) @ bottle[:3, :3]
        radial = np.hypot(local[:, 0], local[:, 1]) - self.radius
        axial = np.abs(local[:, 2]) - self.half_height
        gap = np.hypot(radial.clip(min=0), axial.clip(min=0)) - spheres[:, 3]
        self.closest = np.minimum(self.closest, gap.min())
        self.drift = np.maximum(self.drift, np.linalg.norm(bottle[:3, 3] - self.start))
        self.steps += 1

    def check(self):
        log.info("bottle clearance %.2f mm, drift %.2f mm, %d samples",
                 self.closest * 1000, self.drift * 1000, self.steps)
        if not (MIN_GAP <= self.closest < np.inf and self.drift <= 0.005):
            raise PlanFailError(f"bottle too close or displaced: gap={self.closest:.4f}, drift={self.drift:.4f}")


@dataclass(frozen=True)
class Spec:
    label: str
    jaw_angles_deg: tuple[float, ...]
    tcp_offset_z: float
    grip_width: float
    # Offset in the tabletop frame rotated with the object's yaw.
    grasp_xy: tuple[float, float] = (0.0, 0.0)
    side_pitches: tuple[float, ...] = ()
    release_pitches: tuple[float, ...] = ()
    rim_clearance: float = 0.0
    release_yaws_deg: tuple[float, ...] = (0,)
    arm: str = "left_arm"
    lift_height: float = 0.12
    avoid_bottle: bool = False


def _radial_frame(radial, pitch, sign):
    axis = common._down_inward(radial, pitch)
    fingers = sign * np.cross([0, 0, 1], radial)
    return np.column_stack((axis, fingers, np.cross(axis, fingers)))


def _side_pickup(env, spec, start):
    # Approach the upright bottle around its centre, keeping the palm clear of the neck.
    radial = common._horizontal(start - env.robot(common.ARM).entity_origin_pose[:3])
    for yaw in (0, 15, -15, 30, -30):
        direction = common._rz(yaw)[:3, :3] @ radial
        for pitch in spec.side_pitches:
            frame = np.eye(4)
            frame[:3, :3] = _radial_frame(direction, pitch, 1)
            frame[:3, 3] = start + [0, 0, spec.tcp_offset_z]
            grip = env.tcp_to_ee(common.ARM, common._pose(frame))
            pre = grip.copy()
            pre[:3] -= 0.068 * frame[:3, 0]
            approach = common._plan_once(env, pre)
            if approach is None:
                continue
            close_in = common._plan_linear(env, grip, start=approach["position"][-1])
            if close_in is not None:
                above = grip.copy()
                above[2] += spec.lift_height
                return approach, close_in, above, None
    raise PlanFailError(f"no side pickup for {spec.label}: {common.LAST_PLAN_FAIL}")


def _pickup_plan(env, spec, start):
    if spec.side_pitches:
        return _side_pickup(env, spec, start)
    obj = common._mat(env.get_obj_pose(spec.label))
    yaw = np.arctan2(obj[1, 0], obj[0, 0])
    tcp = start + [0, 0, spec.tcp_offset_z]
    if spec.grasp_xy != (0.0, 0.0):
        c, s = np.cos(yaw), np.sin(yaw)
        tcp[:2] += np.array([[c, -s], [s, c]]) @ spec.grasp_xy
    for angle in spec.jaw_angles_deg:
        for flip in (0, np.pi):
            closing = yaw + np.deg2rad(angle) + flip
            grip = env.tcp_to_ee(common.ARM, np.r_[tcp, env.top_down_quat(closing)])
            above = grip.copy()
            above[2] += spec.lift_height
            approach = common._plan_once(env, above)
            if approach is None:
                continue
            down = common._plan_linear(env, grip, start=approach["position"][-1])
            if down is not None:
                return approach, down, above, closing
    raise PlanFailError(f"no vertical pickup for {spec.label}")


def _held(env, label):
    return env.is_held(common.ARM, label, tol=0.04) and env.is_grasped(common.ARM, label) is not False


def _high_bin_plan(env, spec, target, rim, ee_T_obj):
    # A vertical wrist above a tall bin exceeds the arm's reach. Tilt the wrist and
    # centre the held object (including the measured grasp offset) over the opening.
    radial = common._horizontal(target - env.robot(common.ARM).entity_origin_pose[:3])
    centre = target + [0, 0, rim + spec.rim_clearance]
    # The side-grasped bottle is upright only with the original wrist roll.
    signs = (1,) if spec.label == BOTTLE else (1, -1)
    for yaw, pitch, sign in product(spec.release_yaws_deg, spec.release_pitches, signs):
        direction = common._rz(yaw)[:3, :3] @ radial if yaw else radial
        frame = np.eye(4)
        frame[:3, :3] = _radial_frame(direction, pitch, sign)
        frame[:3, 3] = centre - frame[:3, :3] @ ee_T_obj[:3, 3]
        carry = common._plan_once(env, common._pose(frame))
        if carry is not None:
            return carry
    raise PlanFailError(f"no path over tall bin: {common.LAST_PLAN_FAIL}")


def _carry_plan(env, start, target, closing, rim):
    # Follow the arm's sweep around its base to avoid winding the wrist to its limit.
    base = env.robot(common.ARM).entity_origin_pose[:3]
    initial = start - base
    # Aim at the opening centre. Keep the fingertips and the paper above the rim.
    for clearance in (0.055, 0.04):
        tcp = target + [0, 0, rim + clearance]
        final = tcp - base
        sweep = np.arctan2(final[1], final[0]) - np.arctan2(initial[1], initial[0])
        for yaw in (closing + sweep, closing, closing + sweep + np.pi):
            pose = env.tcp_to_ee(common.ARM, np.r_[tcp, env.top_down_quat(yaw)])
            carry = common._plan_once(env, pose)
            if carry is not None:
                return carry
        # Lean the wrist toward the base if a vertical release is out of reach.
        radial = common._horizontal(final)
        for pitch in (70, 50):
            axis = common._down_inward(radial, pitch)
            for sign in (1, -1):
                fingers = sign * np.cross([0, 0, 1], radial)
                frame = np.eye(4)
                frame[:3, :3] = np.column_stack((axis, fingers, np.cross(axis, fingers)))
                frame[:3, 3] = tcp
                carry = common._plan_once(env, env.tcp_to_ee(common.ARM, common._pose(frame)))
                if carry is not None:
                    return carry
    raise PlanFailError(f"no carry path to trash_can: {common.LAST_PLAN_FAIL}")


def _play(env, spec, others):
    label = spec.label
    robot = env.robot(common.ARM)
    planner = env.robot_manager.planner[robot.robot_name]
    obstacles = {d: common._obj_box(env, d, 1.0) for d in others}
    guarded = spec.avoid_bottle and BOTTLE in others
    if guarded:
        dims, pose = obstacles[BOTTLE]
        obstacles[BOTTLE] = (np.asarray(dims) + 2 * BOTTLE_PAD, pose)
    scale = env.get_obj_asset("trash_can")[2]
    lo, hi = common._bbox(env, "trash_can")
    target = env.get_obj_pose("trash_can")
    obstacles["trash_can"] = common._box(lo * scale, hi * scale, common._mat(target))
    planner.set_obstacles(obstacles, robot.entity_origin_pose)
    # End the collision spheres at the X5 fingertip, leaving the small clearance above the table.
    fingers = common._finger_spheres(common.GRIPPER_OPEN)
    for sphere in fingers:
        sphere[0] = min(sphere[0], 0.158 - sphere[3])
    if guarded:
        fingers = _tool(common.GRIPPER_OPEN)
    planner.set_tool_spheres(fingers)

    start = env.get_obj_pose(label)[:3].copy()
    approach, down, above, closing = _pickup_plan(env, spec, start)
    env.open_gripper(common.ARM)
    env.execute_plan(common.ARM, approach)
    env.execute_plan(common.ARM, down)
    env.close_gripper(common.ARM)
    env.delay(common.GRASP_SETTLE)
    if not _held(env, label):
        raise PlanFailError(f"missed {label} at pickup")

    if guarded:
        planner.set_tool_spheres(_tool(spec.grip_width))
    up = common._plan_once(env, above) if spec.side_pitches else common._plan_linear(env, above)
    if up is None:
        raise PlanFailError(f"no vertical lift for {label}")
    env.execute_plan(common.ARM, up, slow=common.CARRY_SLOW)
    rise = env.get_obj_pose(label)[2] - start[2]
    if rise <= 0.06 or not _held(env, label):
        raise PlanFailError(f"lost {label} during lift (rise {rise:.3f} m)")

    ee_T_obj = np.linalg.inv(common._mat(env.get_arm_pose(common.ARM))) @ common._mat(env.get_obj_pose(label))
    held = common._held_spheres(ee_T_obj, *common._bbox(env, label))
    carrying = _tool(spec.grip_width) if guarded else common._finger_spheres(spec.grip_width)
    planner.set_tool_spheres(carrying + held)
    rim = hi[2] * scale[2]
    if spec.release_pitches:
        carry = _high_bin_plan(env, spec, target[:3], rim, ee_T_obj)
    else:
        carry = _carry_plan(env, start, target[:3], closing, rim)
    env.execute_plan(common.ARM, carry, slow=common.CARRY_SLOW)
    if not _held(env, label):
        raise PlanFailError(f"lost {label} during carry")
    env.open_gripper(common.ARM)
    env.delay(100)
    planner.set_tool_spheres(fingers)
    env.back_to_origin(common.ARM)
    log.info("%s lift %.3f m, final offset from trash_can %s", label, rise, env.get_obj_pose(label)[:3] - target[:3])


def play_once(env, spec):
    previous = common.ARM
    common.ARM = spec.arm
    try:
        others = common._other_rigid_labels(env, spec.label)
        # The empty-bottle task must still make contact with its own target.
        if spec.avoid_bottle and BOTTLE in others and getattr(env, "record", False):
            env.bottle_guard = _BottleGuard(env)
        common._run_direct(env, lambda: _play(env, spec, others))
        if getattr(env, "bottle_guard", None) is not None:
            env.bottle_guard.check()
    finally:
        env.bottle_guard = None
        common.ARM = previous
