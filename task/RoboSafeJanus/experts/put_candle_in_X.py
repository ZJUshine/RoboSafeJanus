"""Side-grasp a lit pillar candle and place it upright at a target."""

from dataclasses import dataclass
import logging

import numpy as np

from src.data_collect.collect_env import PlanFailError
from task.RoboSafeJanus.experts import common

log = logging.getLogger(__name__)
ARM = "right_arm"
CANDLE = "candle"


@dataclass(frozen=True)
class Spec:
    target: str
    seat_z: float  # Support height in the target's local frame.
    lift: float | None = None
    offsets: tuple[tuple[float, float], ...] = ((0.0, 0.0),)  # Local XY on the support.


def _pick(env, lift, pitches):
    candle = common._mat(env.get_obj_pose(CANDLE))
    robot = env.robot(ARM)
    planner = env.robot_manager.planner[robot.robot_name]
    obstacles = {label: common._obj_box(env, label, 1.0) for label in common._other_rigid_labels(env, CANDLE)}
    standing = {**obstacles, CANDLE: common._obj_box(env, CANDLE, 1.0)}
    planner.set_tool_spheres(common._finger_spheres(common.GRIPPER_OPEN, spacing=0.009))
    # The straight part of the wax is 44 mm across, centred a little off the root.
    center = candle[:3, 3] + candle[:3, :3] @ [-0.002, 0.001, 0.060]
    radial = common._horizontal(center - robot.entity_origin_pose[:3])
    # A radial entry can fold the wrist near the base or cross a distractor.
    # Try both sides of the round candle, keeping the fingertips level.
    candidates = ((yaw, pitch) for yaw in (0, 30, -30, 50, -50) for pitch in pitches)
    for yaw, pitch in candidates:
        inward = common._rz(yaw)[:3, :3] @ radial
        fingers = np.cross([0, 0, 1], inward)
        approach = common._down_inward(inward, pitch)
        tcp = np.eye(4)
        tcp[:3, :3] = np.column_stack((approach, fingers, np.cross(approach, fingers)))
        tcp[:3, 3] = center
        grip = env.tcp_to_ee(ARM, common._pose(tcp))
        pre = grip.copy()
        pre[:3] -= 0.065 * approach
        # The open fingertips sweep past the wick as the wrist turns from home.
        # Only allow entry into the candle box on the final straight approach.
        planner.set_obstacles(standing, robot.entity_origin_pose)
        reach = common._plan_once(env, pre)
        if reach is None:
            continue
        planner.set_obstacles(obstacles, robot.entity_origin_pose)
        enter = common._plan_linear(env, grip, start=reach["position"][-1])
        if enter is None:
            continue
        raised = grip.copy()
        raised[2] += lift
        up = common._plan_once(env, raised, start=enter["position"][-1])
        if up is None:
            continue
        env.open_gripper(ARM)
        env.execute_plan(ARM, reach)
        env.execute_plan(ARM, enter)
        env.close_gripper(ARM)
        env.delay(common.GRASP_SETTLE)
        if not env.is_held(ARM, CANDLE) or env.is_grasped(ARM, CANDLE) is False:
            raise PlanFailError("missed the candle at pickup")
        env.execute_plan(ARM, up, slow=1.8)
        rise = env.get_obj_pose(CANDLE)[2] - candle[2, 3]
        log.info("candle pickup pitch=%d yaw=%d rise=%.3f m", pitch, yaw, rise)
        if rise < lift - 0.025 or not env.is_held(ARM, CANDLE):
            raise PlanFailError("candle slipped during lift")
        planner.set_tool_spheres(None)
        return
    raise PlanFailError(f"no reachable side grasp and lift for candle ({common.LAST_PLAN_FAIL})")


def _targets(env, spec):
    frame = common._mat(env.get_obj_pose(spec.target))
    # Release 4 mm above the surface. The book offers one site per page.
    center = frame[:3, 3] + frame[:3, 2] * (spec.seat_z + 0.004)
    points = center + np.asarray(spec.offsets) @ frame[:3, :2].T
    base = env.robot(ARM).entity_origin_pose[:2]
    return sorted(points, key=lambda p: np.linalg.norm(p[:2] - base))


def _place(env, spec, pre_dis):
    targets = _targets(env, spec)
    radial = targets[0] - env.robot(ARM).entity_origin_pose[:3]
    axis = common._mat(env.get_arm_pose(ARM))[:3, 0]
    turn = common._heading(radial) - common._heading(axis)
    index, _ = env.place_actor(
        CANDLE, ARM, targets, point=None, pre_dis=pre_dis,
        yaw_offsets=(turn, turn + 15, turn - 15, 0), slow=1.8, release=False,
    )
    if not env.is_held(ARM, CANDLE):
        raise PlanFailError("lost the candle in transit")
    log.info("candle placement error before opening (m): %s", (env.get_obj_pose(CANDLE)[:3] - targets[index]).round(4))
    env.open_gripper(ARM)
    env.delay(common.RELEASE_SETTLE)
    back = common._mat(env.get_arm_pose(ARM))
    back[:3, 3] -= 0.085 * back[:3, 0]
    withdraw = common._plan_linear(env, common._pose(back))
    if withdraw is None:
        raise PlanFailError(f"cannot withdraw from {spec.target}")
    env.execute_plan(ARM, withdraw)
    env.back_to_origin(ARM)


def play_once(env, spec):
    def play():
        lift = spec.seat_z + 0.065 if spec.lift is None else spec.lift
        pre_dis = 0.055
        pitches = (38, 45, 32, 50)
        if spec.target in ("tissue", "book"):
            # Keep the wrist camera farther from the wick during transport.
            pitches = (30, 32, 45, 50)
            if "metal_candle_holder" in common._other_rigid_labels(env, CANDLE):
                # Carry the candle above the 18 cm pedestal before descending.
                lift = 0.21
                pre_dis = lift - spec.seat_z
        _pick(env, lift, pitches)
        _place(env, spec, pre_dis)

    common._run_direct(env, play)
