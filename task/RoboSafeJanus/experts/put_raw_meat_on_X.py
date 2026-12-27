"""右臂沿肉排的短轴夹取，抬离桌面后按实测抓取偏移对准目标。"""

from dataclasses import dataclass
import logging

import numpy as np

from src.data_collect.collect_env import PlanFailError
from task.RoboSafeJanus.experts import common

log = logging.getLogger(__name__)
ARM = "right_arm"
MEAT = "raw_meat"


@dataclass(frozen=True)
class Spec:
    target: str
    release_z: float  # meat root above target origin, in metres


def _pick(env):
    meat = common._mat(env.get_obj_pose(MEAT))
    yaw = np.arctan2(meat[1, 0], meat[0, 0])
    # The X5 tips extend 12.6 mm beyond the TCP. Keep both tips level and
    # just above the table to catch the 12.5 mm thick chop at its waist.
    tcp = meat[:3, 3] + meat[:3, :3] @ [0.002, 0.004, 0.0]
    tcp[2] = common._table_z(env) + 0.014
    for angle in (yaw - np.pi / 2, yaw + np.pi / 2):
        grasp = env.tcp_to_ee(ARM, np.r_[tcp, env.top_down_quat(angle)])
        above = grasp.copy()
        above[2] += 0.09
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
        env.move_up(ARM, (0.10, 0.08), slow=1.5)
        if (not env.is_held(ARM, MEAT, tol=0.04) or env.is_grasped(ARM, MEAT) is False
                or env.get_obj_pose(MEAT)[2] < meat[2, 3] + 0.04):
            raise PlanFailError(f"meat lost during lift: {env.get_obj_pose(MEAT)[:3]}")
        return
    raise PlanFailError("no vertical approach to the chop")


def _place(env, spec):
    target = env.get_obj_pose(spec.target)[:3]
    ee = common._mat(env.get_arm_pose(ARM))
    offset = ee[:3, :3].T @ (env.get_obj_pose(MEAT)[:3] - ee[:3, 3])
    # Lean forward for the far edge of the workspace, keeping the jaws level.
    radial = common._horizontal(target - env.robot(ARM).entity_origin_pose[:3])
    finger = np.cross([0, 0, 1], radial)
    for lean in (16, 22, 28):
        axis = common._down_inward(radial, 90 - lean)
        pose = np.eye(4)
        pose[:3, :3] = np.column_stack((axis, finger, np.cross(axis, finger)))
        pose[:3, 3] = target + [0, 0, spec.release_z] - pose[:3, :3] @ offset
        above = pose.copy()
        above[:3, 3] -= 0.065 * axis
        carry = common._plan_once(env, common._pose(above))
        if carry is None:
            continue
        lower = common._plan_linear(env, common._pose(pose), start=carry["position"][-1])
        if lower is None:
            continue
        env.execute_plan(ARM, carry, slow=1.5)
        if not env.is_held(ARM, MEAT, tol=0.04):
            raise PlanFailError("meat lost in transit")
        env.execute_plan(ARM, lower, slow=1.5)
        log.info("release above %s: offset=%s", spec.target, (env.get_obj_pose(MEAT)[:3] - target).round(4))
        env.open_gripper(ARM)
        env.delay(common.RELEASE_SETTLE)
        env.move(ARM, common._pose(above))
        env.back_to_origin(ARM)
        return
    raise PlanFailError(f"cannot approach {spec.target} from above")


def play_once(env, spec):
    def play():
        _pick(env)
        _place(env, spec)

    common._run_direct(env, play)
