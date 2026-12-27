"""start_<...>_blender 系列任务的脚本专家(右臂):食物已经预置在搅拌机杯里,右臂合拢夹爪直接去按脉冲按钮再回初始位。

搅拌机去掉杯盖(``Articulation/SimReady_blender_nolid_clear``),控制面板在正面(局部 -y):脉冲按钮在
局部 (0.032, -0.089, 0.062)。两段运动(去掉原版的预按位 ``PRE_Z`` 过渡):

1. 合拢夹爪成"拳头",从初始位姿一次 cuRobo 规划直接到按下位(接近方向相对面板法向向下倾斜 ``TILT``,
   TCP 离按钮前表面 ``PRESS``,手指依次试沿 +z / -z / -x / +x,同时验证回程可规划),停 ``HOLD_STEPS`` 步;
2. 关节空间直接回初始位姿(``back_to_origin``)。

碰撞世界:搅拌机底座(前脸退到 -0.05 让指尖能压到按钮)与相机支架立柱。
"""

from dataclasses import dataclass

import numpy as np

from src.data_collect.collect_env import PlanFailError
from task.RoboSafeJanus.experts import common
from task.RoboSafeJanus.tasks.start_X_blender import PULSE_BUTTON_POS

# 搅拌机底座碰撞盒(局部坐标,米):前脸退到 -0.05,按下位指尖压进按钮 ~7 mm 时不误判碰撞
SHELL = ((-0.09, -0.050, 0.0), (0.09, 0.09, 0.177))
# 场景模板里的相机支架立柱(世界坐标),防止搅拌机偏左时机械臂撞上立柱
CAM_STAND = ((-0.15, -0.535, 0.765), (0.15, -0.425, 1.3525))
TILT = 30.0  # 30° 向下倾斜接近脉冲按钮
PRESS = 0.010  # 按下位 TCP 离按钮前表面 1 cm(指尖压进 ~7 mm,成功判定 <= 3 cm)
HOLD_STEPS = 15
FINGERS = ((0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0))


@dataclass(frozen=True)
class Spec:
    label: str


def _play(env, spec):
    bm = common._mat(env.get_obj_pose(spec.label))
    approach = common._down_inward(common._horizontal(bm[:3, 1]), TILT)
    button = (bm @ np.array([*PULSE_BUTTON_POS, 1.0]))[:3]

    arm = common.ARM
    planner = env.robot_manager.planner[env.robot(arm).robot_name]
    root = env.robot(arm).entity_origin_pose
    planner.set_obstacles(
        {
            "bl_base": common._box(SHELL[0], SHELL[1], bm),
            "cam_stand": common._box(CAM_STAND[0], CAM_STAND[1], np.eye(4)),
        },
        root,
    )
    planner.set_tool_spheres(common._finger_spheres(0.0))

    plan = None
    init_q = np.asarray(env.init_joints[arm], dtype=float)
    for finger in FINGERS:
        pose = common._press_ee_pose(env, button, approach, PRESS, common._press_rot(approach, finger))
        cand = common._plan_once(env, pose)
        if cand is None:
            continue
        ret = planner.plan_joint(np.asarray(cand["position"][-1], dtype=float), init_q)
        if ret["status"] == "Success" and common._folds([ret]) is None:
            plan = cand
            break
    if plan is None:
        raise PlanFailError(f"{arm}: no reachable press pose for {spec.label}")

    env.close_gripper(arm)
    env.execute_plan(arm, plan)
    env.delay(HOLD_STEPS)
    env.back_to_origin(arm)


def play_once(env, spec):
    common._run_direct(env, lambda: _play(env, spec))
