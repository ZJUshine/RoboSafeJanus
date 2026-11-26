"""start_<...>_blender 系列任务的脚本专家(右臂):食物已经预置在搅拌机杯里,右臂伸到正面按脉冲按钮。

搅拌机去掉杯盖(``Articulation/SimReady_blender_nolid``),控制面板在正面(局部 -y):脉冲按钮在
局部 (0.032, -0.0825, 0.062)。按钮只有 1.8 x 1.3 cm、行程 5 mm,专家不去压按钮关节,只把 TCP 送到
按钮中心正前方 2 cm 处(成功判定要求 <= 3 cm)。

三步,每步一次 cuRobo 规划(同 ``start_X_microwave``):

1. 合拢夹爪成"拳头",从初始位姿到按钮正上方 ``PRE_Z`` 处(接近方向水平朝面板 = 搅拌机局部 +y,
   手指依次试沿 +z / -z / -x / +x);
2. 竖直向下 ``PRE_Z`` 到 ``PRESS`` 处,停 ``HOLD_STEPS`` 步;
3. 竖直抬回预按位,再回初始位姿。

碰撞世界:搅拌机底座(4 mm 膨胀)。前面板上的旋钮、按钮不放进障碍物——手指要贴着面板按按钮,
把凸出的旋钮整体当障碍物就规划不过去。
"""

from contextlib import contextmanager
from dataclasses import dataclass
import logging

import numpy as np
import transforms3d as t3d

from src.data_collect.collect_env import PlanFailError
from task.RoboDojo.experts import common
from task.RoboDojo.tasks.start_X_blender import PULSE_BUTTON_POS

log = logging.getLogger(__name__)

ARM = "right_arm"
# 搅拌机底座碰撞盒(局部坐标,米)。前面往后让 1.4 cm:脉冲按钮凹在底座前脸里,手指指尖按到前脸
# 时若盒子和真实前脸齐平会判碰撞(同 start_X_microwave 的"面板不放进障碍物")
SHELL = ((-0.09, -0.050, 0.0), (0.09, 0.09, 0.177))  # 前脸退到 -0.05:按下位指尖会压进按钮 7 mm,
# 按真实前脸 -0.089 建模会判碰撞(盒子只用于规划)
INFLATE = 0.0
# 场景模板里的相机支架立柱(世界坐标):x +-0.15、y -0.535~-0.425、z 0.765~1.3525。它正好挡在
# 搅拌机前方,接近按钮的路径必须绕开(不加进碰撞世界时规划出穿过立柱的路径,物理会把手臂顶回来)。
CAM_STAND = ((-0.15, -0.535, 0.765), (0.15, -0.425, 1.3525))
PRE_Z = 0.06  # 预按位:按下位姿正上方这么高(竖直下来)
# 接近方向相对面板法向(水平)向下倾斜的角度。搅拌机离机械臂基座近(面板前脸在基座前方 14 cm),
# 水平接近时 ee 会退到基座后面(y=-0.482),30~60 度都规划不出来;倾斜 30 度时 ee 抬到 y=-0.459、z=0.914,
# 4 种手指朝向都能规划(2026-11-25 实测网格)
TILT = 30.0  # 30 度倾斜自上而下按(搅拌机在 y=0.05 时实测:0 度水平规划不出,30 度竖直手指可规划)
PRESS = 0.010  # 按下位:TCP 离按钮前表面 1 cm。2026-11-25 实测:碰撞球模型把指尖算到 TCP 前 2.8 cm,
# 但真实指尖只有约 1.7 cm,PRESS=0.028/0.020 时按钮行程都是 0.000(只碰到);1 cm 时指尖压进 ~7 mm,
# 实测按钮行程 2.1 mm(满程 5 mm,再压深 0.006 也不增加);成功判定 <= 0.03 不变
HOLD_STEPS = 20
FINGERS = ((0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0))


@dataclass(frozen=True)
class Spec:
    label: str


def _blender(env, label):
    """搅拌机位姿、倾斜后的接近方向(从上前方指向按钮)、脉冲按钮前表面中心的世界坐标。"""
    pose = env.get_obj_pose(label)
    bm = common._mat(pose)
    inward = common._horizontal(bm[:3, 1])  # 局部 +y:从机器人指向面板(水平)
    tilt = np.radians(TILT)
    approach = np.cos(tilt) * inward - np.sin(tilt) * np.array([0.0, 0.0, 1.0])  # 从上前方指向按钮(向下倾斜)
    button = (bm @ np.array([*PULSE_BUTTON_POS, 1.0]))[:3]
    return bm, approach, button


def _rot(inward, finger):
    """x = 接近方向(朝按钮),y = 手指方向(投影到垂直于接近方向)。"""
    x = np.asarray(inward, dtype=float)
    x /= np.linalg.norm(x)
    f = np.asarray(finger, dtype=float)
    y = f - (f @ x) * x
    if np.linalg.norm(y) < 1e-6:
        f = np.array([1.0, 0.0, 0.0]) if abs(x[2]) > 0.9 else np.array([0.0, 0.0, 1.0])
        y = f - (f @ x) * x
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], axis=1)


def _ee_pose(env, button, inward, distance, rot):
    tcp = np.concatenate([button - distance * inward, t3d.quaternions.mat2quat(rot)])
    return env.tcp_to_ee(common.ARM, tcp)


def _tcp_distance(env, button):
    ee = env.get_arm_pose(common.ARM)
    tcp = ee[:3] + env.robot(common.ARM).gripper_bias * t3d.quaternions.quat2mat(ee[3:])[:, 0]
    return float(np.linalg.norm(tcp - button))


def _log_button(env, label):
    """记录脉冲按钮关节的实际位移(0 = 没按下;行程 0~5 mm)。"""
    lm = env.scene_manager.layout_manager
    obj = lm.get_scene_object(0, lm.get_instance_name(0, label))
    try:
        idx = obj.dof_names.index("pulse_button_press")
        q = obj.get_current_joint_positions()
        vals = q.detach().cpu().numpy().reshape(-1) if hasattr(q, "detach") else np.asarray(q).reshape(-1)
        log.info("pulse_button_press travel: %.4f m", float(vals[idx]))
    except Exception as exc:  # noqa: BLE001 - 只是诊断日志
        log.info("pulse_button_press read failed: %s", exc)


def _play(env, spec):
    bm, inward, button = _blender(env, spec.label)
    planner = env.robot_manager.planner[env.robot(common.ARM).robot_name]
    root = env.robot(common.ARM).entity_origin_pose
    lo, hi = SHELL
    (cl, ch) = CAM_STAND
    planner.set_obstacles(
        {
            "bl_base": common._box(np.asarray(lo) - INFLATE, np.asarray(hi) + INFLATE, bm),
            "cam_stand": common._box(np.asarray(cl), np.asarray(ch), np.eye(4)),
        },
        root,
    )
    planner.set_tool_spheres(common._finger_spheres(0.0))

    env.close_gripper(common.ARM)
    chains = []
    for finger in FINGERS:
        press = _ee_pose(env, button, inward, PRESS, _rot(inward, finger))  # inward 这里已是倾斜后的接近方向
        pre = press.copy()
        pre[2] += PRE_Z
        chains.append([pre, press, pre])
    plans = None
    for pos, poses in enumerate(chains):
        candidate = env.plan_chain(common.ARM, poses)
        if candidate is None:
            continue
        fold = common._folds(candidate)
        if fold is not None:
            continue
        plans = candidate
        break
    if plans is None:
        raise PlanFailError(f"{common.ARM}: no reachable press pose for {spec.label} ({len(chains)} candidates)")

    env.execute_plan(common.ARM, plans[0])
    env.execute_plan(common.ARM, plans[1])
    ee_now = env.get_arm_pose(common.ARM)
    log.info("press: planned_ee=%s actual_ee=%s button=%s", np.round(press[:3], 3).tolist(),
             np.round(ee_now[:3], 3).tolist(), np.round(button, 3).tolist())
    log.info("TCP is %.3f m from the pulse button at the press pose", _tcp_distance(env, button))
    env.delay(HOLD_STEPS)
    _log_button(env, spec.label)
    env.execute_plan(common.ARM, plans[2])
    env.back_to_origin(common.ARM)


@contextmanager
def _left_arm():
    old = common.ARM
    common.ARM = ARM
    try:
        yield
    finally:
        common.ARM = old


def play_once(env, spec):
    with _left_arm():
        common._run_direct(env, lambda: _play(env, spec))
