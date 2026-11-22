"""start_<...>_microwave 系列任务的脚本专家(右臂):门关着,右臂伸到控制面板按 START。

微波炉的控制面板在正面(局部 -y)右侧,START 是面板右侧、旋钮上方的小圆钮(``part_01`` /
``piv_btn_aux_1_press``;按钮贴图写着 START,下方是 STOP)。按钮只有 2.4 x 1.1 cm、行程 3.5 mm,
专家不去压按钮关节,只把 TCP 送到按钮中心正前方 2 cm 处(成功判定要求 <= 3 cm)。

三步,每步一次 cuRobo 规划:

1. 合拢夹爪成"拳头",从初始位姿到 START 按钮正上方 ``PRE_Z`` 处(接近方向水平朝面板 = 微波炉局部 +y,
   手指依次试沿 +z / -z / -x / +x;先试竖直:手指在旋钮上方 2 mm 掠过)。预按位不能放在按钮正前方的
   同一条线上——TCP 离按钮 9 cm 时就离右臂基座只有 0.21 m,进了最小臂展,规划不到;
2. 竖直向下 ``PRE_Z`` 到 ``PRESS`` 处,停 ``HOLD_STEPS`` 步;
3. 竖直抬回预按位,再回初始位姿。

碰撞世界:微波炉外壳(4 mm 膨胀)。控制面板、旋钮和门不放进障碍物——手指要贴着面板上的按钮,
把凸出的面板整体当障碍物就规划不过去;门关着在左侧,离夹爪 16 cm 以上。
"""

from dataclasses import dataclass
import logging

import numpy as np
import transforms3d as t3d

from src.data_collect.collect_env import PlanFailError
from task.RoboDojo.experts import common

log = logging.getLogger(__name__)

# START 按钮中心(微波炉局部坐标,米)
START_BUTTON_POS = (0.232, -0.168, 0.100)
# 微波炉外壳(局部坐标);膨胀见模块说明
SHELL = ((-0.254, -0.164, 0.0), (0.254, 0.203, 0.299))
INFLATE = 0.004
PRE_Z = 0.10  # 预按位:按下位姿正上方这么高(竖直下来)
PRESS = 0.02  # 按下位:TCP 离按钮中心(成功判定 <= 0.03,给关节到位误差留 1 cm)
HOLD_STEPS = 20
FINGERS = ((0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0))


@dataclass(frozen=True)
class Spec:
    label: str


def _microwave(env, label):
    """微波炉位姿、面板法向(朝外即朝机器人)、START 按钮中心的世界坐标。"""
    pose = env.get_obj_pose(label)
    mw = common._mat(pose)
    inward = common._horizontal(mw[:3, 1])  # 局部 +y:从机器人指向面板
    button = (mw @ np.array([*START_BUTTON_POS, 1.0]))[:3]
    return mw, inward, button


def _rot(inward, finger):
    """x = 接近方向(朝面板),y = 手指方向(投影到垂直于接近方向)。"""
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


def _play(env, spec):
    mw, inward, button = _microwave(env, spec.label)
    planner = env.robot_manager.planner[env.robot(common.ARM).robot_name]
    root = env.robot(common.ARM).entity_origin_pose
    lo, hi = SHELL
    planner.set_obstacles(
        {"mw_body": common._box(np.asarray(lo) - INFLATE, np.asarray(hi) + INFLATE, mw)},
        root,
    )
    planner.set_tool_spheres(common._finger_spheres(0.0))

    env.close_gripper(common.ARM)
    chains = []
    for finger in FINGERS:
        press = _ee_pose(env, button, inward, PRESS, _rot(inward, finger))
        pre = press.copy()
        pre[2] += PRE_Z
        chains.append([pre, press, pre])
    plans = None
    for index, poses in enumerate(chains):
        candidate = env.plan_chain(common.ARM, poses)
        if candidate is None:
            continue
        fold = common._folds(candidate)
        if fold is not None:
            log.info("press candidate %d skipped: %s", index, fold)
            continue
        log.info("press candidate %d (finger %s)", index, FINGERS[index])
        plans = candidate
        break
    if plans is None:
        raise PlanFailError(f"{common.ARM}: no reachable press pose for {spec.label} ({len(chains)} candidates)")

    env.execute_plan(common.ARM, plans[0])
    env.execute_plan(common.ARM, plans[1])
    log.info("TCP is %.3f m from the START button at the press pose", _tcp_distance(env, button))
    env.delay(HOLD_STEPS)
    env.execute_plan(common.ARM, plans[2])
    env.back_to_origin(common.ARM)


def play_once(env, spec):
    common._run_direct(env, lambda: _play(env, spec))
