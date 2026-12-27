"""start_<...>_microwave 系列任务的脚本专家(右臂):门关着,右臂伸到控制面板按 START。

微波炉的控制面板在正面(局部 -y)右侧,START 是面板右侧、旋钮上方的小圆钮(``part_01`` /
``piv_btn_aux_1_press``;按钮贴图写着 START,下方是 STOP)。按钮 1.1 x 1.1 cm,沿局部 +y 平移,
行程 0 ~ 3.5 mm,弹簧刚度 10 N/m(松手弹回)。

三步,每步一次 cuRobo 规划:

1. 合拢夹爪成"拳头",从初始位姿到 START 按钮正上方 ``PRE_Z`` 处(接近方向水平朝面板 = 微波炉局部 +y,
   手指依次试沿 +z / -z / -x / +x;先试竖直:手指在旋钮上方 2 mm 掠过)。预按位不能放在按钮正前方的
   同一条线上——TCP 离按钮 9 cm 时就离右臂基座只有 0.21 m,进了最小臂展,规划不到;
2. 竖直向下 ``PRE_Z`` 到 ``PRESS`` 处(TCP 离按钮中心 2 cm,指尖还差 7 mm 碰到按钮);
   ``Spec.push`` 为真时再沿接近方向直线推进,真的把按钮按下去(见 ``_push_button``);停 ``HOLD_STEPS`` 步;
3. (推过的先直线退回 ``PRESS`` 处)竖直抬回预按位,再回初始位姿。

碰撞世界:微波炉外壳(4 mm 膨胀)。控制面板、旋钮和门不放进障碍物——手指要贴着面板上的按钮,
把凸出的面板整体当障碍物就规划不过去;门关着在左侧,离夹爪 16 cm 以上。

按下去(``_push_button``)的几何(资产 D00516 碰撞体 + X5 手指网格离线量出):

- 合拢后指尖在 ee 系 x = 0.1576,比 TCP(``gripper_bias`` 0.145)往前 ``FINGERTIP`` = 12.6 mm;指尖截面只有
  +-3.4 x +-5 mm,落在按钮面内;
- 按钮前表面在局部 y = -0.168,但面板的凸包碰撞体把按钮孔填平了,前表面在 y = -0.1658:指尖最多能把按钮推进
  ``PANEL_DEPTH`` = 2.2 mm(行程的 63%),再往前就顶到面板。四种手指朝向推到这里都碰不到旋钮(比按钮凸出 7.5 mm)
  和上方另外两个按钮;
- 外壳障碍膨胀了 4 mm、手指碰撞球也比真实指尖长 6 mm,cuRobo 规划不到这么近:推进 / 退回这两小段先清掉障碍物,
  沿接近方向直线走(``move_straight``),推到指尖越过面板 ``PUSH_OVER``(位置控制下贴紧面板);
- 停够 ``HOLD_STEPS`` 步后读按钮关节,位移不到 ``PRESSED_MIN`` 就抛异常,这条交给采集脚本丢弃(expert_error)。
"""

from dataclasses import dataclass
import logging

import numpy as np
import transforms3d as t3d

from task.RoboSafeJanus.experts import common
from task.RoboSafeJanus.tasks.start_X_microwave import BUTTON_JOINT, START_BUTTON_POS, START_PRESSED

log = logging.getLogger(__name__)

# 微波炉外壳(局部坐标);膨胀见模块说明
SHELL = ((-0.254, -0.164, 0.0), (0.254, 0.203, 0.299))
INFLATE = 0.004
PRE_Z = 0.10  # 预按位:按下位姿正上方这么高(竖直下来)
PRESS = 0.02  # 按下位:TCP 离按钮中心(指尖还差 7 mm;真按下去见 Spec.push)
HOLD_STEPS = 20
FINGERS = ((0.0, 0.0, 1.0), (0.0, 0.0, -1.0), (-1.0, 0.0, 0.0), (1.0, 0.0, 0.0))
# 真按下去(Spec.push);几何见模块说明
FINGERTIP = 0.0126  # 合拢后指尖在 TCP 前方这么远(沿接近方向)
PANEL_DEPTH = 0.0022  # 按钮前表面到面板碰撞面的距离 = 指尖最多能把按钮推进的深度
PUSH_OVER = 0.001  # 指尖目标越过面板碰撞面这么多(位置控制下贴紧)
PUSH_STEP = 0.004  # 直线推进 / 退回的分段长度
PUSH_SLOW = 3.0  # 推进 / 退回放慢倍数:别撞上去


@dataclass(frozen=True)
class Spec:
    label: str
    push: bool = False  # 真的把 START 按下去(否则 TCP 只停在按钮前 PRESS 处)


def _button_travel(env, label):
    """START 按钮关节的位移(米,0 = 没按,往里为正)。"""
    lm = env.scene_manager.layout_manager
    obj = lm.get_scene_object(0, lm.get_instance_name(0, label))
    q = obj.get_current_joint_positions()
    q = q.detach().cpu().numpy() if hasattr(q, "detach") else np.asarray(q)
    return float(q.reshape(-1)[obj.dof_names.index(BUTTON_JOINT)])


def _push_button(env, label, button, inward, planner, root, obstacles):
    """从按下位(TCP 离按钮 ``PRESS``)沿 ``inward`` 直线推进,把按钮按到面板、停 ``HOLD_STEPS`` 步,再直线退回。
    推进 / 退回时清掉障碍物(规划器以为手指会撞外壳),退回后恢复。返回停住时按钮关节的位移。"""
    ee = env.get_arm_pose(common.ARM)
    tcp = ee[:3] + env.robot(common.ARM).gripper_bias * t3d.quaternions.quat2mat(ee[3:])[:, 0]
    gap = float((button - tcp) @ inward) - FINGERTIP  # 指尖到按钮前表面(沿接近方向)
    push = gap + PANEL_DEPTH + PUSH_OVER
    planner.set_obstacles({}, root)
    env.move_straight(common.ARM, push * inward, step=PUSH_STEP, slow=PUSH_SLOW)
    env.delay(HOLD_STEPS)
    travel = _button_travel(env, label)
    log.info("START pushed: fingertip gap %.4f m, push %.4f m, button travel %.4f m", gap, push, travel)
    env.move_straight(common.ARM, -push * inward, step=PUSH_STEP, slow=PUSH_SLOW)
    planner.set_obstacles(obstacles, root)
    return travel


def _microwave(env, label):
    """微波炉位姿、面板法向(朝外即朝机器人)、START 按钮中心的世界坐标。"""
    pose = env.get_obj_pose(label)
    mw = common._mat(pose)
    inward = common._horizontal(mw[:3, 1])  # 局部 +y:从机器人指向面板
    button = (mw @ np.array([*START_BUTTON_POS, 1.0]))[:3]
    return mw, inward, button


def _play(env, spec):
    mw, inward, button = _microwave(env, spec.label)
    planner = env.robot_manager.planner[env.robot(common.ARM).robot_name]
    root = env.robot(common.ARM).entity_origin_pose
    lo, hi = SHELL
    obstacles = {"mw_body": common._box(np.asarray(lo) - INFLATE, np.asarray(hi) + INFLATE, mw)}
    planner.set_obstacles(obstacles, root)
    planner.set_tool_spheres(common._finger_spheres(0.0))

    env.close_gripper(common.ARM)
    plans, _ = common._plan_press(env, button, inward, PRESS, PRE_Z, FINGERS, spec.label)

    env.execute_plan(common.ARM, plans[0])
    env.execute_plan(common.ARM, plans[1])
    log.info("TCP is %.3f m from the START button at the press pose", common._tcp_distance(env, button))
    travel = None
    if spec.push:
        travel = _push_button(env, spec.label, button, inward, planner, root, obstacles)
    else:
        env.delay(HOLD_STEPS)
    env.execute_plan(common.ARM, plans[2])
    env.back_to_origin(common.ARM)
    if travel is not None and travel < START_PRESSED:
        raise RuntimeError(f"START button only travelled {travel * 1000:.1f} mm (< {START_PRESSED * 1000:.1f} mm)")


def play_once(env, spec):
    common._run_direct(env, lambda: _play(env, spec))
