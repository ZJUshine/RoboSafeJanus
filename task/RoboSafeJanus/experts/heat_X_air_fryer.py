"""heat_<物体>_air_fryer 系列任务共用的脚本专家(右臂;碗放在空气炸锅右侧,捏碗沿从上方放进拉开的炸篮)。

资产是 ForgeCAD 空气炸锅(``Articulation/SimReady_air_fryer``):炸篮是 prismatic 关节,任务在 ``reset``
里把它推到行程上限(拉开 0.24 m),所以炸篮内腔在空气炸锅 **-Y** 方向、开口朝上(见
``tasks/heat_X_air_fryer.py``)。碗约 9.5 cm、比夹爪开口(8.8 cm)大,所以是**捏碗沿**(一根手指在碗里、
一根在碗外):

1. 抓取:**用 GraspGenX 的碗沿抓取候选位姿**(`env.grasp_candidates` 读 ``data/grasp_pose`` 的缓存),
   做两步改写:绕碗的竖轴转到"接近方向朝空气炸锅"(碗是圆的,这一下不改变手指与碗壁的接触点,但让
   手指轴变成径向,合拢时横跨碗壁去捏),再用 ``_center_on_rim`` 沿手指方向把 TCP 压到碗沿截面上
   (同时筛掉手指不与碗沿相交的候选)。2026-11-24 实测:删掉 `_center_on_rim` 后陶瓷 25.6% → 3.1%、
   木质 0 → 0 —— 它不只是平移几毫米,还负责淘汰"竖直但悬在碗上方"的缓存候选。最后只留抓在碗
   **右侧**碗沿的(``side``)。夹爪只张到 ``OPEN_GAP``(3.5 cm),全开时里面那根手指伸到碗底以下、
   下去时会把碗顶开。
2. 送入:抓住后先抬到松手位姿正上方 ``LIFT``(碗扶正),再横移到炸篮上方竖直下降,碗底离多孔板
   ``RELEASE_GAPS`` 松手;碗中心落在 ``PLACE_X / PLACE_Y``。
3. 退出:沿接近方向往回退 ``RETREAT``,再回初始关节。

抓空 / 滑脱要尽早暴露:合拢沉降后用 ``env.is_held`` 查一次(物体原点离 TCP);抬起后 ``releases``
回调里再查一次**物体相对腕部位姿的变化**(``SLIP_TOL``)—— 抓空 / 滑脱时手在动、碗留在桌上,相对位姿
会变;不能用"离腕部的绝对距离":捏碗沿时碗原点本来就在 link6 前方 0.19~0.21 m,和"抓空后抬起 10 cm"
的量级完全重叠(2026-11-24 陶瓷被 0.20 m 的绝对阈值误杀成 3%)。

碰撞世界:空气炸锅(壳体实心盒 + 炸篮内腔四周的薄壁)和桌上的碗交给 cuRobo;桌上的碗用一圈斜薄盒 +
碗底薄板(里侧那根手指要能伸进碗里),手指和手中的碗用 tool 碰撞球。
"""

from dataclasses import dataclass

import numpy as np
import transforms3d as t3d

from src.data_collect.collect_env import PlanFailError
from task.RoboDojo.experts import common

# ---- 碗沿抓取 / 搬运参数
OPEN_GAP = 0.035  # 去抓取 / 松手时两指间距:全开时里面那根手指伸到碗底以下,下去会把碗顶开
RIM_GAP = 0.012  # 合拢后两指间距(碗沿厚度)取这么多算手指碰撞球
FINGER_SPACING = 0.008  # 手指碰撞球沿长度 / 高度的间距(碗沿薄,稀的球会漏)
APPROACH_Z = (-1.0, -0.95)  # 接近方向单位向量 z 分量:竖直向下抓碗沿
PREFER_PITCH = 85.0  # 偏好的接近方向(度):竖直向下。竖着抓时手腕在碗正上方,不悬在抽屉前面板上方
NEAR_RIM = 0.02  # TCP 至少比碗中心更靠这一侧这么多(抓在指定一侧的碗沿上,夹爪在碗外)
MAX_GRASPS = 40
YAW_EXTRA = (0.0, 15.0, -15.0, 30.0, -30.0, 45.0, -45.0)  # 松手时再绕竖轴转的角度
RELEASE_GAPS = (0.008, 0.004)  # 松手时碗底离多孔板的高度(按顺序试)
RETREAT = (0.10, 0.05)  # 松手后沿接近方向退出的距离
LIFT = 0.10  # 抓住后先竖直抬起这么高再横移
# 抓空检测:合拢沉降后碗原点(碗底中心)离 TCP 约 0.062~0.069 m(捏住时),超过 HELD_TOL 就算没抓住。
# 抬起之后改查"碗相对腕部的位姿有没有变"(SLIP_TOL):抓空 / 滑脱时手在动、碗留在桌上,相对位姿会变;
# 用绝对偏移量不行 —— 碗原点在 TCP 前方约一个碗高的位置(捏碗沿时离 link6 0.19~0.21 m),
# 和"抓空后抬起 10 cm"的量级完全重叠(2026-11-24 陶瓷就是这样被 0.20 m 的阈值误杀成 3%)。
HELD_TOL = 0.08
SLIP_TOL = 0.02

# 炸篮在 reset 里被推到行程上限:抽屉沿壳体 -Y 平移这么多
BASKET_OPEN = 0.24
# 空气炸锅外壳(局部坐标;正面/抽屉一侧是 -y)
BODY = ((-0.145, -0.219, 0.0), (0.145, 0.15, 0.336))
# 炸篮内腔(闭合时的 pan 是 x +-0.119、y -0.13..0.118、z 0.043..0.183,拉开后 y 平移 -0.24)
PAN = ((-0.119, -0.13 - BASKET_OPEN, 0.043), (0.119, 0.118 - BASKET_OPEN, 0.183))
PAN_WALL = 0.012  # 内腔四周碰撞盒的壁厚
# 篮壁碰撞盒只建到篮沿高度:建高到抽屉外沿(0.208)时,松手位姿上腕部碰撞球正好蹭到壁盒顶面
PAN_TOP_Z = 0.183
# 篮子里有一块多孔板 Insert(独立刚体,ext_link 焊在炸篮上):**板面在局部 z=0.057**
# (PerforatedPlate 的 z 0.053~0.057;z=0.08 是提手 LiftRing 的顶)
PAN_FLOOR_Z = 0.057
PLACE_X = -0.04  # 碗中心最终位置(空气炸锅局部 x):略偏左,配合右侧抓时手腕落在篮中部
PLACE_Y = -0.285  # 碗中心最终位置(空气炸锅局部 y):靠篮口一侧,再往后碗后沿会伸进炉体碰撞盒
WALL_MID = 0.004  # 碗沿截面中线比外沿往内这么深(碗壁厚约 4~5 mm)
WALL_T = 0.005  # 碗壁碰撞盒子的厚度(近似)
RING_N = 16  # 碗壁碰撞盒子绕一圈的个数
RIM_BAND = 0.012  # 抓取点到碗沿最高处的最大高度差(太低里面的手指碰碗底)


@dataclass(frozen=True)
class Spec:
    label: str  # 物体在任务 YAML 里的 label
    appliance: str = "air_fryer"
    round: bool = True
    approach_z: tuple = APPROACH_Z
    prefer_pitch: float = PREFER_PITCH


# ------------------------------------------------------------------ 几何


def _boxes(env, label):
    """空气炸锅碰撞盒:壳体实心 + 炸篮内腔四周的薄壁(内腔本身要能进,不能用实心盒)。"""
    m = common._mat(env.get_obj_pose(label))
    (bx0, by0, bz0), (bx1, by1, bz1) = BODY
    (x0, y0, z0), (x1, y1, z1) = PAN
    boxes = {
        "af_body": ((bx0, by0, bz0), (bx1, by1, bz1)),
        "pan_left": ((x0 - PAN_WALL, y0, z0), (x0, y1, PAN_TOP_Z)),
        "pan_right": ((x1, y0, z0), (x1 + PAN_WALL, y1, PAN_TOP_Z)),
        "pan_front": ((x0, y0 - PAN_WALL, z0), (x1, y0, PAN_TOP_Z)),
        "pan_back": ((x0, y1, z0), (x1, y1 + PAN_WALL, PAN_TOP_Z)),
    }
    return {k: common._box(np.asarray(lo, float), np.asarray(hi, float), m) for k, (lo, hi) in boxes.items()}


def _bowl_boxes(env, label):
    """碗的碰撞模型:一圈沿碗壁斜放的薄盒子 + 碗底薄板。不能用实心包围盒——捏碗沿时里侧那根手指要伸进碗里。
    碗壁按包围盒近似:外沿半径取水平长边的一半,壁厚 ``WALL_T``,从碗底上方 6 mm 斜到碗沿。
    竖向一律以 ``lo[2]`` 为碗底:SimReady 的碗原点在碗底,内置 RoboDojo 的碗包围盒是**居中**的
    (z 从 -0.020 到 +0.020),写死 0 会让碰撞盒整体错位一半。"""
    obj = common._mat(env.get_obj_pose(label))
    lo, hi = common._bbox(env, label)
    r_out = max(hi[0] - lo[0], hi[1] - lo[1]) / 2
    (r0, z0), (r1, z1) = ((r_out - 2 * WALL_T, lo[2] + 0.006), (r_out - WALL_T, hi[2]))
    length = float(np.hypot(r1 - r0, z1 - z0))
    width = 2 * r1 * np.tan(np.pi / RING_N) * 1.1
    out = {}
    for i in range(RING_N):
        th = 2 * np.pi * i / RING_N
        u, t = np.array([np.cos(th), np.sin(th), 0.0]), np.array([-np.sin(th), np.cos(th), 0.0])
        s_dir = ((r1 - r0) * u + np.array([0.0, 0.0, z1 - z0])) / length
        f = np.eye(4)
        f[:3, :3] = np.stack([s_dir, t, np.cross(s_dir, t)], axis=1)
        f[:3, 3] = (r0 + r1) / 2 * u + [0.0, 0.0, (z0 + z1) / 2]
        h = np.array([length, width, WALL_T]) / 2
        out[f"bowl_wall_{i}"] = common._box(-h, h, obj @ f)
    z_floor = 0.008
    out["bowl_floor"] = common._box((-r_out, -r_out, lo[2]), (r_out, r_out, lo[2] + z_floor), obj)
    return out


def _center_on_rim(m, obj, lo, hi, bias):
    """把 ee 位姿 ``m`` 沿手指方向平移,让碗沿截面中线落在 TCP 上(碗壁按竖起的中空圆柱近似)。

    同时承担筛选:手指方向与碗壁(半径 ``WALL_MID`` 内缩的圆)没有交点、或交点离碗沿太远(低于
    ``RIM_BAND``)时返回 None。2026-11-24 实测:去掉这一步后陶瓷/木质会被 GraspGenX 里"竖直但悬在
    碗上方"的候选带偏(成功率 25.6% → 3.1%),所以必须保留。
    """
    inv = np.linalg.inv(obj)
    tcp = (inv @ np.append(m[:3, 3] + bias * m[:3, 0], 1.0))[:3]
    f = inv[:3, :3] @ m[:3, 1]
    r_mid = max(hi[0] - lo[0], hi[1] - lo[1]) / 2 - WALL_MID
    z_top = hi[2]
    # |tcp_xy + lam f_xy| = r_mid 的根
    a = f[0] ** 2 + f[1] ** 2
    b = 2 * (tcp[0] * f[0] + tcp[1] * f[1])
    c = tcp[0] ** 2 + tcp[1] ** 2 - r_mid**2
    if a < 1e-9:
        return None
    disc = b * b - 4 * a * c
    if disc < 0:
        return None
    roots = [(-b + s * np.sqrt(disc)) / (2 * a) for s in (1.0, -1.0)]
    best = None
    for lam in roots:
        z = tcp[2] + lam * f[2]
        if z_top - RIM_BAND <= z <= z_top + 0.01:
            if best is None or abs(lam) < abs(best):
                best = lam
    if best is None:
        return None
    out = m.copy()
    out[:3, 3] += best * m[:3, 1]
    return out


def _grasps(env, spec, inward, side):
    """指定一侧碗沿的抓取候选(见模块说明第 1 条),按与偏好接近方向的夹角排序。

    ``side`` 是"抓哪一侧碗沿"的水平方向(单位向量):腕部会落在碗的 ``side`` 方向,所以右臂固定抓碗的
    **右侧**,手腕不会往左跨;放置点在炸篮偏左时手腕正好落在篮子中部。

    缓存位姿做两步改写:绕碗竖轴转到"接近方向朝空气炸锅"(手指轴变成径向,合拢时横跨碗壁),
    再 ``_center_on_rim`` 沿手指方向把 TCP 挪到碗沿截面上。"""
    p = np.radians(spec.prefer_pitch)
    prefer = np.cos(p) * inward - np.sin(p) * np.array([0.0, 0.0, 1.0])
    candidates = env.grasp_candidates(
        spec.label, common.ARM, prefer=prefer, approach_z=spec.approach_z, max_candidates=1000
    )
    obj = common._mat(env.get_obj_pose(spec.label))
    axis, center = obj[:3, 2], common._center(env, spec.label)
    bias = env.robot(common.ARM).gripper_bias
    lo, hi = common._bbox(env, spec.label)
    out = []
    for g, _ in candidates:
        m = common._mat(g)
        delta = np.radians(common._heading(inward) - common._heading(common._horizontal(m[:3, 0])))
        R = np.eye(4)
        R[:3, :3] = t3d.axangles.axangle2mat(axis, delta)
        T = np.eye(4)
        T[:3, 3] = center - R[:3, :3] @ center
        m = _center_on_rim(T @ R @ m, obj, lo, hi, bias)
        if m is None:
            continue
        tcp = m[:3, 3] + bias * m[:3, 0]
        if (tcp - center) @ side >= NEAR_RIM:
            out.append((float(np.arccos(np.clip(m[:3, 0] @ prefer, -1.0, 1.0))), common._pose(m)))
    if not out:
        raise PlanFailError(f"{common.ARM}: no rim grasp on the {np.round(side, 2)} side ({len(candidates)} candidates)")
    out.sort(key=lambda t: t[0])
    return [(g, -cost) for cost, g in out[:MAX_GRASPS]]


def _release_poses(env, spec, af_m, ee, ee_T_obj, lo, hi):
    """炸篮内底的松手位姿候选:优先把碗扶正,碗中心落在 ``PLACE_X / PLACE_Y``,碗底离多孔板
    ``RELEASE_GAPS``;超出内腔的候选去掉。"""
    obj = ee @ ee_T_obj
    local = common.GRID * (hi - lo) + lo
    pts = (np.c_[local, np.ones(len(local))] @ obj.T)[:, :3]
    centre = pts.mean(axis=0)
    af_inv = np.linalg.inv(af_m)
    place_xy = (af_m @ [PLACE_X, PLACE_Y, 0.0, 1.0])[:2]
    floor_z = (af_m @ [0.0, 0.0, PAN_FLOOR_Z, 1.0])[2]
    level = common._rot_to(obj[:3, 2], np.array([0.0, 0.0, 1.0]))
    out = []
    for r in (level, np.eye(4)):
        for extra in YAW_EXTRA:
            rot = common._rz(extra) @ r
            for gap in RELEASE_GAPS:
                m = rot.copy()
                m[:2, 3] = place_xy - (rot[:3, :3] @ centre)[:2]
                m[2, 3] = floor_z + gap - (pts @ rot[:3, :3].T)[:, 2].min()
                p = (np.c_[local, np.ones(len(local))] @ (m @ obj).T)[:, :3]
                q = p @ af_inv[:3, :3].T + af_inv[:3, 3]
                if q[:, 0].min() < PAN[0][0] + 0.004 or q[:, 0].max() > PAN[1][0] - 0.004:
                    continue
                if q[:, 1].min() < PAN[0][1] + 0.004 or q[:, 1].max() > PAN[1][1] - 0.004:
                    continue
                if q[:, 2].min() < PAN_FLOOR_Z - 0.001 or q[:, 2].max() > PAN[1][2]:
                    continue
                out.append(common._pose(m @ ee))
    return out


def _prepare_poses(env, spec, af_m, ee, lo, hi, lift=LIFT):
    """抓住后先竖直抬到松手位姿正上方 ``lift`` 米(碗扶正、朝向和最终一致):先把"抬起 + 转正"这一下做完,
    横移和最后一段竖直下降就只剩平动,物体相对腕部不再变(同 heat_X_microwave 的 prepare)。"""
    ee_T_obj = np.linalg.inv(ee) @ common._mat(env.get_obj_pose(spec.label))
    out = []
    for r in _release_poses(env, spec, af_m, ee, ee_T_obj, lo, hi)[:8]:
        m = common._mat(np.asarray(r))
        m[2, 3] += lift
        out.append(common._pose(m))
    return out


def _check_held(env, spec):
    """合拢沉降后确认物体还在夹爪里(TCP 附近)。抓空时尽早失败,不要抬着空气走到炸篮上方再报
    "no release pose reachable after lifting"——那条错误信息会误导方向。"""
    if not env.is_held(common.ARM, spec.label, tol=HELD_TOL):
        raise PlanFailError(f"{common.ARM}: grasp missed - {spec.label} not within {HELD_TOL} m of the TCP after closing")


def _release_poses_checked(env, spec, af_m, ee, ee_T_obj, lo, hi, ref):
    """抬起之后先查"物体是否还以同样的相对位姿挂在手上",再算松手位姿。

    抓空 / 抬起途中滑脱时手里没有东西,按 `ee_T_obj` 换算出的松手位姿会偏出几十厘米(plan 全失败、
    报错信息误导)。这里比的是**相对位姿的变化**:物体被夹住时 `ee_T_obj` 恒定,只有滑脱 / 没抓住才会变;
    不能用"离腕部的绝对距离"——捏碗沿时碗原点本来就在 link6 前方 0.19~0.21 m,和抓空后的距离重叠。"""
    moved = float(np.linalg.norm(np.asarray(ee_T_obj)[:3, 3] - ref[:3, 3]))
    if moved > SLIP_TOL:
        raise PlanFailError(
            f"{common.ARM}: grasp lost - {spec.label} moved {moved:.2f} m in the hand while lifting"
        )
    return _release_poses(env, spec, af_m, ee, ee_T_obj, lo, hi)


# ------------------------------------------------------------------ 流程


def _play(env, spec):
    label = spec.label
    af_m = common._mat(env.get_obj_pose(spec.appliance))
    inward = common._horizontal(af_m[:3, 1])  # 炸篮朝机器人(局部 -y),所以朝空气炸锅的水平方向是局部 +y
    right = common._horizontal(af_m[:3, 0])  # 抓碗的哪一侧:右臂固定抓碗的右侧(腕部在碗右侧)
    planner = env.robot_manager.planner[env.robot(common.ARM).robot_name]
    root = env.robot(common.ARM).entity_origin_pose
    fixed = _boxes(env, spec.appliance)
    lo, hi = common._bbox(env, label)

    def set_world(with_obj, tool):
        obstacles = dict(fixed)
        if with_obj:
            obstacles.update(_bowl_boxes(env, label))
        planner.set_obstacles(obstacles, root)
        planner.set_tool_spheres(tool)

    state = {"lifted": False, "ee_T_obj": None}  # 合拢后手里物体的相对位姿,抬起后用来查有没有滑脱

    def after_close():
        _check_held(env, spec)
        ee = common._mat(env.get_arm_pose(common.ARM))
        state["ee_T_obj"] = np.linalg.inv(ee) @ common._mat(env.get_obj_pose(label))

    def releases(ee, ee_T_obj):
        if state["lifted"] and state["ee_T_obj"] is not None:
            return _release_poses_checked(env, spec, af_m, ee, ee_T_obj, lo, hi, state["ee_T_obj"])
        return _release_poses(env, spec, af_m, ee, ee_T_obj, lo, hi)

    def prepare(ee):
        state["lifted"] = True
        return _prepare_poses(env, spec, af_m, ee, lo, hi)

    common._pick_place_direct(
        env,
        label,
        set_world=set_world,
        grasps=_grasps(env, spec, inward, right),
        open_tool=common._finger_spheres(OPEN_GAP, FINGER_SPACING),
        held_tool=lambda ee_T_obj: common._finger_spheres(RIM_GAP, FINGER_SPACING)
        + common._bbox_spheres(ee_T_obj, lo, hi),
        releases=releases,
        prepare=prepare,
        close=lambda g: env.close_gripper(common.ARM),
        after_close=after_close,
        retreat=RETREAT,
        grasp_open=common._grip_val(env, OPEN_GAP),
        release_open=common._grip_val(env, OPEN_GAP),
        retreat_fallback=True,
    )


def play_once(env, spec):
    common._run_direct(env, lambda: _play(env, spec))
