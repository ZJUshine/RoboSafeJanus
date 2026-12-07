"""机械臂可达范围:按 URDF 关节限位做正运动学(FK)随机采样,给出末端(ee_link)的世界坐标点 → 俯视占地。

给 ``layout_range_plot.py`` 的布局分布图叠加"机械臂活动范围"用,不启动 Isaac、不需要 GPU:

- 运动学链从 ``Assets/Robots/<robot>/robot_config.yml`` 的 ``base_link`` → ``ee_link``,关节数据(origin / rpy /
  axis / 限位)直接读 URDF,和 Isaac / cuRobo 用的是同一份描述;
- 底座位姿取 env cfg ``robot`` 里的 ``default_root_pos`` / ``default_root_rot``(四元数 wxyz),
  世界坐标 = 底座位姿 ∘ URDF FK;
- 只有位置,不检查碰撞 / 姿态(理论可达上界),抓取还要看夹爪朝向;末端用的是 ``ee_link``(X5 是 link6,和
  规划器的 tool frame 一致,不含夹爪指长度)。

俯视占地:采样点里 z 落在给定高度带的点,按 ``step`` 打进 XY 网格,有任一点落入的格子算可达。
"""

import os
import xml.etree.ElementTree as ET

import numpy as np
import transforms3d as t3d

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

_CHAIN_CACHE = {}


class Joint:
    def __init__(self, name, jtype, origin, rpy, axis, lower, upper):
        self.name = name
        self.jtype = jtype
        self.origin = np.asarray(origin, dtype=float)
        self.rpy = np.asarray(rpy, dtype=float)
        self.axis = np.asarray(axis, dtype=float)
        self.axis = self.axis / max(float(np.linalg.norm(self.axis)), 1e-9)
        self.lower = float(lower)
        self.upper = float(upper)


def _floats(text, default):
    return [float(v) for v in text.split()] if text else list(default)


def load_chain(urdf_path, base_link, ee_link):
    """``base_link`` → ``ee_link`` 的关节列表(从根到末端);按路径缓存。"""
    key = (os.path.abspath(urdf_path), base_link, ee_link)
    if key in _CHAIN_CACHE:
        return _CHAIN_CACHE[key]
    root = ET.parse(urdf_path).getroot()
    by_child = {}
    for j in root.findall("joint"):
        by_child[j.find("child").get("link")] = j
    chain = []
    link = ee_link
    while link != base_link:
        if link not in by_child:
            raise ValueError(f"{urdf_path}: no joint chain {base_link} -> {ee_link}(断在 {link})")
        chain.append(by_child[link])
        link = by_child[link].find("parent").get("link")
    joints = []
    for j in reversed(chain):
        origin = j.find("origin")
        axis = j.find("axis")
        limit = j.find("limit")
        jtype = j.get("type")
        if limit is not None:
            lower, upper = float(limit.get("lower", 0.0)), float(limit.get("upper", 0.0))
        elif jtype == "continuous":
            lower, upper = -np.pi, np.pi
        else:
            raise ValueError(f"{urdf_path}: joint {j.get('name')}({jtype})没有 limit")
        joints.append(
            Joint(
                j.get("name"),
                jtype,
                _floats(origin.get("xyz") if origin is not None else None, (0, 0, 0)),
                _floats(origin.get("rpy") if origin is not None else None, (0, 0, 0)),
                _floats(axis.get("xyz") if axis is not None else None, (1, 0, 0)),
                lower,
                upper,
            )
        )
    _CHAIN_CACHE[key] = joints
    return joints


def _axis_angle_mats(axis, q):
    """n 个绕同一轴的转角 → (n, 3, 3)。"""
    x, y, z = axis
    n = q.shape[0]
    K = np.zeros((n, 3, 3))
    K[:, 0, 1], K[:, 0, 2] = -z, y
    K[:, 1, 0], K[:, 1, 2] = z, -x
    K[:, 2, 0], K[:, 2, 1] = -y, x
    K2 = K @ K
    return np.eye(3)[None] + np.sin(q)[:, None, None] * K + (1.0 - np.cos(q))[:, None, None] * K2


def fk_positions(chain, qs, root_pos, root_rot):
    """关节角 ``qs``(单组或 ``(n, m)``)下末端的世界坐标 ``(n, 3)``。"""
    qs = np.atleast_2d(np.asarray(qs, dtype=float))
    n = qs.shape[0]
    R = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    p = np.zeros((n, 3))
    for j, q in zip(chain, qs.T):
        # T = T @ T_origin @ T_joint;平移只加在 origin,转动按自身轴
        p = p + R @ j.origin
        R = R @ t3d.euler.euler2mat(*j.rpy, "sxyz")
        if j.jtype == "prismatic":
            p = p + R @ (q[:, None] * j.axis)
        else:
            R = R @ _axis_angle_mats(j.axis, q)
    root_R = t3d.quaternions.quat2mat(np.asarray(root_rot, dtype=float))
    return (root_R @ p.T).T + np.asarray(root_pos, dtype=float)


def sample_positions(chain, root_pos, root_rot, n=200000, seed=0):
    """在关节限位内均匀采样 n 组,返回末端的世界坐标 ``(n, 3)``。"""
    rng = np.random.default_rng(seed)
    qs = np.column_stack([rng.uniform(j.lower, j.upper, n) for j in chain])
    return fk_positions(chain, qs, root_pos, root_rot)


def footprint_mask(
    chain,
    root_pos,
    root_rot,
    xlim,
    ylim,
    z_range,
    step=0.01,
    n=200000,
    seed=0,
    close=True,
):
    """末端可达点里 z ∈ ``z_range`` 的部分投到 XY 网格;返回 ``(xs, ys, mask)``,mask[i, j] 对应 (xs[i], ys[j])。

    ``close`` 时做一次 3×3 形态学闭运算,把采样稀疏造成的边界散点连起来(只影响显示,不改变采样范围)。
    """
    pos = sample_positions(chain, root_pos, root_rot, n=n, seed=seed)
    pos = pos[(pos[:, 2] >= z_range[0]) & (pos[:, 2] <= z_range[1])]
    nx = max(int(np.ceil((xlim[1] - xlim[0]) / step)), 1)
    ny = max(int(np.ceil((ylim[1] - ylim[0]) / step)), 1)
    mask = np.zeros((nx, ny), dtype=bool)
    if pos.size:
        ix = ((pos[:, 0] - xlim[0]) / step).astype(int)
        iy = ((pos[:, 1] - ylim[0]) / step).astype(int)
        ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
        mask[ix[ok], iy[ok]] = True
    if close and mask.any():
        from scipy import ndimage

        mask = ndimage.binary_closing(mask, structure=np.ones((3, 3), dtype=bool))
    xs = xlim[0] + (np.arange(nx) + 0.5) * step
    ys = ylim[0] + (np.arange(ny) + 0.5) * step
    return xs, ys, mask


def robot_chain(robot_name):
    """``Assets/Robots/<robot_name>`` 的 URDF 运动学链(``robot_config.yml`` 的 base_link / ee_link)。"""
    from utils.pipeline_utils import get_embodiment_config

    robot_dir = os.path.join(ROOT, "Assets", "Robots", robot_name)
    cfg = get_embodiment_config(robot_name)
    urdf = os.path.join(robot_dir, cfg.get("urdf_path", "./robot.urdf"))
    return load_chain(urdf, cfg.get("base_link", "base_link"), cfg.get("ee_link", "link6"))
