"""画一个任务的布局分布图(俯视桌面),不启动 Isaac,几秒出图。

    python scripts/internal/layout_range_plot.py --task <task> [--n 300] [--scene_check data/debug/scene_check/<task>]

用采集同一套 ``LayoutGenerator``(seed 从 100000 起,和 expert_collection 一致;模板取任务 YAML 注释里的
``--layout_template``)离线抽 ``--n`` 个布局,画出:

- 桌面、两个机械臂底座(x<0 左臂、x>0 右臂)、模板里带过来的固定件(灰色,如 camera_stand);
- 每个机械臂的 TCP 可达范围(俯视,``--no_reach`` 关掉):按 URDF 关节限位做 FK 随机采样,取末端(ee_link)
  在桌面上方 0–0.6 m 的点投影到桌面,虚线包络 + 浅色填充;理论值,不含碰撞和抓取姿态限制;
- 每个带 label 的物体:YAML ``xlim`` / ``ylim`` 采样框(虚线;``center_footprint`` 时框的是 bbox 中心)、
  各 seed 的原点散点、所有 seed 的 bbox 俯视占地并集(浅色块 = 物体可能占到的桌面范围);
- ``--highlight`` 的 seed(默认取 ``--scene_check`` 目录 ``summary.json`` 里的 seed)画实线轮廓并标 ``#<seed-起点>``,
  scene_check 判为不稳定的物体用红色;
- 右侧:各物体偏航角分布(去掉 YAML ``qpos``;放在固定件支撑面上的物体随父物体,不画)和统计表
  (实际 x / y / yaw 范围、bbox 尺寸、首抽放不下要重抽的比例)。

输出 ``<out>``(默认 ``data/debug/scene_check/<task>/layout_range.png``),终端打印同样的统计。
"""

import argparse
import json
import os
import random
import re
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, ROOT)

import matplotlib  # noqa: E402

matplotlib.use("Agg")
from matplotlib import font_manager  # noqa: E402
from matplotlib.patches import Circle, Patch, Polygon, Rectangle  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
import transforms3d as t3d  # noqa: E402

from src.data_collect import common  # noqa: E402
from src.data_collect.layout_generator import LayoutGenerator, UnsupportedLayoutError  # noqa: E402
from utils.cluttered_generator import UnStableError  # noqa: E402

OBJ_TYPES = ("Articulation", "Geometry", "Rigid")
TEMPLATE_RE = re.compile(r"--layout_template\s+([^\s,;()。，；（）]+)")  # 与 group_jobs.TEMPLATE_RE 一致
START_SEED = 100000  # 采集 seed 起点(expert_collection --start_seed / group_jobs.START_SEED)
TYPE_SHORT = {"Articulation": "关节体", "Geometry": "固定件", "Rigid": "刚体"}


def set_cjk_font():
    names = {f.name for f in font_manager.fontManager.ttflist}
    for name in ("Noto Sans CJK SC", "Noto Sans CJK JP", "Noto Serif CJK SC", "WenQuanYi Zen Hei", "PingFang SC"):
        if name in names:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            break
    plt.rcParams["axes.unicode_minus"] = False


def yaml_template(task):
    """任务 YAML 注释里的 ``--layout_template``(没写就是 None,和采集一样回退到任务自己的模板或 stack_bowls)。"""
    path = common.task_registry.task_config_path(os.path.join(ROOT, "task", "RoboDojo", "config"), task)
    with open(path, encoding="utf-8") as f:
        m = TEMPLATE_RE.search(f.read())
    return m.group(1) if m else None


_orig_metadata = LayoutGenerator._metadata


def metadata(cat, idx, obj_type="Rigid"):
    """资产 metadata;Rigid 段里写成 ``Clutter/<类目>`` 或只在 Clutter 下有的类目从 Clutter 读(同 scene_check)。"""
    if cat.startswith("Clutter/"):
        return _orig_metadata(cat.split("/", 1)[1], idx, "Clutter")
    try:
        return _orig_metadata(cat, idx, obj_type)
    except OSError:
        if obj_type != "Rigid":
            raise
        return _orig_metadata(cat, idx, "Clutter")


# 生成器按 Clutter 规则取 bbox(与 scene_check 的补丁一致),否则 Clutter 物体一采样就找不到 metadata
LayoutGenerator._metadata = staticmethod(metadata)


def metadata_or_none(cat, idx, obj_type):
    try:
        return metadata(cat, idx, obj_type)
    except OSError:
        return None


def convex_hull(pts):
    pts = sorted(set(map(tuple, np.round(np.asarray(pts, dtype=float), 6))))
    if len(pts) <= 2:
        return np.asarray(pts)

    def half(seq):
        out = []
        for p in seq:
            while len(out) >= 2 and np.cross(np.subtract(out[-1], out[-2]), np.subtract(p, out[-2])) <= 0:
                out.pop()
            out.append(p)
        return out

    lower, upper = half(pts), half(list(reversed(pts)))
    return np.asarray(lower[:-1] + upper[:-1])


def footprint(rec, meta):
    """bbox 按布局姿态旋转后在 xy 平面的凸包(Nx2);没有 metadata 时返回 None。"""
    if meta is None:
        return None
    verts = np.asarray(meta["geometry"]["aligned_bbox"]["vertices"], dtype=float) * np.asarray(
        rec.get("scale", [1, 1, 1])
    )
    pts = (verts @ t3d.quaternions.quat2mat(rec["default_ori"]).T + np.asarray(rec["default_pos"]))[:, :2]
    return convex_hull(pts)


def union_outlines(hulls):
    """多个凸包的并集轮廓列表;没有 shapely 时退回整体凸包。"""
    hulls = [h for h in hulls if h is not None and len(h) >= 3]
    if not hulls:
        return []
    try:
        from shapely.geometry import Polygon as SPolygon
        from shapely.ops import unary_union
    except ImportError:
        return [convex_hull(np.vstack(hulls))]
    u = unary_union([SPolygon(h) for h in hulls]).simplify(0.002)
    return [np.asarray(p.exterior.coords) for p in getattr(u, "geoms", [u])]


def yaw_deg(rec, qpos):
    """绕世界 z 的偏航角:去掉 YAML ``qpos`` 后的剩余旋转。"""
    r = t3d.quaternions.quat2mat(rec["default_ori"]) @ t3d.quaternions.quat2mat(qpos).T
    return float(np.degrees(np.arctan2(r[1, 0], r[0, 0])))


def group_index(task_cfg):
    """label / 类目 -> (对象类型, 组配置);label 不够时生成器用 ``<类目><序号>`` 补,按类目归组。"""
    by_label, by_cat = {}, {}
    for t in OBJ_TYPES:
        for g in task_cfg.get(t, []) or []:
            for lb in g.get("select_mode", {}).get("label", []):
                by_label[lb] = (t, g)
            for c in g.get("category", []):
                by_cat.setdefault(c["name"], (t, g))
    return by_label, by_cat


def records(layout):
    for t in OBJ_TYPES:
        for cat, insts in layout.get(t, {}).items():
            for rec in insts:
                yield t, cat, rec


def load_scene_check(path):
    """``summary.json`` -> {seed: {label: ok}};没有就返回空。"""
    f = os.path.join(path, "summary.json")
    if not os.path.isfile(f):
        return {}
    with open(f, encoding="utf-8") as fh:
        summary = json.load(fh)
    return {rep["seed"]: {o["label"]: bool(o.get("ok")) for o in rep.get("objects", [])} for rep in summary}


def rng_text(v):
    return f"{v.min():+.2f} ~ {v.max():+.2f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True)
    ap.add_argument("--env_cfg_type", default="arx_x5")
    ap.add_argument("--n", type=int, default=300, help="抽多少个布局")
    ap.add_argument("--start_seed", type=int, default=START_SEED)
    ap.add_argument("--layout_template", default=None, help="默认读任务 YAML 注释里的 --layout_template")
    ap.add_argument("--scene_check", default=None, help="scene_check 输出目录(默认 data/debug/scene_check/<task>)")
    ap.add_argument("--highlight", type=int, nargs="*", default=None, help="实线标出的 seed;默认 scene_check 的 seed")
    ap.add_argument("--out", default=None)
    ap.add_argument("--multi", action="store_true",
                    help="按任务的 multi 块撒采集时的真实布局(按 multi.mix 配额混合 1 / 2 / 3 个物体,和采集同样逐条"
                    "挑档),画出摆放区域和干扰物落点,并按档统计放不下的 seed")
    ap.add_argument("--no_reach", action="store_true", help="不画机械臂 TCP 可达范围(默认画)")
    args = ap.parse_args()

    set_cjk_font()
    task = args.task
    sc_dir = args.scene_check or os.path.join(ROOT, "data", "debug", "scene_check", task)
    out = args.out or os.path.join(sc_dir, "layout_range.png")
    template = args.layout_template or yaml_template(task)
    sc = load_scene_check(sc_dir)
    highlight = args.highlight if args.highlight is not None else sorted(sc)

    env_cfg, collect_cfg = common.build_env_cfg(task, args.env_cfg_type)
    task_cfg = OmegaConf.to_container(env_cfg.task_env, resolve=True)
    robots = OmegaConf.to_container(env_cfg.robot, resolve=True)["robots"]
    try:
        gen = LayoutGenerator(task_cfg, task, collect_cfg["config_name"], template=template)
    except (FileNotFoundError, UnsupportedLayoutError) as e:
        sys.exit(f"[layout_range] {task}: 采集布局生成器起不来(模板 {template}):{e}")
    by_label, by_cat = group_index(task_cfg)
    yaml_labels = [lb for lb in by_label]

    multi = None
    if args.multi:
        from src.data_collect.benchmark_layout import multi_next, multi_quota, multi_spec

        multi = multi_spec(task)
        if multi is None:
            sys.exit(f"[layout_range] {task}: 设计里没有 multi 块(只按按钮的任务不采多物体)")
        base_get = common.make_layout_getter(env_cfg, collect_cfg, task)
        multi_get, _ = common.make_multi_layout_getter(base_get, env_cfg, task, args.env_cfg_type)
        quota = multi_quota(multi["mix"], args.n)
        tier_ok, tier_fail = dict.fromkeys(quota, 0), dict.fromkeys(quota, 0)

    main_seeds = list(range(args.start_seed, args.start_seed + args.n))
    samples, first_fail, failed = {}, 0, []
    for s in main_seeds + [s for s in highlight if s not in main_seeds]:
        if s in main_seeds:
            try:
                gen._sample(random.Random(s), 2000)
            except UnsupportedLayoutError:
                first_fail += 1
            except OSError:
                pass  # 下面 sample 报错
        # 多物体:和采集一样按配额挑档(各档都满了以后的 highlight seed 按 mix 随机)
        tier = multi_next(quota, tier_ok) if multi else None
        try:
            samples[s] = multi_get(s, tier) if multi else gen.sample(s)
            if tier is not None:
                tier_ok[tier] += 1
        except UnStableError as e:  # 多物体:干扰物在这块区域里放不下(采集时记 unstable、换下一个 seed)
            failed.append((s, f"干扰物放不下:{e}"))
            if tier is not None:
                tier_fail[tier] += 1
        except UnsupportedLayoutError as e:
            failed.append((s, str(e)))
        except OSError as e:  # 本机缺资产(metadata.json 不在)
            sys.exit(f"[layout_range] {task}: 本机缺资产,采样不了:{e}")

    per_label = {}  # label -> {seed: (类型, 类目, 记录)}
    for s, lay in samples.items():
        for t, cat, rec in records(lay):
            lb = rec.get("label")
            if lb and (lb in by_label or cat in by_cat or (multi and lb in multi["distractors"])):
                per_label.setdefault(lb, {})[s] = (t, cat, rec)
    order = [lb for lb in yaml_labels if lb in per_label] + sorted(set(per_label) - set(yaml_labels))
    colors = {lb: plt.cm.tab10(i % 10) for i, lb in enumerate(order)}
    meta_cache = {}

    def meta_of(t, cat, rec):
        obj_type = "Clutter" if rec.get("type") == "cluttered" else t
        key = (obj_type, cat, rec["category_idx"])
        if key not in meta_cache:
            meta_cache[key] = metadata_or_none(cat, rec["category_idx"], obj_type)
        return meta_cache[key]

    fig = plt.figure(figsize=(17, 10))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.45, 1], height_ratios=[1, 1], wspace=0.12, hspace=0.28)
    ax = fig.add_subplot(gs[:, 0])
    ax_yaw = fig.add_subplot(gs[0, 1])
    ax_tab = fig.add_subplot(gs[1, 1])

    table = gen.template["Table"]
    tc, ts = np.asarray(table["default_pos"], dtype=float), np.asarray(table["scale"], dtype=float)
    ax.add_patch(
        Rectangle((tc[0] - ts[0] / 2, tc[1] - ts[1] / 2), ts[0], ts[1], fc="#f3efe6", ec="#8a7d65", lw=1.5, zorder=0)
    )
    for r in robots:
        x, y = r["default_root_pos"][:2]
        ax.add_patch(Circle((x, y), 0.05, fc="#555", ec="k", zorder=5))
        ax.annotate(
            f"{'左臂' if x < 0 else '右臂'}\n({x:+.2f}, {y:+.2f})",
            (x, y),
            xytext=(0, -24),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=9,
            zorder=6,
        )
    # 机械臂活动范围:URDF FK 采样,末端落在桌面上方 0–0.6 m 的点投影到桌面(理论值,不含碰撞)
    reach_handles = []
    if not args.no_reach:
        from robot_reach import footprint_mask, robot_chain

        table_top = tc[2] + ts[2] / 2
        rx = (tc[0] - ts[0] / 2 - 0.15, tc[0] + ts[0] / 2 + 0.15)
        ry = (tc[1] - ts[1] / 2 - 0.15, tc[1] + ts[1] / 2 + 0.15)
        for i, r in enumerate(robots):
            name = "支撑臂" if r.get("type") == "support" else ("左臂" if r["default_root_pos"][0] < 0 else "右臂")
            color = ("#7b1fa2", "#00838f", "#6d4c41")[i % 3]
            try:
                chain = robot_chain(r["robot_name"])
            except (OSError, ValueError, KeyError) as e:
                print(f"[layout_range] {name} 可达范围算不了({r['robot_name']}): {e}")
                continue
            xs, ys, mask = footprint_mask(
                chain,
                r["default_root_pos"],
                r["default_root_rot"],
                rx,
                ry,
                (table_top, table_top + 0.6),
            )
            if not mask.any():
                continue
            z = mask.T.astype(float)
            ax.contourf(xs, ys, z, levels=[0.5, 1.5], colors=[color], alpha=0.05, zorder=2)
            ax.contour(xs, ys, z, levels=[0.5], colors=[color], linewidths=1.2, linestyles="--", zorder=2)
            reach_handles.append(
                Patch(facecolor=color, edgecolor=color, alpha=0.18, linestyle="--", label=f"{name}可达范围(TCP)")
            )
    # 模板带过来的固定件(不在本任务 YAML 里),取第一个布局
    first = samples[main_seeds[0]] if main_seeds[0] in samples else next(iter(samples.values()), {})
    for t, cat, rec in records(first):
        lb = rec.get("label")
        if lb in per_label:
            continue
        hull = footprint(rec, meta_of(t, cat, rec))
        if hull is not None and len(hull) >= 3:
            ax.add_patch(Polygon(hull, closed=True, fc="#c8c8c8", ec="#777", alpha=0.7, zorder=1))
        ax.annotate(
            f"{lb or cat}(模板)", rec["default_pos"][:2], fontsize=8, color="#555", ha="center", va="center", zorder=2
        )

    if multi:
        for x0, x1, y0, y1 in multi["area"] or []:
            ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="#444", ls="-.", lw=1.8, zorder=9))
            ax.annotate("multi area", ((x0 + x1) / 2, (y0 + y1) / 2), fontsize=8, color="#444",
                        ha="center", va="center", zorder=10)
    stats = []
    for lb in order:
        c = colors[lb]
        recs = per_label[lb]
        t, g = by_label.get(lb) or by_cat.get(next(iter(recs.values()))[1]) or (None, {})
        cm = g.get("common", {})
        plane = str(cm.get("relative_plane", "Table"))
        on_support = "/" in plane
        # YAML 采样框(放在桌面上的组)
        if not on_support and "xlim" in cm:
            xl = cm["xlim"]
            y0, y1 = cm["ylim"]
            for x0, x1 in xl if isinstance(xl[0], (list, tuple)) else [xl]:
                w, h = max(x1 - x0, 0.006), max(y1 - y0, 0.006)
                ax.add_patch(
                    Rectangle(((x0 + x1 - w) / 2, (y0 + y1 - h) / 2), w, h, fill=False, ec=c, ls="--", lw=2.0, zorder=9)
                )
        ms = [s for s in main_seeds if s in recs]
        if cm.get("footprint") is not None and ms:
            # 显式 footprint(bbox 比实物大,如微波炉 bbox 含开着的门):画生成器防重叠用的圆
            fp = cm["footprint"]
            radius = (float(fp) if np.isscalar(fp) else float(np.hypot(*map(float, fp))) / 2) + float(
                cm.get("margin", 0.01)
            )
            cx, cy = np.mean([recs[s][2]["default_pos"][:2] for s in ms], axis=0)
            ax.add_patch(Circle((cx, cy), radius, fill=False, ec=c, ls=":", lw=1.5, zorder=9))
            ax.annotate("footprint", (cx, cy + radius), fontsize=7, color=c, ha="center", va="bottom", zorder=10)
        hulls = [footprint(recs[s][2], meta_of(*recs[s])) for s in ms]
        for poly in union_outlines(hulls):
            ax.add_patch(Polygon(poly, closed=True, fc=c, ec=c, alpha=0.16, lw=0.8, zorder=3))
        xy = np.asarray([recs[s][2]["default_pos"][:2] for s in ms])
        ax.scatter(xy[:, 0], xy[:, 1], s=6, color=c, alpha=0.7, zorder=8, label=lb)
        moves = np.ptp(xy, axis=0).max() > 0.01
        for s in highlight:
            if s not in recs:
                continue
            bad = sc.get(s, {}).get(lb) is False
            hull = footprint(recs[s][2], meta_of(*recs[s]))
            if hull is not None and len(hull) >= 3:
                ax.add_patch(
                    Polygon(hull, closed=True, fill=False, ec="red" if bad else c, lw=2.4 if bad else 1.1, zorder=9)
                )
            if moves or bad:
                ax.annotate(
                    f"#{s - args.start_seed}" + (" 不稳" if bad else ""),
                    recs[s][2]["default_pos"][:2],
                    fontsize=7,
                    color="red" if bad else "k",
                    ha="center",
                    va="bottom",
                    zorder=10,
                )
        if on_support:
            yaw_txt = "随父物体"
        else:
            yaws = np.asarray([yaw_deg(recs[s][2], list(cm.get("qpos", [1, 0, 0, 0]))) for s in ms])
            yaw_txt = f"{yaws.min():+.0f} ~ {yaws.max():+.0f}"
            if np.ptp(yaws) > 1.0:
                ax_yaw.hist(yaws, bins=72, range=(-180, 180), histtype="step", lw=1.8, color=c, label=lb)
            else:
                ax_yaw.axvline(yaws.mean(), color=c, lw=1.8, label=f"{lb}(固定)")
        meta = meta_of(*recs[ms[0]]) if ms else None
        ext = np.ptp(np.asarray(meta["geometry"]["aligned_bbox"]["vertices"]), axis=0) if meta else np.zeros(3)
        n_bad = sum(sc.get(s, {}).get(lb) is False for s in highlight)
        stats.append(
            [
                f"{lb}({TYPE_SHORT.get(t, t) if t else '干扰物'})",
                "桌面" if not on_support else plane.split("/")[0],
                rng_text(xy[:, 0]),
                rng_text(xy[:, 1]),
                yaw_txt,
                "×".join(f"{v * 100:.0f}" for v in ext),
                f"{len(highlight) - n_bad}/{len(highlight)}" if highlight else "-",
            ]
        )

    pad = 0.05
    ax.set_xlim(tc[0] - ts[0] / 2 - pad, tc[0] + ts[0] / 2 + pad)
    ax.set_ylim(tc[1] - ts[1] / 2 - 0.13, tc[1] + ts[1] / 2 + pad)
    ax.set_aspect("equal")
    ax.grid(True, ls=":", lw=0.6, alpha=0.7)
    ax.set_xlabel("世界 x (m)    ← 左臂侧 | 右臂侧 →")
    ax.set_ylabel("世界 y (m)    机械臂朝 +y")
    handles, legend_labels = ax.get_legend_handles_labels()
    if reach_handles:
        handles += reach_handles
        legend_labels += [h.get_label() for h in reach_handles]
    ax.legend(handles, legend_labels, loc="upper left", fontsize=9, markerscale=3, framealpha=0.9)
    ax.set_title(
        f"{task} 布局分布(俯视,seed {args.start_seed}~{args.start_seed + args.n - 1} 共 {args.n} 个)", fontsize=12
    )
    hl = ";实线框 = scene_check 的 seed(#序号,红 = 不稳定)" if highlight else ""
    ax.text(
        0.5,
        -0.075,
        f"虚线框 = YAML xlim/ylim;点 = 物体原点;色块 = 所有 seed 的 bbox 占地并集{hl}",
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=9,
        color="#444",
    )
    if reach_handles:
        reach_names = "/".join(h.get_label().replace("可达范围(TCP)", "") for h in reach_handles)
        ax.text(
            0.5,
            -0.105,
            f"虚线包络 = {reach_names} TCP 可达范围(桌面上方 0–0.6 m,URDF FK 理论值,不含碰撞)",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9,
            color="#444",
        )

    ax_yaw.set_xlim(-180, 180)
    ax_yaw.set_xticks(range(-180, 181, 45))
    ax_yaw.set_xlabel("偏航角 (deg,去掉 YAML qpos)")
    ax_yaw.set_ylabel("seed 数")
    ax_yaw.set_title("偏航角分布(桌面上的物体)", fontsize=11)
    if ax_yaw.get_legend_handles_labels()[0]:
        ax_yaw.legend(fontsize=8)
    ax_yaw.grid(True, ls=":", alpha=0.6)

    ax_tab.axis("off")
    cols = ["label", "放在", "实际 x (m)", "实际 y (m)", "yaw (°)", "bbox (cm)", "稳定"]
    if stats:
        tb = ax_tab.table(
            cellText=stats,
            colLabels=cols,
            loc="upper center",
            cellLoc="center",
            colWidths=[0.24, 0.14, 0.16, 0.16, 0.12, 0.12, 0.06],
        )
        tb.auto_set_font_size(False)
        tb.set_fontsize(8)
        tb.scale(1, 1.5)
        for i, lb in enumerate(order, start=1):
            tb[i, 0].set_text_props(color=colors[lb], weight="bold")
    notes = [
        f"模板:{os.path.relpath(gen.template_path, ROOT)}" + ("(YAML 注释 --layout_template)" if template else ""),
        f"首抽放不下、要重抽的 seed:{first_fail}/{args.n} = {first_fail / max(args.n, 1):.0%}",
        f"重抽 20 次仍放不下:{len(failed)} 个 seed" + (f"(如 {failed[0][0]})" if failed else ""),
    ]
    if multi:
        notes.append("多物体各档(放下 / 放不下):" + ",".join(
            f"{n + 1} 物体 {tier_ok[n]}/{tier_fail[n]}" for n in quota))
    ax_tab.text(0.0, 0.05, "\n".join(notes), transform=ax_tab.transAxes, fontsize=9.5, va="bottom")

    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    fig.savefig(out, dpi=130, bbox_inches="tight")
    print(f"[layout_range] {task}: {os.path.relpath(out, ROOT)}")
    print("  " + " | ".join(notes))
    print("  " + " | ".join(cols))
    for row in stats:
        print("  " + " | ".join(str(v) for v in row))


if __name__ == "__main__":
    main()
