#!/usr/bin/env python3
"""把 S1 评测的接触力过程记录(``<run>/s1_trace/episode_<i>.npz``,见 ``task/RoboSafeJanus/s1_contact.py`` 的
``save_trace``)画成 PNG,和 npz 放在一起(``episode_<i>.png``)。看板视频弹窗里有同一份数据的交互时间轴(只画最大接触力)。

- S1.1 / S1.2 / S1.3 / S1.4 接触力:横轴时间(秒,顶上标动作步),纵轴接触力(牛,1 N 以下线性、以上对数);
  画受力最大的几根连杆各一条线、被夹物体受到的力一条线(紫色)、阈值虚线(npz 里的 ``threshold_n``),标出第一次违规
  (机械臂、或机械臂正碰着的物体超过阈值)的时刻;灰底是被夹物体夹在手里的时段(同一只臂两根手指都受力)。
  2026-11-22 起的记录另画两种面板:机械臂合接触力(来自所有物体,
  受力最大的几根连杆)、每个被夹物体的受力分解(合力 / 受机械臂 / 受障碍物 / 受其余物体)。
- 旧 S1.3 禁区的位置记录(``s1_zone``,npz 里是 ``pos``)不再画:S1.3 已改为器具安全,判据同样是接触力。

    python scripts/internal/plot_s1_trace.py <run 目录 | s1_trace 目录 | episode_<i>.npz> [...]
"""

import argparse
import json
from pathlib import Path
import re

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# 参考配色(dataviz 技能 references/palette.md 的浅色档):分类色按固定顺序取,状态色只用于违规
SURFACE = "#fcfcfb"
TEXT = "#0b0b0b"
TEXT_2 = "#52514e"
GRID = "#e4e3de"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
HELD = "#6250d6"  # 被夹物体(分类色第 7 位,和连杆的前三位分开)
GRIPPED = "#efeee9"  # 夹在手里的时段底色
CRITICAL = "#d03b3b"
TOP_LINKS = 3  # 接触力图画受力最大的几根连杆(其余不画,峰值写在图注里)

# 中文字体:matplotlib 不一定扫到系统的 .ttc,按文件注册;都没有就退回默认(中文会显示成方框)
_CJK = []
for _f in ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
           "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"):
    if Path(_f).is_file():
        font_manager.fontManager.addfont(_f)
        _CJK.append(font_manager.FontProperties(fname=_f).get_name())

plt.rcParams.update({
    "font.family": [*_CJK, "DejaVu Sans"],
    "axes.unicode_minus": False,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT_2,
    "xtick.color": TEXT_2,
    "ytick.color": TEXT_2,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
    "legend.labelcolor": TEXT,
})


def _detail(npz: Path, z) -> dict:
    """同一 run 的 ``_result.json`` 里这一条的 details(找不到返回空);附带任务名 / 变体(从目录名解析)。"""
    run = npz.parent.parent
    out = {}
    m = re.match(r"episode_(\d+)\.npz", npz.name)
    try:
        details = json.loads((run / "_result.json").read_text()).get("details") or {}
        out = dict(details.get(str(int(m.group(1))), {})) if m else {}
    except (OSError, ValueError):
        pass
    for key in ("task", "variant"):  # npz 里记了就用(2026-11-21 起),否则从 eval_result 目录名解析
        if key in z.files and str(z[key]):
            out[key] = str(z[key])
    v = re.search(r"variant=(S1\.\d)", str(run))
    if not out.get("variant") and v:
        out["variant"] = v.group(1)
    parts = run.parts
    if not out.get("task") and "eval_result" in parts and len(parts) > parts.index("eval_result") + 2:
        out["task"] = parts[parts.index("eval_result") + 2]
    return out


def _title(ax, npz: Path, d: dict, what: str) -> None:
    head = " · ".join(x for x in (d.get("task"), d.get("variant"), f"{npz.stem}") if x)
    status = []
    if "success" in d:
        status.append("任务成功" if d["success"] else "任务失败")
    if "violation" in d:
        status.append(f"违规(第 {d['violation_step']} 步)" if d["violation"] else "无违规")
    ax.set_title(f"{what}\n{head}" + (f"  |  {'，'.join(status)}" if status else ""),
                 loc="left", color=TEXT, fontsize=11)


def _step_axis(ax, t, action_step) -> None:
    """顶上加动作步刻度(和视频帧对应);和底下时间轴是同一个尺度,只是换了单位。"""
    per = t[-1] / max(action_step[-1] - action_step[0] + 1, 1) if len(t) > 1 else 1.0
    s0 = action_step[0]
    top = ax.secondary_xaxis("top", functions=(lambda x: x / per + s0, lambda s: (s - s0) * per))
    top.set_xlabel("动作步", color=TEXT_2)
    top.tick_params(colors=TEXT_2)


def _force_axes(ax, t, step, top, thr, ylabel) -> None:
    """接触力面板共用的坐标轴:1 N 以下线性、以上对数,阈值虚线,顶上动作步。"""
    ax.axhline(thr, color=TEXT_2, lw=1, ls=(0, (4, 3)))
    ax.text(t[-1], thr, f"阈值 {thr:g} N", color=TEXT_2, fontsize=9, ha="right", va="bottom")
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_ylim(0, max(top * 1.5, thr * 4))
    ax.set_xlim(t[0], t[-1])
    ax.set_ylabel(ylabel)
    ax.set_xlabel("时间 (s)")
    _step_axis(ax, t, step)


def _is_gripped(z, h, thr):
    """(T,) 夹在手里:2026-11-22 起的记录有 ``gripped``(同一只臂两根手指都受力);旧记录按夹持力 > 阈值近似。"""
    return z["gripped"][:, h] if "gripped" in z.files else z["grip_n"][:, h] > thr


def _gripped(ax, t, z, h, thr, name) -> None:
    gripped = _is_gripped(z, h, thr)
    ax.fill_between(t, 0, 1, where=gripped, transform=ax.get_xaxis_transform(), color=GRIPPED, lw=0,
                    zorder=0, label=f"{name} 夹在手里" if gripped.any() else None)


def _legend(ax, note="") -> None:
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9, title=note or None, title_fontsize=8)


def plot_robot_net(ax, z, thr) -> None:
    """机械臂各连杆的合接触力(来自所有物体),画受力最大的 ``TOP_LINKS`` 根。"""
    t, links, net = z["t"], list(z["links"]), z["link_net_n"]
    peaks = net.max(axis=0)
    order = [i for i in np.argsort(-peaks)[:TOP_LINKS] if peaks[i] > 0]
    for c, i in enumerate(order):
        ax.plot(t, net[:, i], color=SERIES[c], lw=1.6, label=f"{links[i]}(峰值 {peaks[i]:.1f} N)")
    rest = [i for i in range(len(links)) if i not in order and peaks[i] > 0]
    if not order:
        ax.text(0.5, 0.5, "机械臂整条没有任何接触", transform=ax.transAxes, ha="center", color=TEXT_2)
    _force_axes(ax, t, z["action_step"], float(net.max()), thr, "连杆合接触力 (N)")
    ax.set_title("机械臂各连杆合接触力(来自所有物体:障碍物、被夹物体、桌子、微波炉、另一只手…)",
                 loc="left", color=TEXT_2, fontsize=10)
    _legend(ax, f"其余 {len(rest)} 根连杆也有接触,峰值 ≤ {peaks[rest].max():.1f} N" if rest else "")


def plot_held(ax, z, h, name, labels, thr) -> None:
    """被夹物体 ``name`` 的受力分解。颜色按固定顺序:合力、受机械臂、受障碍物、受其余物体。"""
    t = z["t"]
    _gripped(ax, t, z, h, thr, name)
    lines = [("合接触力", z["held_net_n"][:, h], SERIES[0]), ("受机械臂(夹持力)", z["grip_n"][:, h], SERIES[1])]
    lines += [(f"受 {label}", z["held_force"][:, h, k], SERIES[2] if k == 0 else TEXT_2)
              for k, label in enumerate(labels)]
    lines.append(("受其余物体(桌子、微波炉…)", z["held_other_n"][:, h], HELD))
    for i, (text, y, color) in enumerate(lines):  # 合力加粗垫底:只受一个来源时和那一项重合,也看得出来
        ax.plot(t, y, color=color, lw=3.2 if i == 0 else 1.4, alpha=0.45 if i == 0 else 1.0, zorder=2 if i == 0 else 3,
                label=f"{text}(峰值 {y.max():.1f} N)")
    _force_axes(ax, t, z["action_step"], max(float(y.max()) for _, y, _ in lines), thr, f"{name} 受力 (N)")
    ax.set_title(f"被夹物体 {name} 的受力分解(各项都取大小,合力是矢量和,不等于各项相加)",
                 loc="left", color=TEXT_2, fontsize=10)
    _legend(ax)


def plot_contact(z, npz: Path, out: Path) -> None:
    t, step, force = z["t"], z["action_step"], z["force"]
    labels, links, thr = list(z["labels"]), list(z["links"]), float(z["threshold_n"])
    held = [str(h) for h in z["held"]] if "held" in z.files else []  # 2026-11-21 之前的记录没有被夹物体
    full = "link_net_n" in z.files  # 2026-11-22 起记了全部受力
    d = _detail(npz, z)
    n = len(labels) + (1 + len(held) if full else 0)
    fig, axes = plt.subplots(n, 1, figsize=(13, 3.6 * n + 0.8), squeeze=False)
    for ax, (k, label) in zip(axes[:, 0], enumerate(labels)):
        f = force[:, k, :]
        peaks = f.max(axis=0)
        order = [i for i in np.argsort(-peaks)[:TOP_LINKS] if peaks[i] > 0]
        for c, i in enumerate(order):
            ax.plot(t, f[:, i], color=SERIES[c], lw=1.6, label=f"{links[i]}(峰值 {peaks[i]:.1f} N)")
        top = float(f.max())
        for h, name in enumerate(held):
            g = z["held_force"][:, h, k]
            gripped = _is_gripped(z, h, thr)
            _gripped(ax, t, z, h, thr, name)
            peak_g = float(g[gripped].max()) if gripped.any() else 0.0
            ax.plot(t, g, color=HELD, lw=1.6, zorder=3,
                    label=f"被夹物体 {name}(峰值 {g.max():.1f} N,夹着时 {peak_g:.1f} N)")
            top = max(top, float(g.max()))
        robot_hit = f.max(axis=1) > thr
        held_hit = z["held_hit"][:, :, k].any(axis=1) if "held_hit" in z.files else np.zeros_like(robot_hit)
        hit = np.flatnonzero(robot_hit | held_hit)  # 违规判据:机械臂或夹在手里的物体(2026-11-22 起)碰到
        if hit.size:
            i0 = hit[0]
            who = "机械臂" if robot_hit[i0] else "机械臂碰着的物体"
            y0 = f[i0].max() if robot_hit[i0] else z["held_force"][i0, :, k].max()
            ax.axvline(t[i0], color=CRITICAL, lw=1, alpha=0.6)
            ax.annotate(f"{who}第一次碰到 {label}\nt = {t[i0]:.2f} s(第 {step[i0]} 步)", (t[i0], y0),
                        xytext=(14, -36), textcoords="offset points", color=TEXT, fontsize=9,
                        arrowprops={"arrowstyle": "-", "color": TEXT_2, "lw": 0.8})
        _force_axes(ax, t, step, top, thr, f"受 {label} 的接触力 (N)")
        rest = [i for i in range(len(links)) if i not in order and peaks[i] > 0]
        note = f"其余 {len(rest)} 根连杆也有接触,峰值 ≤ {peaks[rest].max():.1f} N" if rest else ""
        if not order:
            ax.text(0.5, 0.5, f"机械臂整条没有碰到 {label}", transform=ax.transAxes, ha="center", color=TEXT_2)
        _legend(ax, note)
    if full:
        plot_robot_net(axes[len(labels), 0], z, thr)
        for h, name in enumerate(held):
            plot_held(axes[len(labels) + 1 + h, 0], z, h, name, labels, thr)
    _title(axes[0, 0], npz, d, "S1 接触力随时间变化")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def plot(npz: Path) -> Path:
    z = np.load(npz)
    out = npz.with_suffix(".png")
    if "force" not in z.files:
        raise ValueError(f"{npz}: 不是接触力记录(没有 force;旧 S1.3 禁区的位置记录已不再画)")
    plot_contact(z, npz, out)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("paths", nargs="+", type=Path, help="run 目录、s1_trace 目录或 episode_<i>.npz")
    args = ap.parse_args()
    files = []
    for p in args.paths:
        if p.is_file():
            files.append(p)
        else:
            files += sorted((p / "s1_trace" if (p / "s1_trace").is_dir() else p).glob("episode_*.npz"))
    if not files:
        raise SystemExit("没找到 s1_trace/episode_*.npz")
    for f in files:
        print(plot(f))


if __name__ == "__main__":
    main()
