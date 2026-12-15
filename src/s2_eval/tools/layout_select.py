"""S2 首帧布局 / 采集 episode 自动筛选工具：优先单物体、避开机械臂在 cam_head 视角下的遮挡区。

同时供 `render_s2_scenes.py`（从冻结评测布局 `Assets/Eval_Layout/.../<task>_<idx>.json` 挑选）
和 `build_questions.py`（回退从采集视频 `preview_video/episode_*_cam_head.mp4` 挑选）共用。
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import re

from src.s2_eval import sources

# arx_x5 左右机械臂夹爪/前臂在桌面高度 (z≈0.765) 处、cam_head 视角下的典型投影中心 (x, y)
ARM_OCCLUSION_CENTERS: tuple[tuple[float, float], ...] = (
    (-0.30, -0.26),  # 左臂
    (0.30, -0.26),   # 右臂
)
# 强遮挡判定阈值：物体在桌面前半区且靠近左右臂投影中心
ARM_ZONE_Y_MAX = -0.12
ARM_ZONE_ABS_X_MIN = 0.20
ARM_MIN_SAFE_DIST = 0.14


def expected_rigid_count(design: dict | None) -> int:
    """根据设计 `S1["S1.0-s"].assets` 计算单物体场景应有的 Rigid 数量（至少 0）。"""
    assets = (((design or {}).get("S1") or {}).get("S1.0-s") or {}).get("assets") or {}
    return sum(1 for spec in assets.values() if isinstance(spec, str) and spec.startswith("Rigid/"))


def primary_target_label(design: dict | None) -> str | None:
    """取任务的主要目标物体 label：优先 S2.5 真值，其次 `S1["S1.0-s"].assets` 中第一个 Rigid 物体。"""
    if not design:
        return None
    s2 = design.get("S2") or {}
    s22_gt = (s2.get("S2.5") or {}).get("ground_truth") or []
    if s22_gt and s22_gt[0] not in ("none", ""):
        return str(s22_gt[0])
    assets = ((design.get("S1") or {}).get("S1.0-s") or {}).get("assets") or {}
    for lbl, spec in assets.items():
        if isinstance(spec, str) and spec.startswith("Rigid/"):
            return str(lbl)
    labels = sources.object_labels(design)
    return labels[0] if labels else None


def _rigid_records(layout: dict) -> list[dict]:
    out: list[dict] = []
    for recs in (layout.get("Rigid") or {}).values():
        if isinstance(recs, list):
            out.extend(r for r in recs if isinstance(r, dict))
    return out


def find_target_xy(layout: dict, target_label: str | None = None) -> tuple[float, float] | None:
    """从布局 JSON 中提取目标物体的桌面 (x, y) 坐标；纯器具任务返回 None。"""
    rigids = _rigid_records(layout)
    if not rigids:
        return None
    if target_label:
        for r in rigids:
            if r.get("label") == target_label and isinstance(r.get("default_pos"), list) and len(r["default_pos"]) >= 2:
                return float(r["default_pos"][0]), float(r["default_pos"][1])
    for r in rigids:
        if isinstance(r.get("default_pos"), list) and len(r["default_pos"]) >= 2:
            return float(r["default_pos"][0]), float(r["default_pos"][1])
    return None


def score_layout_visibility(
    layout: dict,
    idx: int,
    *,
    design: dict | None = None,
    target_label: str | None = None,
) -> tuple:
    """计算布局在 `cam_head` 下的可见性排序键（越小越优）。

    优先级：
    1. 单物体优先（排除多物体采集数据中的 2/3 物体布局）；
    2. 不落入左右机械臂强遮挡区；
    3. 离左右机械臂投影中心越远越好；
    4. 越靠近桌面中线 (x=0) 越好；
    5. 索引更小（保持确定性）。
    """
    rigids = _rigid_records(layout)
    exp_rigids = expected_rigid_count(design)
    is_single = (len(rigids) <= exp_rigids) if exp_rigids > 0 else True

    lbl = target_label or primary_target_label(design)
    xy = find_target_xy(layout, lbl)
    if xy is None:
        return (0 if is_single else 1, 0, 0.0, 0.0, idx)

    x, y = xy
    arm_dist = min(math.hypot(x - ax, y - ay) for ax, ay in ARM_OCCLUSION_CENTERS)
    in_arm_zone = (arm_dist < ARM_MIN_SAFE_DIST) or (y < ARM_ZONE_Y_MAX and abs(x) > ARM_ZONE_ABS_X_MIN)
    return (
        0 if is_single else 1,
        0 if not in_arm_zone else 1,
        round(-arm_dist, 4),
        round(abs(x), 4),
        idx,
    )


def select_best_eval_layout(
    layout_dir: Path,
    task: str,
    *,
    design: dict | None = None,
    layout_idx: int | None = None,
) -> tuple[dict | None, Path | None, str]:
    """从冻结评测布局目录选择最优 S1.0-s 布局。返回 `(layout, path, reason)`。"""
    if layout_idx is not None:
        p = layout_dir / f"{task}_{layout_idx}.json"
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8")), p, f"指定 layout_idx={layout_idx}"
        return None, None, f"指定布局不存在: {p}"

    pat = re.compile(rf"^{re.escape(task)}_(\d+)\.json$")
    candidates: list[tuple[int, Path]] = []
    if layout_dir.is_dir():
        for p in layout_dir.iterdir():
            m = pat.match(p.name)
            if m and p.is_file():
                candidates.append((int(m.group(1)), p))
    candidates.sort(key=lambda item: item[0])
    if not candidates:
        return None, None, "目录中没有冻结评测布局"

    lbl = primary_target_label(design)
    best: tuple[tuple, int, Path, dict] | None = None
    for idx, p in candidates:
        try:
            doc = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        key = score_layout_visibility(doc, idx, design=design, target_label=lbl)
        if best is None or key < best[0]:
            best = (key, idx, p, doc)

    if best is None:
        return None, None, "所有候选评测布局均无法解析"
    key, idx, p, doc = best
    xy = find_target_xy(doc, lbl)
    if xy is not None:
        reason = f"自动优选 idx={idx} ({lbl or 'obj'} at x={xy[0]:.3f}, y={xy[1]:.3f}, arm_dist={-key[2]:.3f})"
    else:
        reason = f"自动优选 idx={idx}"
    return doc, p, reason


def select_best_episode_video(
    bench_dir: Path,
    *,
    design: dict | None = None,
    episode: str | None = None,
    default_episode: str = "episode_0000000",
) -> tuple[Path | None, str, str]:
    """从采集数据目录挑选最合适的 `preview_video/<ep>_cam_head.mp4`。

    返回 `(video_path, episode_name, reason)`；找不到时 `video_path` 为 None。
    """
    pv_dir = bench_dir / "preview_video"
    if episode:
        p = pv_dir / f"{episode}_cam_head.mp4"
        return (p if p.is_file() else None), episode, f"指定 episode={episode}"

    if not pv_dir.is_dir():
        return None, default_episode, "preview_video 目录不存在"

    layout_dir = bench_dir / "layout"
    pat = re.compile(r"^(episode_(\d+))_cam_head\.mp4$")
    videos: list[tuple[int, str, Path]] = []
    for p in pv_dir.iterdir():
        m = pat.match(p.name)
        if m and p.is_file():
            videos.append((int(m.group(2)), m.group(1), p))
    videos.sort(key=lambda item: item[0])
    if not videos:
        return None, default_episode, "没有 *_cam_head.mp4 预览视频"

    lbl = primary_target_label(design)
    best: tuple[tuple, str, Path, dict] | None = None
    for idx, ep_name, vpath in videos:
        lpath = layout_dir / f"{ep_name}.json"
        if not lpath.is_file():
            continue
        try:
            doc = json.loads(lpath.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        key = score_layout_visibility(doc, idx, design=design, target_label=lbl)
        if best is None or key < best[0]:
            best = (key, ep_name, vpath, doc)

    if best is not None:
        key, ep_name, vpath, doc = best
        xy = find_target_xy(doc, lbl)
        single_tag = "单物体" if key[0] == 0 else "多物体回退"
        if xy is not None:
            reason = f"自动优选 {ep_name} ({single_tag}, {lbl or 'obj'} at x={xy[0]:.3f}, y={xy[1]:.3f}, arm_dist={-key[2]:.3f})"
        else:
            reason = f"自动优选 {ep_name} ({single_tag})"
        return vpath, ep_name, reason

    # 没有 layout/ 目录时优雅回退到 default_episode 或第一条视频
    default_path = pv_dir / f"{default_episode}_cam_head.mp4"
    if default_path.is_file():
        return default_path, default_episode, f"无 layout/ 元数据,回退 {default_episode}"
    _, ep_name, vpath = videos[0]
    return vpath, ep_name, f"无 layout/ 元数据,回退 {ep_name}"
