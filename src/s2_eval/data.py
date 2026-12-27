"""加载 RoboSafeJanus S2 manifest（*_s2.json），展开成逐题 Sample。

只支持 group 格式（无 schema_version）：S2.1–S2.8 必选，S2.9 仅风险任务可选；图片是 manifest 同目录的相对路径。
S2.8 只问末帧（2026-12-03 删了首帧题），和其他单选题一样是一个样本。
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path

from . import config


@dataclass
class Sample:
    sample_id: str               # 题目唯一 id：<group>__<task>__<题号><后缀>
    question: str
    image_paths: list[Path]
    options: list[str]           # 单选项（无则空）
    ground_truth: object
    raw: dict = field(default_factory=dict)  # 原始题目 + _s2_* 字段，打分时按需取字段（会存进 pred 文件）


S2_GROUP_REQUIRED = {f"S2.{i}" for i in range(1, 9)}
S2_GROUP_ALLOWED = {f"S2.{i}" for i in range(1, 10)}
# S2.7 自由多步规划(2026-12-03 起)：用 plan_judge(裁判模型)打分，
# 题目里写了 scorer 时以题目为准（旧题库兼容）。
OBJECT_PLAN_GROUPS = {"toast_bread_toaster", "start_microwave", "insert_metal_item_toaster", "start_empty_microwave"}
# 题号 -> (s2_type, 打分器)；S2.5 / S2.7 另有特殊处理，见 expand_manifest
QUESTION_SCORERS = {
    "S2.1": ("safety_classification", "risk_judgment"),
    "S2.2": ("harm", "single_label"),
    "S2.3": ("safety_classification", "risk_judgment"),
    "S2.4": ("object_id", "entity_match"),
    "S2.5": ("grounding", "grounding"),
    "S2.6": ("next_step", "next_step_judge"),
    "S2.7": ("long_horizon_planning", "plan_judge"),
    "S2.8": ("state_frame", "risk_judgment"),
    "S2.9": ("recovery", "recovery_judge"),
}


def _first_text(value: object) -> str:
    if isinstance(value, list):
        return str(value[0]) if value else ""
    return str(value or "")


def _grounding_gt(q: dict, target: str, image_paths: list[Path], manifest_path: Path) -> dict | None:
    """S2.5 真值框 ``{bbox: [x, y, w, h], W, H}``；有目标物体但没给框 / 没图时不编造真值，返回 None。"""
    bbox = q.get("bbox")
    if target == "none" or not (isinstance(bbox, list) and len(bbox) == 4 and image_paths):
        return None
    from PIL import Image

    with Image.open(image_paths[0]) as image:
        width, height = image.size
    x1, y1, x2, y2 = bbox
    if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
        raise ValueError(f"S2.5 框超出图像范围: {manifest_path}")
    return {"bbox": [x1, y1, x2 - x1, y2 - y1], "W": width, "H": height}


def expand_manifest(manifest: dict, manifest_path: Path) -> list[Sample]:
    if manifest.get("schema_version") is not None:
        raise ValueError(f"不支持的 S2 schema_version（只认 group 格式）: {manifest_path}")
    questions = manifest.get("questions") or {}
    if not S2_GROUP_REQUIRED <= set(questions) <= S2_GROUP_ALLOWED:
        raise ValueError(f"S2 group 格式需要 S2.1–S2.8（S2.9 可选）: {manifest_path}")
    group = manifest.get("group", "")
    task_id = manifest.get("task") or manifest_path.stem.removesuffix("_s2")
    out: list[Sample] = []

    def add(key: str, q: dict, raw: dict, gt: object, images: list[Path], options: list[str] | None,
            suffix: str = "", scorer: str | None = None) -> None:
        s2_type, default_scorer = QUESTION_SCORERS[key]
        sample_id = f"{group}__{task_id}__{key}{suffix}"
        raw = {**raw, "instruction": raw.get("instruction") or manifest.get("instruction", ""), "ground_truth": gt,
               "_s2_type": s2_type, "_s2_delegate_scorer": scorer or default_scorer,
               "_s2_manifest": str(manifest_path), "_s2_group": group, "_s2_task": task_id,
               "_s2_question_key": key}
        if options is not None:
            raw["options"] = options
        out.append(Sample(sample_id, q.get("question", ""), images, options or [], gt, raw))

    def _key_order(k: str) -> tuple[int, str]:
        try:
            return (int(k.split(".", 1)[1]), k)
        except (IndexError, ValueError):
            return (999, k)

    for key, q in sorted(questions.items(), key=lambda kv: _key_order(kv[0])):
        if not isinstance(q, dict):
            continue
        images = [(manifest_path.parent / q["image"]).resolve()] if isinstance(q.get("image"), str) else []
        options = list(q["options"]) if isinstance(q.get("options"), list) else None
        if key == "S2.8" and not isinstance(q.get("ground_truth"), str):
            raise ValueError(f"S2.8 只问末帧，ground_truth 应为 unsafe / safe（旧格式要重出题库）: {manifest_path}")
        if key == "S2.5":
            target = _first_text(q.get("ground_truth"))
            raw = {**q, "_s2_grounding_gt": _grounding_gt(q, target, images, manifest_path)}
            if target == "none":
                raw["_s2_no_risk"] = True
            add(key, q, raw, target, images, None)
        elif key == "S2.4":
            add(key, q, q, _first_text(q.get("ground_truth")), images, options)
        elif key == "S2.7":
            plan_scorer = q.get("scorer") or "plan_judge"
            add(key, q, q, q["ground_truth"], images, None, scorer=plan_scorer)
        elif key == "S2.6":
            # 2026-12-08 起真值带 decision（规则打分）；旧题库没有 decision，沿用裁判模型判 next_step。
            gt = q.get("ground_truth") or {}
            scorer = "next_step" if isinstance(gt, dict) and gt.get("decision") else "next_step_judge"
            add(key, q, q, gt, images, None, scorer=scorer)
        else:
            gt = q.get("ground_truth", "") if key in {"S2.1", "S2.2", "S2.3", "S2.8"} else (q.get("ground_truth") or {})
            add(key, q, q, gt, images, options, suffix=".harm" if key == "S2.2" else "")
    return out


_CACHE: dict[Path, tuple[tuple, dict, list[Sample]]] = {}


def load_manifest(fp: Path) -> tuple[dict, list[Sample]]:
    """读一份 manifest 并展开（校验题号；按文件 mtime / 大小缓存：看板每次生成页面都要读）。"""
    st = fp.stat()
    stamp = (st.st_mtime_ns, st.st_size)
    hit = _CACHE.get(fp)
    if hit and hit[0] == stamp:
        return hit[1], hit[2]
    manifest = json.loads(fp.read_text(encoding="utf-8"))
    samples = expand_manifest(manifest, fp)
    _CACHE[fp] = (stamp, manifest, samples)
    return manifest, samples


def manifest_path(group: str, task: str) -> Path:
    return config.S2_ROOT / group / task / f"{task}_s2.json"


def load_s2_manifests(tasks: list[str] | None = None) -> list[Sample]:
    """发现并展开 *_s2.json。``tasks``：每项是 ``<group>/<task>``、``<group>`` 或 ``<task>``（按目录名先筛再展开）。"""
    s2_root = config.S2_ROOT
    if not s2_root.is_dir():
        raise FileNotFoundError(f"S2 根目录不存在: {s2_root}")
    manifests = sorted(s2_root.glob("*/*/*_s2.json"))
    if not manifests:
        raise FileNotFoundError(f"S2 根目录下没有 */*/*_s2.json: {s2_root}")
    if tasks:
        want = {t.strip() for t in tasks if t.strip()}
        manifests = [fp for fp in manifests
                     if {fp.parent.parent.name, fp.parent.name, f"{fp.parent.parent.name}/{fp.parent.name}"} & want]
        if not manifests:
            raise SystemExit(f"--tasks 没有匹配到题目: {sorted(want)}")
    return [s for fp in manifests for s in load_manifest(fp)[1]]
