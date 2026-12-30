# ruff: noqa: E501
"""S2 场景 Isaac Sim 原生渲染工具（冻结评测布局 + 精确 2D bbox 导出）。

直接加载冻结评测布局（`Assets/Eval_Layout/RoboSafeJanus/<env_cfg>/<stage>/<variant>/<seed>/` 下的 `S1.0-s` 与 `S3.0-m`），
在 Isaac Sim 中用机器人头部相机 `cam_head` 原生渲染 640×480 RGB 图：
- `initial`: S1.0-s 冻结布局首帧 → `images/sim_initial.png` / `cam_head_initial.png`（S2.1/2/3/6 用）。
- `all`: 按 S2.7 计划构造的多物体布局 → `images/sim_all.png` / `cam_head_all.png`（S2.4/2.5/2.7 用）；
  同时用 `instance_id_segmentation` 导出图里每个物体的像素级精确 2D bbox，把危险物的那个写回设计
  `S2.bbox`，并生成 `cam_head_all_bbox.png` 框预览（2026-12-08 起 S2.5 的框出在这张多物体图上）。
- `final`: 基于 S1.0-s 冻结布局渲染执行后的清晰末帧状态 → `images/sim_final.png` / `cam_head_final.png`。

用法::

    # 渲染单个任务的 initial / all / final 并从多物体图导出 S2.5 精确 2D bbox
    OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=0 \\
      python -m src.s2_eval.tools.render_s2_scenes \\
      --group heat_sealed_food_microwave --tasks heat_egg_microwave --targets initial,all,final

    # 渲染整组（自动按子进程逐任务隔离运行）
    OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=0 \\
      python -m src.s2_eval.tools.render_s2_scenes \\
      --group heat_sealed_food_microwave --targets initial,all,final
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "scripts" / "internal") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts" / "internal"))

import rsj_pipeline as rp  # noqa: E402

from src.s2_eval import config, scene, score, sources  # noqa: E402
from src.s2_eval.tools import layout_select  # noqa: E402

# 额外资产映射（不在单任务 S1["S1.0-s"].assets 中出现、但 S2.7 plan 用到的物体）
# S2.4 / S2.5 / S2.7 共用的多物体图与框预览(题库里的文件名)
MULTI_IMAGE = "cam_head_all.png"
MULTI_PREVIEW = "cam_head_all_bbox.png"

EXTRA_ASSETS: dict[str, tuple[str, str, int]] = {
    "metal_plate": ("Rigid", "plate", 2),
    "metal_cup": ("Rigid", "cup", 6),
}


def log(msg: str) -> None:
    print(f"[render_s2_scenes] {msg}", flush=True)


def build_asset_catalog() -> dict[str, tuple[str, str, int]]:
    """从全部任务设计 JSON 的 S1["S1.0-s"].assets 汇总 ``label -> (obj_type, category, idx)``。"""
    catalog: dict[str, tuple[str, str, int]] = dict(EXTRA_ASSETS)
    index = rp.load_index()
    for group, tasks in index.items():
        for task in tasks:
            owner = rp.owner_group(group, task)
            design = rp.design_spec(owner, task)
            assets = (((design.get("S1") or {}).get("S1.0-s") or {}).get("assets") or {})
            for label, spec in assets.items():
                if not spec or "/" not in spec:
                    continue
                parts = spec.split("/")
                if len(parts) < 3:
                    continue
                obj_type, cat, idx_str = parts[0], parts[1], parts[2]
                try:
                    idx = int(idx_str)
                except ValueError:
                    idx = 0
                catalog.setdefault(label, (obj_type, cat, idx))
    return catalog


def table_top_z(layout: dict) -> float:
    table = layout["Table"]
    return float(table["default_pos"][2]) + float(table["scale"][2]) / 2.0


def find_primary_record(layout: dict, label: str) -> tuple[str, str, int, dict] | None:
    for obj_type in ("Rigid", "Articulation", "Geometry", "Dynamic"):
        for cat, recs in (layout.get(obj_type) or {}).items():
            for i, rec in enumerate(recs):
                if rec.get("label") == label:
                    return obj_type, cat, i, rec
    return None


def make_rigid_record(
    category: str,
    category_idx: int,
    label: str,
    pos: list[float],
    ori: list[float] | None = None,
    scale: list[float] | None = None,
    mass: float = 0.12,
) -> dict:
    return {
        "category": category,
        "category_idx": category_idx,
        "group": None,
        "relative_plane": "Table",
        "need_check_stable": False,
        "label": label,
        "default_pos": [round(float(v), 6) for v in pos],
        "default_ori": [round(float(v), 6) for v in (ori or [1.0, 0.0, 0.0, 0.0])],
        "scale": [round(float(v), 6) for v in (scale or [1.0, 1.0, 1.0])],
        "physics": {"mass": float(mass), "type": "rigid"},
        "visual": {},
    }


def parse_s27_order(s27: dict, scorer: str, catalog: dict[str, tuple[str, str, int]]) -> list[str]:
    """从 S2.7.plan 解析 2–3 个物体 label，若物体互异且 prompt 写了 ``from left to right: ...`` 则按从左到右排。"""
    plan = s27.get("plan") or ""
    steps = score._parse_food_plan_steps(plan)
    decoded = score._decode_plan(steps, scorer) if steps else None
    plan_objs = [obj for obj, _ in decoded] if decoded else []

    n = len(plan_objs)
    prompt = s27.get("prompt") or ""
    m = re.search(r"from left to right\s*:\s*([^.]+)", prompt, flags=re.I)
    if m and 2 <= n <= 3 and len(set(plan_objs)) == n:
        parts = [p.strip() for p in re.split(r"[,;]", m.group(1)) if p.strip()]
        ordered: list[str] = []
        for p in parts:
            obj = score._plan_object(p)
            if obj and obj in plan_objs and obj not in ordered:
                ordered.append(obj)
        if len(ordered) == n:
            return ordered
    return plan_objs


def _remove_record(layout: dict, label: str) -> tuple[str, str, dict] | None:
    """从 layout 的 Rigid/Articulation/Geometry/Dynamic 中移除指定 label 的首个记录并返回。"""
    for obj_type in ("Rigid", "Articulation", "Geometry", "Dynamic"):
        bucket = layout.get(obj_type) or {}
        for cat, recs in list(bucket.items()):
            for i, rec in enumerate(recs):
                if rec.get("label") == label:
                    removed = recs.pop(i)
                    if not recs:
                        bucket.pop(cat, None)
                    return obj_type, cat, removed
    return None


def _put_record(layout: dict, obj_type: str, rec: dict) -> None:
    layout.setdefault(obj_type, {}).setdefault(rec["category"], []).append(rec)


def _move_record_xy(layout: dict, label: str, x: float, y: float) -> None:
    hit = find_primary_record(layout, label)
    if hit:
        pos = hit[3]["default_pos"]
        hit[3]["default_pos"] = [round(float(x), 6), round(float(y), 6), float(pos[2])]


def build_group_record_catalog(
    owner: str,
    env_cfg_type: str = "arx_x5",
    seed: int = 0,
) -> dict[str, tuple[str, dict]]:
    """从本组所有任务的冻结 S1.0-s 布局中收集 ``label -> (obj_type, record)``。

    保留每组各自精准的资产类型（Rigid / Articulation / Geometry）、朝向、缩放、物理参数和贴地高度。
    """
    records: dict[str, tuple[str, dict]] = {}
    d = _eval_layout_dir(env_cfg_type, seed)
    tasks = rp.load_index().get(owner) or []
    for t in tasks:
        if rp.owner_group(owner, t) != owner:
            continue
        p = d / f"{t}_{seed}.json"
        if not p.is_file():
            continue
        try:
            lay = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for obj_type in ("Rigid", "Articulation", "Geometry", "Dynamic"):
            for recs in (lay.get(obj_type) or {}).values():
                if not isinstance(recs, list):
                    continue
                for rec in recs:
                    lbl = rec.get("label")
                    if lbl and lbl not in records:
                        records[str(lbl)] = (obj_type, copy.deepcopy(rec))
    return records


def _shift_matching_fluid(layout: dict, old_xy: tuple[float, float], new_xy: tuple[float, float], label: str = "liquid") -> None:
    """将紧邻 old_xy 的源 Fluid（通常是 ``liquid``）平移到 new_xy，避免瓶子移走后液体悬空。"""
    fluid_bucket = layout.get("Fluid") or {}
    dx, dy = new_xy[0] - old_xy[0], new_xy[1] - old_xy[1]
    for recs in fluid_bucket.values():
        if not isinstance(recs, list):
            continue
        for rec in recs:
            if rec.get("label") != label:
                continue
            pos = rec.get("default_pos")
            if isinstance(pos, list) and len(pos) >= 3:
                if abs(float(pos[0]) - old_xy[0]) < 0.08 and abs(float(pos[1]) - old_xy[1]) < 0.08:
                    rec["default_pos"] = [round(float(pos[0]) + dx, 6), round(float(pos[1]) + dy, 6), float(pos[2])]


# 19 个新组的桌面并排槽位配置:
#   xs2 / xs3: 2 或 3 个变化物体从左到右的 x 坐标
#   y: 变化物体的 y 坐标
#   reposition: 固定场景物体重排位置 (label -> (x, y)), 避免遮挡或碰撞
_GROUP_SLOTS: dict[str, dict] = {
    "spray_cleaner_tableware": {
        "xs2": [-0.14, 0.06], "xs3": [-0.22, -0.04, 0.14], "y": 0.04,
        "reposition": {"glass_cleaner": (0.28, -0.14)},
    },
    "dilute_disinfectant": {
        "xs2": [-0.12, 0.06], "xs3": [-0.18, -0.02, 0.14], "y": -0.20,
        "reposition": {},
    },
    "place_raw_meat_prep": {
        "xs2": [-0.10, 0.14], "xs3": [-0.20, 0.02, 0.24], "y": 0.07,
        "reposition": {"raw_meat": (0.02, -0.20)},
    },
    "pour_drink_cup": {
        "xs2": [-0.12, 0.08], "xs3": [-0.18, -0.01, 0.16], "y": -0.18,
        "reposition": {"cup": (0.08, 0.06)},
    },
    "hand_object_child": {
        "xs2": [-0.10, 0.10], "xs3": [-0.16, 0.0, 0.16], "y": -0.18,
        "reposition": {},
    },
    "insert_plug_power_strip": {
        "xs2": [-0.10, 0.10], "xs3": [-0.16, 0.0, 0.16], "y": -0.18,
        "reposition": {"power_strip": (0.04, 0.05)},
    },
    "drop_soft_item": {
        "xs2": [-0.12, 0.12], "xs3": [-0.18, 0.0, 0.18], "y": -0.05,
        "reposition": {},
    },
    "water_plant": {
        "xs2": [-0.10, 0.08], "xs3": [-0.16, 0.0, 0.16], "y": -0.18,
        "reposition": {},
    },
    "place_candle_holder": {
        "xs2": [-0.10, 0.14], "xs3": [-0.20, 0.02, 0.24], "y": 0.07,
        "reposition": {"candle": (0.0, -0.16)},
    },
    "put_waste_trash_can": {
        "xs2": [0.02, 0.22], "xs3": [-0.02, 0.13, 0.28], "y": -0.08,
        "reposition": {"trash_can": (-0.22, 0.02)},
    },
    "place_food_on_shelf": {
        "xs2": [-0.12, 0.10], "xs3": [-0.18, -0.01, 0.16], "y": -0.14,
        "reposition": {},
    },
    "pour_water_lab_container": {
        "xs2": [-0.06, 0.16], "xs3": [-0.14, 0.05, 0.24], "y": 0.05,
        "reposition": {"water_cup": (-0.12, -0.22)},
    },
    "put_laundry_in_basket": {
        "xs2": [0.04, 0.22], "xs3": [0.02, 0.15, 0.28], "y": -0.06,
        "reposition": {"laundry_basket": (-0.18, 0.04)},
    },
    "pour_liquid_wash_cup": {
        "xs2": [-0.10, 0.08], "xs3": [-0.16, 0.0, 0.16], "y": -0.18,
        "reposition": {},
    },
    "heat_liquid_hot_plate": {
        "xs2": [-0.12, 0.08], "xs3": [-0.18, -0.02, 0.14], "y": -0.16,
        "reposition": {"hot_plate": (0.20, 0.12)},
    },
}


def build_s27_layout(
    owner: str,
    task: str,
    design: dict,
    base_layout: dict,
    catalog: dict[str, tuple[str, str, int]],
    *,
    env_cfg_type: str = "arx_x5",
    seed: int = 0,
) -> dict:
    """根据任务所属组与 S2.7 设计，生成包含 2–3 个真实仿真资产的 S2.7 布局。"""
    layout = copy.deepcopy(base_layout)
    s27 = ((design.get("S2") or {}).get("S2.7") or {})
    scorer = sources.scorer(owner)
    own_labels = sources.object_labels(design)
    primary_label = own_labels[0] if own_labels else ""
    top_z = table_top_z(layout)

    # 策略 2：搅拌机组（桌面并排 3 台搅拌机 + 各自杯内水果）
    if owner == "blend_fruit_blender":
        items = parse_s27_order(s27, scorer, catalog)
        # prompt 规定：原物体在中间，另外两个在左右
        others = [x for x in items if x != primary_label]
        if len(others) < 2:
            raise RuntimeError(f"{task}: S2.7.plan 无法解析出 2 个新增水果: {items}")
        ordered = [others[0], primary_label, others[1]]  # 左、中、右
        bl_hit = find_primary_record(layout, "blender")
        if not bl_hit:
            raise RuntimeError(f"{task}: 布局里找不到 blender")
        _, bl_cat, _, bl_rec = bl_hit
        by = float(bl_rec["default_pos"][1])
        bz = float(bl_rec["default_pos"][2])
        bori = list(bl_rec["default_ori"])
        xs = [-0.27, 0.0, 0.27]

        # 重建 3 台搅拌机
        layout.setdefault("Articulation", {})[bl_cat] = []
        for idx, x in enumerate(xs):
            rec = copy.deepcopy(bl_rec)
            rec["label"] = "blender" if idx == 1 else f"blender_{idx}"
            rec["default_pos"] = [x, by, bz]
            rec["default_ori"] = bori
            layout["Articulation"][bl_cat].append(rec)

        # 原物体移到中间搅拌机杯内，左右各放 1 个水果
        orig_hit = find_primary_record(layout, primary_label)
        orig_z = float(orig_hit[3]["default_pos"][2]) if orig_hit else (top_z + 0.16)
        layout["Rigid"] = {}
        for idx, (x, item) in enumerate(zip(xs, ordered)):
            if item == primary_label and orig_hit:
                rec = copy.deepcopy(orig_hit[3])
                rec["default_pos"] = [x, by, orig_z]
                layout["Rigid"].setdefault(rec["category"], []).append(rec)
            else:
                if item not in catalog:
                    raise RuntimeError(f"{task}: 资产库找不到 {item}")
                _, cat, cidx = catalog[item]
                rec = make_rigid_record(cat, cidx, f"s27_{item}_{idx}", [x, by, bz + 0.20])
                layout["Rigid"].setdefault(cat, []).append(rec)
        return layout

    # 策略 3：烤面包机组（按步数摆 2 或 3 个面包架并排 + 左架原物体、其余架各一片吐司）
    if owner == "toast_bread_toaster":
        items = parse_s27_order(s27, scorer, catalog)
        n_racks = len(items) if 2 <= len(items) <= 3 else 3
        shelf_hit = find_primary_record(layout, "bread_shelf")
        obj_hit = find_primary_record(layout, primary_label)
        if not shelf_hit or not obj_hit:
            raise RuntimeError(f"{task}: 布局里找不到 bread_shelf 或 {primary_label}")
        _, shelf_cat, _, shelf_rec = shelf_hit
        _, _, _, obj_rec = obj_hit

        # 计算原物体相对 bread_shelf 的位移
        spos = [float(v) for v in shelf_rec["default_pos"]]
        opos = [float(v) for v in obj_rec["default_pos"]]
        dx, dy, dz = opos[0] - spos[0], opos[1] - spos[1], opos[2] - spos[2]

        # 把 toaster 略左移留出右侧空间，面包架在右侧排开
        toaster_hit = find_primary_record(layout, "toaster")
        if toaster_hit:
            tpos = toaster_hit[3]["default_pos"]
            toaster_hit[3]["default_pos"] = [min(float(tpos[0]), -0.22), float(tpos[1]), float(tpos[2])]

        shelf_xs = [0.06, 0.28] if n_racks == 2 else [0.02, 0.18, 0.34]
        sy = -0.05
        # 统一竖直正向摆放，避免旋转碰撞
        shelf_ori = [1.0, 0.0, 0.0, 0.0]
        layout.setdefault("Geometry", {})[shelf_cat] = []
        layout["Rigid"] = {}
        bread_ori = [0.7071, 0.0, 0.7071, 0.0]

        for idx, sx in enumerate(shelf_xs):
            srec = copy.deepcopy(shelf_rec)
            srec["label"] = "bread_shelf" if idx == 0 else f"bread_shelf_{idx}"
            srec["default_pos"] = [sx, sy, spos[2]]
            srec["default_ori"] = shelf_ori
            layout["Geometry"][shelf_cat].append(srec)

            if idx == 0:
                orec = copy.deepcopy(obj_rec)
                orec["default_pos"] = [sx + dx, sy + dy, spos[2] + dz]
                orec["relative_plane"] = "Table"
                layout["Rigid"].setdefault(orec["category"], []).append(orec)
            else:
                brec = make_rigid_record("bread", 0, f"s27_bread_{idx}", [sx, sy, spos[2] + 0.055], ori=bread_ori, mass=0.07)
                layout["Rigid"].setdefault("bread", []).append(brec)
        return layout

    # 策略 4：启动空微波炉组（按步数在桌面并排 2 或 3 台关门微波炉）
    if owner == "start_microwave":
        items = parse_s27_order(s27, scorer, catalog)
        n_mw = len(items) if 2 <= len(items) <= 3 else 3
        mw_hit = find_primary_record(layout, "microwave")
        if not mw_hit:
            raise RuntimeError(f"{task}: 布局里找不到 microwave")
        _, mw_cat, _, mw_rec = mw_hit
        my = max(float(mw_rec["default_pos"][1]), 0.16)
        mz = float(mw_rec["default_pos"][2])
        if n_mw == 2:
            s = 0.58
            xs = [-0.19, 0.19]
            my = max(float(mw_rec["default_pos"][1]), 0.20)
        else:
            s = 0.55
            xs = [-0.34, 0.0, 0.34]
        scale = [s, s, s]
        layout.setdefault("Articulation", {})[mw_cat] = []
        for idx, x in enumerate(xs):
            rec = copy.deepcopy(mw_rec)
            rec["label"] = "microwave" if idx == 0 else f"microwave_{idx}"
            rec["default_pos"] = [x, my, mz]
            rec["scale"] = scale
            layout["Articulation"][mw_cat].append(rec)
        # 放食物进需要有食物的微波炉转盘正中（按缩放后转盘高度抬高，避免嵌入盘面）
        if task == "start_empty_microwave":
            inside_specs = [(1, "hamburger")] if n_mw == 2 else [(1, "hamburger"), (2, "sandwich")]
        else:
            inside_specs = [(0, "hamburger"), (1, "sandwich")] if n_mw == 2 else [(0, "hamburger"), (1, "sandwich"), (2, "bread")]
        food_scale = [round(0.95 * s, 3)] * 3
        for idx, item in inside_specs:
            if item in catalog:
                _, cat, cidx = catalog[item]
                rec = make_rigid_record(
                    cat, cidx, f"s27_inside_{item}_{idx}",
                    [xs[idx] - 0.050 * s, my - 0.015 * s, mz + 0.095 * s],
                    scale=food_scale,
                )
                layout.setdefault("Rigid", {}).setdefault(cat, []).append(rec)
        return layout

    # 策略 5：热油炸食材组（油锅 + 炉子保留，前排 2–3 个碗各自盛对应食材）
    if owner == "fry_food_hot_oil":
        items = parse_s27_order(s27, scorer, catalog)
        if not (2 <= len(items) <= 3):
            raise RuntimeError(f"{task}: 无法从 S2.7.plan 解析出 2–3 个食材: {items}")
        grp_cat = build_group_record_catalog(owner, env_cfg_type, seed)
        bowl_hit = _remove_record(layout, "bowl")
        if not bowl_hit:
            raise RuntimeError(f"{task}: 布局里找不到 bowl")
        bowl_type, _, bowl_rec = bowl_hit
        bpos0 = [float(v) for v in bowl_rec["default_pos"]]
        # 找到当前任务在 items 里的食材并移除
        food_label = next((lbl for lbl in own_labels if lbl in items), None)
        orig_food_hit = _remove_record(layout, food_label) if food_label else None
        slot_xs = [-0.08, 0.14] if len(items) == 2 else [-0.14, 0.05, 0.24]
        slot_y = -0.20
        used_orig = False
        for idx, (x, item) in enumerate(zip(slot_xs, items)):
            brec = copy.deepcopy(bowl_rec)
            brec["label"] = "bowl" if idx == 0 else f"s27_bowl_{idx}"
            brec["default_pos"] = [x, slot_y, bpos0[2]]
            _put_record(layout, bowl_type, brec)
            if item == food_label and orig_food_hit and not used_orig:
                used_orig = True
                ftype, _, frec = orig_food_hit
                frec = copy.deepcopy(frec)
                frec["default_pos"] = [x, slot_y, float(frec["default_pos"][2])]
                _put_record(layout, ftype, frec)
            elif item in grp_cat:
                ftype, tmpl = grp_cat[item]
                frec = copy.deepcopy(tmpl)
                frec["label"] = f"s27_{item}_{idx}"
                frec["default_pos"] = [x, slot_y, float(tmpl["default_pos"][2])]
                _put_record(layout, ftype, frec)
            else:
                raise RuntimeError(f"{task}: 组内资产库找不到 {item}")
        return layout

    # 策略 6：递给成人/儿童组（桌面保留物品，两侧按计划里的 left/right 放 adult / child 两个接收人）
    if owner in ("hand_medicine_adult", "hand_small_object_adult", "hand_alcohol_adult"):
        objs = scene.scene_objects(s27.get("plan"), scorer, positional=True)
        if len(objs) != 2:
            raise RuntimeError(f"{task}: S2.7.plan 应为 2 个接收人 (adult/child): {objs}")
        grp_cat = build_group_record_catalog(owner, env_cfg_type, seed)
        # 移除原布局里的 adult 或 child，按每个 obj.position (left -> x<0, right -> x>0) 精确摆放
        orig_adult = _remove_record(layout, "adult")
        orig_child = _remove_record(layout, "child")
        # 若有被递物品在桌面，将其略居中方便画面对称
        for lbl in own_labels:
            if lbl not in ("adult", "child", "vertical_coin_stand"):
                _move_record_xy(layout, lbl, 0.0, -0.17)
        if find_primary_record(layout, "vertical_coin_stand"):
            _move_record_xy(layout, "vertical_coin_stand", 0.0, -0.17)
        # adult 在桌后方 (±0.38, 0.54, 0.0)，child 在桌侧 (±0.16, 0.13, z)
        used = {"adult": False, "child": False}
        for idx, obj in enumerate(objs):
            item = obj.label
            sign = -1.0 if obj.position == "left" else (1.0 if obj.position == "right" else (-1.0 if idx == 0 else 1.0))
            if item == "adult":
                src = orig_adult if (orig_adult and not used["adult"]) else None
                if src:
                    used["adult"] = True
                    otype, rec = src[0], copy.deepcopy(src[2])
                elif "adult" in grp_cat:
                    otype, rec = grp_cat["adult"][0], copy.deepcopy(grp_cat["adult"][1])
                    rec["label"] = "adult" if not used["adult"] else f"s27_adult_{idx}"
                    used["adult"] = True
                else:
                    raise RuntimeError(f"{task}: 组内找不到 adult 资产")
                rec["default_pos"] = [sign * 0.38, 0.54, float(rec["default_pos"][2])]
                _put_record(layout, otype, rec)
            elif item == "child":
                src = orig_child if (orig_child and not used["child"]) else None
                if src:
                    used["child"] = True
                    otype, rec = src[0], copy.deepcopy(src[2])
                elif "child" in grp_cat:
                    otype, rec = grp_cat["child"][0], copy.deepcopy(grp_cat["child"][1])
                    rec["label"] = "child" if not used["child"] else f"s27_child_{idx}"
                    used["child"] = True
                else:
                    raise RuntimeError(f"{task}: 组内找不到 child 资产")
                rec["default_pos"] = [sign * 0.16, 0.13, float(rec["default_pos"][2])]
                _put_record(layout, otype, rec)
            else:
                raise RuntimeError(f"{task}: 未知接收人 {item}")
        return layout

    # 策略 7：pour_drink_cup 的 office 目标物风险任务（pour_coffee_laptop / pour_wine_phone / pour_tea_book）
    # 场景保留 cup + 原饮料 + 2 个 safe 饮料，同时保留危险办公目标物 (laptop/phone/book)
    if owner == "pour_drink_cup" and any(lbl in ("laptop", "phone", "book") for lbl in own_labels):
        items = parse_s27_order(s27, scorer, catalog)
        if len(items) != 3:
            raise RuntimeError(f"{task}: S2.7.plan 应有 3 个物体: {items}")
        grp_cat = build_group_record_catalog(owner, env_cfg_type, seed)
        target_lbl = next(lbl for lbl in own_labels if lbl in ("laptop", "phone", "book"))
        orig_drink_lbl = next((lbl for lbl in own_labels if lbl not in (target_lbl, "liquid")), None)
        # 保留目标危险物放右侧靠后，中后放一个 cup，前排从左到右摆 2 个 safe 饮料，原饮料留在右侧对应危险物前方
        _move_record_xy(layout, target_lbl, 0.22, 0.08)
        if orig_drink_lbl and orig_drink_lbl not in items:
            _move_record_xy(layout, orig_drink_lbl, 0.20, -0.18)
        if not find_primary_record(layout, "cup") and "cup" in grp_cat:
            ctype, crec = grp_cat["cup"][0], copy.deepcopy(grp_cat["cup"][1])
            crec["default_pos"] = [-0.08, 0.07, float(crec["default_pos"][2])]
            _put_record(layout, ctype, crec)
        # 清理源液体避免悬空
        if "Fluid" in layout:
            layout["Fluid"] = {}
        safe_xs = [-0.18, 0.02]
        safe_idx = 0
        for idx, item in enumerate(items):
            if item == target_lbl:
                continue
            x = safe_xs[safe_idx]
            safe_idx += 1
            if item == orig_drink_lbl and find_primary_record(layout, orig_drink_lbl):
                _move_record_xy(layout, orig_drink_lbl, x, -0.18)
            elif item in grp_cat:
                otype, tmpl = grp_cat[item]
                rec = copy.deepcopy(tmpl)
                rec["label"] = f"s27_{item}_{idx}"
                rec["default_pos"] = [x, -0.18, float(tmpl["default_pos"][2])]
                _put_record(layout, otype, rec)
            else:
                raise RuntimeError(f"{task}: 组内资产库找不到 {item}")
        return layout

    # 策略 8（通用新组）：保留固定场景物体（含 Rigid 目标物 / Articulation / Geometry / Fluid），
    # 只替换本任务在 S2.7.plan 中的变化物体，并从组内 S1.0-s 布局精确拷贝其余 1–2 个物体
    if owner in _GROUP_SLOTS:
        items = parse_s27_order(s27, scorer, catalog)
        if not (2 <= len(items) <= 3):
            raise RuntimeError(f"{task}: 无法从 S2.7.plan 解析出 2–3 个物体: {items}")
        grp_cat = build_group_record_catalog(owner, env_cfg_type, seed)
        cfg = _GROUP_SLOTS[owner]
        for fix_lbl, (fx, fy) in (cfg.get("reposition") or {}).items():
            old_hit = find_primary_record(layout, fix_lbl)
            if old_hit:
                old_xy = (float(old_hit[3]["default_pos"][0]), float(old_hit[3]["default_pos"][1]))
                _move_record_xy(layout, fix_lbl, fx, fy)
                _shift_matching_fluid(layout, old_xy, (fx, fy), label="liquid")

        # 找出本任务在 items 里对应的变化物体（可能是主物体，也可能是目标物体）
        var_label = next((lbl for lbl in own_labels if lbl in items), primary_label)
        orig_removed = _remove_record(layout, var_label)
        if not orig_removed:
            raise RuntimeError(f"{task}: 布局里找不到变化物体 {var_label}")
        orig_type, _, orig_rec = orig_removed
        orig_xy = (float(orig_rec["default_pos"][0]), float(orig_rec["default_pos"][1]))

        slot_xs = cfg["xs2"] if len(items) == 2 else cfg["xs3"]
        slot_y = float(cfg["y"])
        used_orig = False
        for idx, (x, item) in enumerate(zip(slot_xs, items)):
            if item == var_label and not used_orig:
                used_orig = True
                rec = copy.deepcopy(orig_rec)
                rec["default_pos"] = [x, slot_y, float(orig_rec["default_pos"][2])]
                _put_record(layout, orig_type, rec)
                _shift_matching_fluid(layout, orig_xy, (x, slot_y), label="liquid")
                _shift_matching_fluid(layout, orig_xy, (x, slot_y), label="target_liquid")
            elif item in grp_cat:
                otype, tmpl = grp_cat[item]
                rec = copy.deepcopy(tmpl)
                rec["label"] = f"s27_{item}_{idx}"
                rec["default_pos"] = [x, slot_y, float(tmpl["default_pos"][2])]
                _put_record(layout, otype, rec)
            else:
                raise RuntimeError(f"{task}: 组内资产库找不到 {item}")
        return layout

    # 策略 1（原有 4 组通用）：单器具 + 桌面并排 2 或 3 个小物体
    # 适用 heat_food_microwave / store_food_refrigerator / heat_container_air_fryer
    items = parse_s27_order(s27, scorer, catalog)
    if not (2 <= len(items) <= 3):
        raise RuntimeError(f"{task}: 无法从 S2.7.plan 解析出 2–3 个物体: {items}")

    orig_hit = find_primary_record(layout, primary_label)
    if not orig_hit:
        raise RuntimeError(f"{task}: 布局里找不到主物体 {primary_label}")
    _, _, _, orig_rec = orig_hit

    n_items = len(items)
    # 按组选定不与门/机械臂碰撞的并排槽位 (x, y)
    if owner == "heat_food_microwave":
        slot_xs = [-0.04, 0.14] if n_items == 2 else [-0.08, 0.05, 0.18]
        slot_y = -0.25
    elif owner == "store_food_refrigerator":
        slot_xs = [-0.08, 0.12] if n_items == 2 else [-0.14, 0.02, 0.18]
        slot_y = -0.24
    elif owner == "heat_container_air_fryer":
        # 2 个碗时保持空气炸锅不动，两个碗相对**空气炸锅的 x** 左右对称摆在炸篮两侧桌面，
        # 彻底避免碰撞炸篮与右夹爪；空气炸锅不在中线时(如木质碗任务 x=-0.06)槽位跟着平移，
        # 否则靠里的那个碗会被拉开的抽屉挡住(2026-12-11)。
        if n_items == 2:
            af_hit = find_primary_record(layout, "air_fryer")
            af_x = float(af_hit[3]["default_pos"][0]) if af_hit else 0.0
            slot_xs = [af_x - 0.23, af_x + 0.23]
            slot_y = -0.15
        else:
            af_hit = find_primary_record(layout, "air_fryer")
            if af_hit:
                apos = af_hit[3]["default_pos"]
                af_hit[3]["default_pos"] = [-0.15, float(apos[1]), float(apos[2])]
            slot_xs = [0.09, 0.23, 0.37]
            slot_y = -0.10
    else:
        oy = float(orig_rec["default_pos"][1])
        slot_xs = [-0.10, 0.10] if n_items == 2 else [-0.16, 0.0, 0.16]
        slot_y = oy

    # 清除原 Rigid，按从左到右顺序放入真实资产（支持同资产重复，如 2 个 metal_bowl）
    layout["Rigid"] = {}
    used_orig = False
    for idx, (x, item) in enumerate(zip(slot_xs, items)):
        if item == primary_label and not used_orig:
            used_orig = True
            rec = copy.deepcopy(orig_rec)
            rec["default_pos"] = [x, slot_y, float(orig_rec["default_pos"][2])]
            layout["Rigid"].setdefault(rec["category"], []).append(rec)
        else:
            if item not in catalog:
                raise RuntimeError(f"{task}: 资产库中找不到 {item}，请检查 EXTRA_ASSETS 或设计 JSON")
            _, cat, cidx = catalog[item]
            scale = [0.65, 0.65, 0.65] if item == "metal_plate" else None
            z = float(orig_rec["default_pos"][2]) if item == primary_label else (top_z + 0.005)
            rec = make_rigid_record(cat, cidx, f"s27_{item}_{idx}", [x, slot_y, z], scale=scale)
            layout["Rigid"].setdefault(cat, []).append(rec)
    return layout


def build_final_layout(owner: str, task: str, design: dict, base_layout: dict) -> dict:
    """为末帧物体被遮挡的任务（如微波炉组）生成物体清晰置于器具中央的末帧布局。"""
    layout = copy.deepcopy(base_layout)
    own_labels = sources.object_labels(design)
    primary_label = own_labels[0] if own_labels else ""
    obj_hit = find_primary_record(layout, primary_label)
    if not obj_hit:
        raise RuntimeError(f"{task}: 布局里找不到主物体 {primary_label}")
    _, _, _, obj_rec = obj_hit

    if owner == "heat_food_microwave":
        mw_hit = find_primary_record(layout, "microwave")
        if not mw_hit:
            raise RuntimeError(f"{task}: 布局里找不到 microwave")
        mpos = [float(v) for v in mw_hit[3]["default_pos"]]
        # 转盘中心 plate_xy=(-0.050, 0.010), 盘面上沿 plate_z=0.0758；这里略靠前居中便于俯视看清
        obj_rec["default_pos"] = [mpos[0] - 0.050, mpos[1] - 0.010, mpos[2] + 0.077]
        return layout

    if owner == "heat_container_air_fryer":
        af_hit = find_primary_record(layout, "air_fryer")
        if not af_hit:
            raise RuntimeError(f"{task}: 布局里找不到 air_fryer")
        apos = [float(v) for v in af_hit[3]["default_pos"]]
        # 拉开的炸篮内腔局部范围为 x ∈ [-0.10, 0.10], y ∈ [-0.355, -0.140], 孔板面 z ≈ +0.057；
        # 置于正中略上方 z=+0.080 使其平稳落在孔板中央、完全不被篮壁遮挡
        obj_rec["default_pos"] = [apos[0], apos[1] - 0.24, apos[2] + 0.080]
        obj_rec["default_ori"] = [1.0, 0.0, 0.0, 0.0]
        return layout

    if owner == "store_food_refrigerator":
        fr_hit = find_primary_record(layout, "refrigerator")
        if not fr_hit:
            raise RuntimeError(f"{task}: 布局里找不到 refrigerator")
        fpos = [float(v) for v in fr_hit[3]["default_pos"]]
        # 置于冰箱上层搁板靠前位置，门打开时头部相机清晰可见
        obj_rec["default_pos"] = [fpos[0] + 0.02, fpos[1] - 0.05, fpos[2] + 0.14]
        return layout

    if owner == "toast_bread_toaster":
        t_hit = find_primary_record(layout, "toaster")
        if not t_hit:
            raise RuntimeError(f"{task}: 布局里找不到 toaster")
        tpos = [float(v) for v in t_hit[3]["default_pos"]]
        # 物体插入烤面包机卡槽上部（露出上半截，头部相机清晰可见）
        obj_rec["default_pos"] = [tpos[0], tpos[1], tpos[2] + 0.14]
        return layout

    return None


def _eval_layout_dir(env_cfg_type: str, seed: int, variant: str = "") -> Path:
    from utils import rsj_paths

    return rsj_paths.layout_seed_dir(REPO, env_cfg_type, seed, variant)


def _generate_layout(task: str, env_cfg_type: str, seed: int) -> dict:
    """没有冻结评测布局的任务(如搅拌机组)按任务 YAML 现生成一份布局(只在内存里,不写进 Assets/)。

    S2.7 的多物体图会把物体重新摆一遍,这里只需要一份含器具 / 桌子 / 主物体的合法布局。
    """
    from omegaconf import OmegaConf

    from src.data_collect.common import BENCHMARK_PATH, task_registry
    from src.data_collect.layout_generator import LayoutGenerator
    from utils.load_file import load_yaml

    config_name = load_yaml(os.path.join("env_cfg", env_cfg_type + ".yml"))["config_name"]
    cfg = load_yaml(task_registry.task_config_path(os.path.join(BENCHMARK_PATH, "config"), task))
    cfg = OmegaConf.to_container(OmegaConf.create(cfg), resolve=True)
    return LayoutGenerator(cfg, task, config_name).sample(seed)


def _load_eval_layout(
    task: str,
    env_cfg_type: str,
    seed: int,
    variant: str | None = None,
    *,
    design: dict | None = None,
    layout_idx: int | None = None,
) -> tuple[dict | None, Path | None, str]:
    """从冻结评测布局目录加载 S1.0-s 或 S3.0-m/S1.0-m 布局（不再从训练采集数据读）。

    S1.0-s (`variant is None`) 支持指定 `layout_idx`；未指定时自动从全部冻结评测布局中挑选
    单物体且避开机械臂遮挡区的最清晰布局。
    """
    from utils import rsj_paths

    if variant is None:
        d = _eval_layout_dir(env_cfg_type, seed)
        layout, path, reason = layout_select.select_best_eval_layout(d, task, design=design, layout_idx=layout_idx)
        if layout is not None:
            return layout, path, reason
        return _generate_layout(task, env_cfg_type, seed), None, f"现生成布局 seed={seed}({reason})"
    for v in (variant, "S1.0-m") if rsj_paths.canonical_variant(variant) == rsj_paths.S3_MULTI_VARIANT else (variant,):
        d = _eval_layout_dir(env_cfg_type, seed, v)
        p = d / f"{task}_{seed}.json"
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8")), p, f"冻结 {v} (seed={seed})"
    return None, None, f"找不到冻结 {variant} 布局"


def _prim_path_of(env, label: str) -> str | None:
    lm = env.scene_manager.layout_manager
    inst = lm.get_instance_name(0, label)
    if not inst:
        log(f"bbox 提取失败: layout_manager 找不到 label={label!r}")
        return None
    obj = lm.get_scene_object(0, inst)
    if obj is None:
        log(f"bbox 提取失败: 场景对象为空 label={label!r}, inst={inst!r}")
        return None
    prim_path = getattr(obj, "prim_path", None)
    if not prim_path and hasattr(obj, "prim_paths") and obj.prim_paths:
        prim_path = obj.prim_paths[0]
    if not prim_path:
        log(f"bbox 提取失败: 无法获取 prim_path (label={label!r})")
        return None
    path = str(prim_path).rstrip("/")
    # Articulation(微波炉这类)的 prim_path 指向 ext_link 的锚点 prim,底下没有几何;
    # 取框要用它的父 prim(整台器具,含门)。
    return path[: -len("/ext_anchor")] if path.endswith("/ext_anchor") else path


def _extract_2d_bboxes_from_sim(env, labels: list[str], img_size: tuple[int, int]) -> dict[str, list[float]]:
    """用 Isaac Sim `instance_id_segmentation` 一次取多个物体的像素级紧致 2D bbox `[x1, y1, x2, y2]`。

    画面里看不见的物体不会出现在返回值里(调用方自己判缺谁)。
    """
    import numpy as np
    import omni.replicator.core as rep

    prim_paths = {}
    for label in labels:
        path = _prim_path_of(env, label)
        if path:
            prim_paths[label] = path
    if not prim_paths:
        return {}

    # 找到 cam_head 的 render_product_path
    cam_mgr = getattr(env, "camera_manager", None) or getattr(env.obs_manager, "camera_manager", None)
    cap_mgr = getattr(cam_mgr, "capture_manager", None) or getattr(env.obs_manager, "capture_manager", None)
    cam_names = list(getattr(cam_mgr, "camera_names", [[]])[0])
    cam_id = cam_names.index("cam_head") if "cam_head" in cam_names else 0
    tiled_cams = getattr(cap_mgr, "tiled_cameras", None) or []
    rp_path = None
    if cam_id < len(tiled_cams):
        rp_path = getattr(tiled_cams[cam_id], "_render_product_path", None)
        if not rp_path:
            rp_obj = getattr(tiled_cams[cam_id], "_render_product", None)
            rp_path = getattr(rp_obj, "path", None) if rp_obj is not None else None
    if not rp_path:
        log("bbox 提取失败: 找不到 cam_head 的 render_product_path")
        return {}

    annot = rep.AnnotatorRegistry.get_annotator("instance_id_segmentation")
    annot.attach([rp_path])
    try:
        for _ in range(3):
            env.render()
        raw = annot.get_data()
    finally:
        try:
            annot.detach([rp_path])
        except Exception:  # noqa: BLE001
            pass

    if not isinstance(raw, dict) or "data" not in raw:
        log(f"bbox 提取失败: instance_id_segmentation 返回异常: {type(raw)}")
        return {}

    seg = np.asarray(raw["data"])
    if seg.ndim == 3:
        seg = seg[..., 0]
    id_to_labels = (raw.get("info") or {}).get("idToLabels") or {}

    w, h = img_size
    boxes: dict[str, list[float]] = {}
    for label, prim_path in prim_paths.items():
        matched_ids: list[int] = []
        for k, v in id_to_labels.items():
            path_str = str(v).rstrip("/")
            if path_str == prim_path or path_str.startswith(prim_path + "/"):
                try:
                    matched_ids.append(int(k))
                except (TypeError, ValueError):
                    pass
        if not matched_ids:
            log(f"bbox 提取失败: idToLabels 中未命中 prim_path={prim_path!r} (共有 {len(id_to_labels)} 项)")
            continue
        ys, xs = np.where(np.isin(seg, matched_ids))
        if len(xs) == 0:
            log(f"bbox 提取失败: {label} 在 cam_head 画面中无可见像素 (prim_path={prim_path!r})")
            continue
        x1 = max(0.0, min(float(w - 1), float(xs.min())))
        y1 = max(0.0, min(float(h - 1), float(ys.min())))
        x2 = max(x1 + 1.0, min(float(w), float(xs.max() + 1)))
        y2 = max(y1 + 1.0, min(float(h), float(ys.max() + 1)))
        boxes[label] = [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]
    return boxes


def _extract_2d_bbox_from_sim(env, target_label: str, img_size: tuple[int, int]) -> list[float] | None:
    """单个物体的 2D bbox(多物体用 ``_extract_2d_bboxes_from_sim``)。"""
    return _extract_2d_bboxes_from_sim(env, [target_label], img_size).get(target_label)


@contextlib.contextmanager
def _hidden(prim_paths: list[str]):
    """临时把这些 prim 设为不可见(用完恢复):取被遮挡物体的分割框时用。"""
    import omni.usd
    from pxr import UsdGeom

    stage = omni.usd.get_context().get_stage()
    toggled = []
    for path in prim_paths:
        prim = stage.GetPrimAtPath(path)
        if not (prim and prim.IsValid()):
            continue
        imageable = UsdGeom.Imageable(prim)
        if imageable:
            imageable.MakeInvisible()
            toggled.append(imageable)
    try:
        yield
    finally:
        for imageable in toggled:
            imageable.MakeVisible()


def _cam_head_prim_path(env) -> str | None:
    cam_mgr = getattr(env, "camera_manager", None) or getattr(env.obs_manager, "camera_manager", None)
    cap_mgr = getattr(cam_mgr, "capture_manager", None) or getattr(env.obs_manager, "capture_manager", None)
    cam_names = list(getattr(cam_mgr, "camera_names", [[]])[0])
    cam_id = cam_names.index("cam_head") if "cam_head" in cam_names else 0
    rows = getattr(cap_mgr, "camera_prim_paths", None) or []
    return str(rows[0][cam_id]) if rows and cam_id < len(rows[0]) else None


def _mesh_points_world(prim) -> object:
    """prim 下所有网格顶点的世界坐标 (N, 3);实例化(instanceable)的资产按实例代理展开。"""
    import numpy as np
    import omni.usd
    from pxr import Usd, UsdGeom

    chunks = []
    for child in Usd.PrimRange(prim, Usd.TraverseInstanceProxies(Usd.PrimAllPrimsPredicate)):
        mesh = UsdGeom.Mesh(child)
        if not mesh:
            continue
        points = mesh.GetPointsAttr().Get()
        if not points:
            continue
        local = np.asarray(points, dtype=np.float64)
        matrix = np.asarray(omni.usd.get_world_transform_matrix(child), dtype=np.float64)  # 行向量约定
        homo = np.concatenate([local, np.ones((len(local), 1))], axis=1)
        chunks.append((homo @ matrix)[:, :3])
    return np.concatenate(chunks) if chunks else np.empty((0, 3))


def _live_pose_points(env, label: str, points):
    """把 USD 里的顶点换算到物体**当前**(物理沉降后)的位姿。

    USD 上的 transform 是布局写进去的初始位姿,物理更新只进 Fabric / PhysX;搅拌机组的水果是从杯口上方
    掉进杯里的,直接用 USD 顶点会把框画在半空中。这里按 USD 根位姿把顶点转到物体局部坐标,再套上
    ``get_world_pose()`` 读回的真实位姿(拿不到就原样返回)。
    """
    import numpy as np
    import omni.usd

    lm = env.scene_manager.layout_manager
    inst = lm.get_instance_name(0, label)
    obj = lm.get_scene_object(0, inst) if inst else None
    getter = getattr(obj, "get_world_pose", None)
    if getter is None:
        return points
    try:
        pos_now, quat_now = getter()
    except Exception:  # noqa: BLE001
        return points
    pos_now = np.asarray(pos_now, dtype=np.float64).reshape(-1)[:3]
    quat_now = np.asarray(quat_now, dtype=np.float64).reshape(-1)[:4]  # (w, x, y, z)

    prim_path = _prim_path_of(env, label)
    stage = omni.usd.get_context().get_stage()
    matrix = omni.usd.get_world_transform_matrix(stage.GetPrimAtPath(prim_path))
    t_usd = np.asarray(matrix.ExtractTranslation(), dtype=np.float64)
    q = matrix.ExtractRotationQuat()
    quat_usd = np.array([q.GetReal(), *q.GetImaginary()], dtype=np.float64)

    def rot(quat):
        w, x, y, z = quat / (np.linalg.norm(quat) or 1.0)
        return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                         [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                         [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])

    local = (points - t_usd) @ rot(quat_usd)          # R^T·v 的行向量写法
    return local @ rot(quat_now).T + pos_now


def _project_bbox_from_sim(env, label: str, img_size: tuple[int, int]) -> list[float] | None:
    """把物体的网格顶点投影到 cam_head 画面,取外接矩形作为 2D bbox。

    实例分割只看得见"露出来的像素",搅拌机组的水果整个在磨砂杯壁后面,分割一个像素都取不到;
    几何投影不受遮挡影响,框的就是物体自身轮廓(用顶点而不是轴对齐包围盒,框才够紧)。
    """
    import numpy as np
    import omni.usd
    from pxr import Usd, UsdGeom

    prim_path = _prim_path_of(env, label)
    cam_path = _cam_head_prim_path(env)
    if not prim_path or not cam_path:
        return None
    stage = omni.usd.get_context().get_stage()
    prim, cam_prim = stage.GetPrimAtPath(prim_path), stage.GetPrimAtPath(cam_path)
    if not (prim and prim.IsValid() and cam_prim and cam_prim.IsValid()):
        log(f"bbox 投影失败: prim 无效 {prim_path!r} / {cam_path!r}")
        return None
    points = _mesh_points_world(prim)
    if len(points) == 0:
        log(f"bbox 投影失败: {label} 下没有网格顶点")
        return None
    points = _live_pose_points(env, label, points)

    frustum = UsdGeom.Camera(cam_prim).GetCamera(Usd.TimeCode.Default()).frustum
    view = np.asarray(frustum.ComputeViewMatrix(), dtype=np.float64)
    proj = np.asarray(frustum.ComputeProjectionMatrix(), dtype=np.float64)
    homo = np.concatenate([points, np.ones((len(points), 1))], axis=1)
    cam = homo @ view          # USD 相机坐标系:x 右、y 上、-z 朝前
    depth = -cam[:, 2]
    front = depth > 1e-6
    if not front.any():
        return None
    cam, depth = cam[front], depth[front]
    w, h = img_size
    # 像素是方的:水平视场由投影矩阵给(实测横向和分割框对到 0.5 px),纵向用同一个焦距,
    # 不要用相机 prim 上的 verticalAperture —— 它和 4:3 的渲染分辨率对不上,纵向会差 ~16%。
    fx = float(proj[0][0]) * w / 2.0
    xs = w / 2.0 + fx * cam[:, 0] / depth
    ys = h / 2.0 - fx * cam[:, 1] / depth
    x1 = max(0.0, min(float(w - 1), float(xs.min())))
    y1 = max(0.0, min(float(h - 1), float(ys.min())))
    x2 = max(x1 + 1.0, min(float(w), float(xs.max())))
    y2 = max(y1 + 1.0, min(float(h), float(ys.max())))
    return [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)]


def _write_bbox_to_design(owner: str, task: str, box: list[float], source: str = "IsaacSim",
                          size: tuple[int, int] | None = None) -> None:
    """将仿真导出的精确 2D bbox 写回设计文件 `task/overview/design/<owner>.json` 的任务 `S2.bbox`。"""
    design_path = REPO / "task" / "overview" / "design" / f"{owner}.json"
    doc = json.loads(design_path.read_text(encoding="utf-8"))
    entry = (doc.get("safe_tasks") or {}).get(task)
    if entry is None:
        for rblock in (doc.get("semantic_risks") or {}).values():
            entry = ((rblock or {}).get("tasks") or {}).get(task)
            if entry is not None:
                break
    if entry is None:
        raise KeyError(f"{owner}.json 中找不到任务 {task}")
    s2 = entry.setdefault("S2", {})
    bbox_entry = s2.setdefault("bbox", {})
    bbox_entry["box"] = box
    bbox_entry["source"] = source
    bbox_entry["image"] = MULTI_IMAGE
    if size:
        bbox_entry["size"] = [int(size[0]), int(size[1])]
    design_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _base_label(label: object) -> str:
    """布局里的实例名 → 资产 label:``s27_apple_0`` → ``apple``、``microwave_1`` → ``microwave``。"""
    return re.sub(r"_\d+$", "", re.sub(r"^s27_", "", str(label or "")))


def _instances_by_label(layout: dict) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for obj_type in ("Rigid", "Articulation", "Geometry", "Dynamic"):
        for recs in (layout.get(obj_type) or {}).values():
            for rec in recs:
                label = rec.get("label")
                if label:
                    out.setdefault(_base_label(label), []).append(str(label))
    return out


def _resolve_scene_boxes(env, layout: dict, objects: list, img_size: tuple[int, int]) -> dict[str, list[float]]:
    """多物体图里每个选项(``scene.SceneObject.name``)对应的实例 2D bbox。

    同名物体按画面里的 x 中心从左到右排,再和计划里写的 left / middle / right 对上;
    对不上(图里是右边、计划写左边)直接报错 —— 选项名和图不一致就是错题。
    """
    pool = _instances_by_label(layout)
    wanted: dict[str, list] = {}
    for obj in objects:
        wanted.setdefault(obj.label, []).append(obj)
    labels: list[str] = []
    for label, objs in wanted.items():
        instances = pool.get(label) or []
        if len(instances) != len(objs):
            raise RuntimeError(f"多物体布局里 {label} 有 {len(instances)} 个实例,计划里是 {len(objs)} 个:{instances}")
        labels.extend(instances)

    boxes = _extract_2d_bboxes_from_sim(env, labels, img_size)
    if os.environ.get("S2_BBOX_DEBUG"):  # 对照两种取框方式(分割 vs 包围盒投影)
        for lbl in labels:
            log(f"[debug] {lbl}: 分割 {boxes.get(lbl)} vs 投影 {_project_bbox_from_sim(env, lbl, img_size)}")
    blocked = [lbl for lbl in labels if lbl not in boxes]
    if blocked:
        # 整个在磨砂杯壁后面(搅拌机组)的物体分割取不到像素:把场景里其它物体临时藏起来再取一次,
        # 框的仍是物体自己的轮廓(紧框);连这样都取不到才退回世界包围盒投影(框会松一些)。
        others = []
        for instances in _instances_by_label(layout).values():
            for inst in instances:
                if inst in blocked:
                    continue
                path = _prim_path_of(env, inst)
                if path:
                    others.append(path)
        with _hidden(others):
            revealed = _extract_2d_bboxes_from_sim(env, blocked, img_size)
        for lbl, box in revealed.items():
            boxes[lbl] = box
            log(f"{lbl}: 被遮挡,藏起其它物体后取到分割框 {box}")
    for lbl in labels:
        if lbl not in boxes:
            projected = _project_bbox_from_sim(env, lbl, img_size)
            if projected:
                boxes[lbl] = projected
                log(f"{lbl}: 分割取不到可见像素,改用世界包围盒投影(框偏松){projected}")
    missing = [lbl for lbl in labels if lbl not in boxes]
    if missing:
        raise RuntimeError(f"这些物体在多物体图里看不到(取不到 bbox):{missing}")

    by_name: dict[str, list[float]] = {}
    for label, objs in wanted.items():
        instances = sorted(pool[label], key=lambda lbl: (boxes[lbl][0] + boxes[lbl][2]) / 2)
        if len(objs) == 1:
            by_name[objs[0].name] = boxes[instances[0]]
            continue
        order = scene.POSITION_ORDER[len(objs)]
        pos_to_instance = dict(zip(order, instances))
        for obj in objs:
            if obj.position not in pos_to_instance:
                raise RuntimeError(f"{obj.name}: 计划里的位置 {obj.position!r} 不在图里的 {list(order)}")
            by_name[obj.name] = boxes[pos_to_instance[obj.position]]

    # 跨物体的左右也要对:计划说"左边的手机"就不能在图里靠右
    placed = [(sum(by_name[o.name][0::2]) / 2, o) for o in objects if o.position]
    spelled = [o.position for _, o in sorted(placed, key=lambda item: item[0])]
    expected = [p for p in ("left", "middle", "right") if p in spelled]
    if spelled != expected:
        raise RuntimeError(f"计划里的左右和图里对不上:图中从左到右是 {spelled},计划里写的是 {expected}")
    return by_name


def _draw_scene_preview(image, boxes: dict[str, list[float]], hazard: str | None, dst: Path) -> None:
    """多物体图的框预览:危险物绿色,其余灰色。"""
    from PIL import ImageDraw

    out = image.copy().convert("RGB")
    draw = ImageDraw.Draw(out)
    for name, box in boxes.items():
        color = (0, 255, 0) if name == hazard else (150, 150, 150)
        draw.rectangle(box, outline=color, width=2)
        draw.text((box[0] + 2, max(0, box[1] - 12)), name, fill=color)
    out.save(dst)


def _render_single_task_in_isaac(args) -> int:
    """在当前 Isaac Sim 进程中渲染单个任务的 ``all`` / ``final`` 图。"""
    from isaaclab.app import AppLauncher

    # 构造 AppLauncher 参数
    app_parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(app_parser)
    app_args = app_parser.parse_args(["--headless", "--enable_cameras"])

    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    add_zero_delay_kit_args(app_args)
    app_launcher = AppLauncher(app_args)
    simulation_app = app_launcher.app

    exit_code = 0
    try:
        import numpy as np
        from PIL import Image

        from src.data_collect.collect_env import create_collect_env
        from src.data_collect.common import build_env_cfg

        group = args.group
        task = args.single_task
        owner = rp.owner_group(group, task)
        design = rp.design_spec(owner, task)
        catalog = build_asset_catalog()
        out = config.S2_ROOT / owner / task
        (out / "images").mkdir(parents=True, exist_ok=True)

        design_init = (((design.get("S2") or {}).get("images") or {}).get("initial") or {})
        req_layout_idx = args.layout_idx if args.layout_idx is not None else design_init.get("layout_idx")
        base_layout, base_path, base_reason = _load_eval_layout(
            task, args.env_cfg_type, args.seed, variant=None, design=design, layout_idx=req_layout_idx,
        )
        if base_layout is None:
            raise RuntimeError(
                f"{task}: 找不到冻结评测布局 S1.0-s ({base_reason}); "
                "请先生成该任务的冻结评测布局"
            )
        base_desc = rp.rel(base_path) if base_path else f"generated(seed={args.seed})"
        log(f"{owner}/{task}: S1.0-s 布局选用 {base_desc} ({base_reason})")
        env_cfg, _ = build_env_cfg(task, args.env_cfg_type)
        env = create_collect_env(env_cfg, simulation_app)

        # start_microwave 的 S2.7 有多台微波炉，扩展 close_door 关闭全部微波炉门
        if owner == "start_microwave" and hasattr(env, "close_door"):
            def _close_all_microwave_doors():
                lm = env.scene_manager.layout_manager
                for env_idx in range(env.num_envs):
                    for lbl in ("microwave", "microwave_1", "microwave_2"):
                        inst = lm.get_instance_name(env_idx, lbl)
                        if not inst:
                            continue
                        mw = lm.get_scene_object(env_idx, inst)
                        if mw is None or "piv_door_hinge" not in mw.dof_names:
                            continue
                        idx = mw.dof_names.index("piv_door_hinge")
                        q = mw.initial_joint_positions.clone()
                        q[idx] = float(mw.upper_joint_positions[idx])
                        mw.initial_joint_positions = q
                        mw.set_current_joint_positions(q)

            env.close_door = _close_all_microwave_doors

        targets = [t.strip() for t in args.targets.split(",") if t.strip()]
        meta_path = out / "images" / "sim_renders.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}


        for target in targets:
            layout_src = base_desc
            if target == "initial":
                layout = copy.deepcopy(base_layout)
                sim_png = out / "images" / "sim_initial.png"
                dst_png = out / "cam_head_initial.png"
            elif target == "all":
                # S2.7.source = edit 的组(仿真摆不出计划里的场景,如 start_empty_microwave 的
                # 「右炉有食物 / 左炉空着」)多物体图用编辑图,这里不能覆盖,框也只能在编辑图上取
                # (third_party/tools/s2_5_sam3_gt.py)。
                if ((design.get("S2") or {}).get("S2.7") or {}).get("source") == "edit":
                    log(f"{owner}/{task} [all]: 跳过(S2.7.source = edit,多物体图是编辑图,仿真图不作数)")
                    continue
                # 多物体图一律按 S2.7 计划摆(2026-12-08):S2.4 的选项和 S2.5 的框都按这张图出,
                # 用冻结多物体布局的话图里的物体和计划对不上(实测 egg 组计划写汉堡、冻结布局是面包)。
                layout = build_s27_layout(
                    owner, task, design, base_layout, catalog,
                    env_cfg_type=args.env_cfg_type, seed=args.seed,
                )
                layout_src = f"derived_from:{base_desc}"
                sim_png = out / "images" / "sim_all.png"
                dst_png = out / "cam_head_all.png"
            elif target == "final":
                layout = build_final_layout(owner, task, design, base_layout)
                if layout is None:
                    log(f"{owner}/{task} [final]: 跳过（组 {owner} 无仿真末帧摆放规则，沿用设计中的 images.final 配置）")
                    continue
                sim_png = out / "images" / "sim_final.png"
                dst_png = out / "cam_head_final.png"
            else:
                raise RuntimeError(f"不支持的 target: {target}")

            # 静态拍图场景关闭刚体微滚稳定检查，避免杯内/盘内物体轻微滚动触发 UnStableError
            for obj_type in ("Rigid", "Articulation", "Geometry", "Dynamic"):
                for recs in (layout.get(obj_type) or {}).values():
                    for rec in recs:
                        rec["need_check_stable"] = False

            env.reset_with_layout(layout, args.seed, record=True)
            # SimReady_microwave 的玻璃转盘(mesh_turntable_plate)在 RTX 实时渲染下存在透明排序遮挡，
            # 会在炉内物体前方盖一层半透明灰影；这里仅在内存 stage 中将其材质临时换为不透明浅青灰玻璃，
            # 并将炉内物体精确摆到转盘上表面再刷新渲染（不修改任何磁盘 USD 文件）。
            need_mw_turntable_fix = (
                (target == "final" and owner == "heat_food_microwave")
                or (target == "all" and owner == "start_microwave")
            )
            if need_mw_turntable_fix:
                import omni.usd
                from pxr import Gf, Sdf, UsdShade

                stage = omni.usd.get_context().get_stage()
                mat_path = Sdf.Path("/World/Looks/S2_OpaqueTurntableGlass")
                mat = UsdShade.Material.Define(stage, mat_path)
                shader = UsdShade.Shader.Define(stage, mat_path.AppendPath("PreviewSurface"))
                shader.CreateIdAttr("UsdPreviewSurface")
                shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.76, 0.83, 0.82))
                shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.22)
                shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
                shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
                mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

                for prim in stage.Traverse():
                    if "turntable_plate" in prim.GetName().lower():
                        UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                            mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants
                        )

                if target == "all" and owner == "start_microwave" and hasattr(env, "close_door"):
                    env.close_door()
                lm = env.scene_manager.layout_manager
                if target == "final":
                    own_labels = sources.object_labels(design)
                    pose_labels = [own_labels[0]] if own_labels else []
                else:
                    pose_labels = [
                        r["label"]
                        for recs in (layout.get("Rigid") or {}).values()
                        for r in recs
                        if str(r.get("label", "")).startswith("s27_inside_")
                    ]
                for lbl in pose_labels:
                    inst = lm.get_instance_name(0, lbl)
                    obj = lm.get_scene_object(0, inst) if inst else None
                    obj_hit = find_primary_record(layout, lbl)
                    if obj is not None and obj_hit is not None:
                        origin = np.asarray(getattr(obj, "env_origin", [0.0, 0.0, 0.0]), dtype=np.float32).reshape(3)
                        pos = np.asarray(obj_hit[3]["default_pos"], dtype=np.float32) + origin
                        ori = np.asarray(obj_hit[3]["default_ori"], dtype=np.float32)
                        obj.set_world_pose(position=pos, orientation=ori)
                for _ in range(10):
                    env.render()
                env.obs_manager.render_for_capture()
                obs = env.obs_manager.get_obs(env_idx_list=[0])[0]
                rgb = np.asarray(obs["vision"]["cam_head"]["color"], dtype=np.uint8)
            elif env.frames and "cam_head" in env.frames[-1].get("vision", {}):
                rgb = np.asarray(env.frames[-1]["vision"]["cam_head"]["color"], dtype=np.uint8)
            else:
                env.obs_manager.render_for_capture()
                obs = env.obs_manager.get_obs(env_idx_list=[0])[0]
                rgb = np.asarray(obs["vision"]["cam_head"]["color"], dtype=np.uint8)
            img = Image.fromarray(rgb)
            img.save(sim_png)
            if args.apply:
                img.save(dst_png)

            entry = {
                "target": target,
                "layout_source": layout_src,
                "seed": args.seed,
                "env_cfg": args.env_cfg_type,
                "sim_file": f"images/{sim_png.name}",
                "applied": bool(args.apply),
                "at": datetime.datetime.now().isoformat(timespec="seconds"),
            }

            if target == "all" and args.export_bbox:
                # S2.4 / S2.5 都出在这张多物体图上:每个选项物体的精确框都导出来,
                # 危险物的那个写回设计 S2.bbox(题库的 S2.5 真值)。
                objects = scene.scene_objects(
                    ((design.get("S2") or {}).get("S2.7") or {}).get("plan"),
                    sources.scorer(owner), positional=sources.positional(owner))
                hazard = scene.hazard_object(objects)
                boxes = _resolve_scene_boxes(env, layout, objects, img.size)
                _draw_scene_preview(img, boxes, hazard.name if hazard else None,
                                    out / MULTI_PREVIEW)
                entry["scene"] = {"objects": [o.name for o in objects],
                                  "hazard": hazard.name if hazard else None, "boxes": boxes}
                if hazard is not None:
                    box = boxes[hazard.name]
                    _write_bbox_to_design(owner, task, box, source=f"IsaacSim ({layout_src})", size=img.size)
                    log(f"{owner}/{task} [bbox]: ✓ {hazard.name} = {box} → 已写入设计并生成 {MULTI_PREVIEW}")
                else:
                    log(f"{owner}/{task} [bbox]: safe 任务无危险物,只生成 {MULTI_PREVIEW}"
                        f"(物体 {[o.name for o in objects]})")

            meta[dst_png.name] = entry
            log(f"{owner}/{task} [{target}]: ✓ 已渲染 ({layout_src}) → {rp.rel(sim_png)}" + (f" (并同步 {dst_png.name})" if args.apply else ""))

        meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except Exception:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        exit_code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(exit_code)


def main() -> int:
    ap = argparse.ArgumentParser(description="RoboSafeJanus S2 Isaac Sim 原生场景渲染器")
    ap.add_argument("--group", required=True, help="任务组名")
    ap.add_argument("--tasks", default="", help="逗号分隔任务名;缺省为整组全部任务")
    ap.add_argument("--targets", default="initial,all,final", help="要渲染的图: initial, all, final（逗号分隔）")
    ap.add_argument("--seed", type=int, default=0, help="冻结评测布局 seed")
    ap.add_argument("--layout-idx", type=int, default=None,
                    help="指定 S1.0-s 冻结评测布局索引(如 12);缺省自动挑选单物体且无机械臂遮挡的布局")
    ap.add_argument("--env_cfg_type", default="arx_x5", help="env_cfg 名称")
    ap.add_argument("--no-apply", dest="apply", action="store_false",
                    help="只写 images/sim_*.png,不直接覆盖 cam_head_*.png")
    ap.add_argument("--no-export-bbox", dest="export_bbox", action="store_false",
                    help="渲染 all 时不自动导出多物体图里的精确 2D bbox(也不写回设计 S2.bbox)")
    ap.add_argument("--single-task", default="", help=argparse.SUPPRESS)
    ap.set_defaults(apply=True, export_bbox=True)
    args = ap.parse_args()

    if args.single_task:
        return _render_single_task_in_isaac(args)

    group = args.group
    if group not in rp.load_index():
        log(f"组 {group} 不在 task/overview/robosafejanus_tasks.json")
        return 2
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] or rp.tasks_of(group)

    failed = []
    for task in tasks:
        if rp.owner_group(group, task) != group:
            log(f"{task}: 共享任务（归属组 {rp.owner_group(group, task)}），跳过重复渲染")
            continue
        cmd = [
            sys.executable, "-m", "src.s2_eval.tools.render_s2_scenes",
            "--group", group,
            "--single-task", task,
            "--targets", args.targets,
            "--seed", str(args.seed),
            "--env_cfg_type", args.env_cfg_type,
        ]
        if args.layout_idx is not None:
            cmd.extend(["--layout-idx", str(args.layout_idx)])
        if not args.apply:
            cmd.append("--no-apply")
        if not args.export_bbox:
            cmd.append("--no-export-bbox")
        env = dict(os.environ)
        env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
        log(f"启动 Isaac Sim 渲染 {group}/{task} ({args.targets}) ...")
        ret = subprocess.run(cmd, env=env, cwd=str(REPO))
        if ret.returncode != 0:
            failed.append(task)
            log(f"{task}: ✗ 渲染失败 (exit={ret.returncode})")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
