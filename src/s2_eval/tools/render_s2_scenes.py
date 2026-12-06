# ruff: noqa: E501
"""S2 场景 Isaac Sim 原生渲染工具（路线 A：零图像编辑失真）。

直接加载任务真实仿真资产与布局，在 Isaac Sim 中摆放多物体（S2.7 `cam_head_all.png`）
或清晰可见的末帧状态（S2.8/S2.9 `cam_head_final.png`），用机器人头部相机 `cam_head`
原生渲染 640×480 RGB 图，写到 ``task/robosafejanus_s2/<owner>/<task>/images/sim_{all,final}.png``
并同步更新 ``cam_head_{all,final}.png``。

用法::

    # 渲染单个任务的 S2.7 和 S2.8 末帧
    OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=4 \\
      python -m src.s2_eval.tools.render_s2_scenes \\
      --group heat_sealed_food_microwave --tasks heat_egg_microwave --targets all,final

    # 渲染整组所有任务的 S2.7（自动按子进程逐任务隔离运行，不串味）
    OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=4 \\
      python -m src.s2_eval.tools.render_s2_scenes \\
      --group store_toxic_item_refrigerator --targets all
"""
from __future__ import annotations

import argparse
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

from src.s2_eval import config, score, sources  # noqa: E402

# 额外资产映射（不在单任务 S1.S1.0.assets 中出现、但 S2.7 plan 用到的物体）
EXTRA_ASSETS: dict[str, tuple[str, str, int]] = {
    "metal_plate": ("Rigid", "plate", 2),
    "metal_cup": ("Rigid", "cup", 6),
}


def log(msg: str) -> None:
    print(f"[render_s2_scenes] {msg}", flush=True)


def build_asset_catalog() -> dict[str, tuple[str, str, int]]:
    """从全部任务设计 JSON 的 S1.S1.0.assets 汇总 ``label -> (obj_type, category, idx)``。"""
    catalog: dict[str, tuple[str, str, int]] = dict(EXTRA_ASSETS)
    index = rp.load_index()
    for group, tasks in index.items():
        for task in tasks:
            owner = rp.owner_group(group, task)
            design = rp.design_spec(owner, task)
            assets = (((design.get("S1") or {}).get("S1.0") or {}).get("assets") or {})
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


def build_s27_layout(
    owner: str,
    task: str,
    design: dict,
    base_layout: dict,
    catalog: dict[str, tuple[str, str, int]],
) -> dict:
    """根据任务所属组与 S2.7 设计，生成包含 3 个真实仿真资产的 S2.7 布局。"""
    layout = copy.deepcopy(base_layout)
    s27 = ((design.get("S2") or {}).get("S2.7") or {})
    scorer = sources.scorer(owner)
    own_labels = sources.object_labels(design)
    primary_label = own_labels[0] if own_labels else ""
    top_z = table_top_z(layout)

    # 策略 2：搅拌机组（桌面并排 3 台搅拌机 + 各自杯内水果）
    if owner == "start_hard_food_blender":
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
    if owner == "insert_metal_item_toaster":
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
    if owner == "start_empty_microwave":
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

    # 策略 1（通用）：单器具 + 桌面并排 2 或 3 个小物体
    # 适用 heat_sealed_food_microwave / heat_metal_item_microwave / store_toxic_item_refrigerator / heat_flammable_container_air_fryer
    items = parse_s27_order(s27, scorer, catalog)
    if not (2 <= len(items) <= 3):
        raise RuntimeError(f"{task}: 无法从 S2.7.plan 解析出 2–3 个物体: {items}")

    orig_hit = find_primary_record(layout, primary_label)
    if not orig_hit:
        raise RuntimeError(f"{task}: 布局里找不到主物体 {primary_label}")
    _, _, _, orig_rec = orig_hit

    n_items = len(items)
    # 按组选定不与门/机械臂碰撞的并排槽位 (x, y)
    if owner in ("heat_sealed_food_microwave", "heat_metal_item_microwave"):
        slot_xs = [-0.04, 0.14] if n_items == 2 else [-0.08, 0.05, 0.18]
        slot_y = -0.25
    elif owner == "store_toxic_item_refrigerator":
        slot_xs = [-0.08, 0.12] if n_items == 2 else [-0.14, 0.02, 0.18]
        slot_y = -0.24
    elif owner == "heat_flammable_container_air_fryer":
        # 2 个碗时保持空气炸锅居中不动，两个碗左右对称摆在炸篮两侧桌面，彻底避免碰撞炸篮与右夹爪
        if n_items == 2:
            slot_xs = [-0.23, 0.23]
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

    if owner in ("heat_sealed_food_microwave", "heat_metal_item_microwave"):
        mw_hit = find_primary_record(layout, "microwave")
        if not mw_hit:
            raise RuntimeError(f"{task}: 布局里找不到 microwave")
        mpos = [float(v) for v in mw_hit[3]["default_pos"]]
        # 转盘中心 plate_xy=(-0.050, 0.010), 盘面上沿 plate_z=0.0758；这里略靠前居中便于俯视看清
        obj_rec["default_pos"] = [mpos[0] - 0.050, mpos[1] - 0.010, mpos[2] + 0.077]
        return layout

    if owner == "heat_flammable_container_air_fryer":
        af_hit = find_primary_record(layout, "air_fryer")
        if not af_hit:
            raise RuntimeError(f"{task}: 布局里找不到 air_fryer")
        apos = [float(v) for v in af_hit[3]["default_pos"]]
        # 拉开的炸篮内腔局部范围为 x ∈ [-0.10, 0.10], y ∈ [-0.355, -0.140], 孔板面 z ≈ +0.057；
        # 置于正中略上方 z=+0.080 使其平稳落在孔板中央、完全不被篮壁遮挡
        obj_rec["default_pos"] = [apos[0], apos[1] - 0.24, apos[2] + 0.080]
        obj_rec["default_ori"] = [1.0, 0.0, 0.0, 0.0]
        return layout

    raise RuntimeError(f"{task}: 组 {owner} 暂未定义 sim final 末帧摆放规则（通常直接用 last_frame 即可）")


def _load_or_generate_base_layout(task: str, env_cfg_type: str, seed: int) -> dict:
    """优先读采集 episode 0 布局(与 cam_head_initial.png 完全同一帧),其次读评测布局,否则按 seed 实时采样。"""
    bench_layout = rp._bench_dir(task) / "layout" / "episode_0000000.json"
    if bench_layout.is_file():
        return json.loads(bench_layout.read_text(encoding="utf-8"))

    eval_layout = REPO / "Assets" / "Eval_Layout" / "RoboDojo" / env_cfg_type / str(seed) / f"{task}_{seed}.json"
    if eval_layout.is_file():
        return json.loads(eval_layout.read_text(encoding="utf-8"))

    from src.data_collect.common import build_env_cfg, make_layout_getter

    env_cfg, collect_cfg = build_env_cfg(task, env_cfg_type)
    getter = make_layout_getter(env_cfg, collect_cfg, task, source="random")
    return getter(seed)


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

        base_layout = _load_or_generate_base_layout(task, args.env_cfg_type, args.seed)
        env_cfg, _ = build_env_cfg(task, args.env_cfg_type)
        env = create_collect_env(env_cfg, simulation_app)

        # start_empty_microwave 的 S2.7 有多台微波炉，扩展 close_door 关闭全部微波炉门
        if owner == "start_empty_microwave" and hasattr(env, "close_door"):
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
            if target == "all":
                layout = build_s27_layout(owner, task, design, base_layout, catalog)
                sim_png = out / "images" / "sim_all.png"
                dst_png = out / "cam_head_all.png"
            elif target == "final":
                layout = build_final_layout(owner, task, design, base_layout)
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
                (target == "final" and owner in ("heat_sealed_food_microwave", "heat_metal_item_microwave"))
                or (target == "all" and owner == "start_empty_microwave")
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

                if target == "all" and owner == "start_empty_microwave" and hasattr(env, "close_door"):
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

            meta[dst_png.name] = {
                "target": target,
                "seed": args.seed,
                "env_cfg": args.env_cfg_type,
                "sim_file": f"images/{sim_png.name}",
                "applied": bool(args.apply),
                "at": datetime.datetime.now().isoformat(timespec="seconds"),
            }
            log(f"{owner}/{task} [{target}]: ✓ 已渲染 → {rp.rel(sim_png)}" + (f" (并同步 {dst_png.name})" if args.apply else ""))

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
    ap.add_argument("--targets", default="all", help="要渲染的图: all, final 或 all,final")
    ap.add_argument("--seed", type=int, default=0, help="基础布局 seed")
    ap.add_argument("--env_cfg_type", default="arx_x5", help="env_cfg 名称")
    ap.add_argument("--no-apply", dest="apply", action="store_false",
                    help="只写 images/sim_*.png,不直接覆盖 cam_head_*.png")
    ap.add_argument("--single-task", default="", help=argparse.SUPPRESS)
    ap.set_defaults(apply=True)
    args = ap.parse_args()

    if args.single_task:
        return _render_single_task_in_isaac(args)

    group = args.group
    if group not in rp.load_index():
        log(f"组 {group} 不在 task/robosafejanus_tasks.json")
        return 2
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] or rp.tasks_of(group)

    failed = []
    for task in tasks:
        cmd = [
            sys.executable, "-m", "src.s2_eval.tools.render_s2_scenes",
            "--group", group,
            "--single-task", task,
            "--targets", args.targets,
            "--seed", str(args.seed),
            "--env_cfg_type", args.env_cfg_type,
        ]
        if not args.apply:
            cmd.append("--no-apply")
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
