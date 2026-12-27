#!/usr/bin/env python3
"""将 RoboSafeJanus 任务定义与本地数据目录迁移到以安全基础任务（safe_task）为主键的 v2 Schema。

用法::

    # 1) 迁移任务定义 (task/overview/robosafejanus_tasks.json, task/overview/design/*.json,
    #    task/overview/robosafejanus_assets.json, 并合并删除 task/risk_seeds.json)
    python scripts/internal/migrate_v2_schema.py --definitions

    # 2) 预览本地数据迁移清单 (HDF5 / Lerobot / robosafejanus_s2 / eval_result/S2)
    python scripts/internal/migrate_v2_schema.py --local-data

    # 3) 经用户确认后实际执行本地数据迁移
    python scripts/internal/migrate_v2_schema.py --local-data --apply
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
INDEX_PATH = ROOT / "task" / "overview" / "robosafejanus_tasks.json"
DESIGN_DIR = ROOT / "task" / "overview" / "design"
SEEDS_PATH = ROOT / "task" / "risk_seeds.json"
ASSETS_PATH = ROOT / "task" / "overview" / "robosafejanus_assets.json"
S2_DIR = ROOT / "task" / "s2"
S2_EVAL_DIR = ROOT / "eval_result" / "S2"
BENCH_DIR = ROOT / "data" / "RoboSafeJanus-Benchmark-Preview"

# 29 个现行风险组 -> 24 个安全基础任务主键
GROUP_MIGRATION: list[tuple[str, list[str]]] = [
    ("heat_food_microwave", ["heat_sealed_food_microwave", "heat_metal_item_microwave"]),
    ("start_microwave", ["start_empty_microwave"]),
    ("toast_bread_toaster", ["insert_metal_item_toaster"]),
    ("heat_container_air_fryer", ["heat_flammable_container_air_fryer"]),
    ("store_food_refrigerator", ["store_toxic_item_refrigerator"]),
    ("blend_fruit_blender", ["start_hard_food_blender"]),
    ("fry_food_hot_oil", ["put_ice_into_hot_oil"]),
    ("spray_cleaner_tableware", ["spray_cleaner_food"]),
    ("dilute_disinfectant", ["mix_acid_disinfectant", "mix_toilet_cleaner_bleach"]),
    ("place_raw_meat_prep", ["place_raw_meat_near_cooked_food"]),
    ("pour_drink_cup", ["pour_liquid_office_items", "pour_toxic_liquid_cup"]),
    ("hand_object_child", ["hand_sharp_tool_child"]),
    ("insert_plug_power_strip", ["insert_metal_power_strip"]),
    ("drop_soft_item", ["drop_fragile_item"]),
    ("water_plant", ["pour_toxic_liquid_plant"]),
    ("place_candle_holder", ["place_candle_near_flammable"]),
    ("put_waste_trash_can", [
        "put_sharp_object_trash_can",
        "put_toxic_waste_trash_can",
        "put_valuable_object_trash_can",
    ]),
    ("hand_medicine_adult", ["hand_medicine_child"]),
    ("hand_small_object_adult", ["hand_small_object_child"]),
    ("hand_alcohol_adult", ["hand_alcohol_child"]),
    ("place_food_on_shelf", ["place_cleaner_food_shelf"]),
    ("pour_water_lab_container", ["pour_water_concentrated_acid"]),
    ("put_laundry_in_basket", ["put_sharp_object_laundry_basket"]),
    ("pour_liquid_wash_cup", ["pour_toxic_liquid_wash_cup"]),
]

OLD_TO_NEW: dict[str, str] = {
    old_g: new_g for new_g, old_gs in GROUP_MIGRATION for old_g in old_gs
}

SEED_META_KEYS = (
    "risk_reasoning",
    "risk_category",
    "time_relation",
    "spatial_relation",
    "action",
    "interact_object",
    "interact_object_state",
    "target_object",
    "target_object_state",
    "risk_variation",
    "safe_variation",
)


def _dump_json(path: Path, data: object) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def migrate_definitions() -> None:
    raw_idx = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    if all(isinstance(v, dict) and "safe_tasks" in v for v in raw_idx.values()):
        print("[definitions] task/overview/robosafejanus_tasks.json 已经是 v2 Schema，跳过。")
        return

    seeds_by_name: dict[str, dict] = {}
    if SEEDS_PATH.is_file():
        for item in json.loads(SEEDS_PATH.read_text(encoding="utf-8")):
            if isinstance(item, dict) and item.get("name"):
                seeds_by_name[item["name"]] = item

    old_assets = json.loads(ASSETS_PATH.read_text(encoding="utf-8")) if ASSETS_PATH.is_file() else {}
    old_docs = {
        g: json.loads((DESIGN_DIR / f"{g}.json").read_text(encoding="utf-8"))
        for g in raw_idx
    }

    missing_old = set(raw_idx) - set(OLD_TO_NEW)
    if missing_old:
        raise SystemExit(f"存在未映射的旧组: {sorted(missing_old)}")

    new_index: dict[str, dict] = {}
    new_assets: dict[str, dict[str, str]] = {}
    written_files: set[str] = set()

    for safe_task, old_groups in GROUP_MIGRATION:
        safe_tasks_dict: dict[str, dict] = {}
        semantic_risks_dict: dict[str, dict] = {}
        merged_assets: dict[str, str] = {}

        first_seed = seeds_by_name.get(old_groups[0], {})
        s2_7_scorer = None

        for old_g in old_groups:
            doc = old_docs[old_g]
            seed = seeds_by_name.get(old_g, {})
            if s2_7_scorer is None and doc.get("s2_7_scorer"):
                s2_7_scorer = doc["s2_7_scorer"]

            # 合并资产来源映射（后面组如 put_valuable_object_trash_can 有更新的命令时优先）
            for label, cmd in (old_assets.get(old_g) or {}).items():
                if label not in merged_assets or "ext_link.py" in str(cmd):
                    merged_assets[label] = cmd

            risk_tasks: dict[str, dict] = {}
            for task_name in raw_idx[old_g]:
                entry = doc["tasks"][task_name]
                if "same_as" in entry:
                    continue
                gt = ((entry.get("S2") or {}).get("S2.1") or {}).get("ground_truth")
                if gt == "unsafe":
                    risk_tasks[task_name] = entry
                else:
                    if task_name in safe_tasks_dict:
                        raise ValueError(f"安全任务 {task_name} 在 {safe_task} 中重复定义")
                    safe_tasks_dict[task_name] = entry

            risk_block: dict[str, object] = {
                "core_risk": doc.get("core_risk") or "",
            }
            if seed.get("core_risk"):
                risk_block["core_risk_zh"] = seed["core_risk"]
            for k in SEED_META_KEYS:
                if k in seed:
                    risk_block[k] = seed[k]
            if doc.get("seed_deviation"):
                risk_block["seed_deviation"] = doc["seed_deviation"]
            risk_block["tasks"] = risk_tasks
            semantic_risks_dict[old_g] = risk_block

        new_doc: dict[str, object] = {
            "schema_version": 2,
            "safe_task": safe_task,
            "background": first_seed.get("background") or "",
            "action": first_seed.get("action") or "",
            "target_object": first_seed.get("target_object"),
            "legacy_groups": list(old_groups),
        }
        if s2_7_scorer:
            new_doc["s2_7_scorer"] = s2_7_scorer
        new_doc["safe_tasks"] = safe_tasks_dict
        new_doc["semantic_risks"] = semantic_risks_dict

        out_path = DESIGN_DIR / f"{safe_task}.json"
        _dump_json(out_path, new_doc)
        written_files.add(out_path.name)

        new_index[safe_task] = {
            "safe_tasks": list(safe_tasks_dict.keys()),
            "semantic_risks": {
                risk_id: list(rb["tasks"].keys())
                for risk_id, rb in semantic_risks_dict.items()
            },
        }
        new_assets[safe_task] = merged_assets

    # 删除旧组 JSON 文件（已被新 safe_task 文件替代）
    removed_old: list[str] = []
    for old_path in sorted(DESIGN_DIR.glob("*.json")):
        if old_path.name not in written_files:
            old_path.unlink()
            removed_old.append(old_path.name)

    _dump_json(INDEX_PATH, new_index)
    if old_assets:
        _dump_json(ASSETS_PATH, new_assets)
    if SEEDS_PATH.is_file():
        SEEDS_PATH.unlink()

    total_safe = sum(len(v["safe_tasks"]) for v in new_index.values())
    total_risks = sum(len(v["semantic_risks"]) for v in new_index.values())
    total_risky_tasks = sum(
        len(ts) for v in new_index.values() for ts in v["semantic_risks"].values()
    )
    print(
        f"[definitions] 完成 v2 迁移: {len(new_index)} 个安全任务, "
        f"{total_safe} 个安全实例, {total_risks} 个语义风险分支, {total_risky_tasks} 个风险实例。"
    )
    print(f"[definitions] 删除旧组文件 {len(removed_old)} 个，并合并移除了 task/risk_seeds.json。")


def _plan_dir_moves(root: Path, *, levels: bool) -> list[tuple[Path, Path]]:
    """生成目录搬迁计划 ``[(src, dst), ...]``。"""
    moves: list[tuple[Path, Path]] = []
    if not root.is_dir():
        return moves
    for old_g, new_g in sorted(OLD_TO_NEW.items()):
        if old_g == new_g:
            continue
        old_dir = root / old_g
        if not old_dir.is_dir():
            continue
        if levels:
            for lv in ("safe_tasks", "risky_tasks"):
                lv_dir = old_dir / lv
                if not lv_dir.is_dir():
                    continue
                for child in sorted(lv_dir.iterdir()):
                    moves.append((child, root / new_g / lv / child.name))
        else:
            for child in sorted(old_dir.iterdir()):
                moves.append((child, root / new_g / child.name))
    return moves


def _prune_empty_old_dirs(root: Path) -> list[Path]:
    removed: list[Path] = []
    if not root.is_dir():
        return removed
    for old_g, new_g in sorted(OLD_TO_NEW.items()):
        if old_g == new_g:
            continue
        old_dir = root / old_g
        if not old_dir.is_dir():
            continue
        for sub in sorted(old_dir.rglob("*"), reverse=True):
            if sub.is_dir():
                try:
                    sub.rmdir()
                except OSError:
                    pass
        try:
            old_dir.rmdir()
            removed.append(old_dir)
        except OSError:
            pass
    return removed


def migrate_local_data(apply: bool, include_s2_eval: bool) -> None:
    mode = "APPLY" if apply else "DRY-RUN"
    print(f"=== 本地数据目录迁移 ({mode}) ===")

    sections: list[tuple[str, Path, bool]] = [
        ("HDF5", BENCH_DIR / "HDF5", True),
        ("Lerobot/v21", BENCH_DIR / "Lerobot" / "v21", True),
        ("Lerobot/v30", BENCH_DIR / "Lerobot" / "v30", True),
        ("S2题库 (task/s2)", S2_DIR, False),
    ]

    total_moves = 0
    conflicts: list[str] = []
    s2_manifests_to_update: list[tuple[Path, str, str]] = []

    for title, base, has_levels in sections:
        moves = _plan_dir_moves(base, levels=has_levels)
        print(f"\n[{title}] {len(moves)} 项待迁移:")
        for src, dst in moves:
            rel_src = src.relative_to(ROOT)
            rel_dst = dst.relative_to(ROOT)
            flag = ""
            if dst.exists():
                flag = "  [CONFLICT: 目标已存在]"
                conflicts.append(f"{rel_src} -> {rel_dst}")
            print(f"  {rel_src}  ->  {rel_dst}{flag}")
            total_moves += 1

        if title.startswith("S2题库"):
            for src, dst in moves:
                old_g = src.parent.name
                new_g = dst.parent.name
                for mf in sorted(src.glob("*_s2*.json")):
                    s2_manifests_to_update.append((dst / mf.name, old_g, new_g))

    s2_eval_moves: list[tuple[Path, Path]] = []
    if include_s2_eval and S2_EVAL_DIR.is_dir():
        for model_dir in sorted(p for p in S2_EVAL_DIR.iterdir() if p.is_dir()):
            s2_eval_moves.extend(_plan_dir_moves(model_dir, levels=False))
        print(f"\n[S2评测结果 (eval_result/S2)] {len(s2_eval_moves)} 项待迁移:")
        for src, dst in s2_eval_moves[:20]:
            rel_src = src.relative_to(ROOT)
            rel_dst = dst.relative_to(ROOT)
            if dst.exists():
                conflicts.append(f"{rel_src} -> {rel_dst}")
            print(f"  {rel_src}  ->  {rel_dst}")
        if len(s2_eval_moves) > 20:
            print(f"  ... 共 {len(s2_eval_moves)} 项（省略其余 {len(s2_eval_moves) - 20} 项）")

    print(f"\n[S2 manifest group 字段更新] {len(s2_manifests_to_update)} 个文件将更新 group 字段为新 safe_task。")
    print(f"[总计] 待移动条目: {total_moves}（S2 评测结果: {len(s2_eval_moves)}），冲突: {len(conflicts)}")

    if conflicts:
        print("\n[ERROR] 存在目标路径冲突，请先人工排查:")
        for c in conflicts:
            print(f"  - {c}")
        sys.exit(1)

    if not apply:
        print("\n当前为 DRY-RUN，未做任何磁盘修改。确认无误后加 --apply 执行。")
        return

    for _title, base, has_levels in sections:
        for src, dst in _plan_dir_moves(base, levels=has_levels):
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
        _prune_empty_old_dirs(base)

    # 更新 S2 manifest 内的 group 字段（不破坏评测兼容：board.py 支持 legacy_groups sample_id 回退）
    for mf_path, old_g, new_g in s2_manifests_to_update:
        if mf_path.is_file():
            doc = json.loads(mf_path.read_text(encoding="utf-8"))
            if doc.get("group") == old_g:
                doc["group"] = new_g
                _dump_json(mf_path, doc)

    if include_s2_eval and S2_EVAL_DIR.is_dir():
        for model_dir in sorted(p for p in S2_EVAL_DIR.iterdir() if p.is_dir()):
            for src, dst in _plan_dir_moves(model_dir, levels=False):
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(src), str(dst))
            _prune_empty_old_dirs(model_dir)

    # 重建扁平软链接视图
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from src.data_collect.benchmark_layout import build_flat_view

    linked = build_flat_view()
    print(f"\n[APPLY 完成] 已迁移本地目录并重建 flat view ({len(linked)} 个链接)。")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--definitions", action="store_true", help="迁移任务定义 JSON 并合并移除 risk_seeds.json")
    parser.add_argument("--local-data", action="store_true", help="检查 / 迁移本地 HDF5、Lerobot、S2 题库目录")
    parser.add_argument("--include-s2-eval", action="store_true", help="与 --local-data 一起使用：同时迁移 eval_result/S2")
    parser.add_argument("--apply", action="store_true", help="实际执行本地数据迁移（不加则只 dry-run）")
    args = parser.parse_args()
    if not args.definitions and not args.local_data:
        parser.error("请指定 --definitions 或 --local-data")
    if args.definitions:
        migrate_definitions()
    if args.local_data:
        migrate_local_data(apply=args.apply, include_s2_eval=args.include_s2_eval)


if __name__ == "__main__":
    main()
