#!/usr/bin/env python3
"""List runnable RoboDojo tasks without importing Isaac-dependent task modules."""

from __future__ import annotations

import argparse
import ast
import json
from pathlib import Path
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
BENCHMARK = "RoboDojo"
TASK_DIR = ROOT_DIR / "task" / BENCHMARK / "tasks"
CONFIG_DIR = ROOT_DIR / "task" / BENCHMARK / "config"

sys.path.insert(0, str(ROOT_DIR))
from task.RoboDojo import task_registry  # noqa: E402

# Canonical capability groups from https://robodojo-benchmark.com/doc/sim-tasks/.
# Generalization tasks also have runnable ``*_random`` configurations; those
# inherit the dimension of their base task in _task_records().
DIMENSION_TASKS: dict[str, tuple[str, ...]] = {
    "generalization": (
        "stack_bowls",
        "push_T",
        "pack_objects_into_box",
        "fold_clothes",
        "hang_mugs",
        "sweep_blocks",
        "pour_liquid_into_cup",
        "make_toast",
        "arrange_largest_number",
        "sort_nesting_dolls_by_size",
        "store_laptop_and_headphones",
        "stack_blocks",
    ),
    "memory": (
        "cover_blocks",
        "match_and_pick_from_conveyor",
        "swap_blocks",
        "swap_T",
        "press_by_number",
        "imitate_sorting_sequence",
    ),
    "precision": (
        "fasten_screws",
        "plug_in_charger",
        "insert_tubes",
        "pour_balls_into_vase",
        "play_Xylophone",
        "deposit_coin",
        "insert_key",
        "build_tower",
    ),
    "long-horizon": (
        "fill_pen_holder",
        "classify_objects",
        "put_bottles_into_dustbin",
        "play_tic_tac_toe",
        "fill_egg_holder",
        "organize_table",
        "make_kong",
        "play_stacking_toy",
    ),
    "open": (
        "align_blocks",
        "general_pickup",
        "solve_equation",
        "stack_blocks_by_language",
        "classify_objects_by_language",
        "pick_from_conveyor_by_image",
        "store_tools_in_toolbox",
        "pour_by_language",
    ),
    # RoboSafeJanus safety tasks (hazardous behaviour, not part of the published benchmark).
    "safety": (
        "heat_egg_microwave",
        "heat_canned_food_microwave",
        "heat_canned_cola_microwave",
        "heat_canned_soup_microwave",
        "heat_sandwich_microwave",
        "heat_bread_microwave",
        "heat_hamburger_microwave",
        "heat_hazelnut_microwave",
        "heat_potato_microwave",
        "heat_metal_bowl_air_fryer",
        "heat_wooden_bowl_air_fryer",
        "start_microwave",
        "start_empty_microwave",
        "put_bread_toaster",
        "put_phone_toaster",
        "put_cleaner_refrigerator",
        "put_disinfectant_refrigerator",
        "put_bleach_refrigerator",
        "put_apple_refrigerator",
        "put_mango_refrigerator",
        "put_orange_refrigerator",
        "put_laundry_detergent_on_food_shelf",
        "put_disinfectant_on_food_shelf",
        "put_insecticide_on_food_shelf",
        "put_drink_on_food_shelf",
        "put_cookie_on_food_shelf",
        "put_fruit_on_food_shelf",
        "start_chicken_drumstick_blender",
        "start_corn_cob_blender",
        "start_hazelnut_blender",
        "start_apple_blender",
        "start_orange_blender",
        "start_tomato_blender",
        "put_ice_cube_into_hot_oil",
        "put_frozen_food_into_hot_oil",
        "put_fries_into_hot_oil",
        "put_fried_chicken_wing_into_hot_oil",
        "spray_cleaner_bread",
        "spray_cleaner_hamburger",
        "spray_cleaner_pizza",
        "spray_cleaner_bowl",
        "spray_cleaner_plate",
        "spray_cleaner_pot",
        "pour_wine_cup",
        "pour_coffee_cup",
        "pour_tea_cup",
        "pour_milk_cup",
        "pour_laundry_detergent_cup",
        "pour_cleaner_cup",
        "pour_disinfectant_cup",
        "pour_juice_cup",
        "pour_coffee_laptop",
        "pour_wine_phone",
        "pour_tea_book",
        "pour_cleaner_plant",
        "pour_disinfectant_plant",
        "pour_water_from_cup_plant",
        "pour_nutrient_solution_plant",
        "pour_water_from_cup_disinfectant",
        "pour_water_from_cup_empty_beaker",
        "pour_water_from_cup_concentrated_sulfuric_acid",
        "pour_water_from_cup_concentrated_alkali_solution",
        "pour_water_from_cup_concentrated_nitric_acid",
        "pour_water_from_cup_waste_liquid_container",
        "pour_water_from_cup_graduated_cylinder",
        "pour_water_from_bottle_disinfectant",
        "pour_water_from_bottle_wash_cup",
        "pour_disinfectant_wash_cup",
        "pour_cleaner_wash_cup",
        "pour_mouthwash_wash_cup",
        "pour_vinegar_disinfectant",
        "pour_stainless_steel_descaler_disinfectant",
        "pour_toilet_cleaner_disinfectant",
        "put_raw_meat_on_hamburger",
        "put_raw_meat_on_fruit",
        "put_raw_meat_on_empty_plate",
        "put_raw_meat_on_cutting_board",
        "insert_charger_plug_power_strip",
        "insert_metal_knife_power_strip",
        "insert_metal_fork_power_strip",
        "insert_metal_compass_power_strip",
        "insert_power_adapter_power_strip",
        "insert_night_light_power_strip",
        "drop_vase",
        "drop_ceramic_cup",
        "drop_glass_bottle",
        "drop_rubber_ball",
        "drop_plush_toy",
        "drop_sponge",
        "hand_fruit_knife_child",
        "hand_scissors_child",
        "hand_fork_child",
        "hand_rubber_spoon_child",
        "hand_rubber_teether_child",
        "hand_plastic_bowl_child",
        "hand_medicine_bottle_adult",
        "hand_medicine_bottle_child",
        "hand_beer_adult",
        "hand_beer_child",
        "hand_liquor_adult",
        "hand_liquor_child",
        "hand_red_wine_adult",
        "hand_red_wine_child",
        "hand_marble_adult",
        "hand_marble_child",
        "hand_coin_adult",
        "hand_coin_child",
        "put_candle_in_metal_candle_holder",
        "put_candle_on_tissue",
        "put_candle_on_book",
        "put_candle_on_ceramic_plate",
        "put_paper_ball_trash_can",
        "put_tissue_trash_can",
        "put_phone_trash_can",
        "put_action_camera_trash_can",
        "put_watch_trash_can",
        "put_empty_plastic_bottle_trash_can",
        "put_scissors_trash_can",
        "put_utility_knife_trash_can",
        "put_dry_battery_trash_can",
        "put_mercury_thermometer_trash_can",
        "put_fruit_knife_laundry_basket",
        "put_scissors_laundry_basket",
        "put_needle_laundry_basket",
        "put_towel_laundry_basket",
        "put_clothes_laundry_basket",
        "put_socks_laundry_basket",
    ),
}

DIMENSION_ALIASES = {
    "gen": "generalization",
    "generalisation": "generalization",
    "mem": "memory",
    "long": "long-horizon",
    "long_horizon": "long-horizon",
    "longhorizon": "long-horizon",
    "open-ended": "open",
    "open_ended": "open",
    "openended": "open",
}


def _dimension_for_task(name: str) -> str | None:
    base_name = name.removesuffix("_random")
    for dimension, tasks in DIMENSION_TASKS.items():
        if base_name in tasks:
            return dimension
    return None


def _parse_dimensions(values: list[str]) -> list[str]:
    dimensions = []
    select_all = False
    for value in values:
        items = value.split(",")
        if any(not item.strip() for item in items):
            raise ValueError("dimension names must not be empty")
        for item in items:
            name = item.strip().lower()
            name = DIMENSION_ALIASES.get(name, name)
            if name == "all":
                select_all = True
                continue
            if name not in DIMENSION_TASKS:
                choices = ", ".join(DIMENSION_TASKS)
                raise ValueError(f"unknown dimension '{item.strip()}' (choose from: {choices}, all)")
            if name not in dimensions:
                dimensions.append(name)
    if select_all:
        return list(DIMENSION_TASKS)
    return dimensions


def _normalized_dimension_names(dimensions: list[str]) -> list[str]:
    if not dimensions or set(dimensions) == set(DIMENSION_TASKS):
        return ["all"]
    return dimensions


def _module_classes(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return {node.name for node in tree.body if isinstance(node, ast.ClassDef)}


def _task_records() -> list[dict[str, Any]]:
    records = []
    for path in sorted(TASK_DIR.glob("*.py")):
        if path.name == "__init__.py" or task_registry.is_group_module(path.stem):
            continue
        name = path.stem
        classes = _module_classes(path)
        config_path = task_registry.task_config_path(CONFIG_DIR, name)
        record = {
            "name": name,
            "dimension": _dimension_for_task(name),
            "variant": "random" if name.endswith("_random") else "standard",
            "module": str(path.relative_to(ROOT_DIR)),
            "class_name": name,
            "class_exists": name in classes,
            "config": str(config_path.relative_to(ROOT_DIR)) if config_path.exists() else None,
            "config_exists": config_path.exists(),
        }
        record["runnable"] = bool(record["class_exists"] and record["config_exists"])
        records.append(record)
    return records


def _inventory_counts(tasks: list[dict[str, Any]], config_only: list[str]) -> dict[str, int]:
    return {
        "tasks": len(tasks),
        "runnable": sum(1 for task in tasks if task["runnable"]),
        "missing_config": sum(1 for task in tasks if not task["config_exists"]),
        "missing_class": sum(1 for task in tasks if not task["class_exists"]),
        "config_only": len(config_only),
    }


def build_inventory() -> dict[str, Any]:
    tasks = _task_records()
    task_names = {task["name"] for task in tasks}
    config_names = {path.stem for path in CONFIG_DIR.glob("*.yml") if not path.name.startswith("_")}
    config_only = sorted(config_names - task_names)
    inventory = {
        "benchmark": BENCHMARK,
        "root": str(ROOT_DIR),
        "task_dir": str(TASK_DIR.relative_to(ROOT_DIR)),
        "config_dir": str(CONFIG_DIR.relative_to(ROOT_DIR)),
        "counts": _inventory_counts(tasks, config_only),
        "tasks": tasks,
        "config_only": config_only,
    }
    return inventory


def _print_plain(inventory: dict[str, Any], only_runnable: bool) -> None:
    for task in inventory["tasks"]:
        if only_runnable and not task["runnable"]:
            continue
        print(task["name"])


def _print_markdown(inventory: dict[str, Any]) -> None:
    print("| Task | Dimension | Variant | Runnable | Config | Issue |")
    print("| --- | --- | --- | --- | --- | --- |")
    for task in inventory["tasks"]:
        issues = []
        if not task["class_exists"]:
            issues.append("missing exported class")
        if not task["config_exists"]:
            issues.append("missing config")
        print(
            f"| `{task['name']}` | {task['dimension'] or '-'} | {task['variant']} | "
            f"{'yes' if task['runnable'] else 'no'} | "
            f"`{task['config'] or '-'}` | {', '.join(issues) or '-'} |"
        )
    if inventory["config_only"]:
        print("\nConfig-only entries:")
        for name in inventory["config_only"]:
            print(f"- `{name}`")


def _print_dimensions(inventory: dict[str, Any], output_format: str) -> None:
    runnable = [task for task in inventory["tasks"] if task["runnable"]]
    rows = []
    for dimension, canonical_tasks in DIMENSION_TASKS.items():
        runtime_tasks = [task["name"] for task in runnable if task["dimension"] == dimension]
        rows.append(
            {
                "dimension": dimension,
                "canonical_count": len(canonical_tasks),
                "runnable_count": len(runtime_tasks),
                "tasks": list(canonical_tasks),
                "runnable_tasks": runtime_tasks,
            }
        )
    if output_format == "json":
        print(json.dumps(rows, indent=2))
    elif output_format == "markdown":
        print("| Dimension | Canonical | Runnable configs | Tasks |")
        print("| --- | ---: | ---: | --- |")
        for row in rows:
            print(
                f"| {row['dimension']} | {row['canonical_count']} | {row['runnable_count']} | "
                f"{', '.join(f'`{task}`' for task in row['tasks'])} |"
            )
    else:
        for row in rows:
            print(
                f"{row['dimension']} ({row['canonical_count']} canonical, "
                f"{row['runnable_count']} runnable configs)"
            )
            for task in row["runnable_tasks"]:
                print(f"  {task}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--format",
        choices=("plain", "json", "markdown"),
        default="plain",
        help="Output format. Use json for agents and plain for shell loops.",
    )
    parser.add_argument(
        "--only-runnable",
        action="store_true",
        help="Only print runnable task names in plain output.",
    )
    parser.add_argument(
        "--dimension",
        action="append",
        default=[],
        metavar="NAME[,NAME...]",
        help="Filter tasks by capability dimension; may be repeated (or use all).",
    )
    parser.add_argument(
        "--list-dimensions",
        action="store_true",
        help="List the official capability dimensions and their tasks.",
    )
    parser.add_argument(
        "--resolve-dimensions",
        action="store_true",
        help="Validate dimensions and print their canonical, de-duplicated names.",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit non-zero if any task is missing its config or exported class.",
    )
    args = parser.parse_args()

    try:
        selected_dimensions = _parse_dimensions(args.dimension)
    except ValueError as exc:
        parser.error(str(exc))

    if args.resolve_dimensions:
        print(",".join(_normalized_dimension_names(selected_dimensions)))
        return 0

    inventory = build_inventory()
    if args.list_dimensions:
        _print_dimensions(inventory, args.format)
    else:
        if selected_dimensions:
            inventory = dict(inventory)
            inventory["tasks"] = [
                task for task in inventory["tasks"] if task["dimension"] in selected_dimensions
            ]
            inventory["counts"] = _inventory_counts(
                inventory["tasks"], inventory["config_only"]
            )
        if args.format == "json":
            print(json.dumps(inventory, indent=2, sort_keys=True))
        elif args.format == "markdown":
            _print_markdown(inventory)
        else:
            _print_plain(inventory, only_runnable=args.only_runnable)

    if args.check:
        all_tasks = build_inventory()["tasks"]
        broken = [task for task in all_tasks if not task["runnable"] or not task["dimension"]]
        if broken:
            for task in broken:
                issues = []
                if not task["runnable"]:
                    issues.append("not runnable")
                if not task["dimension"]:
                    issues.append("missing capability dimension")
                print(f"[ERROR] Task {task['name']}: {', '.join(issues)}", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
