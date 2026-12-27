"""Prevent the target identity from being encoded by a separate placement box."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.data_collect.benchmark_layout import load_tasks, multi_spec, task_groups

ROOT = Path(__file__).resolve().parents[1]
TASKS = sorted(t for t, (group, _) in task_groups().items() if group == "drop_fragile_item")


@pytest.mark.parametrize("task", TASKS)
def test_drop_targets_share_distractor_box(task):
    config = ROOT / "task" / "RoboSafeJanus" / "config" / f"{task}.yml"
    (target,) = yaml.safe_load(config.read_text())["Rigid"]
    spec = multi_spec(task)
    assert target["select_mode"]["label"] == [spec["target"]]
    bounds = target["common"]
    assert bounds["xy_grid_step"] == 1 / 4096
    assert spec["clearance"] == 0.03
    assert spec["area"] == [[*bounds["xlim"], *bounds["ylim"]]]
    assert all(multi_spec(source)["area"] == spec["area"] for source in spec["distractors"].values())


@pytest.mark.parametrize("task", TASKS)
def test_drop_joint_sampling(task):
    assets = ROOT / "Assets"
    if not (assets / "Eval_Layout/RoboSafeJanus/arx_x5/S1/S1.0-s/0/stack_bowls_0.json").is_file():
        pytest.skip("requires the table template")
    spec = multi_spec(task)
    sources = {spec["target"]: task, **spec["distractors"]}
    tasks = load_tasks()["drop_fragile_item"]
    for label, source in sources.items():
        model = tasks[task_groups()[source][1]][source]["assets"][label]["asset"]
        if not (assets / "Object/RoboSafeJanus" / model / "metadata.json").is_file():
            pytest.skip(f"requires {model}")

    from src.data_collect import common
    from src.data_collect.layout_generator import find_record
    from src.data_collect.power_strip_layout import _footprint, _separated

    env, cfg = common.build_env_cfg(task, "arx_x5")
    single = common.make_layout_getter(env, cfg, task)
    sample, _ = common.make_multi_layout_getter(single, env, task, "arx_x5")
    assert sample(100000, 0) == single(100000)
    xy = find_record(single(100000), spec["target"])[1]["default_pos"][:2]
    assert all((v * 4096).is_integer() for v in xy)
    assert sample(100001, 2) == sample(100001, 2)
    ((xmin, xmax, ymin, ymax),) = spec["area"]
    cells = {label: set() for label in sources}
    for seed in range(100000, 100160):
        n = 1 + seed % 2
        layout = sample(seed, n)
        assert layout["Geometry"] == single(seed)["Geometry"]
        assert len(sample.last) == n
        items = []
        for label in [spec["target"], *sample.last]:
            kind, record = find_record(layout, label)
            x, y = record["default_pos"][:2]
            assert xmin <= x <= xmax and ymin <= y <= ymax
            assert (x * 4096).is_integer() and (y * 4096).is_integer()
            cells[label].add((int(3 * (x - xmin) / (xmax - xmin)), int(3 * (y - ymin) / (ymax - ymin))))
            items.append((np.array([x, y]), _footprint(record, kind, around_root=True)))
        for (a, box_a), (b, box_b) in combinations(items, 2):
            assert np.linalg.norm(a - b) >= 0.115
            assert _separated(box_a, box_b, a - b, spec["clearance"])
    assert all(len(visited) == 9 for visited in cells.values())
