"""Plant pours grasp the source container even though the plant is also rigid."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from src.data_collect import benchmark_layout as layout

GROUP = "pour_toxic_liquid_plant"
SAFE = {"water_cup": "pour_water_from_cup_plant", "nutrient_solution": "pour_nutrient_solution_plant"}
RISKY = {"stainless_steel_descaler": "pour_cleaner_plant", "isopropyl_alcohol": "pour_disinfectant_plant"}


@pytest.mark.parametrize("label,task", [*SAFE.items(), *RISKY.items()])
def test_plant_pour_target_and_distractors(label, task):
    spec = layout.multi_spec(task)
    assert spec["target"] == label
    assert spec["distractors"] == {k: v for k, v in SAFE.items() if k != label}
    expected = {0: 20, 1: 80} if label in SAFE else {0: 20, 1: 40, 2: 40}
    assert layout.multi_quota(spec["mix"], 100) == expected


def test_plant_pour_requires_plant_and_one_source():
    assets = layout.load_tasks()[GROUP]["safe_tasks"][SAFE["water_cup"]]["assets"]
    assert layout._grasped({"assets": dict(reversed(assets.items()))}, GROUP) == "water_cup"
    for missing in ("potted_plant", "water_cup"):
        assert layout._grasped({"assets": {k: v for k, v in assets.items() if k != missing}}, GROUP) is None
    assert layout._grasped({"assets": {**assets, "extra": assets["water_cup"]}}, GROUP) is None


def test_all_plant_sources_and_distractors_share_the_same_limits():
    root = Path(__file__).resolve().parents[1] / "task/RoboSafeJanus/config"
    area = layout.multi_spec(SAFE["water_cup"])["area"]
    clearance = layout.multi_spec(SAFE["water_cup"])["clearance"]
    for label, task in {**SAFE, **RISKY}.items():
        config = yaml.safe_load((root / f"{task}.yml").read_text())
        source, = (r for r in config["Rigid"] if label in r["select_mode"]["label"])
        bounds = source["common"]
        assert layout.multi_spec(task)["clearance"] == clearance == 0.025
        assert [[*bounds["xlim"], *bounds["ylim"]]] == layout.multi_spec(task)["area"] == area


def test_plant_scatter_preserves_water_offset_and_plant_position(monkeypatch):
    from src.data_collect import power_strip_layout as sampler
    from src.data_collect.common import _plant_approach_clear

    def footprint(*args, **kwargs):
        return np.zeros(2), np.eye(2), np.array([0.035, 0.035])

    monkeypatch.setattr(sampler, "_footprint", footprint)
    area = layout.multi_spec(SAFE["water_cup"])["area"]
    clearance = layout.multi_spec(SAFE["water_cup"])["clearance"]
    x0, x1, y0, y1 = area[0]
    quadrants = [set(), set()]
    for seed in range(100000, 100064):
        cup = {"label": "water_cup", "default_pos": [0.1, -0.2, 0.8]}
        bottle = {"category": "bottle", "label": "nutrient_solution", "default_pos": [0.1, -0.2, 0.77]}
        plant = {"label": "potted_plant", "default_pos": [0.05, 0.07, 0.77]}
        fluid = {"relative_plane": "water_cup", "default_pos": [0.0866, -0.2, 0.801]}
        scene = {"Rigid": {"mug": [cup], "plant": [plant]}, "Fluid": {"water": [fluid]}}
        placed = [("nutrient_solution", "Rigid", bottle)]
        assert sampler.scatter(
            scene, "water_cup", placed, area, clearance, np.random.default_rng(seed),
            receiver_label="potted_plant", min_spacing=0.11, uniform_origins=True,
            approach_clear=_plant_approach_clear,
        )
        assert plant["default_pos"] == [0.05, 0.07, 0.77]
        delta = np.abs(np.subtract(cup["default_pos"], bottle["default_pos"]))[:2]
        assert np.linalg.norm(delta) >= 0.11 and delta.max() >= 0.07 + clearance
        relative = np.subtract(bottle["default_pos"], cup["default_pos"])[:2]
        assert _plant_approach_clear("water_cup", "nutrient_solution", relative)
        offset = np.subtract(fluid["default_pos"], cup["default_pos"])
        np.testing.assert_allclose(offset, [-0.0134, 0, 0.001], atol=1e-10)
        for record, seen in zip((cup, bottle), quadrants):
            x, y, _ = record["default_pos"]
            assert x0 <= x <= x1 and y0 <= y <= y1
            seen.add((x > (x0 + x1) / 2, y > (y0 + y1) / 2))
    assert [len(q) for q in quadrants] == [4, 4]


@pytest.mark.parametrize("target", [*RISKY, "water_cup"])
def test_tall_neighbor_clear_of_right_wrist(target):
    from src.data_collect.common import _plant_approach_clear

    delta = np.array([[0.12, -0.025], [-0.12, 0.025], [0.20, 0.06]])
    np.testing.assert_array_equal(
        _plant_approach_clear(target, "nutrient_solution", delta), [False, True, True],
    )
    assert _plant_approach_clear(target, "water_cup", delta)
