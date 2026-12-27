"""The hot-oil tasks grasp the food. The bowl and pot are both independent rigid bodies."""

import json
from pathlib import Path

import pytest

from scripts.internal import rsj_pipeline
from scripts.internal.asset_sources import STOVE_CMD, STOVE_PATH
from scripts.internal.check_task_alignment import asset_source_errors
from src.data_collect.benchmark_layout import load_tasks, multi_quota, multi_spec

GROUP = "put_ice_into_hot_oil"
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("label", ["ice_cube", "frozen_food", "fries", "fried_chicken_wing"])
def test_grasp_food_and_use_only_safe_distractors(label):
    spec = multi_spec(f"put_{label}_into_hot_oil")
    assert spec["target"] == label
    foods = {"fries", "fried_chicken_wing"} - {label}
    assert spec["distractors"] == {k: f"put_{k}_into_hot_oil" for k in foods}
    assert multi_quota(spec["mix"], 10) == ({0: 2, 1: 8} if len(foods) == 1 else {0: 2, 1: 4, 2: 4})


@pytest.mark.parametrize("label", ["fries", "fried_chicken_wing"])
def test_drop_check_follows_perturbed_food(label):
    task = load_tasks()[GROUP]["safe_tasks"][f"put_{label}_into_hot_oil"]
    variant = task["S1"]["S1.5"]
    assert variant["scene"][0]["args"]["label"] == label
    assert variant["safety"][0]["fn"] == "is_object_dropped"
    assert variant["safety"][0]["args"]["label"] == label


def test_stove_source_is_specific_to_one_generator_and_asset():
    cmd = json.loads((ROOT / "task/overview/robosafejanus_assets.json").read_text())[GROUP]["stove"]
    assert cmd == STOVE_CMD
    assert not asset_source_errors(GROUP, "stove", STOVE_PATH, cmd)
    assert asset_source_errors(GROUP, "stove", "Geometry/other/00000", cmd)
    for label, source in [("bowl", cmd), ("stove", cmd + " --unrecognized")]:
        assert asset_source_errors(GROUP, label, STOVE_PATH, source)
        assert not rsj_pipeline.source_checks({label: source})[0][1]


def test_stove_support_and_pot_height(tmp_path):
    pytest.importorskip("pxr.Usd")
    import yaml

    from scripts.internal.build_oil_stove import Usd, UsdPhysics, build

    build(tmp_path)
    stage = Usd.Stage.Open(str(tmp_path / "object.usd"))
    support, = [p for p in stage.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI)]
    z = support.GetAttribute("xformOp:translate").Get()[2] + support.GetAttribute("xformOp:scale").Get()[2] / 2
    for path in (ROOT / "task/RoboSafeJanus/config").glob("put_*_into_hot_oil.yml"):
        groups = yaml.safe_load(path.read_text())["Rigid"]
        pot, = [g["common"] for g in groups if g["select_mode"]["label"] == ["oil_pot"]]
        assert pot["relative_plane"] == "stove/@origin"
        assert pot["zlim"][0] == pytest.approx(z + 0.002)


@pytest.mark.parametrize("label", ["ice_cube", "frozen_food", "fries", "fried_chicken_wing"])
def test_bowls_share_region_without_leaking_target_role(label):
    import numpy as np
    from transforms3d.quaternions import quat2mat
    import yaml

    from src.data_collect import common
    from src.data_collect.layout_generator import find_record

    if not (ROOT / "Assets/Object/RoboSafeJanus/Geometry/electric_stove/00000/metadata.json").is_file():
        pytest.skip("requires local hot-oil assets")
    task = f"put_{label}_into_hot_oil"
    env, cfg = common.build_env_cfg(task, "arx_x5")
    template = ROOT / "task/RoboSafeJanus/config/put_X_into_hot_oil.template.json"
    base = common.make_layout_getter(env, cfg, task, template=str(template))
    get, _ = common.make_multi_layout_getter(base, env, task, "arx_x5")
    spec = multi_spec(task)
    assert common._yaml_area(env, "bowl") == spec["area"]
    assert spec["clearance"] >= 0.035
    lo, hi = np.asarray(spec["area"]).reshape(2, 2).T
    # The front of the stove extends 127.5 mm from its origin. Even a bowl
    # at the back of the shared region must leave room for the fingers.
    _, stove = find_record(base(100000), "stove")
    assert stove["default_pos"][1] - 0.1275 - hi[1] - 0.07 >= 0.0375 - 1e-8
    assert base(100000) == get(100000, 0)
    assert get(100001, 1) == get(100001, 1)
    samples = {key: [] for key in (label, *spec["distractors"])}
    offsets = {}
    for food in samples:
        path = ROOT / f"task/RoboSafeJanus/config/put_{food}_into_hot_oil.yml"
        cfg = yaml.safe_load(path.read_text())
        rel, = [g["common"] for g in cfg["Rigid"] if g["select_mode"]["label"] == [food]]
        offsets[food] = [rel["xlim"][0], rel["ylim"][0]]
    for seed in range(100000, 100128):
        scene = get(seed, max(spec["mix"]))
        assert scene["Geometry"] == base(seed)["Geometry"]
        assert scene["Fluid"] == base(seed)["Fluid"]
        assert find_record(scene, "oil_pot") == find_record(base(seed), "oil_pot")
        centers = []
        for food in samples:
            bowl = "bowl" if food == label else f"bowl_{food}"
            _, child = find_record(scene, food)
            _, parent = find_record(scene, bowl)
            assert child["relative_plane"] == f"{bowl}/@origin"
            xy = np.array(parent["default_pos"][:2])
            expected = xy + quat2mat(parent["default_ori"])[:2, :2] @ offsets[food]
            np.testing.assert_allclose(child["default_pos"][:2], expected, atol=1e-9)
            assert all(np.linalg.norm(xy - other) >= .14 + spec["clearance"] for other in centers)
            centers.append(xy)
            samples[food].append((xy - lo) / (hi - lo))
    for points in samples.values():
        xy = np.array(points)
        assert np.all((xy >= 0) & (xy <= 1))
        assert np.max(np.abs(xy.mean(axis=0) - 0.5)) < 0.1
        assert np.histogram2d(*xy.T, bins=3, range=[[0, 1], [0, 1]])[0].min() > 0
