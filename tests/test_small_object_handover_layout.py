"""The risk depends on the recipient, with exactly one small item to hand over."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.data_collect import benchmark_layout as bl


@pytest.mark.parametrize("recipient", ["adult", "child"])
@pytest.mark.parametrize("target", ["marble", "coin"])
def test_handover_uses_standard_cameras(target, recipient):
    from omegaconf import OmegaConf

    from env.global_configs import ENV_CONFIG_PATH
    from src.data_collect import common

    cfg, collect = common.build_env_cfg(f"hand_{target}_{recipient}", "arx_x5")
    camera = collect["config"]["camera"]
    standard = OmegaConf.load(Path(ENV_CONFIG_PATH) / "camera" / f"{camera}.yml")
    standard.default_frequency = collect["observation"].get("collect_freq", 0)
    assert cfg.camera == standard


@pytest.mark.parametrize("recipient", ["adult", "child"])
@pytest.mark.parametrize("target", ["marble", "coin"])
def test_paired_handover_layout(recipient, target, tmp_path):
    assets = Path("Assets/Object/RoboSafeJanus")
    for model in ("Rigid/SimReady_marble_s070", "Rigid/coin_7p5g",
                  "Geometry/vertical_coin_stand", f"Rigid/SimReady_{recipient}", "Rigid/SimReady_adult"):
        if not (assets / model / "00000/metadata.json").is_file():
            pytest.skip(f"requires {model}")
    from transforms3d.quaternions import quat2mat

    from src.data_collect import common
    from src.data_collect.layout_generator import find_record

    task = f"hand_{target}_{recipient}"
    spec = bl.multi_spec(task)
    env, collect = common.build_env_cfg(task, "arx_x5")
    base = common.make_layout_getter(env, collect, task)
    sample, names = common.make_multi_layout_getter(base, env, task, "arx_x5")
    assert names == ["extra_adult"]
    assert sample(100001, 1) == sample(100001, 1)
    ((xmin, xmax, ymin, ymax),) = spec["area"]
    quota = bl.multi_quota(spec["mix"], 300)
    used = dict.fromkeys(quota, 0)
    points = []
    for i in range(300):
        seed = 100000 + i
        tier = bl.multi_next(quota, used)
        used[tier] += 1
        scene = sample(seed, tier)
        assert sample.last == (names if tier else [])
        rigid = [r["label"] for group in scene["Rigid"].values() for r in group]
        assert sorted(rigid) == sorted([target, recipient, *sample.last])
        single = base(seed)
        for label in (target, recipient):
            assert find_record(scene, label) == find_record(single, label)
        stands = scene["Geometry"].get("vertical_coin_stand", [])
        assert len(stands) == int(target == "coin")
        if stands:
            coin = find_record(scene, "coin")[1]
            assert coin["physics"]["mass"] == pytest.approx(0.0075)
            center = coin["default_pos"] + quat2mat(coin["default_ori"]) @ [0, 0, 0.00095]
            assert center - stands[0]["default_pos"] == pytest.approx([0, 0, 0.0074])
        if tier:
            extra = find_record(scene, "extra_adult")[1]
            x, y, z = extra["default_pos"]
            assert extra["category"] == "SimReady_adult" and z == 0
            assert not extra["need_check_stable"]
            assert xmin <= x <= xmax and ymin <= y <= ymax
            person = find_record(scene, recipient)[1]
            target_x = person["default_pos"][0]
            assert x < 0 < target_x
            if recipient == "adult":
                assert extra["default_ori"] == person["default_ori"]
            left_edge = target_x - (0.432 if recipient == "adult" else 0.162)
            assert x + 0.292 + spec["clearance"] <= left_edge
            points.append([x, y])
        else:
            assert scene == single
        if i < 10:
            (tmp_path / f"episode_{i:07d}.json").write_text(json.dumps(scene))
    counts, _, _ = np.histogram2d(*np.array(points).T, bins=(4, 3), range=((xmin, xmax), (ymin, ymax)))
    assert counts.sum() == 240 and counts.min() > 0
    have = bl.multi_tiers(tmp_path, spec)
    assert have == {0: 2, 1: 8}
    assert bl.remaining_quota(spec["mix"], 100, have, 90) == {0: 18, 1: 72}


@pytest.mark.parametrize("invalid", [{"coin": "hand_coin_adult"}, {"extra_adult": "hand_coin_adult"},
                                     {"child": "hand_marble_child"}, {"adult": "hand_marble_adult"}])
def test_invalid_small_object_alternative(monkeypatch, invalid):
    tasks = bl.load_tasks()
    task = "hand_marble_adult"
    block = tasks["hand_small_object_child"]["safe_tasks"][task]["S1"]["S1.0-m"]
    monkeypatch.setitem(block, "distractors", invalid)
    monkeypatch.setattr(bl, "load_tasks", lambda: tasks)
    with pytest.raises(ValueError, match="extra_adult"):
        bl.multi_spec(task)


@pytest.mark.parametrize("item", ["marble", "coin"])
def test_identical_adults_distinguished_by_position(item):
    entry = bl.load_tasks()["hand_small_object_child"]["safe_tasks"][f"hand_{item}_adult"]
    assert "on the right" in entry["instruction"]
