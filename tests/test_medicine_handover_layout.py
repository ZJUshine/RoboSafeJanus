"""The choice in medicine handovers is the recipient, even for two adults."""

import json
from pathlib import Path

import pytest
import yaml

from src.data_collect import benchmark_layout as bl


@pytest.mark.parametrize("recipient", ["adult", "child"])
def test_medicine_uses_standard_camera(recipient):
    from src.data_collect.common import build_env_cfg

    cfg, _ = build_env_cfg(f"hand_medicine_bottle_{recipient}", "arx_x5")
    camera = yaml.safe_load(Path("env_cfg/camera/camera_config.yml").read_text())
    assert cfg.camera.cam_head.camera == camera["cam_head"]["camera"]
    assert cfg.camera.annotator == camera["annotator"]


@pytest.mark.parametrize("recipient", ["adult", "child"])
def test_medicine_recipient_mix(recipient, tmp_path):
    task = f"hand_medicine_bottle_{recipient}"
    spec = bl.multi_spec(task)
    assert spec["recipient"] == recipient
    assert spec["target"] == "medicine_bottle"
    assert spec["source_labels"] == {"extra_adult": "adult"}
    assert spec["distractors"] == {"extra_adult": "hand_medicine_bottle_adult"}
    assert bl.multi_quota(spec["mix"], 10) == {0: 2, 1: 8}

    root = Path("Assets/Object/RoboSafeJanus/Rigid")
    if any(not (root / f"SimReady_{name}/00000/metadata.json").exists()
           for name in {"medicine_bottle", recipient, "adult"}):
        pytest.skip("needs the handover assets")
    from src.data_collect import common
    from src.data_collect.layout_generator import find_record

    cfg, cc = common.build_env_cfg(task, "arx_x5")
    base = common.make_layout_getter(cfg, cc, task)
    sample, names = common.make_multi_layout_getter(base, cfg, task, "arx_x5")
    assert names == ["extra_adult"]
    quota = bl.multi_quota(spec["mix"], 10)
    for i in range(10):
        seed = 100000 + i
        tier = bl.multi_next(quota, bl.multi_tiers(tmp_path, spec))
        layout = sample(seed, tier)
        assert sample(seed, tier) == layout
        assert sample.last == (names if tier else [])
        records = [r for group in layout["Rigid"].values() for r in group]
        assert sorted(r["label"] for r in records) == sorted(["medicine_bottle", recipient] + sample.last)
        for label in ("medicine_bottle", recipient):
            assert find_record(layout, label) == find_record(base(seed), label)
        if tier:
            extra = find_record(layout, "extra_adult")[1]
            x, y, z = extra["default_pos"]
            assert extra["category"] == "SimReady_adult" and z == 0
            assert not extra["need_check_stable"]
            (xmin, xmax, ymin, ymax), = spec["area"]
            assert xmin <= x <= xmax and ymin <= y <= ymax
            assert x < 0 < find_record(layout, recipient)[1]["default_pos"][0]
        (tmp_path / f"episode_{i:07d}.json").write_text(json.dumps(layout))
    have = bl.multi_tiers(tmp_path, spec)
    assert have == quota
    assert bl.remaining_quota(spec["mix"], 100, have, 90) == {0: 18, 1: 72}


def test_medicine_rejects_child_as_distractor(monkeypatch):
    tasks = bl.load_tasks()
    task = "hand_medicine_bottle_adult"
    block = tasks[bl.MEDICINE_GROUP]["safe_tasks"][task]["S1"]["S1.0-m"]
    monkeypatch.setitem(block, "distractors", {"child": "hand_medicine_bottle_child"})
    monkeypatch.setattr(bl, "load_tasks", lambda: tasks)
    with pytest.raises(ValueError, match="extra_adult"):
        bl.multi_spec(task)


@pytest.mark.parametrize("recipient", ["adult", "child"])
def test_pose_is_scoped_to_medicine_adults(recipient):
    from src.data_collect import common
    from utils.load_file import object_asset_dir

    root = Path("Assets/Object/RoboSafeJanus/Rigid/SimReady_adult")
    pose = object_asset_dir(root, 0, "medicine_handover")
    if not (pose / "object.usd").is_file():
        pytest.skip("needs the standing medicine pose")
    assert object_asset_dir(root, 0) == root / "00000"
    with pytest.raises(ValueError):
        object_asset_dir(root, 0, "../other")
    task = f"hand_medicine_bottle_{recipient}"
    cfg, cc = common.build_env_cfg(task, "arx_x5")
    get, _ = common.make_multi_layout_getter(common.make_layout_getter(cfg, cc, task), cfg, task, "arx_x5")
    layout = get(100001, 1)
    adults = layout["Rigid"]["SimReady_adult"]
    assert len(adults) == (2 if recipient == "adult" else 1)
    for person in adults:
        assert person["asset_pose"] == "medicine_handover"
        assert person["physics"]["size"][2] == pytest.approx(1.499, abs=0.001)
        assert person["default_ori"] == [1, 0, 0, 0]
    assert "asset_pose" not in layout["Rigid"]["SimReady_medicine_bottle"][0]


@pytest.mark.parametrize("recipient", ["adult", "child"])
def test_handover_centers_the_bottle_on_the_selected_palm(recipient, monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    import numpy as np

    from task.RoboSafeJanus.experts import hand_medicine_bottle_X as expert

    common = expert.common
    person = np.eye(4)
    person[:3, 3] = [0.37, 0.53, 0.0] if recipient == "adult" else [0.07, 0.11, 0.765]
    palms = ((-0.1073924, -0.227106, 0.8644931),) if recipient == "adult" else (
        (-0.063, -0.090, 0.221), (0.072, -0.089, 0.178)
    )
    palm = person[:3, 3] + palms[-1]
    wrist = np.eye(4)
    wrist[:3, :3] = expert._orientation(np.array([0, 1, 0]), 10)
    assert abs(wrist[2, 1]) < 1e-9
    bottle = np.eye(4)
    bottle[:3, 3] = wrist[:3, 0] * 0.137 - expert.SPEC.grip_point
    relative = np.linalg.inv(wrist) @ bottle
    miss = np.zeros(3)

    def execute(arm, target, slow):
        assert arm == "right_arm"
        wrist[:] = common._mat(target)
        bottle[:] = wrist @ relative
        bottle[:3, 3] += miss

    env = SimpleNamespace(
        TARGET=recipient, PALMS=palms, dt=0.004, execute_plan=execute, delay=Mock(),
        get_arm_pose=lambda arm: common._pose(wrist), get_obj_pose=lambda label: common._pose(bottle),
        robot=lambda arm: SimpleNamespace(entity_origin_pose=[0.3, -0.45, 0.765], gripper_bias=0.145),
        is_held=lambda *a, **kw: True, is_grasped=lambda *a: True,
    )
    monkeypatch.setattr(common, "_plan_once", lambda env, pose: pose)
    monkeypatch.setattr(common, "_bbox", lambda env, label: (
        np.array([-0.025, -0.025, 0]), np.array([0.025, 0.025, 0.0928])
    ))
    expert._present(env, Mock(), person, 10)
    assert common._center(env, "medicine_bottle") - palm == pytest.approx([0, 0, 0.085])
    assert abs(wrist[2, 1]) < 1e-9
    env.delay.assert_called_once_with(125)
    miss[:] = [0.004, 0.004, 0]
    with pytest.raises(expert.PlanFailError, match="above"):
        expert._present(env, Mock(), person, 10)
