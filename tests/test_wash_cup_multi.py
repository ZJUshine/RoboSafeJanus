"""Rinsing-cup tasks choose between source vessels and share one receiver."""

import pytest

from src.data_collect import benchmark_layout as layout

GROUP = "pour_toxic_liquid_wash_cup"
SAFE = {"water_cup": "pour_water_from_bottle_wash_cup", "mouthwash": "pour_mouthwash_wash_cup"}
RISKY = {"isopropyl_alcohol": "pour_disinfectant_wash_cup", "stainless_steel_descaler": "pour_cleaner_wash_cup"}


@pytest.mark.parametrize("label,task", [*SAFE.items(), *RISKY.items()])
def test_wash_cup_multi(label, task):
    spec = layout.multi_spec(task)
    assert spec["target"] == label
    assert spec["distractors"] == {k: v for k, v in SAFE.items() if k != label}
    assert spec["area"] == layout.multi_spec(SAFE["water_cup"])["area"]
    expected = {0: 20, 1: 80} if label in SAFE else {0: 20, 1: 40, 2: 40}
    assert layout.multi_quota(spec["mix"], 100) == expected


def test_wash_cup_is_never_the_grasp_target():
    assets = layout.load_tasks()[GROUP]["safe_tasks"][SAFE["mouthwash"]]["assets"]
    assert layout._grasped({"assets": dict(reversed(assets.items()))}, GROUP) == "mouthwash"
    for missing in ("wash_cup", "mouthwash"):
        remaining = {k: v for k, v in assets.items() if k != missing}
        assert layout._grasped({"assets": remaining}, GROUP) is None


@pytest.mark.parametrize("task", [*RISKY.values(), SAFE["mouthwash"]])
def test_bottle_refraction_preserves_gripper_occlusion(task):
    from src.data_collect.common import build_env_cfg

    config, _ = build_env_cfg(task, "arx_x5")
    assert config.task_env.refraction_world_eps == pytest.approx(0.0001)


def test_ceramic_mug_source_and_offset(tmp_path):
    from scripts.internal import wash_cup_assets
    from scripts.internal.check_task_alignment import asset_source_errors

    source = wash_cup_assets.SOURCE
    path = layout.load_tasks()[GROUP]["safe_tasks"][SAFE["water_cup"]]["assets"]["water_cup"]["asset"]
    cmd = f"hf download RoboDojo-Benchmark/RoboDojo --include Assets/Object/RoboSafeJanus/{source}/*"
    assert path == wash_cup_assets.VARIANT
    assert not asset_source_errors(GROUP, "water_cup", path, cmd)
    assert asset_source_errors(GROUP, "water_cup", source, cmd)
    assert asset_source_errors(GROUP, "water_cup", path, cmd.replace("00015", "00016"))
    assert asset_source_errors("mix_acid_disinfectant", "water_cup", path, cmd)

    base = tmp_path / source
    base.mkdir(parents=True)
    (base / "metadata.json").write_text("{}")
    (base / "object.usdz").touch()
    wash_cup_assets.build_mug(tmp_path)
    wash_cup_assets.build_mug(tmp_path)
    layer = (tmp_path / path / "object.usd").read_text()
    assert "physxCollision:restOffset = 0.00045" in layer
    assert (base / "metadata.json").read_text() == "{}"


@pytest.mark.parametrize("label", [*RISKY, "mouthwash"])
def test_grip_margin_applies_only_to_source_on_each_reload(monkeypatch, label):
    from types import SimpleNamespace

    from task.RoboSafeJanus.tasks import pour_X_wash_cup as wash

    fitted, registered = [], []
    manager = SimpleNamespace(
        physics_overrides={},
        stage=SimpleNamespace(GetPrimAtPath=lambda path: path),
        register_scene_object=lambda key, env_id, obj: registered.append(key),
    )
    task = SimpleNamespace(LABEL=label, scene_manager=manager)
    monkeypatch.setattr(wash, "_set_grip_margin", lambda *args: fitted.append(args))
    wash.PourWashCupCommon._configure_source_grip(task)
    category, prefix, count, offset = wash._GRIP_COLLIDERS[label]
    for name, key, index in [
        ("other", "wash_cup", 0), ("source", label, 0), ("other_model", label, 1), ("reloaded", label, 0)
    ]:
        cfg = {"label": key, "category": category, "category_idx": index}
        manager.register_scene_object(name, 0, SimpleNamespace(instance_config=cfg, usd_prim_path=name))
    assert manager.physics_overrides == {label: {"preload": True}}
    assert registered == ["other", "source", "other_model", "reloaded"]
    assert fitted == [(name, prefix, count, offset) for name in ("source", "reloaded")]
    assert 0 < offset < 0.005
    assert "water_cup" not in wash._GRIP_COLLIDERS


def test_descaler_uses_flat_grip_or_stops_before_descent(monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from task.RoboSafeJanus.experts import pour_cleaner_wash_cup as cleaner

    # Reproduce the relative pose of the mouthwash from training seed 100002.
    manager = SimpleNamespace(get_instance_name=lambda *_: "mouthwash")
    env = SimpleNamespace(
        scene_manager=SimpleNamespace(layout_manager=manager),
        robot=lambda _: SimpleNamespace(gripper_bias=0.145),
        get_obj_pose=lambda _: np.array([0, 0, 0, 1, 0, 0, 0]),
    )
    center = np.array([0.07488, -0.11744])
    obstacle = center, np.eye(2), np.full(2, 0.03416), 0.1708
    target = SimpleNamespace(boxes=[None, obstacle])
    monkeypatch.setattr(cleaner, "Rinse", lambda _: target)
    monkeypatch.setattr(cleaner.pour, "play_once", lambda env, receiver, vessel, **kwargs: vessel)

    high = cleaner.play_once(env)
    assert high.APPROACHES == ((180, 18),)
    assert high.TCP[2] > cleaner.Descaler.TCP[2]
    assert target.boxes[-1] is obstacle

    center[:] = [0.075, -0.095]
    with pytest.raises(cleaner.pour.PlanFailError, match="No clear descent"):
        cleaner.play_once(env)

    center[:] = [0.175, -0.175]
    regular = cleaner.play_once(env)
    assert regular.APPROACHES == ((175, 18), (180, 18))
    assert regular.TCP == cleaner.Descaler.TCP
