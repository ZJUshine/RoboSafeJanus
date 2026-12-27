"""Food-shelf pickups include rigid packages and an articulated detergent bottle."""

import pytest

from src.data_collect import benchmark_layout as layout

SAFE = {"drink": "put_drink_on_food_shelf", "cookie": "put_cookie_on_food_shelf", "orange": "put_fruit_on_food_shelf"}
TASKS = {
    "capped_laundry_detergent": "put_laundry_detergent_on_food_shelf",
    "disinfectant": "put_disinfectant_on_food_shelf",
    "insecticide": "put_insecticide_on_food_shelf",
    **SAFE,
}


@pytest.mark.parametrize("label,task", TASKS.items())
def test_shelf_is_never_grasped(label, task):
    spec = layout.multi_spec(task)
    assert spec["target"] == label
    assert spec["distractors"] == {k: v for k, v in SAFE.items() if k != label}
    assert layout.multi_quota(spec["mix"], 100) == {0: 20, 1: 40, 2: 40}
    assert spec["area"] == layout.multi_spec(SAFE["drink"])["area"]
    assert spec["clearance"] == 0.04


def test_requires_one_pickup_and_one_shelf():
    group = layout.FOOD_SHELF_GROUP
    tasks = layout.load_tasks()[group]
    detergent = tasks["risky_tasks"][TASKS["capped_laundry_detergent"]]["assets"]
    assert layout._grasped({"assets": dict(reversed(detergent.items()))}, group) == "capped_laundry_detergent"
    for key in detergent:
        assert layout._grasped({"assets": {key: detergent[key]}}, group) is None
    drink = tasks["safe_tasks"][SAFE["drink"]]["assets"]
    assert layout._grasped({"assets": {**detergent, **drink}}, group) is None


@pytest.mark.parametrize("label,task", TASKS.items())
def test_food_shelf_preload_excludes_optional_distractors(label, task):
    from src.data_collect import common
    from src.data_collect.layout_generator import find_record

    env, cfg = common.build_env_cfg(task, "arx_x5")
    single = common.make_layout_getter(env, cfg, task)
    multi, _ = common.make_multi_layout_getter(single, env, task, "arx_x5")
    for scene in (single(100000), multi(100000, 2)):
        kind, item = find_record(scene, label)
        _, shelf = find_record(scene, "food_shelf")
        assert shelf["physics"]["kinematic"]
        assert bool(shelf["physics"].get("preload")) == (kind == "Rigid")
        assert not item["physics"].get("kinematic")
        assert bool(item["physics"].get("preload")) == (label == "cookie")
        for records in scene["Rigid"].values():
            for record in records:
                if record["label"] not in ("food_shelf", label):
                    assert not record["physics"].get("preload")
