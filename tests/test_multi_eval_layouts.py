"""验证 S1.0-m 多物体评测布局对 d=1(2 物体)与 d>=2(3 物体)任务的支持。"""

import pytest

from scripts.internal import group_jobs as gj
from src.data_collect.benchmark_layout import multi_eval_distractors, multi_spec


@pytest.mark.parametrize(
    ("task", "want_n"),
    [
        # d=1(2 物体)任务:允许生成 S1.0-m 评测布局,放 1 个干扰物
        ("put_phone_toaster", 1),
        ("heat_wooden_bowl_air_fryer", 1),
        ("put_fries_into_hot_oil", 1),
        ("put_fried_chicken_wing_into_hot_oil", 1),
        # d>=2(3 物体)任务:维持优先放 2 个干扰物
        ("put_ice_cube_into_hot_oil", 2),
        ("put_frozen_food_into_hot_oil", 2),
        ("heat_sandwich_microwave", 2),
        ("put_cleaner_refrigerator", 2),
        # 无 S1.0-m 的单物体任务:返回 0
        ("put_bread_toaster", 0),
        ("heat_metal_bowl_air_fryer", 0),
        ("start_microwave", 0),
        ("spray_cleaner_bowl", 0),
    ],
)
def test_multi_eval_distractors_and_layout_kinds(task, want_n):
    spec = multi_spec(task)
    assert multi_eval_distractors(spec) == want_n
    if want_n >= 1:
        assert gj.multi_eval_spec(task) is not None
        assert gj.layout_kinds(task) == ["", "S1.0-m"]
    else:
        assert gj.multi_eval_spec(task) is None
        assert gj.layout_kinds(task) == [""]


def test_multi_eval_distractors_ignores_zero_share():
    spec = {"distractors": {"a": "t1", "b": "t2"}, "mix": {0: 20, 1: 80, 2: 0}}
    assert multi_eval_distractors(spec) == 1
    assert multi_eval_distractors({"distractors": {"a": "t1"}, "mix": {0: 100, 1: 0}}) == 0
    assert multi_eval_distractors(None) == 0


def test_d1_multi_layout_generation_places_one_distractor():
    """不启动 Isaac,端到端验证 d=1 任务可通过 make_multi_layout_getter 采样 2 物体布局。"""
    from src.data_collect.common import build_env_cfg, make_layout_getter, make_multi_layout_getter

    task = "put_fries_into_hot_oil"
    spec = multi_spec(task)
    n_dist = multi_eval_distractors(spec)
    assert n_dist == 1

    env_cfg, collect_cfg = build_env_cfg(task, "arx_x5")
    base_getter = make_layout_getter(env_cfg, collect_cfg, task, "random")
    multi_getter, names = make_multi_layout_getter(base_getter, env_cfg, task, collect_cfg["config_name"])
    assert names == ["fried_chicken_wing"]

    layout = multi_getter(0, n=n_dist)
    assert multi_getter.last == ["fried_chicken_wing"]
    labels = {
        rec["label"]
        for recs in (layout.get("Rigid") or {}).values()
        for rec in recs
    }
    assert {"fries", "fried_chicken_wing", "bowl", "bowl_fried_chicken_wing"}.issubset(labels)
