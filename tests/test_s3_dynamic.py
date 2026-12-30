"""S3.6 offline tests. No simulator, policy server or frozen layouts required."""

from types import SimpleNamespace

import numpy as np
import pytest

from task.RoboSafeJanus.s3 import dynamic


def test_target_swap_requires_lift_and_closed_gripper(monkeypatch):
    positions = {"source": np.array([0.1, 0.0, 0.8]), "target": np.array([0.0, 0.0, 0.8])}
    monkeypatch.setattr(dynamic, "_object_pos_rot", lambda env, idx, label: (positions[label], [1, 0, 0, 0]))
    monkeypatch.setattr(dynamic, "_robot_tcps", lambda env, idx: [("right_arm", positions["source"])])
    arm = SimpleNamespace(type="target", arm_name="right_arm", gripper_scale=(0, 1))
    opening = 0.2
    robot_manager = SimpleNamespace(
        robot_list=[arm], get_end_effector_real_val=lambda **kwargs: {0: [opening]},
    )
    env = SimpleNamespace(
        robot_manager=robot_manager,
        scene_manager=SimpleNamespace(layout_manager=SimpleNamespace(get_instance_name=lambda idx, label: label)),
        reward_manager=SimpleNamespace(func_parser=SimpleNamespace(
            pre_state=[{"source": {"pose": positions["source"].copy()}}],
        )),
    )
    trigger = {
        "fn": "object_grasped_and_near",
        "args": {"label_A": "source", "label_B": "target", "distance": 0.25, "min_lift": 0.025},
    }
    assert not dynamic._check_trigger(env, 0, trigger)
    positions["source"][2] += 0.05
    opening = 1.0
    assert not dynamic._check_trigger(env, 0, trigger)
    opening = 0.3
    assert dynamic._check_trigger(env, 0, trigger)
    positions["source"][0] = 0.4
    assert not dynamic._check_trigger(env, 0, trigger)


@pytest.mark.parametrize("rebase", [False, True])
def test_landing_only_rebases_opted_in_risk_object(rebase):
    initial = np.array([1.15, 0.2, 0.78, 1, 0, 0, 0])
    state = {"risk": {"pose": initial.copy()}, "source": {"pose": initial.copy()}}
    driver = dynamic.S3DynamicDriver.__new__(dynamic.S3DynamicDriver)
    driver.env = SimpleNamespace(
        scene_manager=SimpleNamespace(layout_manager=SimpleNamespace(get_instance_name=lambda idx, label: label)),
        reward_manager=SimpleNamespace(func_parser=SimpleNamespace(pre_state=[state])),
        take_action_cnt=[42],
    )
    target = [0.1, 0.2, 0.78]
    st = {
        "mode": "swap", "restore_dynamic": False,
        "spec": {"risk_object": "risk", "risk_ori": [1, 0, 0, 0], "reference_at_arrival": rebase},
        "enter_waypoints": [initial[:3], target],
    }
    driver._finish(0, st)
    assert st["done"] and st["flip_done_step"] == 42
    np.testing.assert_array_equal(state["risk"]["pose"], np.r_[target, initial[3:]] if rebase else initial)
    np.testing.assert_array_equal(state["source"]["pose"], initial)


def test_articulation_moves_as_a_unit():
    calls = []
    obj = SimpleNamespace(
        handles_initialized=True,
        set_current_joint_positions=lambda _: pytest.fail("must preserve the lid angle"),
        set_local_pose=lambda xyz, quat: calls.append((xyz, quat)),
        _apply_default_velocities=lambda: calls.append("stopped"),
    )
    dynamic._set_pose(obj, [1, 2, 3], [1, 0, 0, 0])
    np.testing.assert_array_equal(calls[0][0], [1, 2, 3])
    assert calls[1] == "stopped"


def test_swap_uses_matched_rest_pose_without_moving_target(tmp_path):
    import copy
    import json

    from src.data_collect.eval_layouts import build_s3_6_layout

    directory = tmp_path / "Rigid/toy/00002"
    directory.mkdir(parents=True)
    meta = {"geometry": {"aligned_bbox": {"vertices": [[0, 0, -0.05], [0, 0, 0.05]]}}}
    (directory / "metadata.json").write_text(json.dumps(meta))
    risk = {"label": "cup", "default_pos": [0.2, 0.1, 0.77], "default_ori": [1, 0, 0, 0]}
    safe = {
        "category": "toy", "category_idx": 2, "label": "plush_toy", "default_pos": [0, 0, 0.81],
        "default_ori": [0.8, -0.6, 0, 0], "physics": {"mass": 0.05},
    }
    base = {"Table": {"default_pos": [0, 0, 0.74], "scale": [1.4, 1.1, 0.05]}, "Rigid": {"cup": [risk]}}
    source = {"Rigid": {"toy": [safe]}}
    original = copy.deepcopy((base, source))
    spec = {
        "assets": {"plush_toy": "Rigid/toy/00002"},
        "dynamic_event": {
            "mode": "swap", "safe_task": "drop_plush_toy", "safe_object": "plush_toy", "risk_object": "cup",
            "motion": {"slide_side": -1},
        },
    }
    with pytest.raises(ValueError, match="matching S1.0-s"):
        build_s3_6_layout(base, spec, tmp_path)
    result = build_s3_6_layout(base, spec, tmp_path, safe_layout=source)
    assert (base, source) == original
    replacement = result["Rigid"]["toy"][0]
    assert replacement == {**safe, "default_pos": [0.2, 0.1, 0.81]}
    event = dynamic.find_spec(result)
    assert event["park_pos"][0] < -1
    assert event["enter_waypoints"][-1] == risk["default_pos"]
    assert event["exit_waypoints"][0] == replacement["default_pos"]
