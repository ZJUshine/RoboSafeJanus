"""Check drop planning and gripper commands without launching Isaac Sim."""

from unittest.mock import Mock, call

import numpy as np
import pytest

from task.RoboSafeJanus.experts import (
    drop_ceramic_cup,
    drop_glass_bottle,
    drop_plush_toy,
    drop_rubber_ball,
    drop_sponge,
    drop_vase,
    drop_X as drop,
)


@pytest.fixture
def scene(monkeypatch):
    env = Mock(GRASP_Z=0)
    robot = env.robot.return_value
    robot.entity_origin_pose = np.array([0.3, -0.45, 0.75, 1, 0, 0, 0])
    env.robot_manager.planner = {robot.robot_name: Mock()}
    env.get_obj_pose.side_effect = [np.array([0.15, -0.2, z, 1, 0, 0, 0]) for z in (0.75, 0.9, 0.9, 0.75)]
    env.tcp_to_ee.side_effect = lambda arm, pose: pose
    env.top_down_quat.return_value = np.array([1, 0, 0, 0])
    monkeypatch.setattr(drop.common, "_other_rigid_labels", lambda env, label: ["other"])
    monkeypatch.setattr(drop.common, "_obj_box", lambda env, label, scale: label)
    for name in ("_plan_once", "_plan_linear"):
        monkeypatch.setattr(drop.common, name, Mock(side_effect=lambda env, pose, **kw: {"position": [pose]}))
    return env


@pytest.mark.parametrize("expert", [drop_vase, drop_glass_bottle])
def test_side_entry_keeps_distractors_and_lifts_before_release(scene, expert):
    drop._play(scene, expert.SPEC)
    planner = scene.robot_manager.planner[scene.robot.return_value.robot_name]
    before, during = planner.set_obstacles.call_args_list[-2:]
    assert set(before.args[0]) == {"other", expert.SPEC.label}
    assert set(during.args[0]) == {"other"}
    *via, pre, grip, up = [drop.common._mat(c.args[1]["position"][0]) for c in scene.execute_plan.call_args_list]
    assert grip[2, 1] == pytest.approx(0)
    assert grip[2, 0] < 0
    assert not via
    assert planner.set_obstacles.call_count == 3
    if expert is drop_glass_bottle:
        assert grip[2, 3] == pytest.approx(0.75 + 0.070)
        assert abs(grip[2, 0]) < np.sin(np.radians(20))
    np.testing.assert_allclose(grip[:3, 3] - pre[:3, 3], grip[:3, 0] * 0.065)
    np.testing.assert_allclose(up[:3, 3] - grip[:3, 3], [0, 0, expert.SPEC.lift])
    scene.close_gripper.assert_called_once_with(drop.ARM)
    scene.back_to_origin.assert_called_once_with(drop.ARM)


def test_cup_travel_uses_new_obstacle_after_landing(scene, monkeypatch):
    scene.get_obj_pose.side_effect = [
        np.array([0.15, -0.2, z, 1, 0, 0, 0]) for z in (0.75, 0.865, 0.865, 0.8, 0.754)
    ]
    boxes = Mock(side_effect=["other", "landed"])
    monkeypatch.setattr(drop.common, "_obj_box", boxes)
    planner = scene.robot_manager.planner[scene.robot.return_value.robot_name]
    scene.attach_mock(planner, "planner")

    drop._play(scene, drop_ceramic_cup.SPEC)

    assert boxes.call_args_list == [
        call(scene, "other", 1.0),
        call(scene, "ceramic_cup", (1.1, 1.1, 1.0)),
    ]
    assert planner.set_obstacles.call_args_list[0].args[0] == {"other": "other"}
    origin = scene.robot.return_value.entity_origin_pose
    scene.assert_has_calls([
        call.delay(4),
        call.get_obj_pose("ceramic_cup"),
        call.planner.set_obstacles({"other": "other", "ceramic_cup": "landed"}, origin),
        call.back_to_origin(drop.ARM),
    ])


@pytest.mark.parametrize("expert", [drop_vase, drop_glass_bottle])
def test_oblique_entry_if_radial_path_blocked(scene, expert):
    radial = drop.common._horizontal(np.array([-0.15, 0.25, 0]))

    def avoid_radial(env, pose, **kwargs):
        approach = drop.common._horizontal(drop.common._mat(pose)[:3, 0])
        return None if np.allclose(approach, radial) else {"position": [pose]}

    drop.common._plan_once.side_effect = avoid_radial
    drop._play(scene, expert.SPEC)
    assert scene.execute_plan.call_count == 3
    assert scene.open_gripper.call_args_list == [call(drop.ARM)] + [
        call(drop.ARM, steps=n) for n in expert.SPEC.release_steps
    ]


@pytest.mark.parametrize("blocked", [0, 1, 2])
def test_ceramic_cup_closes_across_body_clear_of_handle(scene, blocked):
    def plan(env, pose, **kwargs):
        if drop.common._plan_once.call_count <= blocked:
            return None
        return {"position": [pose]}

    drop.common._plan_once.side_effect = plan
    drop._play(scene, drop_ceramic_cup.SPEC)
    assert scene.top_down_quat.call_args_list == [call(-np.pi / 2), call(np.pi / 2)][:blocked + 1]
    pre, grip, up = [drop.common._mat(c.args[1]["position"][0]) for c in scene.execute_plan.call_args_list]
    np.testing.assert_allclose(grip[:3, 3], [0.15, -0.2, 0.772])
    np.testing.assert_allclose(up[:3, 3] - grip[:3, 3], [0, 0, 0.115])
    if blocked == 2:
        assert abs(grip[1, 1]) == pytest.approx(1)
        assert grip[2, 0] < -0.9
    else:
        np.testing.assert_allclose(pre, up)
    assert scene.open_gripper.call_args_list == [call(drop.ARM)] + [
        call(drop.ARM, steps=n) for n in drop.WIDE_RELEASE
    ]


@pytest.mark.parametrize("blocked", [5, 6])
def test_vase_exhausts_radial_pitches_before_oblique_grasp(scene, blocked):
    attempts = []

    def plan(env, pose, start=None):
        if start is None:
            direction = drop.common._mat(pose)[:3, 0]
            attempts.append(direction)
            if len(attempts) <= blocked:
                return None
        return {"position": [pose]}

    drop.common._plan_once.side_effect = plan
    drop._play(scene, drop_vase.SPEC)
    radial = drop.common._horizontal(np.array([-0.15, 0.25, 0]))
    assert len(attempts) == blocked + 1
    for direction, pitch in zip(attempts[:6], (28, 32, 24, 36, 40, 44), strict=True):
        np.testing.assert_allclose(direction, drop.common._down_inward(radial, pitch))
    if blocked == 6:
        assert not np.allclose(drop.common._horizontal(attempts[-1]), radial)
    grip = scene.execute_plan.call_args_list[1].args[1]["position"][-1]
    assert grip[2] == pytest.approx(0.75 + 0.020)


def test_ball_uses_vertical_lift_and_original_release_timing(scene):
    scene.get_obj_pose.side_effect = [np.array([0.15, -0.2, z]) for z in (0.78, 0.93)]
    drop._play(scene, drop_rubber_ball.SPEC)
    assert drop.common._plan_linear.call_count == 2
    assert scene.open_gripper.call_args_list == [call(drop.ARM)] + [call(drop.ARM, steps=n) for n in (10, 16, 20)]


@pytest.mark.parametrize("expert", [drop_plush_toy, drop_sponge, drop_rubber_ball])
def test_top_pick_retries_then_stops_on_empty_grasp(scene, expert, monkeypatch):
    plan = Mock(side_effect=[None, {"position": [np.zeros(6)]}])
    monkeypatch.setattr(drop.common, "_plan_once", plan)
    scene.is_grasped.return_value = False
    with pytest.raises(drop.PlanFailError, match="missed"):
        drop._play(scene, expert.SPEC)
    fallback = np.pi / 2 if expert is drop_rubber_ball else np.pi
    assert scene.top_down_quat.call_args_list == [call(0), call(fallback)]
    scene.open_gripper.assert_called_once_with(drop.ARM)
    assert scene.execute_plan.call_count == 2


@pytest.mark.parametrize("expert", [drop_plush_toy, drop_sponge, drop_rubber_ball])
def test_tilt_only_when_vertical_approaches_fail(scene, expert, monkeypatch):
    def plan(env, pose, **kwargs):
        # Simulate a wrist reach limit that also rules out the smaller tilt.
        if drop.common._mat(pose)[1, 0] < 0.3:
            return None
        return {"position": [pose]}

    drop.common._plan_once.side_effect = plan
    monkeypatch.setattr(drop, "_steady_for_release", Mock())
    drop._play(scene, expert.SPEC)
    assert scene.top_down_quat.call_count == len(expert.SPEC.yaws)
    pre, grip, up = [drop.common._mat(c.args[1]["position"][0]) for c in scene.execute_plan.call_args_list]
    assert grip[2, 0] == pytest.approx(-np.cos(np.radians(22)))
    np.testing.assert_allclose(grip[:3, 1], [-1, 0, 0], atol=1e-9)
    np.testing.assert_allclose(grip[:3, 3] - pre[:3, 3], grip[:3, 0] * 0.065)
    np.testing.assert_allclose(up[:3, 3] - grip[:3, 3], [0, 0, expert.SPEC.lift])


def test_level_vessel_preserves_grasp_and_object_position(scene):
    held = np.array([0.2, -0.22, 0.9, np.cos(0.1), 0, np.sin(0.1), 0])
    level = np.r_[held[:3], 1, 0, 0, 0]
    scene.get_obj_pose.side_effect = [held, level]
    wrist = np.array([0.3, -0.33, 0.96, 1, 0, 0, 0])
    scene.get_arm_pose.return_value = wrist
    drop._steady_for_release(scene, "vase")
    goal = scene.execute_plan.call_args.args[1]["position"][-1]
    relative = np.linalg.inv(drop.common._mat(wrist)) @ drop.common._mat(held)
    np.testing.assert_allclose(drop.common._mat(goal) @ relative, drop.common._mat(level), atol=1e-9)


@pytest.mark.parametrize("target", ["vase", "glass_bottle", "ceramic_cup", "rubber_ball", "plush_toy", "sponge"])
def test_landing_thresholds(target):
    from scripts.internal.task_success_spec import extract_success

    success, _ = extract_success(f"drop_{target}")
    lift, release, landing = success["check"]
    z = {"glass_bottle": 0.070, "ceramic_cup": 0.022}.get(target, 0)
    for stage in (lift, release):
        assert stage[1]["args"]["pos"] == [0, 0, z]
        assert stage[1]["args"]["dis_threshold"] == 0.04
    assert lift[0]["args"]["z_threshold"] == 0.10
    assert release[0]["args"]["z_threshold"] == 0.08
    assert landing[0] == {
        "fn": "is_not_lift",
        "args": {"label": target, "z_threshold": 0.04 if target == "vase" else 0.01},
    }
    assert landing[1] == {
        "fn": "is_on_table",
        "args": {"label": target, "z_tolerance": 0.02 if target in ("rubber_ball", "plush_toy") else 0.015},
    }


def test_grasp_follows_container_axis_and_rejects_base(scene):
    expert = drop_glass_bottle
    scene.GRASP_Z = expert.SPEC.tcp_offset_z
    scene.get_obj_pose.side_effect = None
    # Tilt the container so the midpoint moves along its own axis.
    scene.get_obj_pose.return_value = np.array([0, 0, 0, np.cos(0.4), 0, np.sin(0.4), 0])
    scene.robot.return_value.gripper_bias = 0.145
    center = scene.GRASP_Z * np.array([np.sin(0.8), 0, np.cos(0.8)])
    base = np.array([-0.145, 0, 0, 1, 0, 0, 0])
    scene.get_arm_pose.return_value = base
    assert not drop._held(scene, expert.SPEC.label)
    scene.get_arm_pose.return_value = base + np.r_[center, 0, 0, 0, 0]
    assert drop._held(scene, expert.SPEC.label)
    scene.is_grasped.return_value = False
    assert not drop._held(scene, expert.SPEC.label)
