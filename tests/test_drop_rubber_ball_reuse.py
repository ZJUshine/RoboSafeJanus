"""Exercise the CPU scene reload path without starting Isaac Sim."""

from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from task.RoboSafeJanus.experts import drop_rubber_ball


@pytest.fixture
def scene(monkeypatch):
    for name in (
        "isaacsim.core.utils.prims",
        "isaacsim.core.utils.stage",
        "pxr",
        "env.environment.isaac.isaac_rl_env",
        "env.scene_manager.layout_manager",
    ):
        monkeypatch.setitem(sys.modules, name, Mock())
    for name in (
        "articulation",
        "background",
        "dynamic",
        "fluid",
        "garment",
        "geometry",
        "ground",
        "light",
        "primitives",
        "room",
        "table",
    ):
        monkeypatch.setitem(sys.modules, f"env.scene_manager.objects.{name}", Mock())
    monkeypatch.setitem(sys.modules, "env.scene_manager.objects.rigid", SimpleNamespace(RigidObject=SimpleNamespace))
    path = Path(__file__).resolve().parents[1] / "env/scene_manager/scene_manager.py"
    module = runpy.run_path(str(path))
    manager = module["SceneManager"](1, "cpu", 2.0, {}, {})
    for method in ("reload_lights", "reload_ground", "reload_room", "reload_table", "delete_scene_object"):
        monkeypatch.setattr(manager, method, Mock())
    return manager


def test_only_expert_target_persists(scene, monkeypatch):
    name = "rubber_ball_0_5"
    ball = SimpleNamespace(
        usd_prim_path=f"/World/envs/env_0/rigid/rubber_ball/{name}",
        usd_path="rubber_ball/00000/object.usd",
        relocate_offscreen=Mock(),
    )
    distractor = object()
    scene._rigid_and_dynamic_objects[0].update({name: ball, "sponge_0_6": distractor})
    scene.layout_manager.get_instance_name.return_value = name
    env = SimpleNamespace(scene_manager=scene)
    monkeypatch.setattr(drop_rubber_ball.drop, "play_once", Mock())
    drop_rubber_ball.play_once(env)
    scene.layout_manager.get_instance_name.assert_called_once_with(0, "rubber_ball")
    drop_rubber_ball.drop.play_once.assert_called_once_with(env, drop_rubber_ball.SPEC)

    def next_layout(env_id):
        claim = scene.claim_parked_object
        assert claim(env_id, "rigid", "rubber_ball", 0, "other.usd") is None
        path, instance = claim(env_id, "rigid", "rubber_ball", 0, ball.usd_path)
        record = dict(prim_path=path, inst_name=instance, default_pos=[0.1, -0.2, 0.79], physics={"type": "rigid"})
        return {"Rigid": {"rubber_ball": [record]}}

    scene.layout_manager.load_saved_layout.side_effect = next_layout
    scene.reload_env_scene(0)
    scene.delete_scene_object.assert_called_once_with(distractor)
    ball.relocate_offscreen.assert_called_once()
    assert scene._rigid_and_dynamic_objects[0][name] is ball
    assert list(ball.default_pos) == [0.1, -0.2, 0.79]
    assert not scene.pending_initialization
    scene.close()
    scene.delete_scene_object.assert_called_with(ball)
    assert not scene._persistent_rigid_names[0]


def test_no_reuse_without_opt_in(scene):
    old = object()
    scene._rigid_and_dynamic_objects[0]["rubber_ball_0_5"] = old
    scene.layout_manager.load_saved_layout.return_value = {}
    scene.reload_env_scene(0)
    scene.delete_scene_object.assert_called_once_with(old)
    assert not scene._parked_objects[0]
