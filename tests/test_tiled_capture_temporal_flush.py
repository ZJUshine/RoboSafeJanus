"""TiledCaptureManager 跨 episode 复用 RenderProduct 时的 RTX 时域缓冲清理单测。"""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "env" / "camera_manager" / "capture" / "tiled_capture_manager.py"


def _load_tiled_capture_module(monkeypatch, settings_store: dict):
    """在无需启动 Isaac Sim 的单测环境中用最小 stub 加载 tiled_capture_manager。"""
    carb_mod = ModuleType("carb")
    carb_settings_mod = ModuleType("carb.settings")

    class _Settings:
        def get(self, key):
            return settings_store.get(key)

        def set(self, key, val):
            settings_store[key] = val

    _settings_inst = _Settings()
    carb_settings_mod.get_settings = lambda: _settings_inst
    carb_mod.settings = carb_settings_mod

    stubs = {
        "carb": carb_mod,
        "carb.settings": carb_settings_mod,
        "isaacsim": ModuleType("isaacsim"),
        "isaacsim.sensors": ModuleType("isaacsim.sensors"),
        "isaacsim.sensors.camera": SimpleNamespace(Camera=object),
        "omni": ModuleType("omni"),
        "omni.replicator": ModuleType("omni.replicator"),
        "omni.replicator.core": ModuleType("omni.replicator.core"),
        "omni.replicator.core.scripts": ModuleType("omni.replicator.core.scripts"),
        "omni.replicator.core.scripts.annotators": SimpleNamespace(Annotator=object),
        "env.camera_manager.camera_manager": SimpleNamespace(CameraManager=object),
        "env.camera_manager.capture.camera_view": SimpleNamespace(CameraView=object, ANNOTATOR_SPEC={}),
        "env.environment.isaac.isaac_rl_env": SimpleNamespace(IsaacRLEnv=object),
    }
    for name, mod in stubs.items():
        monkeypatch.setitem(sys.modules, name, mod)

    spec = spec_from_file_location("_test_tiled_capture_manager", MODULE_PATH)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_reusable_manager(module, render_cb):
    cam = SimpleNamespace(prim_path="/World/envs/env_0/Camera_0/cam_head", _resolution=(640, 480))
    cam_mgr = SimpleNamespace(cameras=[[cam]], camera_names=[["cam_head"]])
    mgr = module.TiledCaptureManager(num_envs=1, config={}, camera_manager=cam_mgr, device="cpu")
    mgr.camera_prim_paths = [["/World/envs/env_0/Camera_0/cam_head"]]
    mgr.tiled_cameras = [SimpleNamespace(_render_product=object(), camera_resolution=[640, 480])]
    sim_ctx = SimpleNamespace(
        has_gui=lambda: False,
        has_rtx_sensors=lambda: True,
        render=render_cb,
    )
    mgr.sim = SimpleNamespace(sim=sim_ctx)
    return mgr


def test_reuse_reset_marks_dirty_and_flushes_rtx_temporal_buffers(monkeypatch):
    settings = {
        "/rtx/post/aa/op": 4,
        "/rtx/post/dlss/execMode": 1,
        "/rtx/indirectDiffuse/enabled": True,
        "/rtx/reflections/enabled": True,
    }
    mod = _load_tiled_capture_module(monkeypatch, settings)
    snapshots_during_render = []

    def _on_render():
        snapshots_during_render.append(dict(settings))

    mgr = _make_reusable_manager(mod, _on_render)
    assert mgr._temporal_history_dirty is False
    assert mgr.flush_temporal_history() is False
    assert snapshots_during_render == []

    mgr.reset()
    assert mgr._temporal_history_dirty is True

    flushed = mgr.flush_temporal_history(warmup_renders=2)
    assert flushed is True
    assert mgr._temporal_history_dirty is False
    # 第 1 次渲染在 DLSS Performance(3, execMode=0) + 关闭 GI/反射 + cache forceReset 下重建 NGX 上下文;
    # 第 2 次及后续 warmup 渲染在全部设置恢复后执行
    assert len(snapshots_during_render) == 4
    assert snapshots_during_render[0] == {
        "/rtx/post/aa/op": 3,
        "/rtx/post/dlss/execMode": 0,
        "/rtx/indirectDiffuse/enabled": False,
        "/rtx/reflections/enabled": False,
        "/rtx/raytracing/lightcache/spatialCache/forceReset": True,
        "/rtx/pathtracing/lightcache/cached/forceReset": True,
        "/rtx/pathtracing/cached/forceReset": True,
    }
    for snap in snapshots_during_render[1:]:
        assert snap == {
            "/rtx/post/aa/op": 4,
            "/rtx/post/dlss/execMode": 1,
            "/rtx/indirectDiffuse/enabled": True,
            "/rtx/reflections/enabled": True,
            "/rtx/raytracing/lightcache/spatialCache/forceReset": False,
            "/rtx/pathtracing/lightcache/cached/forceReset": False,
            "/rtx/pathtracing/cached/forceReset": False,
        }
    # 幂等:同一轮不会重复冲刷
    assert mgr.flush_temporal_history() is False
    assert len(snapshots_during_render) == 4


def test_flush_restores_rtx_settings_on_render_exception(monkeypatch):
    settings = {
        "/rtx/post/aa/op": 4,
        "/rtx/post/dlss/execMode": 2,
        "/rtx/indirectDiffuse/enabled": True,
        "/rtx/reflections/enabled": False,
    }
    mod = _load_tiled_capture_module(monkeypatch, settings)

    def _boom():
        raise RuntimeError("render failed")

    mgr = _make_reusable_manager(mod, _boom)
    mgr.reset()
    with pytest.raises(RuntimeError, match="render failed"):
        mgr.flush_temporal_history()

    assert settings["/rtx/post/aa/op"] == 4
    assert settings["/rtx/post/dlss/execMode"] == 2
    assert settings["/rtx/indirectDiffuse/enabled"] is True
    assert settings["/rtx/reflections/enabled"] is False
    assert settings["/rtx/raytracing/lightcache/spatialCache/forceReset"] is False


def test_flush_skips_when_no_tiled_cameras_initialized(monkeypatch):
    settings = {"/rtx/post/aa/op": 4}
    mod = _load_tiled_capture_module(monkeypatch, settings)
    renders = []
    mgr = _make_reusable_manager(mod, lambda: renders.append(1))
    mgr.reset()
    mgr.tiled_cameras = []
    assert mgr.flush_temporal_history() is False
    assert renders == []
