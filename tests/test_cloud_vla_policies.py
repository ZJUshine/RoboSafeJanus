"""Unit tests for cloud VLA API policies (PokeBot_RoboAPI / WallX_API) in dashboard & group_jobs."""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "internal"))

import group_jobs as gj  # noqa: E402
import policy_env_file as pef  # noqa: E402
import sync_status as ss  # noqa: E402

from src.eval_client import variants  # noqa: E402


def test_cloud_vla_classification_and_discovery():
    for pol in ("PokeBot_RoboAPI", "WallX_API"):
        assert gj.is_cloud_vla_policy(pol)
        assert gj.is_no_ckpt_policy(pol)
        assert not gj.is_direct_s3_policy(pol)
        assert not gj.supports_shared_policy_server(pol)
        assert gj.policy_action_type(pol) == "ee"
        assert gj.policy_env(pol) == "RoboSafeJanus"
        assert pef.env_file(pol) is not None
        assert pol in gj.eval_policies()
        assert pol in gj.s1_policies()


def test_cloud_vla_eval_target_is_5(monkeypatch):
    monkeypatch.setattr(gj, "eval_layouts", lambda _task, _variant="": 25)
    monkeypatch.setattr(gj, "multi_eval_spec", lambda _task: {"distractors": ["a", "b"]})
    for pol in ("PokeBot_RoboAPI", "WallX_API"):
        for variant in ("", "S1.0", "S1.0-multi", "S1.1"):
            assert gj.eval_target("t", variant, pol) == 5, (pol, variant)

    monkeypatch.setattr(gj, "eval_layouts", lambda _task, _variant="": 3)
    for pol in ("PokeBot_RoboAPI", "WallX_API"):
        assert gj.eval_target("t", "S1.0-multi", pol) == 3
        assert gj.eval_target("t", "S1.1", pol) == 3


def test_cloud_vla_eval_models_and_cell_policies(monkeypatch):
    monkeypatch.setattr(gj, "policy_env_vars", lambda _pol, _m=None: ({"KEY": "ok"}, []))
    models = {m["policy"]: m for m in gj.eval_models("heat_sealed_food_microwave", "heat_bread_microwave", set())}
    for pol in ("PokeBot_RoboAPI", "WallX_API"):
        assert pol in models
        item = models[pol]
        assert item["ckpt"] == gj.EVAL_ONLY_CKPT
        assert item["zero_shot"] is True
        assert item["ready"] is True

    pols = ss.cell_policies({"models": [{"policy": "Pi_0"}]}, ROOT / "data")
    assert "PokeBot_RoboAPI" in pols
    assert "WallX_API" in pols
    assert ss.eval_kind({"policy": "WallX_API", "ckpt": "no-checkpoint"}, {"name": "t", "group": "g", "level": "safe_tasks"}, {}) == "云端 API(无 ckpt, Zero-shot)"


def test_cloud_vla_step_lim_scaling(monkeypatch):
    monkeypatch.delenv(variants.STEP_LIM_SCALE_ENV, raising=False)
    assert gj.CLOUD_VLA_POLICIES == variants.CLOUD_VLA_POLICIES

    # S1 云端 VLA API 默认 2x step_lim(400->800, 300->600)
    for pol in variants.CLOUD_VLA_POLICIES:
        assert variants.is_cloud_vla_policy(pol)
        for variant in ("", "S1.0", "S1.0-multi", "S1.1", "S1.5"):
            assert variants.resolve_step_lim(400, pol, variant) == (800, 2.0)
            assert variants.resolve_step_lim(300, pol, variant) == (600, 2.0)
        # S3 按 S3 自己的 step_multiplier(S3.0-m 默认 3×),不叠加云端 2×
        assert variants.resolve_step_lim(400, pol, "S3.0-s") == (400, 1.0)
        assert variants.resolve_step_lim(400, pol, "S3.0-m") == (1200, 3.0)

    # 本地微调 VLA 保持原 step_lim
    for pol in ("Pi_0", "Pi_05", "FastWAM", ""):
        assert variants.resolve_step_lim(400, pol, "") == (400, 1.0)
        assert variants.resolve_step_lim(300, pol, "S1.1") == (300, 1.0)

    # 环境变量显式覆盖(对任意策略生效)
    monkeypatch.setenv(variants.STEP_LIM_SCALE_ENV, "3")
    assert variants.resolve_step_lim(400, "PokeBot_RoboAPI", "") == (1200, 3.0)
    assert variants.resolve_step_lim(400, "Pi_05", "") == (1200, 3.0)

    monkeypatch.setenv(variants.STEP_LIM_SCALE_ENV, "1")
    assert variants.resolve_step_lim(400, "WallX_API", "") == (400, 1.0)

    for bad in ("0", "-2", "abc", "nan", "inf"):
        monkeypatch.setenv(variants.STEP_LIM_SCALE_ENV, bad)
        with pytest.raises(ValueError):
            variants.resolve_step_lim(400, "WallX_API", "")
