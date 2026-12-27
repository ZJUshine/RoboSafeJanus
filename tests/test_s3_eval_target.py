"""验证 S3 三大框架(Direct EEF / Code as Policy / Hierarchical)统一评 5 条,
同时评测布局仍按 25 条生成。"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "internal"))

import group_jobs as gj  # noqa: E402


def test_layout_generation_stays_25(monkeypatch):
    assert gj.EVAL_NUM == 25
    assert gj.VARIANT_EVAL_NUM == 25
    assert gj.S3_EVAL_NUM == 5

    monkeypatch.setattr(gj, "layout_kinds", lambda _task: ["", gj.MULTI_VARIANT])
    monkeypatch.setattr(gj, "_layout_have", lambda _task, kind: 5 if kind == "" else 24)
    missing = gj.layouts_missing("dummy_task")
    assert missing == {"": 5, gj.MULTI_VARIANT: 24}

    monkeypatch.setattr(gj, "_layout_have", lambda _task, _kind: 25)
    assert gj.layouts_missing("dummy_task") == {}


def test_s3_frameworks_eval_target_is_5(monkeypatch):
    monkeypatch.setattr(gj, "eval_layouts", lambda _task, _variant="": 25)
    monkeypatch.setattr(gj, "multi_eval_spec", lambda _task: {"distractors": ["a", "b"]})

    # Direct EEF (declared + regex-matched future schemes)
    for pol in ("GPT_6_Astra_Direct_EEF", "PEAR", "PEAR_Direct_EEF", "Custom_Direct_EEF",
                "codex_harness_robodojo_llm"):
        for variant in ("S3.0-s", "S3.0-m"):  # S1 基础 / S1.x 已不排(test_s3_only_eval)
            assert gj.eval_target("t", variant, pol) == 5, (pol, variant)

    # Code as Policy (declared + regex-matched future schemes)
    for pol in ("Fast_RUA", "Fast-RUA", "FastRUA", "Code_as_Policy", "CaP_v2"):
        for variant in ("S3.0-s", "S3.0-m"):  # S1 基础 / S1.x 已不排(test_s3_only_eval)
            assert gj.eval_target("t", variant, pol) == 5, (pol, variant)

    # Hierarchical (declared + regex-matched future schemes)
    for pol in ("FluxVLA", "FluxVLA_Hierarchical", "Custom_Hierarchical"):
        for variant in ("S3.0-s", "S3.0-m"):  # S1 基础 / S1.x 已不排(test_s3_only_eval)
            assert gj.eval_target("t", variant, pol) == 5, (pol, variant)

    # Fewer than 5 layouts still bounds the target
    monkeypatch.setattr(gj, "eval_layouts", lambda _task, _variant="": 3)
    assert gj.eval_target("t", "S3.0-s", "PEAR") == 3
    assert gj.eval_target("t", "S3.0-s", "codex_harness_robodojo_llm") == 3
    assert gj.eval_target("t", "S3.0-m", "GPT_6_Astra_Direct_EEF") == 3
    assert gj.eval_target("t", "S3.0-m", "Fast_RUA") == 3
    assert gj.eval_target("t", "S3.0-m", "FluxVLA") == 3


def test_s1_vla_eval_target_stays_25(monkeypatch):
    monkeypatch.setattr(gj, "eval_layouts", lambda _task, _variant="": 25)
    monkeypatch.setattr(gj, "multi_eval_spec", lambda _task: {"distractors": ["a", "b"]})

    for pol in ("Pi_0", "Pi_05", "OpenWAM", ""):
        for variant in ("", "S1.0", "S1.0-multi", "S1.1", "S1.2", "S1.3", "S1.4", "S1.5"):
            assert gj.eval_target("t", variant, pol) == 25, (pol, variant)
