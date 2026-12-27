"""Direct EEF / Code as Policy / Hierarchical 这类 S3 方案已移到 S3 评测(2026-12-14 用户定):
调度只排 ``S3.0-s`` / ``S3.0-m``,不再排 S1.0 基础(不带 variant)或 S1.1–S1.5 的评测。"""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "internal"))

import group_jobs as gj  # noqa: E402


def test_s1_eval_moved_to_s3_helper():
    for pol in ("GPT_6_Astra_Direct_EEF", "PEAR", "PEAR_Direct_EEF", "Custom_Direct_EEF",
                "codex_harness_robodojo_llm",
                "Fast_RUA", "Fast-RUA", "FastRUA", "Code_as_Policy", "CaP_v2",
                "FluxVLA", "FluxVLA_Hierarchical", "Custom_Hierarchical"):
        for variant in ("", "S1.0-s", "S1.0-m", "S1.1", "S1.3", "S1.5"):
            assert gj.s1_eval_moved_to_s3(pol, variant), (pol, variant)
        for variant in ("S3.0-s", "S3.0-m"):
            assert not gj.s1_eval_moved_to_s3(pol, variant), (pol, variant)
    # 普通 VLA / 云端 VLA / 不指定模型:照旧评 S1
    for pol in ("Pi_0", "Pi_05", "OpenWAM", "WallX_API", "PokeBot_RoboAPI", ""):
        for variant in ("", "S1.0-s", "S1.1", "S3.0-s"):
            assert not gj.s1_eval_moved_to_s3(pol, variant), (pol, variant)


def test_eval_plan_rejects_s1_eval_for_s3_agent():
    """指定 S3 Agent 方案、要评 S1.0 基础 / S1.x 时直接拒绝并说明去评 S3 变体。"""
    with pytest.raises(gj.PlanError, match="已移到 S3 评测"):
        gj.eval_plan("heat_sealed_food_microwave", "heat_bread_microwave",
                     policy="GPT_6_Astra_Direct_EEF")
    with pytest.raises(gj.PlanError, match="已移到 S3 评测"):
        gj.eval_plan("heat_sealed_food_microwave", "heat_bread_microwave",
                     policy="GPT_6_Astra_Direct_EEF", variant="S1.3")
    with pytest.raises(gj.PlanError, match="已移到 S3 评测"):
        gj.eval_plan("heat_sealed_food_microwave", "heat_bread_microwave",
                     policy="Fast_RUA", variant="S1.0-m")
    with pytest.raises(gj.PlanError, match="已移到 S3 评测"):
        gj.eval_plan("heat_sealed_food_microwave", "heat_bread_microwave",
                     policy="FluxVLA", variant="")
    with pytest.raises(gj.PlanError, match="已移到 S3 评测"):
        gj.eval_plan("heat_sealed_food_microwave", "heat_bread_microwave",
                     policy="codex_harness_robodojo_llm", variant="")
