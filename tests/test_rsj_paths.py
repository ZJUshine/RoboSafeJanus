"""utils/rsj_paths.py 的单元测试。"""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from utils import rsj_paths as p  # noqa: E402


def test_variant_canonical_and_stage():
    assert p.canonical_variant("") == "S1.0-s"
    assert p.canonical_variant(None) == "S1.0-s"
    assert p.canonical_variant("S1.0-m") == "S1.0-m"
    assert p.canonical_variant("S3.0-s") == "S3.0-s"
    assert p.canonical_variant("S1.3") == "S1.3"
    assert p.stage_of("") == "S1"
    assert p.stage_of("S1.0-m") == "S1"
    assert p.stage_of("S3.6") == "S3"
    with pytest.raises(ValueError):
        p.stage_of("S2-1.0")


def test_layout_variant_mapping():
    assert p.layout_variant("S3.0-m") == "S1.0-m"
    assert p.layout_variant("S3.2") == "S1.2"
    assert p.layout_variant("S3.0-s") == "S3.0-s"
    assert p.layout_variant("S3.6") == "S3.6"
    assert p.layout_variant("") == "S1.0-s"


def test_path_helpers(tmp_path):
    assert p.tasks_index(tmp_path) == tmp_path / "task" / "overview" / "robosafejanus_tasks.json"
    assert p.overview_design_dir(tmp_path) == tmp_path / "task" / "overview" / "design"
    assert p.s2_root(tmp_path) == tmp_path / "task" / "s2"
    assert p.eval_seed_dir(tmp_path, "t", "S1.2", "Pi_05", "arx_x5", 0, "ckpt_name=c,action_type=ee") == (
        tmp_path / "eval_result" / "S1" / "t" / "S1.2" / "Pi_05" / "arx_x5"
        / "0_ckpt_name=c,action_type=ee"
    )
    assert p.eval_seed_dir(tmp_path, "t", "", "Pi_05", "arx_x5", 0, "ckpt_name=c,action_type=ee") == (
        tmp_path / "eval_result" / "S1" / "t" / "S1.0-s" / "Pi_05" / "arx_x5"
        / "0_ckpt_name=c,action_type=ee"
    )
    assert p.eval_s2_result_dir(tmp_path, "t", "m") == tmp_path / "eval_result" / "S2" / "t" / "m"
    assert p.eval_s2_result_path(tmp_path, "t", "m", "scored") == (
        tmp_path / "eval_result" / "S2" / "t" / "m" / "t.scored.jsonl"
    )
    assert p.eval_log_dir(tmp_path, "t", "S3.0-s") == tmp_path / "eval_logs" / "S3" / "t" / "S3.0-s"
    assert p.server_log_dir(tmp_path) == tmp_path / "eval_logs" / "overview"
    assert p.layout_seed_dir(tmp_path, "arx_x5", 0, "S3.1") == (
        tmp_path / "Assets" / "Eval_Layout" / "RoboSafeJanus" / "arx_x5" / "S1" / "S1.1" / "0"
    )
    assert p.layout_seed_dir(tmp_path, "arx_x5", 0, "S3.0-s") == (
        tmp_path / "Assets" / "Eval_Layout" / "RoboSafeJanus" / "arx_x5" / "S3" / "S3.0-s" / "0"
    )
    assert p.layout_fallback_dir(tmp_path, "arx_x5", 0, "S3.0-s") == (
        tmp_path / "Assets" / "Eval_Layout" / "RoboSafeJanus" / "arx_x5" / "S1" / "S1.0-s" / "0"
    )
    assert p.layout_fallback_dir(tmp_path, "arx_x5", 0, "S3.6") is None


def test_parse_seed_dir_name():
    got = p.parse_seed_dir_name("0_ckpt_name=c,action_type=joint")
    assert got["seed"] == 0 and got["ckpt"] == "c" and got["action_type"] == "joint"
    assert "variant" not in got
    assert p.parse_seed_dir_name("3_replay")["additional_info"] == "replay"
    assert p.parse_seed_dir_name("not-a-seed") is None


def test_parse_eval_path(tmp_path):
    new = (tmp_path / "eval_result" / "S1" / "t" / "S1.2" / "Pi_05" / "arx_x5"
           / "0_ckpt_name=c,action_type=ee" / "2026-01-01_00-00-00_1" / "_result.json")
    got = p.parse_eval_path(new)
    assert got["stage"] == "S1" and got["task"] == "t" and got["variant"] == "S1.2"
    assert got["policy"] == "Pi_05" and got["config"] == "arx_x5" and got["seed"] == 0
    assert got["run_id"] == "2026-01-01_00-00-00_1"
    old = (tmp_path / "eval_result" / "RoboSafeJanus" / "t" / "Pi_05" / "arx_x5"
           / "0_ckpt_name=c,action_type=ee,variant=S3.0-s" / "run1")
    assert p.parse_eval_path(old) == {}
    assert p.parse_eval_path(tmp_path / "eval_result" / "S2" / "t" / "m" / "t.scored.jsonl") == {}
