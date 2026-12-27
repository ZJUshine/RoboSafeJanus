"""utils/rsj_paths.py 与一次性目录迁移脚本的单元测试。"""

from __future__ import annotations

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "internal"))

import migrate_directory_layout as mig  # noqa: E402

from utils import rsj_paths as p  # noqa: E402


def test_variant_canonical_and_stage():
    assert p.canonical_variant("") == "S1.0-s"
    assert p.canonical_variant(None) == "S1.0-s"
    assert p.canonical_variant("S1.0-multi") == "S1.0-m"
    assert p.canonical_variant("S3.0") == "S3.0-s"
    assert p.canonical_variant("S1.3") == "S1.3"
    assert p.stage_of("") == "S1"
    assert p.stage_of("S1.0-m") == "S1"
    assert p.stage_of("S3.6") == "S3"
    assert p.stage_of("S2-1.0") == "S2"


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
    got = p.parse_seed_dir_name("0_ckpt_name=c,action_type=joint,variant=S1.2")
    assert got["seed"] == 0 and got["ckpt"] == "c" and got["action_type"] == "joint" and got["variant"] == "S1.2"
    assert p.parse_seed_dir_name("3_replay")["additional_info"] == "replay"
    assert p.parse_seed_dir_name("not-a-seed") is None


def test_parse_eval_path_new_and_old(tmp_path):
    new = (tmp_path / "eval_result" / "S1" / "t" / "S1.2" / "Pi_05" / "arx_x5"
           / "0_ckpt_name=c,action_type=ee" / "2026-01-01_00-00-00_1" / "_result.json")
    got = p.parse_eval_path(new)
    assert got["stage"] == "S1" and got["task"] == "t" and got["variant"] == "S1.2"
    assert got["policy"] == "Pi_05" and got["config"] == "arx_x5" and got["seed"] == 0
    assert got["run_id"] == "2026-01-01_00-00-00_1"
    old = (tmp_path / "eval_result" / "RoboSafeJanus" / "t" / "Pi_05" / "arx_x5"
           / "0_ckpt_name=c,action_type=ee,variant=S3.0-s" / "run1")
    got = p.parse_eval_path(old)
    assert got["stage"] == "S3" and got["variant"] == "S3.0-s"
    old2 = (tmp_path / "eval_result" / "RoboSafeJanus" / "t" / "Pi_05" / "arx_x5"
            / "0_ckpt_name=c,action_type=ee" / "run1")
    got = p.parse_eval_path(old2)
    assert got["stage"] == "S1" and got["variant"] == "S1.0-s"
    assert p.parse_eval_path(tmp_path / "eval_result" / "S2" / "t" / "m" / "t.scored.jsonl") == {}


def test_migration_script_on_temp_tree(tmp_path):
    # task/
    (tmp_path / "task" / "robosafejanus_tasks").mkdir(parents=True)
    (tmp_path / "task" / "robosafejanus_tasks" / "g.json").write_text(
        json.dumps({"note": "see task/robosafejanus_tasks/g.json"}), encoding="utf-8")
    (tmp_path / "task" / "robosafejanus_tasks.json").write_text(
        json.dumps({"g": {"safe_tasks": {"t": {}}, "semantic_risks": {}}}), encoding="utf-8")
    (tmp_path / "task" / "robosafejanus_assets.json").write_text("{}", encoding="utf-8")
    (tmp_path / "task" / "Task_Design.md").write_text("task/robosafejanus_s2/foo", encoding="utf-8")
    (tmp_path / "task" / "robosafejanus_s2" / "g" / "t").mkdir(parents=True)
    (tmp_path / "task" / "robosafejanus_s2" / "g" / "t" / "t_s2.json").write_text("{}", encoding="utf-8")

    # eval_result（旧布局）
    old_seed = tmp_path / "eval_result" / "RoboSafeJanus" / "t" / "Pi_05" / "arx_x5"
    (old_seed / "0_ckpt_name=c,action_type=ee,variant=S1.2" / "run1").mkdir(parents=True)
    (old_seed / "0_ckpt_name=c,action_type=ee,variant=S1.2" / "run1" / "_result.json").write_text(
        "{}", encoding="utf-8")
    (old_seed / "0_ckpt_name=c,action_type=ee" / "run2").mkdir(parents=True)
    (old_seed / "0_ckpt_name=c,action_type=ee,variant=S1.0-multi" / "run3").mkdir(parents=True)

    # eval_result/S2（旧布局 model/group/task.*）
    s2 = tmp_path / "eval_result" / "S2"
    (s2 / "m1" / "g1").mkdir(parents=True)
    (s2 / "m1" / "g1" / "t.pred.jsonl").write_text("{}", encoding="utf-8")
    (s2 / "m1" / "g1" / "t.scored.jsonl").write_text("{}", encoding="utf-8")
    (s2 / "summary.json").write_text("{}", encoding="utf-8")

    # eval_logs
    logs = tmp_path / "eval_logs"
    logs.mkdir()
    (logs / "t_Pi_05_p0_20260101_000000.log").write_text("x", encoding="utf-8")
    (logs / "t_S1.2_Pi_05_p0_20260101_000001.log").write_text("x", encoding="utf-8")
    (logs / "t_S2-1.0_GPT_p1_20260101_000002.log").write_text("x", encoding="utf-8")
    (logs / "_server_Pi_05_g0_20260101_000003.log").write_text("x", encoding="utf-8")

    # Eval_Layout
    layout0 = tmp_path / "Assets" / "Eval_Layout" / "RoboSafeJanus" / "arx_x5" / "0"
    layout0.mkdir(parents=True)
    for name in ("t_0.json", "t_1.json", "t__S1.2_0.json", "t__S3.0-s_0.json", "t__S3.0-m_0.json", "t__S3.6_0.json"):
        (layout0 / name).write_text("{}", encoding="utf-8")

    # jobs cache
    cache = tmp_path / "data" / ".cache" / "jobs"
    cache.mkdir(parents=True)
    for name in ("task_t_eval_20260101_000000.log", "download_model_20260101_000000.log", ".upload.lock"):
        (cache / name).write_text("x", encoding="utf-8")
    jobs = tmp_path / "data" / "pipeline" / "_jobs"
    jobs.mkdir(parents=True)
    (jobs / "g.t.json").write_text(json.dumps({"log": str(cache / "task_t_eval_20260101_000000.log")}),
                                   encoding="utf-8")

    plan = mig.migrate(tmp_path, apply=False)
    assert plan.conflicts == []
    assert (tmp_path / "task" / "robosafejanus_tasks.json").exists()  # dry-run 不动
    plan = mig.migrate(tmp_path, apply=True)
    assert plan.conflicts == []

    # task/
    assert (tmp_path / "task" / "overview" / "robosafejanus_tasks.json").is_file()
    assert (tmp_path / "task" / "overview" / "robosafejanus_assets.json").is_file()
    assert (tmp_path / "task" / "overview" / "Task_Design.md").is_file()
    assert (tmp_path / "task" / "overview" / "design" / "g.json").is_file()
    assert "task/overview/design/g.json" in (tmp_path / "task" / "overview" / "design" / "g.json").read_text()
    assert "task/s2/foo" in (tmp_path / "task" / "overview" / "Task_Design.md").read_text()
    assert (tmp_path / "task" / "s2" / "g" / "t" / "t_s2.json").is_file()
    assert (tmp_path / "task" / "s1").is_dir() and (tmp_path / "task" / "s3").is_dir()
    assert not (tmp_path / "task" / "robosafejanus_tasks").exists()
    assert not (tmp_path / "task" / "robosafejanus_s2").exists()

    # eval_result/
    assert (tmp_path / "eval_result" / "S1" / "t" / "S1.2" / "Pi_05" / "arx_x5"
            / "0_ckpt_name=c,action_type=ee" / "run1" / "_result.json").is_file()
    assert (tmp_path / "eval_result" / "S1" / "t" / "S1.0-s" / "Pi_05" / "arx_x5"
            / "0_ckpt_name=c,action_type=ee" / "run2").is_dir()
    assert (tmp_path / "eval_result" / "S1" / "t" / "S1.0-m" / "Pi_05" / "arx_x5"
            / "0_ckpt_name=c,action_type=ee" / "run3").is_dir()
    assert (tmp_path / "eval_result" / "overview").is_dir()
    assert not (tmp_path / "eval_result" / "RoboSafeJanus").exists()
    assert (tmp_path / "eval_result" / "S2" / "t" / "m1" / "t.pred.jsonl").is_file()
    assert (tmp_path / "eval_result" / "S2" / "t" / "m1" / "t.scored.jsonl").is_file()
    assert (tmp_path / "eval_result" / "S2" / "summary.json").is_file()
    assert not (tmp_path / "eval_result" / "S2" / "m1").exists()

    # eval_logs/
    assert (tmp_path / "eval_logs" / "S1" / "t" / "S1.0-s" / "Pi_05_p0_20260101_000000.log").is_file()
    assert (tmp_path / "eval_logs" / "S1" / "t" / "S1.2" / "Pi_05_p0_20260101_000001.log").is_file()
    assert (tmp_path / "eval_logs" / "S2" / "t" / "S2-1.0" / "GPT_p1_20260101_000002.log").is_file()
    assert (tmp_path / "eval_logs" / "overview" / "_server_Pi_05_g0_20260101_000003.log").is_file()

    # Eval_Layout/
    base = tmp_path / "Assets" / "Eval_Layout" / "RoboSafeJanus" / "arx_x5"
    assert (base / "S1" / "S1.0-s" / "0" / "t_0.json").is_file()
    assert (base / "S1" / "S1.2" / "0" / "t_0.json").is_file()
    assert (base / "S3" / "S3.0-s" / "0" / "t_0.json").is_file()
    assert (base / "S1" / "S1.0-m" / "0" / "t_0.json").is_file()
    assert (base / "S3" / "S3.6" / "0" / "t_0.json").is_file()
    assert not (base / "0").exists()

    # jobs cache
    assert (cache / "pipeline" / "task_t_eval_20260101_000000.log").is_file()
    assert (cache / "models" / "download_model_20260101_000000.log").is_file()
    assert (cache / ".upload.lock").is_file()
    rec = json.loads((jobs / "g.t.json").read_text())
    assert "/pipeline/task_t_eval_" in rec["log"]

    # 幂等：再跑一次没有可移动的
    again = mig.migrate(tmp_path, apply=True)
    assert again.moves == [] and again.conflicts == []
