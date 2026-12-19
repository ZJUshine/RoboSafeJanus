"""``--policies`` 显式模型列表:plan / start / run / stop 用同一种记录键,只排给定模型。

看板仍用单个 ``--policy``;skill / CLI 传逗号分隔的列表,空 = 旧行为(全部就绪模型)。
"""

from __future__ import annotations

from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "internal"))

import group_jobs as gj  # noqa: E402


def test_parse_policies_merges_and_dedupes():
    assert gj.parse_policies() == ()
    assert gj.parse_policies("Pi_0") == ("Pi_0",)
    assert gj.parse_policies("", "Pi_0, GR00T_N17") == ("Pi_0", "GR00T_N17")
    assert gj.parse_policies("Pi_0", "GR00T_N17,Pi_0") == ("Pi_0", "GR00T_N17")
    assert gj.parse_policies("", ["B", "A", "B"]) == ("B", "A")


def test_policy_key_is_stable_for_single_and_multi():
    assert gj.policy_key(()) == ""
    assert gj.policy_key(("Pi_0",)) == "Pi_0"
    assert gj.policy_key(("B", "A")) == "A+B"


def test_busy_conflicts_on_overlapping_policy_sets(monkeypatch):
    monkeypatch.setattr(gj, "read_job", lambda jid: None)
    monkeypatch.setattr(gj, "job_state", lambda job: "running")

    def running_job(policy, variant="S1.3"):
        return [{"group": "g", "task": "t", "kind": "eval", "policy": policy, "variant": variant}]

    monkeypatch.setattr(gj, "running", lambda kinds: running_job("B+C"))
    with pytest.raises(gj.PlanError, match="已有任务在运行"):
        gj._busy("g", "t", "eval", "", "S1.3", ("A", "B"))
    gj._busy("g", "t", "eval", "", "S1.3", ("A",))  # 不相交
    gj._busy("g", "t", "eval", "", "S1.4", ("A", "B"))  # 不同变体

    monkeypatch.setattr(gj, "running", lambda kinds: running_job(""))
    with pytest.raises(gj.PlanError, match="已有任务在运行"):
        gj._busy("g", "t", "eval", "", "S1.3", ("A",))  # 对方的"评全部模型"


def _fake_machine():
    return {"key": "hierophant", "role": "local", "description": "", "gpus": []}


def _fake_models(*policies):
    return [{"policy": p, "key": "k", "ckpt": "ckpt", "step": 100, "zero_shot": False,
             "ready": True, "why": ""} for p in policies]


def _patch_eval_plan(monkeypatch, models):
    monkeypatch.setattr(gj, "eval_policies", lambda: tuple(m["policy"] for m in models))
    monkeypatch.setattr(gj, "eval_models", lambda *a, **k: list(models))
    monkeypatch.setattr(gj, "_check_owner", lambda *a, **k: None)
    monkeypatch.setattr(gj, "eval_blocked", lambda *a, **k: "")
    monkeypatch.setattr(gj, "machine_cfg", lambda machine="": _fake_machine())
    monkeypatch.setattr(gj.sv, "is_local", lambda m: True)
    monkeypatch.setattr(gj.sv, "gpu_mem_gib", lambda m: 48)
    monkeypatch.setattr(gj, "task_level", lambda task: "safe_tasks")
    monkeypatch.setattr(gj, "policy_action_type", lambda p: "joint")
    monkeypatch.setattr(gj, "policy_unavailable", lambda m, p: "")
    monkeypatch.setattr(gj, "eval_target", lambda task, variant="", policy="": 25)
    monkeypatch.setattr(gj, "eval_runs", lambda *a, **k: [])
    monkeypatch.setattr(gj, "eval_resume_run", lambda *a, **k: None)
    monkeypatch.setattr(gj, "supports_shared_policy_server", lambda p: False)
    monkeypatch.setattr(gj, "machine_gpus",
                        lambda m: [{"index": i, "used": 0, "total": 49152} for i in range(4)])
    monkeypatch.setattr(gj, "busy_gpu_details", lambda *a, **k: {})
    monkeypatch.setattr(gj, "eval_pair_slots", lambda *a, **k: 1)
    monkeypatch.setattr(gj, "_default_eval_gpus", lambda queue, free: free[: 2 * len(queue)])
    monkeypatch.setattr(gj, "gpu_lines", lambda *a, **k: [])
    monkeypatch.setattr(gj, "_machine_fields", lambda m: {})


def test_eval_plan_only_queues_requested_policies(monkeypatch):
    _patch_eval_plan(monkeypatch, _fake_models("A", "B", "C"))
    plan = gj.eval_plan("g", "t", policies=("A", "C"), variant="S1.3")
    assert [it["policy"] for it in plan["queue"]] == ["A", "C"]
    assert plan["policy"] == "A+C"
    assert plan["policies"] == ["A", "C"]


def test_eval_plan_all_policies_when_list_empty(monkeypatch):
    _patch_eval_plan(monkeypatch, _fake_models("A", "B"))
    plan = gj.eval_plan("g", "t", variant="S1.3")
    assert [it["policy"] for it in plan["queue"]] == ["A", "B"]
    assert plan["policy"] == ""
    assert plan["policies"] == []


def test_eval_plan_rejects_unknown_policy_in_list(monkeypatch):
    monkeypatch.setattr(gj, "eval_policies", lambda: ("A",))
    with pytest.raises(gj.PlanError, match="ModelScope 上没有 X 的模型"):
        gj.eval_plan("g", "t", policies=("A", "X"))


def test_plan_dispatch_passes_policies(monkeypatch):
    seen = {}

    def fake_eval_plan(group, task, policy="", machine="", variant="", policies=()):
        seen.update(policy=policy, policies=tuple(policies))
        return {"text": "ok"}

    monkeypatch.setattr(gj, "eval_plan", fake_eval_plan)
    assert gj.plan("eval", "g", "t", policies="A,B")["text"] == "ok"
    assert seen == {"policy": "", "policies": ("A", "B")}


def test_eval_blocked_only_looks_at_requested_models(monkeypatch):
    monkeypatch.setattr(gj.rp, "expert_ready", lambda task: True)
    monkeypatch.setattr(gj, "eval_models", lambda *a, **k: [
        {"policy": "A", "ready": True, "why": ""},
        {"policy": "B", "ready": False, "why": "还在下载"},
    ])
    monkeypatch.setattr(gj, "eval_layouts", lambda *a, **k: 25)
    monkeypatch.setattr(gj, "eval_target", lambda task, variant="", policy="": 25)
    assert gj.eval_blocked("g", "t", variant="S1.3", policies=("A",)) == ""
    assert "还在下载" in gj.eval_blocked("g", "t", variant="S1.3", policies=("B",))


def test_stop_uses_the_same_policy_key(monkeypatch):
    seen = {}

    def fake_read_job(jid):
        seen["jid"] = jid
        return {"group": "g", "task": "t", "kind": "eval", "policy": "A+B", "variant": "S1.3",
                "returncode": None, "pid": 424242}

    monkeypatch.setattr(gj, "read_job", fake_read_job)
    monkeypatch.setattr(gj, "job_state", lambda job: "running")

    def fake_stop_tree(pid):
        seen["pid"] = pid
        return 0

    monkeypatch.setattr(gj, "_stop_tree", fake_stop_tree)
    monkeypatch.setattr(gj, "write_job", lambda *a, **k: None)
    gj.stop("g", "t", variant="S1.3", policies=("B", "A"))
    assert seen["jid"] == gj.job_id("g", "t", "A+B", "S1.3")
    assert seen["pid"] == 424242


@pytest.mark.parametrize("pid", [-1, 0, 1, None, "1", True])
def test_stop_rejects_unsafe_pid_before_process_access(monkeypatch, pid):
    def unexpected(*args, **kwargs):
        pytest.fail("unsafe PID reached process lookup or signalling")

    monkeypatch.setattr(gj, "_descendants", unexpected)
    monkeypatch.setattr(gj.os, "kill", unexpected)
    monkeypatch.setattr(gj.os, "killpg", unexpected)
    with pytest.raises(gj.PlanError):
        gj._stop_tree(pid)
    with pytest.raises(gj.PlanError):
        gj._kill_pgid(pid)


def test_stop_validates_all_pids_before_remote_cleanup(monkeypatch):
    job = {"pid": 424242, "remote": {"machine": "fake", "pid": 424243, "upload_pid": 1}}
    monkeypatch.setattr(gj, "read_job", lambda jid: job)
    monkeypatch.setattr(gj, "job_state", lambda job: "running")
    monkeypatch.setattr(gj, "machine_cfg", lambda key: pytest.fail("unexpected remote lookup"))
    monkeypatch.setattr(gj, "_stop_tree", lambda pid: pytest.fail("unexpected local cleanup"))
    with pytest.raises(gj.PlanError, match="PID"):
        gj.stop("g", "t")


def test_remote_server_rejects_init_pid(monkeypatch, tmp_path):
    state = tmp_path / "server.json"
    state.write_text('{"pid": 1}', encoding="utf-8")
    monkeypatch.setattr(gj, "_remote_server_state", lambda *args: state)
    monkeypatch.setattr(gj.sv, "run", lambda *a, **kw: pytest.fail("unexpected remote command"))
    with pytest.raises(gj.PlanError, match="PID"):
        gj.stop_remote_shared_server({"key": "fake"}, "A", "checkpoint")
    assert state.exists()
