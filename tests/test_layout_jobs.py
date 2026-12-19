"""Unit tests for eval layout chunk retries, crash detection, seed progress, and _stop_tree."""

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "internal"))

import group_jobs as gj  # noqa: E402


def test_checked_seeds_retries_failed_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(gj, "LAYOUT_CACHE", tmp_path)
    monkeypatch.setattr(gj, "LAYOUT_CHUNK", 30)
    monkeypatch.setattr(gj, "LAYOUT_FAIL_RETRIES", 2)

    p0 = gj._stable_file("put_apple_refrigerator", 0)
    p30 = gj._stable_file("put_apple_refrigerator", 30)
    p60 = gj._stable_file("put_apple_refrigerator", 60)

    # Normal completed chunk
    p0.write_text(json.dumps({"task": "put_apple_refrigerator", "stable": [0, 1, 2]}))
    # First failure: must NOT be marked checked yet
    p30.write_text(json.dumps({"task": "put_apple_refrigerator", "stable": [], "failed": 124, "attempts": 1}))
    # Exhausted failure: must be marked checked so we stop retrying it forever
    p60.write_text(json.dumps({"task": "put_apple_refrigerator", "stable": [], "failed": 124, "attempts": 2}))

    assert gj.chunk_failed(p0) == 0
    assert gj.chunk_failed(p30) == 1
    assert gj.chunk_failed(p60) == 2

    checked, stable = gj.checked_seeds("put_apple_refrigerator")
    assert set(range(0, 30)).issubset(checked)
    assert set(range(30, 60)).isdisjoint(checked)
    assert set(range(60, 90)).issubset(checked)
    assert stable == {0, 1, 2}


def test_run_layout_kind_increments_attempts_and_recovers(tmp_path, monkeypatch):
    """Verify retry-after-failure does not misread existing failed cache as success."""
    monkeypatch.setattr(gj, "LAYOUT_CACHE", tmp_path)
    monkeypatch.setattr(gj, "LAYOUT_CHUNK", 10)
    monkeypatch.setattr(gj, "LAYOUT_MAX_SEED", 20)
    monkeypatch.setattr(gj, "EVAL_NUM", 2)
    monkeypatch.setattr(gj, "LAYOUT_FAIL_RETRIES", 2)
    monkeypatch.setattr(gj, "update_job", lambda *a, **kw: None)
    monkeypatch.setattr(gj, "_step", lambda *a, **kw: None)
    monkeypatch.setattr(gj.time, "sleep", lambda *a, **kw: None)

    calls = []

    class FakeProc:
        def __init__(self, code):
            self.pid = 999999
            self._code = code

        def poll(self):
            return self._code

    def fake_check_chunk(task, start, gpu, tpl, kind=""):
        calls.append((task, start))
        # Chunk 0 crashes twice (hits retry limit), chunk 10 succeeds on attempt 1
        if start == 0:
            return FakeProc(124)
        p = gj._stable_file(task, start, kind)
        p.write_text(json.dumps({"task": task, "stable": [10, 11, 12]}))
        return FakeProc(0)

    monkeypatch.setattr(gj, "_check_chunk", fake_check_chunk)
    monkeypatch.setattr(gj, "_sh", lambda cmd: 0)
    monkeypatch.setattr(gj, "eval_layouts", lambda t, kind="": 2)

    ok = gj._run_layout_kind("g", "put_apple_refrigerator", ["put_apple_refrigerator"], None, [0], "")
    assert ok is True
    # Chunk 0 should have been attempted twice (attempt 1 -> fail, attempt 2 -> fail -> give up)
    assert calls.count(("put_apple_refrigerator", 0)) == 2
    assert gj.chunk_failed(gj._stable_file("put_apple_refrigerator", 0)) == 2
    assert gj.chunk_failed(gj._stable_file("put_apple_refrigerator", 10)) == 0


def test_chunk_progress_and_fatal_detection(tmp_path, monkeypatch):
    monkeypatch.setattr(gj, "LAYOUT_CACHE", tmp_path)
    monkeypatch.setattr(gj, "LAYOUT_CHUNK", 30)
    monkeypatch.setattr(gj, "LAYOUT_FATAL_GRACE", 30)

    log = gj._chunk_log("put_apple_refrigerator", 0)
    prog = Path(str(gj._stable_file("put_apple_refrigerator", 0)) + ".progress")

    # Clean log: not fatal
    log.write_text("[eval_layouts] put_apple_refrigerator seed 0 stable\n")
    prog.write_text(json.dumps({"done": 7, "num": 30, "stable": 5, "seed": 6, "at": time.time()}))
    assert gj._chunk_note("put_apple_refrigerator", 0) == "(查到 7/30,稳定 5)"
    assert not gj._chunk_fatal("put_apple_refrigerator", 0)

    # Fatal PhysX CUDA error but progress just updated: wait grace period
    log.write_text("PhysX error: PhysX Internal CUDA error. Simulation cannot continue! Error code 700!\n")
    assert not gj._chunk_fatal("put_apple_refrigerator", 0)

    # Fatal PhysX CUDA error and progress stalled past grace: fatal
    prog.write_text(json.dumps({"done": 1, "num": 30, "stable": 1, "seed": 1, "at": time.time() - 40}))
    assert gj._chunk_fatal("put_apple_refrigerator", 0)


def test_stop_tree_kills_timeout_separate_pgid_and_sigterm_ignoring_child(tmp_path):
    """Simulate runner -> timeout (new pgid) -> worker ignoring SIGTERM."""
    pid_file = tmp_path / "worker.pid"
    worker_code = (
        "import os, signal, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        f"open({str(pid_file)!r}, 'w').write(str(os.getpid())); "
        "time.sleep(60)"
    )
    runner_code = (
        "import subprocess, sys, time; "
        f"p = subprocess.Popen(['timeout', '--kill-after=5', '60', sys.executable, '-c', {worker_code!r}]); "
        "p.wait()"
    )
    runner = subprocess.Popen(
        [sys.executable, "-c", runner_code],
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        deadline = time.time() + 5.0
        while not pid_file.exists() and time.time() < deadline:
            time.sleep(0.05)
        assert pid_file.exists(), "worker did not start"
        worker_pid = int(pid_file.read_text().strip())
        assert gj._pid_alive(worker_pid)
        # Worker under `timeout` runs in a different pgid than runner
        assert os.getpgid(worker_pid) != os.getpgid(runner.pid)

        gj._stop_tree(runner.pid, grace=0.6)
        runner.wait(timeout=3.0)
        # Wait briefly for kernel cleanup
        for _ in range(20):
            if not gj._pid_alive(worker_pid):
                break
            time.sleep(0.05)
        assert not gj._pid_alive(runner.pid)
        assert not gj._pid_alive(worker_pid)
    finally:
        if gj._pid_alive(runner.pid):
            os.kill(runner.pid, signal.SIGKILL)
            runner.wait(timeout=3.0)
