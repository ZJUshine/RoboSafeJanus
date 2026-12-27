"""Unit tests for shared multi-client Policy Server integration in group_jobs."""

from __future__ import annotations

import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "internal"))

import group_jobs as gj  # noqa: E402


class SharedPolicyServerTests(unittest.TestCase):
    def test_supports_shared_policy_server(self):
        for policy in ("Pi_0", "Pi_05", "FastWAM", "OpenWAM", "GR00T_N17", "LingBot_VLA"):
            self.assertTrue(gj.supports_shared_policy_server(policy), policy)
        self.assertFalse(gj.supports_shared_policy_server("LingBot_VA"))
        self.assertFalse(gj.supports_shared_policy_server("GPT_6_Astra_Direct_EEF"))

    def test_eval_client_cmd_keeps_policy_dir_and_variant(self):
        item = {"policy": "OpenWAM", "ckpt": "demo_ckpt"}
        cmd = gj._eval_client_cmd(item, "heat_bread_microwave", 3, 25, "S1.1", 19001, "127.0.0.1", traj=True)
        self.assertEqual(cmd[:3], ["bash", "scripts/robosafejanus.sh", "client"])
        self.assertIn("XPolicyLab/policy/OpenWAM", cmd)
        self.assertIn("--policy-port", cmd)
        self.assertIn("19001", cmd)
        self.assertIn("--env-gpu", cmd)
        self.assertIn("3", cmd)
        self.assertIn("--variant", cmd)
        self.assertIn("S1.1", cmd)
        self.assertIn("--save-traj", cmd)

    def test_acquire_reuse_and_refcounted_release(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            srv_dir = tmp_path / "policy_servers"
            log_dir = tmp_path / "eval_logs"
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            port = sock.getsockname()[1]
            sleep_proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                                          start_new_session=True)
            try:
                with (patch.object(gj, "SHARED_SERVER_DIR", srv_dir),
                      patch.object(gj, "EVAL_LOGS", log_dir),
                      patch.object(gj, "_free_tcp_port", return_value=port),
                      patch.object(gj.subprocess, "Popen", return_value=sleep_proc) as popen_mock,
                      patch.object(gj.subprocess, "call", return_value=0)):
                    item = {"policy": "OpenWAM", "ckpt": "shared_ckpt"}
                    first = gj._acquire_shared_server(item, "heat_bread_microwave", 2, client_pid=1001)
                    self.assertFalse(first["reused"])
                    self.assertEqual(first["port"], port)
                    self.assertEqual(first["gpu"], 2)
                    self.assertEqual(popen_mock.call_count, 1)

                    with patch.object(gj, "_pid_alive", side_effect=lambda p: p in (sleep_proc.pid, 1001, 1002)):
                        second = gj._acquire_shared_server(item, "heat_egg_microwave", 4, client_pid=1002)
                        self.assertTrue(second["reused"])
                        self.assertEqual(second["port"], port)
                        self.assertEqual(second["gpu"], 2)
                        self.assertEqual(second["clients"], [1001, 1002])
                        self.assertEqual(popen_mock.call_count, 1)

                        # Releasing first client keeps server alive for second client.
                        gj._release_shared_server(first["key"], client_pid=1001)
                        state_file = srv_dir / f"{first['key']}.json"
                        self.assertTrue(state_file.is_file())
                        self.assertEqual(json.loads(state_file.read_text(encoding="utf-8"))["clients"], [1002])
                        self.assertIsNone(sleep_proc.poll())

                    # Releasing last client kills server and cleans up state file.
                    gj._release_shared_server(first["key"], client_pid=1002)
                    self.assertFalse((srv_dir / f"{first['key']}.json").exists())
                    self.assertIsNotNone(sleep_proc.wait(timeout=5))
            finally:
                sock.close()
                if sleep_proc.poll() is None:
                    sleep_proc.kill()
                    sleep_proc.wait(timeout=5)

    def test_default_eval_gpus_prefers_shared_server_gpu(self):
        # Single reused model: [shared_gpu, first_free_sim_gpu]
        self.assertEqual(
            gj._default_eval_gpus([{"policy": "Pi_0", "shared_gpu": 3}], [5, 6, 7]),
            [3, 5],
        )
        # Mixed queue: reused model takes (3, 5), new model takes (6, 7)
        self.assertEqual(
            gj._default_eval_gpus(
                [{"policy": "Pi_0", "shared_gpu": 3}, {"policy": "Pi_05"}],
                [5, 6, 7],
            ),
            [3, 5, 6, 7],
        )
        # Reused model prefers a different sim GPU over shared_gpu when available
        self.assertEqual(
            gj._default_eval_gpus([{"policy": "Pi_0", "shared_gpu": 3}], [3, 5]),
            [3, 5],
        )
        # No reused model: keeps original 2 GPUs per item behavior
        self.assertEqual(
            gj._default_eval_gpus([{"policy": "Pi_0"}], [3, 4, 5]),
            [3, 4],
        )

    def test_eval_sim_pairs_parses_sim_only_and_compat_pair(self):
        # Standard sim-only input: each GPU is a sim card (-1, sim_gpu)
        pairs, counts = gj._eval_sim_pairs("4", [{"policy": "Pi_0", "shared_gpu": 3}])
        self.assertEqual(pairs, [(-1, 4)])
        self.assertEqual(counts, {(-1, 4): 1})

        # Backward-compat: single model with policy_gpu,sim_gpu takes sim_gpu
        pairs, counts = gj._eval_sim_pairs("3,5", [{"policy": "Pi_0", "shared_gpu": 3}])
        self.assertEqual(pairs, [(-1, 5)])
        self.assertEqual(counts, {(-1, 5): 1})

        # Multiple sim GPUs for multi-model or repeated sim slots
        pairs, counts = gj._eval_sim_pairs("4,5,4", [{"policy": "Pi_0", "shared_gpu": 3}])
        self.assertEqual(pairs, [(-1, 4), (-1, 5)])
        self.assertEqual(counts, {(-1, 4): 2, (-1, 5): 1})

    def test_manual_policy_server_survives_client_release_until_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            srv_dir = tmp_path / "policy_servers"
            log_dir = tmp_path / "eval_logs"
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.bind(("127.0.0.1", 0))
            sock.listen(1)
            port = sock.getsockname()[1]
            sleep_proc = subprocess.Popen(
                [sys.executable, "-c", "import time; time.sleep(60)"],
                start_new_session=True,
            )
            try:
                plan_stub = {"kind": "policy_server", "nothing": False, "text": "ok"}
                with (patch.object(gj, "SHARED_SERVER_DIR", srv_dir),
                      patch.object(gj, "EVAL_LOGS", log_dir),
                      patch.object(gj, "policy_server_plan", return_value=plan_stub),
                      patch.object(gj, "_free_tcp_port", return_value=port),
                      patch.object(gj.subprocess, "Popen", return_value=sleep_proc)):
                    started = gj.start_policy_server("Pi_0", "manual_ckpt", "3", "heat_bread_microwave")
                    self.assertTrue(started["manual"])
                    self.assertEqual(started["gpu"], 3)
                    self.assertEqual(started["port"], port)

                    servers = gj.list_shared_servers()
                    self.assertIn(started["key"], servers)
                    self.assertEqual(servers[started["key"]]["status"], "ready")

                    item = {"policy": "Pi_0", "ckpt": "manual_ckpt"}
                    with patch.object(gj, "_pid_alive", side_effect=lambda p: p in (sleep_proc.pid, 2001)):
                        acq = gj._acquire_shared_server(item, "heat_bread_microwave", 3, client_pid=2001)
                        self.assertTrue(acq["reused"])
                        self.assertEqual(acq["clients"], [2001])

                        # Releasing the last client must NOT kill a manually started server.
                        gj._release_shared_server(started["key"], client_pid=2001)
                        state_file = srv_dir / f"{started['key']}.json"
                        self.assertTrue(state_file.is_file())
                        self.assertEqual(json.loads(state_file.read_text(encoding="utf-8"))["clients"], [])
                        self.assertIsNone(sleep_proc.poll())

                    # Explicit stop kills the server and removes its state file.
                    msg = gj.stop_policy_server("Pi_0", "manual_ckpt")
                    self.assertIn("已终止", msg)
                    self.assertFalse((srv_dir / f"{started['key']}.json").exists())
                    self.assertIsNotNone(sleep_proc.wait(timeout=5))
            finally:
                sock.close()
                if sleep_proc.poll() is None:
                    sleep_proc.kill()
                    sleep_proc.wait(timeout=5)

    def test_gpu_lines_shows_running_task_types_and_counts(self):
        fake_jobs = [
            {"kind": "eval", "policy": "Pi_0", "gpus": [4], "machine": "hierophant"},
            {"kind": "eval", "policy": "Pi_0", "gpus": [4], "machine": "hierophant"},
            {"kind": "collect", "gpus": [5], "machine": "hierophant"},
            {"kind": "layouts", "gpus": [5, 5], "machine": "hierophant"},
        ]
        fake_servers = {
            "k1": {"policy": "Pi_0", "gpu": 3},
        }
        with (patch.object(gj, "running", return_value=fake_jobs),
              patch.object(gj, "list_shared_servers", return_value=fake_servers),
              patch.object(gj.sv, "default_key", return_value="hierophant"),
              patch.object(gj.sv, "get", return_value={"key": "hierophant", "local": True}),
              patch.object(gj.sv, "is_local", return_value=True)):
            details = gj.busy_gpu_details(("collect", "eval", "layouts"), "", "hierophant")
        self.assertEqual(details, {
            3: {"Pi_0服务": 1},
            4: {"Pi_0评测": 2},
            5: {"采集": 1, "生成布局": 2},
        })
        gpus = [
            {"index": 3, "used": 14336, "total": 49152},
            {"index": 4, "used": 28672, "total": 49152},
            {"index": 5, "used": 20480, "total": 49152},
            {"index": 6, "used": 0, "total": 49152},
        ]
        lines = gj.gpu_lines(gpus, details, {"key": "hierophant"})
        self.assertEqual(len(lines), 2)
        self.assertIn("3:14/48G(Pi_0服务×1)", lines[1])
        self.assertIn("4:28/48G(Pi_0评测×2)", lines[1])
        self.assertIn("5:20/48G(采集×1、生成布局×2)", lines[1])
        self.assertIn("6:0/48G", lines[1])
        self.assertNotIn("6:0/48G(", lines[1])


if __name__ == "__main__":
    unittest.main()
