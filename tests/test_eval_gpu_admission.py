"""本机评测派发前按真实剩余显存把关(group_jobs.try_reserve_eval_gpus / gpu_shortage)。"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "internal"))

import group_jobs as gj  # noqa: E402

GIB = 1024


def _gpu(idx: int, used_gib: float, total_gib: float = 48) -> dict:
    return {"index": idx, "used": int(used_gib * GIB), "total": int(total_gib * GIB), "util": "0"}


class EvalGpuAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.patch_file = patch.object(gj, "GPU_RESERVE_FILE", Path(self.tmp.name) / "res.json")
        self.patch_file.start()

    def tearDown(self):
        self.patch_file.stop()
        self.tmp.cleanup()

    def test_idle_gpu_always_fits(self):
        self.assertEqual(gj.gpu_shortage({0: 60}, [_gpu(0, 0.5)], []), "")

    def test_other_users_memory_blocks(self):
        # 别的用户占了 30G:剩 18G,放不下 15+5
        short = gj.gpu_shortage({0: gj.SIM_EVAL_GIB}, [_gpu(0, 30)], [])
        self.assertIn("GPU 0", short)
        self.assertEqual(gj.gpu_shortage({0: gj.SIM_EVAL_GIB}, [_gpu(0, 20)], []), "")

    def test_reservation_counts_until_released(self):
        gpus = [_gpu(0, 10), _gpu(1, 10)]
        with patch.object(gj, "gpu_usage", return_value=gpus):
            rid, short = gj.try_reserve_eval_gpus({0: 22, 1: gj.SIM_EVAL_GIB}, "t")
            self.assertTrue(rid)
            self.assertEqual(short, "")
            # nvidia-smi 还没看到刚启动的进程:第二条 LingBot_VA 要等预留
            rid2, short2 = gj.try_reserve_eval_gpus({0: 22}, "t2")
            self.assertIsNone(rid2)
            self.assertIn("预留", short2)
            gj.release_eval_gpus(rid)
            rid3, _ = gj.try_reserve_eval_gpus({0: 22}, "t3")
            self.assertTrue(rid3)

    def test_dead_owner_reservation_dropped(self):
        gpus = [_gpu(0, 10)]
        with patch.object(gj, "gpu_usage", return_value=gpus):
            with patch.object(gj.os, "getpid", return_value=2**22 + 12345):  # 不存在的 pid
                rid, _ = gj.try_reserve_eval_gpus({0: 30}, "dead")
            self.assertTrue(rid)
            rid2, short = gj.try_reserve_eval_gpus({0: 30}, "alive")
            self.assertTrue(rid2, short)
        self.assertNotEqual(os.getpid(), 2**22 + 12345)

    def test_no_nvidia_smi_does_not_block(self):
        with patch.object(gj, "gpu_usage", return_value=[]):
            self.assertEqual(gj.try_reserve_eval_gpus({0: 99}, "t"), ("", ""))

    def test_budgets_match_measured(self):
        self.assertGreaterEqual(gj.POLICY_EVAL_GIB["LingBot_VA"], 22)
        self.assertGreaterEqual(gj.SIM_EVAL_GIB, 15)


if __name__ == "__main__":
    unittest.main()
