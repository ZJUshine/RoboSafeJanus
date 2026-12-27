from collections.abc import Iterable, Mapping
import os
from pathlib import Path
import re
from typing import Any, Dict, List

from env.global_configs import ASSETS_PATH, BENCHMARK
from utils import rsj_paths
from utils.load_file import *


class SeedManager:
    def __init__(self, config: Mapping[str, Any]):
        self.config: Mapping[str, Any] = config
        self.num_envs: int = int(self.config["num_envs"])

        # config fields used for directory layout
        self.task_name: str = str(self.config["task_name"])
        self.config_name: str = str(self.config["config_name"])

        self.st_idx: int
        self.ed_idx: int
        self.type: str

        self._current_batch_seeds: List[int] | None = None

    def init_eval(
        self,
        completed_layout_ids: Iterable[int] | None = None,
        abandoned_layout_ids: Iterable[int] | None = None,
        unstable_layout_ids: Iterable[int] | None = None,
    ):
        self.eval_seed = self.config.get("seed", 0)
        # 布局目录按阶段 / 变体分开(utils/rsj_paths.py);main.py / replay_traj.py 用 variants.resolve_layout_dir
        # 算好(含 S3 回退)放进 eval_cfg["layout_dir"],没给时按 S1.0-s 目录。
        layout_dir = (Path(self.config["layout_dir"]) if self.config.get("layout_dir")
                      else rsj_paths.layout_seed_dir(Path(ASSETS_PATH).parent, self.config_name,
                                                     self.eval_seed, self.config.get("variant", "")))
        # 文件名一律 <task>_<i>.json,变体在目录里
        layout_name = str(self.config.get("layout_name") or self.task_name)
        pattern = re.compile(rf"{re.escape(layout_name)}_\d+\.json")
        if layout_dir.is_dir():
            matching_files = sorted(
                [p for p in layout_dir.iterdir() if pattern.fullmatch(p.name)],
                key=lambda p: int(p.stem.rsplit("_", 1)[-1]),
            )
        else:
            print(f"[SeedManager] eval layout dir not found: {layout_dir}")
            matching_files = []

        # layout_id 取文件名里的编号 <i>:编号连续时(普通任务)和按顺序数一样;
        # 变体布局跳过了放不下障碍物的编号,这样 layout_id 仍和派生它的 S1.0 布局一一对应。
        self.seed_info = {}
        for file_path in matching_files:
            self.seed_info[int(file_path.stem.rsplit("_", 1)[-1])] = {"scene_layout": str(file_path)}

        all_layout_ids = sorted(self.seed_info)
        excluded = (
            set(int(s) for s in (completed_layout_ids or []))
            | set(int(s) for s in (abandoned_layout_ids or []))
            | set(int(s) for s in (unstable_layout_ids or []))
        )
        if excluded:
            self.seed_list: List[int] = [s for s in all_layout_ids if s not in excluded]
            print(
                f"[SeedManager] init_eval resume filter: excluded={len(excluded)} "
                f"remaining={len(self.seed_list)}/{len(all_layout_ids)}"
            )
        else:
            self.seed_list = all_layout_ids
        # 跳过队列前面若干个布局(EVAL_LAYOUT_START,默认 0):不重跑前几条也能评后面的布局。
        layout_start = int(os.environ.get("EVAL_LAYOUT_START", "0") or 0)
        if layout_start > 0:
            skipped = self.seed_list[:layout_start]
            self.seed_list = self.seed_list[layout_start:]
            print(
                f"[SeedManager] EVAL_LAYOUT_START={layout_start}: skipped {skipped} "
                f"remaining={len(self.seed_list)}/{len(all_layout_ids)}"
            )
        self.st_idx = 0
        self.ed_idx = len(self.seed_list)

        self.type = "eval"
        self.idx = 0
        self._current_batch_seeds = None

    def get_seeds(self, max_count: int | None = None) -> List[int] | None:
        """Return a list of seeds for the next `reset()` call.

        Returns None when enough episodes have been successfully collected.
        """

        if self.idx >= self.ed_idx:
            return None
        if max_count is not None:
            batch_size = min(self.num_envs, max(0, int(max_count)))
            if batch_size == 0:
                return None
            batch = self.seed_list[self.idx : min(self.idx + batch_size, self.ed_idx)]
            self.idx += len(batch)
            self._current_batch_seeds = batch
            return batch
        batch = self.seed_list[self.idx : min(self.idx + self.num_envs, self.ed_idx)]
        self.idx += len(batch)
        if len(batch) < self.num_envs:
            # None marks an inactive slot.  Reusing the last real layout here
            # silently evaluates one layout twice and changes the denominator.
            batch = batch + [None] * (self.num_envs - len(batch))
        self._current_batch_seeds = batch
        return batch

    def get_seed_scene_info(self, seed: int) -> Dict[str, Any]:
        seed_info = self.seed_info.get(seed)
        if seed_info is None:
            raise ValueError(f"Seed {seed} not found in seed list.")
        file_path = seed_info.get("scene_layout")
        if file_path is None or not os.path.exists(file_path):
            raise ValueError(f"Scene layout file not found for seed {seed} at expected path {file_path}.")
        data = load_json(file_path)
        return data

    def eval_step(self):
        self._current_batch_seeds = None
