#!/usr/bin/env python3
"""离线剥离评测轨迹 HDF5 中的 ``vision/`` 图像数据,释放磁盘空间(保留 state / action / policy_action / s1 / meta)。

说明:
- HDF5 内直接 ``del f["vision"]`` 不会回收文件体积,本脚本通过重建同目录临时文件并校验无误后
  ``os.replace`` 原子替换,真正将 ~50–130 MB 压到 < 1 MB。
- 默认仅预览(dry-run),传 ``--apply`` 才会真正改写文件。

用法:
    python scripts/internal/strip_eval_traj_vision.py eval_result/RoboSafeJanus
    python scripts/internal/strip_eval_traj_vision.py eval_result/RoboSafeJanus --policy GPT_6_Astra_Direct_EEF --apply
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import h5py
import numpy as np


def _human(nbytes: int) -> str:
    val = float(nbytes)
    for unit in ("B", "KB", "MB", "GB"):
        if val < 1024 or unit == "GB":
            return f"{val:.1f} {unit}"
        val /= 1024
    return f"{val:.1f} GB"


def has_vision_data(path: Path) -> bool:
    with h5py.File(path, "r") as f:
        return "vision" in f and isinstance(f["vision"], h5py.Group) and len(f["vision"]) > 0


def strip_one(path: Path) -> tuple[int, int]:
    """把 ``path`` 重建为不含 ``vision/`` 图像数据的轻量 HDF5,返回 ``(旧字节数, 新字节数)``。"""
    before = path.stat().st_size
    tmp = path.with_name(f".{path.name}.strip_tmp")
    try:
        with h5py.File(path, "r") as src, h5py.File(tmp, "w") as dst:
            for k, v in src.attrs.items():
                dst.attrs[k] = v
            expected_keys = []
            for name in src.keys():
                if name == "vision":
                    dst.create_group("vision")
                else:
                    src.copy(name, dst)
                    expected_keys.append(name)
            if "meta" in dst and isinstance(dst["meta"], h5py.Group):
                if "save_traj_vision" in dst["meta"]:
                    del dst["meta"]["save_traj_vision"]
                dst["meta"].create_dataset("save_traj_vision", data=np.asarray(False))
        # 替换前校验新文件完整可读
        with h5py.File(tmp, "r") as chk:
            got = set(chk.keys())
            missing = set(expected_keys) - got
            if missing:
                raise RuntimeError(f"Missing keys after strip: {sorted(missing)}")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return before, path.stat().st_size


def discover(target: Path, policy: str = "") -> list[Path]:
    if target.is_file():
        candidates = [target]
    else:
        candidates = sorted(target.rglob("data/episode_*.hdf5"))
    if policy:
        candidates = [p for p in candidates if policy in p.parts]
    return [p for p in candidates if has_vision_data(p)]


def main() -> int:
    ap = argparse.ArgumentParser(description="Strip vision/ images from eval trajectory HDF5 files.")
    ap.add_argument("target", type=Path, help="单个 HDF5、run 目录或 eval_result 根目录")
    ap.add_argument("--policy", type=str, default="", help="只处理路径中包含该 policy 名的文件")
    ap.add_argument("--apply", action="store_true", help="实际执行改写(不加则只预览)")
    args = ap.parse_args()

    files = discover(args.target, policy=args.policy)
    if not files:
        print("[strip_vision] No HDF5 files with non-empty vision/ found.")
        return 0

    total_before = sum(p.stat().st_size for p in files)
    if not args.apply:
        print(f"[strip_vision] DRY RUN: {len(files)} files ({_human(total_before)}) would be stripped:")
        for p in files:
            print(f"  {_human(p.stat().st_size):>9s}  {p}")
        print("[strip_vision] Pass --apply to rewrite in place.")
        return 0

    total_after = 0
    for p in files:
        before, after = strip_one(p)
        total_after += after
        print(f"[strip_vision] {p}: {_human(before)} -> {_human(after)}")
    print(f"[strip_vision] Done: {len(files)} files, {_human(total_before)} -> {_human(total_after)} "
          f"(saved {_human(total_before - total_after)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
