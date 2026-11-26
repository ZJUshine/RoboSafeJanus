#!/usr/bin/env python3
"""把 ModelScope dataset ``zjushine/RoboSafeJanus-Evaluation`` 上的评测数据下载回本机的评测结果目录。

远端评测的轨迹 HDF5 不走 rsync 拉回(``group_jobs.TRAJ_EXCLUDE``):远端评满后直接传 ModelScope,本机再用这个
脚本从 ModelScope 下载(远端→ModelScope→本机比远端→本机 rsync 快)。只下本机已有的 run(``_result.json`` 已经
rsync 回来了)里缺的 / 大小不同的文件:远端布局 ``<task>/<variant>/<policy>/<run_id>/<name>`` 对应本机
``eval_result/RoboDojo/<task>/<policy>/<config>/<ckpt 目录>/<run_id>/<name>``。先下到
``data/.cache/eval_download/``,下全了再挪进 run 目录;中断后再跑会续下。最后一行 ``pending=`` / ``missing=``
给 ``group_jobs`` 解析。

    python scripts/internal/download_eval_results.py --task heat_bread_microwave --policy GR00T_N17 \
        --variant S1.1 --dry_run
    python scripts/internal/download_eval_results.py --task heat_bread_microwave --policy GR00T_N17 --variant S1.1
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import socket
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from upload_eval_results import DEFAULT_REPO, ROOT, human, remote_path, remote_sizes, run_dirs  # noqa: E402

STAGING = ROOT / "data" / ".cache" / "eval_download"


def force_ipv4() -> None:
    """本机到 ModelScope 文件 CDN 的 IPv6 路由丢包严重(见 download_models_from_modelscope.py),只用 IPv4。"""
    import urllib3.util.connection as urllib3_connection

    urllib3_connection.allowed_gai_family = lambda: socket.AF_INET


def plan(remote: dict[str, int | None], task: str, variant: str,
         runs: list[tuple[str, str, Path]]) -> list[tuple[str, Path, int]]:
    """要下的文件 ``[(远端路径, 本机目标路径, 大小), ...]``:远端有、本机没有或大小不同的。"""
    out = []
    for policy, run_id, run_dir in runs:
        prefix = remote_path(task, variant, policy, run_id, "")
        for path, size in sorted(remote.items()):
            if not path.startswith(prefix):
                continue
            dest = run_dir / path[len(prefix):]
            if not dest.is_file() or (size is not None and dest.stat().st_size != size):
                out.append((path, dest, size or 0))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", required=True)
    parser.add_argument("--policy", default="", help="只下这个模型;默认所有模型")
    parser.add_argument("--variant", required=True, help="S1.0(原任务)或 S1 变体 S1.1 … S1.5")
    parser.add_argument("--repo_id", default=DEFAULT_REPO)
    parser.add_argument("--num_workers", type=int, default=8, help="文件级下载并发数(默认 8)")
    parser.add_argument("--dry_run", action="store_true", help="只列出要下的文件,不下载")
    parser.add_argument("--ipv6", action="store_true", help="用系统默认地址族;默认强制 IPv4")
    args = parser.parse_args()

    if not re.fullmatch(r"S1\.[0-5]", args.variant):
        print(f"[download_eval] 变体写错了:{args.variant!r}(S1.0 … S1.5)")
        return 2
    try:
        from modelscope_hub import HubApi
    except ImportError:
        print('[download_eval] modelscope_hub not found; run: pip install -U "modelscope>=1.40"')
        return 2
    if not args.ipv6:
        force_ipv4()
    runs = run_dirs(args.task, args.policy, args.variant)
    if not runs:
        print(f"[download_eval] 本机没有 {args.task} {args.policy} {args.variant} 的评测结果(先拉回 _result.json)")
        return 1
    api = HubApi()
    remote, error = remote_sizes(api, args.repo_id)
    if error:
        print(f"[download_eval] 列不出远端 {args.repo_id}:{error}")
        return 1
    todo = plan(remote, args.task, args.variant, runs)
    total = sum(n for _, _, n in todo)
    print(f"[download_eval] {len(runs)} 个 run;要从 {args.repo_id} 下 {len(todo)} 个文件 {human(total)}", flush=True)
    for policy, run_id, _ in runs:
        prefix = remote_path(args.task, args.variant, policy, run_id, "")
        mine = [n for p, _, n in todo if p.startswith(prefix)]
        if mine:
            print(f"  {policy}/{run_id}: {len(mine)} 个文件 {human(sum(mine))}")
    if args.dry_run or not todo:
        print(f"[download_eval] pending={len(todo)} bytes={total}")
        return 0

    STAGING.mkdir(parents=True, exist_ok=True)
    api.download_repo(args.repo_id, "dataset", local_dir=str(STAGING), allow_patterns=[p for p, _, _ in todo],
                      max_workers=max(args.num_workers, 1))
    missing = 0
    for path, dest, size in todo:
        src = STAGING / path
        if not src.is_file() or (size and src.stat().st_size != size):
            missing += 1
            print(f"[download_eval] ✗ 没下全:{path}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        if src.stat().st_dev == dest.parent.stat().st_dev:
            os.replace(src, dest)
        else:
            shutil.move(src, dest)
    from upload_eval_results import broken_hdf5

    broken = broken_hdf5(runs)
    if broken:  # ModelScope 上的就是截断的(旧流程传上去的):要从远端原件重传
        for path, why in broken:
            print(f"[download_eval] ✗ 下回来的轨迹打不开:{path}({why})")
        missing += len(broken)
    for path in sorted(STAGING.rglob("*"), reverse=True):  # 挪完后留下的空目录删掉(子目录先删)
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()
    if missing:
        print(f"[download_eval] missing={missing}:有 {missing}/{len(todo)} 个文件没下全,再跑一次会续下")
        return 1
    print(f"[download_eval] downloaded {len(todo)} 个文件 {human(total)} → 本机评测结果目录")
    print("[download_eval] pending=0 missing=0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
