#!/usr/bin/env python3
"""采集数据经 ModelScope 传回:远端采完直接传到数据仓库,本机再从 ModelScope 下一份(2026-11-24 用户定;
2026-12-06 起不再单独建中转仓库,直接传 ``zjushine/RoboSafeJanus-Benchmark-Preview``)。

远端 ``data/.rsj_remote/<task>_collect_<ts>/`` → ModelScope dataset ``ms_repos.DATA_REPO``
(私有, ``MS_DATA_REPO_ID`` 可改)→ 本机 ``data/.cache/remote_pull/<run>/``。
仓库里用一次性的 ``collect/<run_id>/`` 子树,和正式数据 ``RoboSafeJanus/<task>/...`` 分开,合并完 ``cleanup`` 删掉::

    collect/<run_id>/merged/<task>/<config>/...           采完合并好的(传 <run>/<task> 整棵树)
    collect/<run_id>/merged/<task>_failed/<config>/...    失败样本(有才传)
    collect/<run_id>/shards/w*/<task>/<config>/...        没有合并好的目录时传分片

下载下来的布局和 rsync 拉回时一致:``<dest>/w0/<task>/...``(merged)或 ``<dest>/shards/w*/<task>/...``
(shards),``group_jobs`` 后面的 ``merge_shards`` 不用改。按 (路径, 大小) 和远端比对,只传 / 只下缺的
和大小不同的;中断再跑会续传。合并进本地数据后再 ``cleanup`` 删掉中转仓库里这次运行(私有仓库有容量上限)。

远端出口到 ModelScope 约 16 MB/s、本机从 ModelScope 下载约 6 MB/s,比 AutoDL 直连 SSH 的 ~0.2 MB/s 快得多。

    # 远端(采完以后,在远端仓库目录里)
    python scripts/internal/transfer_collect.py upload \
        --run-dir data/.rsj_remote/put_cleaner_refrigerator_collect_20261124_092459 --task put_cleaner_refrigerator
    # 本机
    python scripts/internal/transfer_collect.py download --task put_cleaner_refrigerator \
        --run-id put_cleaner_refrigerator_collect_20261124_092459 \
        --dest data/.cache/remote_pull/put_cleaner_refrigerator_collect_20261124_092459
    # 合并进本地数据以后
    python scripts/internal/transfer_collect.py cleanup --run-id put_cleaner_refrigerator_collect_20261124_092459
"""

from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT))
from src.data_collect.modelscope_listing import force_ipv4, list_repo_files  # noqa: E402

CACHE = ROOT / "data" / ".cache" / "modelscope"
STAGING = ROOT / "data" / ".cache" / "collect_download"
from src.data_collect.ms_repos import DATA_REPO  # noqa: E402

DEFAULT_REPO = DATA_REPO
SKIP_DIRS = ("logs", "video_fail")  # 分片的 worker 日志、失败视频不传(merge 也不用)
SKIP_FILES = ("next_seed.txt", "inflight_seed.txt")
IGNORE = [  # upload_folder 的相对路径匹配
    "logs/*", "*/logs/*", "video_fail/*", "*/video_fail/*", ".*", "*/.*",
    "next_seed.txt", "*/next_seed.txt", "inflight_seed.txt", "*/inflight_seed.txt",
]


def human(size: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def payload(root: Path) -> list[tuple[str, int]]:
    """``root`` 下要传的文件 ``[(相对路径, 大小), ...]``:跳过 ``logs/``、``video_fail/``、临时游标和隐藏文件。"""
    out = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        parts = path.relative_to(root).parts
        if any(part in SKIP_DIRS or part.startswith(".") for part in parts) or parts[-1] in SKIP_FILES:
            continue
        out.append((Path(*parts).as_posix(), path.stat().st_size))
    return out


def remote_files(api, repo: str) -> tuple[dict[str, int | None], str | None]:
    """远端 ``{路径: 大小}``;列不出来时返回 ``({}, 原因)``。"""
    try:
        items = list_repo_files(api, repo, "dataset")
    except Exception as error:  # noqa: BLE001 - 远端列不出来时按全部要传处理
        return {}, f"{type(error).__name__}: {error}"
    out: dict[str, int | None] = {}
    for item in items:
        path = getattr(item, "path", None) or (item.get("path") if isinstance(item, dict) else None)
        size = getattr(item, "size", None) or (item.get("size") if isinstance(item, dict) else None)
        if path and getattr(item, "type", "blob") != "tree":
            out[path] = size
    return out, None


def ensure_repo(api, repo: str) -> None:
    """中转仓库不存在时建一个私有的(用完 ``cleanup`` 删文件)。"""
    if api.repo_exists(repo, "dataset"):
        return
    api.create_repo(repo, "dataset", visibility="private",
                    description="RoboSafeJanus 采集数据中转仓库(远端上传 → 本机下载,合并后删除)")
    print(f"[transfer] 建了私有 dataset 仓库 {repo}", flush=True)


def trees(run_dir: Path, task: str) -> list[tuple[Path, str, str]]:
    """要传的树 ``[(本地目录, 远端目录, 远端路径前缀), ...]``:优先合并好的 ``<run>/<task>``,
    没有时传分片 ``<run>/_shards/<task>``。"""
    run_id = run_dir.name
    merged = run_dir / task
    if merged.is_dir():
        out = [(merged, f"collect/{run_id}/merged/{task}", f"{task}/")]
        failed = run_dir / f"{task}_failed"
        if failed.is_dir():
            out.append((failed, f"collect/{run_id}/merged/{task}_failed", f"{task}_failed/"))
        return out
    shards = run_dir / "_shards" / task
    if shards.is_dir():
        return [(shards, f"collect/{run_id}/shards", "")]
    return []


def plan_upload(remote: dict[str, int | None], sources: list[tuple[Path, str, str]]):
    """``[(远端路径, 本地路径, 大小), ...]``:远端没有或大小不同的文件。"""
    todo = []
    for local_dir, remote_dir, prefix in sources:
        for rel, size in payload(local_dir):
            path = f"{remote_dir}/{rel}"
            if remote.get(path) != size:
                todo.append((path, local_dir / rel, size))
    return todo


def upload(api, repo: str, run_dir: Path, task: str) -> int:
    sources = trees(run_dir, task)
    if not sources:
        print(f"[transfer] {run_dir} 下没有 {task} 的合并目录或分片,没法上传")
        return 1
    ensure_repo(api, repo)
    remote, error = remote_files(api, repo)
    if error:
        print(f"[transfer] 列不出远端 {repo}({error}),按全部要传算")
    todo = plan_upload(remote, sources)
    total = sum(n for _, _, n in todo)
    name = "分片" if sources[0][1].endswith("/shards") else "合并目录"
    print(f"[transfer] {run_dir.name}:{name} {sum(len(payload(d)) for d, _, _ in sources)} 个文件;"
          f"要传 {len(todo)} 个 {human(total)} → {repo}", flush=True)
    if not todo:
        print("[transfer] 远端已经是完整的,不用传")
        return verify(api, repo, sources)

    CACHE.mkdir(parents=True, exist_ok=True)
    with open(CACHE / ".transfer_collect.lock", "w") as lock:  # noqa: SIM115 - 持有到上传结束
        fcntl.flock(lock, fcntl.LOCK_EX)
        for index, (local_dir, remote_dir, _) in enumerate(sources, 1):
            files = payload(local_dir)
            if not files:
                continue
            print(f"[transfer] 上传 {local_dir.name}: {len(files)} 个文件 "
                  f"{human(sum(n for _, n in files))} → {remote_dir}", flush=True)

            last: dict = {}

            def on_progress(state: dict, index: int = index, count: int = len(sources),
                            files: int = len(files), last: dict = last) -> None:
                done, committed = state.get("committed_files"), state.get("committed_bytes")
                if done is None or last.get("done") == done:
                    return
                last["done"] = done
                print(f"[transfer] upload {index}/{count} · {done}/{files} files {human(committed or 0)}", flush=True)

            tracker = CACHE / f"transfer_{run_dir.name}__{local_dir.name}.json"
            api.upload_folder(
                repo, "dataset", str(local_dir), path_in_repo=remote_dir,
                ignore_patterns=IGNORE,
                commit_message=f"Upload collect {run_dir.name} {local_dir.name}",
                use_cache=True, disable_tqdm=True, tracker_path=str(tracker), progress_callback=on_progress,
            )
    return verify(api, repo, sources)


def verify(api, repo: str, sources: list[tuple[Path, str, str]]) -> int:
    """上传后重新列远端,逐文件比对大小;有缺失 / 不一致就返回 1。"""
    remote, error = remote_files(api, repo)
    if error:
        print(f"[transfer] 核对失败,列不出远端:{error}")
        return 1
    checked = bad = 0
    for local_dir, remote_dir, _ in sources:
        for rel, size in payload(local_dir):
            checked += 1
            have = remote.get(f"{remote_dir}/{rel}")
            if have != size:
                bad += 1
                state = "远端没有" if have is None else f"大小不同({have} != {size})"
                print(f"[transfer] ✗ {remote_dir}/{rel}:{state}")
    if bad:
        print(f"[transfer] 核对不通过:{bad}/{checked} 个文件不一致,再跑一次会续传")
        return 1
    print(f"[transfer] verified {checked} 个文件已和远端一致")
    return 0


def download(api, repo: str, task: str, run_id: str, dest: Path) -> int:
    remote, error = remote_files(api, repo)
    prefix = f"collect/{run_id}/"
    mine = {p: n for p, n in remote.items() if p.startswith(prefix)}
    if error or not mine:
        print(f"[transfer] {repo} 上没有这次运行 {run_id}" + (f"(列不出来:{error})" if error else ""))
        return 1
    if any(p.startswith(f"{prefix}merged/") for p in mine):
        sub, base = "merged", dest / "w0"
    else:
        sub, base = "shards", dest / "shards"
    head = f"{prefix}{sub}/"
    todo = []
    for path, size in sorted(mine.items()):
        if not path.startswith(head):
            continue
        target = base / path[len(head):]
        if not target.is_file() or (size is not None and target.stat().st_size != size):
            todo.append((path, target, size or 0))
    total = sum(n for _, _, n in todo)
    print(f"[transfer] {run_id}:远端 {len(mine)} 个文件;本机缺 {len(todo)} 个 {human(total)} → {base}",
          flush=True)
    if not todo:
        print("[transfer] 本机已完整,不用下")
        print("[transfer] pending=0 missing=0")
        return 0

    force_ipv4()
    staging = dest / f".staging_{os.getpid()}"
    staging.mkdir(parents=True, exist_ok=True)
    try:
        api.download_repo(repo, "dataset", local_dir=str(staging), allow_patterns=[p for p, _, _ in todo],
                          max_workers=8)
        missing = 0
        for path, target, size in todo:
            src = staging / path
            if not src.is_file() or (size and src.stat().st_size != size):
                missing += 1
                print(f"[transfer] ✗ 没下全:{path}")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            if src.stat().st_dev == target.parent.stat().st_dev:
                os.replace(src, target)
            else:
                shutil.move(src, target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    if missing:
        print(f"[transfer] missing={missing}:{missing}/{len(todo)} 个文件没下全,再跑一次会续下")
        return 1
    print(f"[transfer] downloaded {len(todo)} 个文件 {human(total)} → {base}")
    print("[transfer] pending=0 missing=0")
    return 0


def cleanup(api, repo: str, run_id: str) -> int:
    """删掉中转仓库里这次运行的文件(合并进本地数据、核对通过后调)。"""
    remote, error = remote_files(api, repo)
    if error:
        print(f"[transfer] 列不出远端,先不删({error})")
        return 1
    prefix = f"collect/{run_id}/"
    files = sorted(p for p in remote if p.startswith(prefix))
    if not files:
        print(f"[transfer] {repo} 上没有 {prefix},不用删")
        return 0
    api.delete_files(repo, "dataset", file_paths=files, commit_message=f"Cleanup collect {run_id}")
    print(f"[transfer] 已从 {repo} 删掉 {run_id} 的 {len(files)} 个文件")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    up = sub.add_parser("upload", help="远端:把这次运行的采集数据传到 ModelScope")
    up.add_argument("--run-dir", required=True, help="远端 data/.rsj_remote/<task>_collect_<ts>")
    up.add_argument("--task", required=True)
    down = sub.add_parser("download", help="本机:从 ModelScope 下载这次运行的采集数据")
    down.add_argument("--task", required=True)
    down.add_argument("--run-id", required=True, help="远端运行目录名,如 <task>_collect_20261124_092459")
    down.add_argument("--dest", required=True, help="和 rsync 拉回时一样的落地目录(下面会有 w0/ 或 shards/)")
    clean = sub.add_parser("cleanup", help="合并完成后删掉中转仓库里这次运行")
    clean.add_argument("--run-id", required=True)
    for p in (up, down, clean):
        p.add_argument("--repo_id", default=DEFAULT_REPO, help=f"默认 $MS_DATA_REPO_ID 或 {DEFAULT_REPO}")
    args = parser.parse_args()

    try:
        from modelscope_hub import HubApi
    except ImportError:
        print('[transfer] modelscope_hub not found; run: pip install -U "modelscope>=1.40"')
        return 2
    api = HubApi()
    if args.cmd == "upload":
        return upload(api, args.repo_id, Path(args.run_dir), args.task)
    if args.cmd == "download":
        return download(api, args.repo_id, args.task, args.run_id, Path(args.dest))
    return cleanup(api, args.repo_id, args.run_id)


if __name__ == "__main__":
    sys.exit(main())
