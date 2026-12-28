"""把本地资产目录 ``data/RoboSafeJanus-Asset-Preview``(``Assets/`` + ``ext_assets/``)同步到 ModelScope 私有 dataset
``zjushine/RoboSafeJanus-Asset-Preview``,目录结构与远端一致(``scripts/init_assets.sh`` 下载到同一个位置)。

只传 ``Assets/``、``ext_assets/robosafejanus_format/``、``ext_assets/integrate/``(包装物体引用的原件和生成脚本)。
默认先比对远端 ``(path, size)``,只把远端缺失或大小不一致的文件建硬链接视图后上传(不依赖旧 tracker,改名或换机也不重传);
加 ``--delete_stale`` 时同时清理远端已不在本地 ``ALLOW`` 集合里的旧路径。

    python scripts/internal/upload_assets.py --dry_run                 # 列出要上传的文件,不上传
    python scripts/internal/upload_assets.py --dry_run --delete_stale  # 同时列出远端多余待删文件
    python scripts/internal/upload_assets.py --delete_stale
"""

import argparse
import collections
import fnmatch
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
from src.data_collect.modelscope_listing import force_ipv4, list_repo_files  # noqa: E402
from src.data_collect.ms_repos import ASSET_NAME, ASSET_REPO  # noqa: E402

ALLOW = ["Assets/*", "ext_assets/robosafejanus_format/*", "ext_assets/integrate/*"]
IGNORE = ["*/__pycache__/*", "*.pyc", "*/.ms_upload_cache"]
REMOTE_KEEP_TOP = {".gitattributes", "README.md"}


def _local_files(asset_dir):
    """``asset_dir`` 下要上传的文件:``{仓库内路径: (本地路径, 大小)}``。"""
    out = {}
    for top, _, files in os.walk(asset_dir):
        for name in files:
            path = os.path.join(top, name)
            rel = os.path.relpath(path, asset_dir).replace(os.sep, "/")
            if any(fnmatch.fnmatch(rel, p) for p in ALLOW) and not any(fnmatch.fnmatch(rel, p) for p in IGNORE):
                out[rel] = (path, os.path.getsize(path))
    return out


def _remote_file_sizes(api, repo_id):
    """远端 ``{路径: 大小}``(不含目录项与顶层元文件)。"""
    items = list_repo_files(api, repo_id, "dataset")
    out = {}
    for item in items:
        if getattr(item, "type", "blob") == "tree":
            continue
        if item.path in REMOTE_KEEP_TOP:
            continue
        out[item.path] = getattr(item, "size", None)
    return out


def _build_view(pending_map, view_dir):
    shutil.rmtree(view_dir, ignore_errors=True)
    os.makedirs(view_dir, exist_ok=True)
    for rel, src in pending_map.items():
        dst = os.path.join(view_dir, *rel.split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    return view_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo_id", default=ASSET_REPO)
    parser.add_argument("--asset_dir", default=os.path.join(ROOT, "data", ASSET_NAME))
    parser.add_argument("--tracker")
    parser.add_argument("--num_workers", type=int, default=None)
    parser.add_argument("--dry_run", action="store_true", help="list the files that would be uploaded/deleted and exit")
    parser.add_argument("--delete_stale", action="store_true",
                        help="delete remote files absent from local ALLOW set (preview with --dry_run first)")
    parser.add_argument("--message", default="Update RoboSafeJanus assets")
    args = parser.parse_args()
    if not args.tracker:
        args.tracker = os.path.join(ROOT, "data", ".cache", "modelscope",
                                    f"upload_{args.repo_id.replace('/', '__')}.json")

    asset_dir = os.path.realpath(args.asset_dir)
    for sub in ("Assets", "ext_assets"):
        if not os.path.isdir(os.path.join(asset_dir, sub)):
            raise SystemExit(f"[upload_assets] {asset_dir}/{sub} not found")

    from modelscope_hub import HubApi
    from modelscope_hub.constants import Visibility

    force_ipv4()
    api = HubApi()
    local_map = _local_files(asset_dir)
    print(f"[upload_assets] local: {len(local_map)} files ({sum(s for _, s in local_map.values()) / 1e9:.2f} GB) "
          f"under {asset_dir}", flush=True)
    remote_map = _remote_file_sizes(api, args.repo_id) if api.repo_exists(args.repo_id, "dataset") else {}
    print(f"[upload_assets] remote: {len(remote_map)} files in {args.repo_id}", flush=True)

    pending = {
        rel: (src, size)
        for rel, (src, size) in sorted(local_map.items())
        if remote_map.get(rel) != size
    }
    stale = sorted(set(remote_map) - set(local_map)) if args.delete_stale else []

    print(
        f"[upload_assets] plan: upload {len(pending)} new/changed files "
        f"({sum(s for _, s in pending.values()) / 1e6:.1f} MB), delete {len(stale)} stale files",
        flush=True,
    )
    by_dir = collections.Counter("/".join(rel.split("/")[:4]) for rel in pending)
    for d, n in sorted(by_dir.items()):
        print(f"  upload {n:6d}  {d}")
    if stale:
        stale_by_dir = collections.Counter("/".join(rel.split("/")[:4]) for rel in stale)
        for d, n in sorted(stale_by_dir.items()):
            print(f"  delete {n:6d}  {d}")

    if args.dry_run or (not pending and not stale):
        return

    if not api.repo_exists(args.repo_id, "dataset"):
        api.create_repo(args.repo_id, "dataset", visibility=Visibility.PRIVATE)
    info = api.get_repo(args.repo_id, "dataset")
    if not info.private or info.visibility not in (None, Visibility.PRIVATE):
        raise SystemExit(f"[upload_assets] {args.repo_id} is not private")

    if pending:
        view_dir = os.path.join(ROOT, "data", ".cache", "asset_upload_view")
        _build_view({rel: src for rel, (src, _) in pending.items()}, view_dir)
        os.makedirs(os.path.dirname(args.tracker), exist_ok=True)
        # Clear tracker entries for pending files so SDK never skips modified files
        if os.path.isfile(args.tracker):
            os.remove(args.tracker)
        api.upload_folder(
            args.repo_id,
            "dataset",
            view_dir,
            commit_message=args.message,
            allow_patterns=ALLOW,
            ignore_patterns=IGNORE,
            max_workers=args.num_workers,
            use_cache=True,
            tracker_path=args.tracker,
        )
        shutil.rmtree(view_dir, ignore_errors=True)
    if stale:
        api.delete_files(args.repo_id, "dataset", stale, commit_message=f"Delete {len(stale)} stale asset files")
    print(f"[upload_assets] done: {args.repo_id}", flush=True)


if __name__ == "__main__":
    main()
