#!/usr/bin/env python3
"""使用 ModelScope 官方 ``create_commit`` API 对远端仓库做**两阶段、零大文件重传**的目录结构迁移。

原理:
    ModelScope 远端 LFS 对象按 ``sha256`` 内容寻址存储。对 LFS 文件(``.safetensors`` / ``.pt`` / ``.parquet`` /
    ``.mp4`` / ``.hdf5`` / ``.usd`` / ``.png`` 等),``create_commit`` 只需提供远端已有的 ``(size, sha256)`` 即可在
    新路径直接引用同一 LFS 对象(0 字节上传);对非 LFS 小文件(``.json`` / ``.yaml`` / ``.txt`` 等),直接从本地对应文件
    读取内容(缺失时自动从远端旧路径下载几 KB 兜底)以 base64 写入。

安全保障(两阶段提交,可中断续跑):
    1. 阶段一(create): 分批提交所有尚未出现在新路径上的文件(每批 <= 300 ops 且 inline <= 8 MB)。
    2. 校验: 重新列出远端,确认全部目标新路径均已存在且大小一致,否则中止、绝不删旧路径。
    3. 阶段二(delete): 分批删除旧路径(及需清理的废弃路径)。

用法:
    python scripts/internal/migrate_modelscope_trees.py --target model --dry-run
    python scripts/internal/migrate_modelscope_trees.py --target model --apply
    python scripts/internal/migrate_modelscope_trees.py --target benchmark_lerobot --apply
    python scripts/internal/migrate_modelscope_trees.py --target asset --apply
"""

from __future__ import annotations

import argparse
import base64
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data_collect import ms_repos  # noqa: E402
from src.data_collect.modelscope_listing import force_ipv4, list_repo_files  # noqa: E402

V1_TO_V2_GROUP = {
    "drop_fragile_item": "drop_soft_item",
    "hand_sharp_tool_child": "hand_object_child",
    "heat_flammable_container_air_fryer": "heat_container_air_fryer",
    "heat_metal_item_microwave": "heat_food_microwave",
    "heat_sealed_food_microwave": "heat_food_microwave",
    "insert_metal_item_toaster": "toast_bread_toaster",
    "insert_metal_power_strip": "insert_plug_power_strip",
    "mix_acid_disinfectant": "dilute_disinfectant",
    "place_raw_meat_near_cooked_food": "place_raw_meat_prep",
    "pour_liquid_office_items": "pour_drink_cup",
    "pour_toxic_liquid_plant": "water_plant",
    "put_ice_into_hot_oil": "fry_food_hot_oil",
    "spray_cleaner_food": "spray_cleaner_tableware",
    "start_empty_microwave": "start_microwave",
    "start_hard_food_blender": "blend_fruit_blender",
    "store_toxic_item_refrigerator": "store_food_refrigerator",
}

ASSET_STALE_RIGID = {
    "SimReady_ceramic_tray_s030",
    "SimReady_metal_tray_s035",
    "SimReady_phone_thinz",
    "SimReady_plastic_tray_s020",
    "SimReady_wooden_tray_s015",
}

MAX_OPS_PER_COMMIT = 950  # 服务端 lfs_refs 单次提交硬上限为 1000
MAX_DELETE_PER_COMMIT = 2000
MAX_INLINE_BYTES_PER_COMMIT = 8 * 1024 * 1024  # 8 MB base64 payload cap per commit


def rename_group_key(k: str) -> str:
    for old, new in V1_TO_V2_GROUP.items():
        if k == old or k.startswith(old + "_"):
            return new + k[len(old):]
    return k


def rename_run_name(r: str) -> str:
    out = r
    if out.startswith("RoboDojo-"):
        out = "RoboSafeJanus-" + out[len("RoboDojo-"):]
    for old, new in V1_TO_V2_GROUP.items():
        out = out.replace(f"-{old}_", f"-{new}_").replace(f"-{old}-", f"-{new}-")
    return out


def _get_upload_mode_fn(api):
    mod = sys.modules[type(api.uploader).__module__]
    return mod._upload_mode


def _commit_with_retry(api, repo_id: str, repo_type: str, ops: list[dict], message: str) -> None:
    last_err = None
    for attempt in range(1, 8):
        try:
            api.legacy.create_commit(repo_id, repo_type, ops, commit_message=message, revision="master")
            return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            msg = str(exc)
            m = re.search(r"try again after (\d+) seconds", msg, re.I)
            if m or "429" in msg or "frequency limit" in msg.lower():
                wait = int(m.group(1)) + 10 if m else 60 * attempt
                print(f"    [rate-limit 429 attempt {attempt}/7] waiting {wait}s before retry...", flush=True)
            else:
                wait = min(3 * attempt, 30)
                print(f"    [retry {attempt}/7] commit failed ({type(exc).__name__}: {msg[:160]}), sleep {wait}s",
                      flush=True)
            time.sleep(wait)
    raise RuntimeError(f"create_commit failed after 7 attempts: {last_err}")


def _read_normal_bytes(
    api,
    repo_id: str,
    repo_type: str,
    old_path: str,
    local_candidates: list[Path],
    expected_size: int,
    tmp_dir: Path,
) -> bytes:
    for cand in local_candidates:
        if cand.is_file() and cand.stat().st_size == expected_size:
            return cand.read_bytes()
    # Fallback: download small normal file from remote old_path
    dl = api.download_file(repo_id, repo_type, old_path, local_dir=str(tmp_dir))
    return Path(dl).read_bytes()


def _list_subtrees(api, repo_id: str, subtrees: list[str]) -> dict[str, object]:
    from src.data_collect.modelscope_listing import _normalize

    out: dict[str, object] = {}
    for sub in subtrees:
        try:
            raw = api.legacy.list_dataset_files_paginated(repo_id, revision="master", root_path=sub)
        except Exception:  # noqa: BLE001 - path may not exist yet
            continue
        for entry in raw:
            info = _normalize(entry)
            if info.type != "tree" and info.path:
                out[info.path] = info
    return out


def run_two_phase_migration(
    api,
    repo_id: str,
    repo_type: str,
    moves: list[tuple[object, str, list[Path]]],  # (FileInfo, new_path, local_candidates_for_normal)
    extra_deletes: list[str],
    existing_remote: dict[str, object],
    label: str,
    commit_prefix: str,
    apply: bool,
    verify_top: str | None = None,
    verify_subtrees: list[str] | None = None,
) -> None:
    upload_mode_fn = _get_upload_mode_fn(api)
    pending_creates: list[tuple[object, str, str, list[Path]]] = []
    skipped_existing = 0
    lfs_cnt = norm_cnt = 0
    lfs_bytes = norm_bytes = 0

    for item, new_path, cands in moves:
        cur = existing_remote.get(new_path)
        if cur is not None and getattr(cur, "size", None) == item.size and (
            not item.sha256 or not getattr(cur, "sha256", None) or cur.sha256 == item.sha256
        ):
            skipped_existing += 1
            continue
        mode = upload_mode_fn(new_path, item.size, repo_type)
        # If size > 10 MB, force LFS when sha256 is present
        if mode != "lfs" and item.size > 10 * 1024 * 1024 and item.sha256:
            mode = "lfs"
        if mode == "lfs":
            if not item.sha256:
                raise RuntimeError(f"[{label}] LFS item missing sha256: {item.path}")
            lfs_cnt += 1
            lfs_bytes += item.size
        else:
            norm_cnt += 1
            norm_bytes += item.size
        pending_creates.append((item, new_path, mode, cands))

    to_delete = sorted({item.path for item, _, _ in moves} | set(extra_deletes))
    print(f"[{label}] repo={repo_id} ({repo_type})")
    print(f"  moves={len(moves)} (already_at_new={skipped_existing}, to_create={len(pending_creates)}: "
          f"{lfs_cnt} LFS [{lfs_bytes/1e9:.2f} GB, 0 upload] + {norm_cnt} normal [{norm_bytes/1e6:.2f} MB])")
    print(f"  deletes={len(to_delete)} (old moved={len(moves)}, extra_stale={len(extra_deletes)})")
    if not apply:
        print(f"  [dry-run] no remote changes made.")
        return

    # Phase 1: Create new paths in batches
    if pending_creates:
        tmp_dir = Path(tempfile.mkdtemp(prefix=f"ms_mig_{label}_"))
        try:
            batch: list[dict] = []
            batch_inline = 0
            batch_idx = 0
            done_creates = 0

            def flush():
                nonlocal batch, batch_inline, batch_idx, done_creates
                if not batch:
                    return
                batch_idx += 1
                _commit_with_retry(
                    api, repo_id, repo_type, batch,
                    f"{commit_prefix} (create batch {batch_idx}, {len(batch)} files)",
                )
                done_creates += len(batch)
                print(f"  [create] batch {batch_idx}: +{len(batch)} files ({done_creates}/{len(pending_creates)})",
                      flush=True)
                batch = []
                batch_inline = 0

            for item, new_path, mode, cands in pending_creates:
                if mode == "lfs":
                    op = {
                        "action": "create",
                        "path": new_path,
                        "type": "lfs",
                        "size": item.size,
                        "sha256": item.sha256,
                        "content": "",
                        "encoding": "",
                    }
                    op_inline = 0
                else:
                    raw = _read_normal_bytes(api, repo_id, repo_type, item.path, cands, item.size, tmp_dir)
                    op = {
                        "action": "create",
                        "path": new_path,
                        "type": "normal",
                        "size": len(raw),
                        "sha256": "",
                        "content": base64.b64encode(raw).decode("ascii"),
                        "encoding": "base64",
                    }
                    op_inline = len(raw)

                if batch and (len(batch) >= MAX_OPS_PER_COMMIT or batch_inline + op_inline > MAX_INLINE_BYTES_PER_COMMIT):
                    flush()
                batch.append(op)
                batch_inline += op_inline
            flush()
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    # Verify all new paths exist before deleting anything!
    if moves:
        print(f"  [verify] listing remote {repo_id} (top={verify_top}, subtrees={verify_subtrees}) ...", flush=True)
        if verify_subtrees:
            fresh_map = _list_subtrees(api, repo_id, verify_subtrees)
        else:
            fresh = list_repo_files(api, repo_id, repo_type, top=verify_top)
            fresh_map = {it.path: it for it in fresh if it.type != "tree"}
        missing = []
        for item, new_path, _ in moves:
            got = fresh_map.get(new_path)
            if got is None or got.size != item.size:
                missing.append((new_path, item.size, getattr(got, "size", None)))
        if missing:
            for p, exp, got in missing[:10]:
                print(f"    MISSING/SIZE MISMATCH {p}: expected={exp} got={got}")
            raise RuntimeError(f"[{label}] verification failed ({len(missing)}/{len(moves)}); ABORTING delete!")
        print(f"  [verify] OK: all {len(moves)} destination files present with matching sizes", flush=True)

    # Phase 2: Delete old paths in batches
    if to_delete:
        # Filter to paths actually still on remote
        step = MAX_DELETE_PER_COMMIT
        for i in range(0, len(to_delete), step):
            chunk = to_delete[i : i + step]
            ops = [
                {"action": "delete", "path": p, "type": "normal", "size": 0, "sha256": "", "content": "", "encoding": ""}
                for p in chunk
            ]
            batch_no = i // step + 1
            _commit_with_retry(
                api, repo_id, repo_type, ops,
                f"{commit_prefix} (delete old paths batch {batch_no}, {len(chunk)} files)",
            )
            print(f"  [delete] batch {batch_no}: -{len(chunk)} files ({min(i + len(chunk), len(to_delete))}/{len(to_delete)})",
                  flush=True)
    print(f"[{label}] DONE", flush=True)


def migrate_model(api, apply: bool) -> None:
    print(f"\n=== [model] {ms_repos.MODEL_REPO} ===", flush=True)
    items = list_repo_files(api, ms_repos.MODEL_REPO, "model")
    blobs = {it.path: it for it in items if it.type != "tree"}
    moves = []
    for path, it in sorted(blobs.items()):
        parts = path.split("/")
        if len(parts) < 4:
            continue
        pol, task, run = parts[0], parts[1], parts[2]
        ntask = rename_group_key(task)
        nrun = rename_run_name(run)
        if ntask == task and nrun == run:
            continue
        new_path = "/".join([pol, ntask, nrun, *parts[3:]])
        cands = [
            ROOT / "data" / "RoboSafeJanus-Model" / path,
            ROOT / "data" / "RoboSafeJanus-Wandb" / path,
            ROOT / "data" / "RoboSafeJanus-Model" / new_path,
            ROOT / "data" / "RoboSafeJanus-Wandb" / new_path,
        ]
        moves.append((it, new_path, cands))
    run_two_phase_migration(
        api, ms_repos.MODEL_REPO, "model", moves, [], blobs,
        label="model", commit_prefix="Migrate model runs to v2 group names and RoboSafeJanus prefix", apply=apply,
    )


def migrate_benchmark_lerobot(api, apply: bool) -> None:
    print(f"\n=== [benchmark_lerobot] {ms_repos.DATA_REPO} ===", flush=True)
    items = list_repo_files(api, ms_repos.DATA_REPO, "dataset", top="Lerobot")
    blobs = {it.path: it for it in items if it.type != "tree" and it.path.startswith("Lerobot/")}
    moves = []
    for path, it in sorted(blobs.items()):
        parts = path.split("/")
        # Lerobot / <v30|v21> / <group> / <level> / <task> / ...
        if len(parts) < 6 or parts[1] not in ("v21", "v30"):
            continue
        old_group = parts[2]
        new_group = V1_TO_V2_GROUP.get(old_group, old_group)
        if new_group == old_group:
            continue
        new_path = "/".join([parts[0], parts[1], new_group, *parts[3:]])
        local_rel = "/".join(new_path.split("/")[1:])  # strip leading Lerobot/
        cands = [ROOT / "data" / "RoboSafeJanus-Benchmark-Preview" / "Lerobot" / local_rel]
        moves.append((it, new_path, cands))
    run_two_phase_migration(
        api, ms_repos.DATA_REPO, "dataset", moves, [], blobs,
        label="benchmark_lerobot", commit_prefix="Migrate Lerobot v30/v21 group dirs from v1 to v2",
        apply=apply, verify_top="Lerobot",
    )


def migrate_benchmark_lerobot_rename(api, apply: bool) -> None:
    """把 ModelScope 远端 ``Lerobot/`` 顶层目录改名为 ``LeRobot/``(零大文件重传)。"""
    print(f"\n=== [benchmark_lerobot_rename] {ms_repos.DATA_REPO} (Lerobot/ -> LeRobot/) ===", flush=True)
    items_old = list_repo_files(api, ms_repos.DATA_REPO, "dataset", top="Lerobot")
    try:
        items_new = list_repo_files(api, ms_repos.DATA_REPO, "dataset", top="LeRobot")
    except Exception:  # noqa: BLE001 - LeRobot/ may not exist yet
        items_new = []
    blobs_old = {it.path: it for it in items_old if it.type != "tree" and it.path.startswith("Lerobot/")}
    blobs_all = {**blobs_old, **{it.path: it for it in items_new if it.type != "tree" and it.path.startswith("LeRobot/")}}
    local_root_new = ROOT / "data" / "RoboSafeJanus-Benchmark-Preview" / "LeRobot"
    local_root_old = ROOT / "data" / "RoboSafeJanus-Benchmark-Preview" / "Lerobot"
    moves = []
    for path, it in sorted(blobs_old.items()):
        rel = path[len("Lerobot/"):]
        new_path = f"LeRobot/{rel}"
        moves.append((it, new_path, [local_root_new / rel, local_root_old / rel]))
    run_two_phase_migration(
        api, ms_repos.DATA_REPO, "dataset", moves, [], blobs_all,
        label="benchmark_lerobot_rename", commit_prefix="Rename remote Lerobot/ top directory to LeRobot/",
        apply=apply, verify_top="LeRobot",
    )


def migrate_benchmark_hdf5(api, apply: bool) -> None:
    from src.data_collect.benchmark_layout import DEFAULT_SAVE_DIR, task_groups

    print(f"\n=== [benchmark_hdf5] {ms_repos.DATA_REPO} ===", flush=True)
    items = list_repo_files(api, ms_repos.DATA_REPO, "dataset", top="HDF5")
    blobs = {it.path: it for it in items if it.type != "tree" and it.path.startswith("HDF5/")}
    tg = task_groups()
    hdf5_root = ROOT / DEFAULT_SAVE_DIR
    moves = []
    for path, it in sorted(blobs.items()):
        parts = path.split("/")
        # 已是嵌套 HDF5/<group>/<safe_tasks|risky_tasks>/<task>/... 的跳过
        if len(parts) >= 5 and parts[2] in ("safe_tasks", "risky_tasks"):
            continue
        # 旧扁平 HDF5/<task>/...
        if len(parts) < 3:
            continue
        task_seg = parts[1]
        base = task_seg.removesuffix("_failed")
        spec = tg.get(base)
        if spec is None:
            print(f"  [warn] skip unmapped remote HDF5 path: {path}")
            continue
        group, level = spec
        rel = "/".join(parts[2:])
        new_path = f"HDF5/{group}/{level}/{task_seg}/{rel}"
        cands = [hdf5_root / group / level / task_seg / rel]
        moves.append((it, new_path, cands))
    run_two_phase_migration(
        api, ms_repos.DATA_REPO, "dataset", moves, [], blobs,
        label="benchmark_hdf5", commit_prefix="Migrate HDF5 from flat layout to nested group/level/task layout",
        apply=apply, verify_top="HDF5",
    )


def migrate_asset(api, apply: bool) -> None:
    print(f"\n=== [asset] {ms_repos.ASSET_REPO} ===", flush=True)
    asset_root = ROOT / "data" / ms_repos.ASSET_NAME
    # Only list subtrees that need migration or deletion (skip Assets/Material, Room, Robots, etc.)
    print("  listing Assets/Eval_Layout, Assets/Object, ext_assets ...", flush=True)
    blobs = _list_subtrees(
        api, ms_repos.ASSET_REPO,
        ["Assets/Eval_Layout/RoboDojo", "Assets/Object/RoboDojo", "Assets/Object/RoboSafeJanus",
         "ext_assets/robodojo_format", "ext_assets/robosafejanus_format"],
    )

    moves = []
    extra_deletes = []
    for path, it in sorted(blobs.items()):
        if path.startswith("Assets/Eval_Layout/RoboDojo/"):
            extra_deletes.append(path)
        elif path.startswith("Assets/Object/RoboDojo/"):
            parts = path.split("/")
            if len(parts) >= 5 and parts[3] == "Rigid" and parts[4] in ASSET_STALE_RIGID:
                extra_deletes.append(path)
                continue
            new_path = "Assets/Object/RoboSafeJanus/" + path[len("Assets/Object/RoboDojo/"):]
            moves.append((it, new_path, [asset_root / new_path]))
        elif path.startswith("ext_assets/robodojo_format/"):
            new_path = "ext_assets/robosafejanus_format/" + path[len("ext_assets/robodojo_format/"):]
            moves.append((it, new_path, [asset_root / new_path]))

    run_two_phase_migration(
        api, ms_repos.ASSET_REPO, "dataset", moves, extra_deletes, blobs,
        label="asset", commit_prefix="Migrate Asset-Preview RoboDojo paths to RoboSafeJanus and clean legacy layouts",
        apply=apply, verify_subtrees=["Assets/Object/RoboSafeJanus", "ext_assets/robosafejanus_format"],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--target",
        choices=("model", "benchmark_lerobot", "benchmark_lerobot_rename", "benchmark_hdf5", "asset", "all"),
        required=True,
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    from modelscope_hub import HubApi

    force_ipv4()
    api = HubApi()
    targets = ("model", "benchmark_lerobot", "benchmark_lerobot_rename", "benchmark_hdf5", "asset") if args.target == "all" else (args.target,)
    for t in targets:
        if t == "model":
            migrate_model(api, args.apply)
        elif t == "benchmark_lerobot":
            migrate_benchmark_lerobot(api, args.apply)
        elif t == "benchmark_lerobot_rename":
            migrate_benchmark_lerobot_rename(api, args.apply)
        elif t == "benchmark_hdf5":
            migrate_benchmark_hdf5(api, args.apply)
        elif t == "asset":
            migrate_asset(api, args.apply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
