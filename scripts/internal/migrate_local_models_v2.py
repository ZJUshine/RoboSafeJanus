#!/usr/bin/env python3
"""方案 A 本地迁移脚本:将本地模型、W&B、policy checkpoints 软链接/shim 和 eval_result 里的
v1 旧组名与 ``RoboDojo-`` 前缀统一迁移为 v2 安全任务组名 + ``RoboSafeJanus-`` 前缀。

迁移范围:
    1. ``data/RoboSafeJanus-Model/<policy>/<task>/<run>``
    2. ``data/RoboSafeJanus-Wandb/<policy>/<task>/<run>``
    3. ``XPolicyLab/policy/<policy>/checkpoints/<run>`` (软链接、GR00T_N17/LingBot_VLA/Xiaomi_Robotics_1/Awomo05 shim)
    4. ``eval_result/{S1,S3}/<task>/<variant>/<policy>/<config>/<seed>_ckpt_name=<ckpt>,...``
       以及其内部 ``_resume_*.json`` 与 ``_result.json`` 中记录的旧 ckpt 字符串

用法:
    python scripts/internal/migrate_local_models_v2.py --dry-run
    python scripts/internal/migrate_local_models_v2.py --apply
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "internal"))
from migrate_modelscope_trees import V1_TO_V2_GROUP, rename_group_key, rename_run_name  # noqa: E402


def _replace_model_path_refs(text: str) -> str:
    """把指向 ``data/RoboSafeJanus-Model/<pol>/<old_task>/<old_run>`` 的路径文本替换为新路径。"""
    def repl(m: re.Match) -> str:
        prefix, pol, task, run = m.group(1), m.group(2), m.group(3), m.group(4)
        return f"{prefix}{pol}/{rename_group_key(task)}/{rename_run_name(run)}"

    return re.sub(
        r"(data/RoboSafeJanus-Model/)([^/\s\"']+)/([^/\s\"']+)/([^/\s\"']+)",
        repl,
        text,
    )


def _rename_runs_tree(base: Path, label: str, apply: bool) -> list[tuple[Path, Path]]:
    moves: list[tuple[Path, Path]] = []
    if not base.is_dir():
        return moves
    for pol_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        for task_dir in sorted(p for p in pol_dir.iterdir() if p.is_dir()):
            new_task = rename_group_key(task_dir.name)
            for run_dir in sorted(p for p in task_dir.iterdir() if p.is_dir()):
                new_run = rename_run_name(run_dir.name)
                if new_task == task_dir.name and new_run == run_dir.name:
                    continue
                dst = pol_dir / new_task / new_run
                if dst.exists():
                    raise RuntimeError(f"[{label}] destination already exists: {dst}")
                moves.append((run_dir, dst))
    print(f"\n=== [{label}] {len(moves)} run dir(s) ===")
    for src, dst in moves:
        print(f"  {src.relative_to(ROOT)} -> {dst.relative_to(ROOT)}")
        if apply:
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dst)
    if apply:
        # Clean empty old task dirs
        for pol_dir in sorted(p for p in base.iterdir() if p.is_dir()):
            for task_dir in sorted(p for p in pol_dir.iterdir() if p.is_dir()):
                if not any(task_dir.iterdir()):
                    task_dir.rmdir()
    return moves


def _migrate_checkpoints(apply: bool) -> None:
    pol_root = ROOT / "XPolicyLab" / "policy"
    if not pol_root.is_dir():
        return
    print("\n=== [XPolicyLab checkpoints] ===")
    renamed = 0
    relinked = 0
    patched_files = 0
    for pol_dir in sorted(p for p in pol_root.iterdir() if p.is_dir()):
        ckpt_dir = pol_dir / "checkpoints"
        if not ckpt_dir.is_dir():
            continue
        for item in sorted(ckpt_dir.iterdir()):
            old_name = item.name
            new_name = rename_run_name(old_name)
            if item.is_symlink():
                old_target = os.readlink(item)
                new_target = _replace_model_path_refs(old_target)
                if new_name == old_name and new_target == old_target:
                    continue
                dst = ckpt_dir / new_name
                if dst != item and (dst.exists() or dst.is_symlink()):
                    raise RuntimeError(f"[checkpoints] destination exists: {dst}")
                print(f"  SYMLINK {pol_dir.name}/{old_name} -> {new_name} (target updated={new_target != old_target})")
                renamed += 1
                if apply:
                    item.unlink()
                    os.symlink(new_target, dst)
            elif item.is_dir():
                if not (item / ".rsj_ckpt_shim").exists() and new_name == old_name:
                    continue
                dst = ckpt_dir / new_name
                if dst != item and dst.exists():
                    raise RuntimeError(f"[checkpoints] destination exists: {dst}")
                if dst != item:
                    print(f"  DIR     {pol_dir.name}/{old_name} -> {new_name}")
                    renamed += 1
                    if apply:
                        item.rename(dst)
                target_dir = dst if apply else item
                # Update symlinks and shim text files inside
                for sub in sorted(target_dir.rglob("*")):
                    if sub.is_symlink():
                        ot = os.readlink(sub)
                        nt = _replace_model_path_refs(ot)
                        if nt != ot:
                            relinked += 1
                            if apply:
                                sub.unlink()
                                os.symlink(nt, sub)
                    elif sub.is_file() and sub.name in ("lingbotvla_cli.yaml", "config.py"):
                        txt = sub.read_text(encoding="utf-8", errors="ignore")
                        ntxt = _replace_model_path_refs(txt)
                        if ntxt != txt:
                            patched_files += 1
                            print(f"    PATCH {sub.relative_to(ROOT)}")
                            if apply:
                                sub.write_text(ntxt, encoding="utf-8")
    print(f"  summary: renamed={renamed}, inner_symlinks_updated={relinked}, shim_files_patched={patched_files}")


def _migrate_eval_results(apply: bool) -> None:
    print("\n=== [eval_result/{S1,S3} ckpt_name] ===")
    dir_moves: list[tuple[Path, Path, str, str]] = []
    ckpt_map: dict[str, str] = {}
    for stage in ("S1", "S3"):
        st_root = ROOT / "eval_result" / stage
        if not st_root.is_dir():
            continue
        for seed_dir in sorted(st_root.glob("*/*/*/*/*")):
            if not seed_dir.is_dir():
                continue
            m = re.match(r"^(\d+_ckpt_name=)([^,]+)(,.*)?$", seed_dir.name)
            if not m:
                continue
            old_ckpt = m.group(2)
            new_ckpt = rename_run_name(old_ckpt)
            if new_ckpt == old_ckpt:
                continue
            dst = seed_dir.parent / f"{m.group(1)}{new_ckpt}{m.group(3) or ''}"
            if dst.exists():
                raise RuntimeError(f"[eval_result] destination exists: {dst}")
            dir_moves.append((seed_dir, dst, old_ckpt, new_ckpt))
            ckpt_map[old_ckpt] = new_ckpt

    print(f"  seed_dirs to rename: {len(dir_moves)} across {len(ckpt_map)} distinct ckpt names")
    for old_ckpt, new_ckpt in sorted(ckpt_map.items()):
        cnt = sum(1 for _, _, o, _ in dir_moves if o == old_ckpt)
        print(f"    ({cnt:3d}) {old_ckpt} -> {new_ckpt}")

    # Also scan _resume_*.json and _result.json inside eval_result/{S1,S3}
    json_updates = 0
    # Replace longest old ckpt names first, then any bare old group_safe_tasks
    repl_pairs = sorted(ckpt_map.items(), key=lambda kv: -len(kv[0]))
    for old_g, new_g in sorted(V1_TO_V2_GROUP.items(), key=lambda kv: -len(kv[0])):
        repl_pairs.append((f"{old_g}_safe_tasks", f"{new_g}_safe_tasks"))

    for src, dst, _, _ in dir_moves:
        if apply:
            src.rename(dst)

    for stage in ("S1", "S3"):
        st_root = ROOT / "eval_result" / stage
        if not st_root.is_dir():
            continue
        for jf in sorted(list(st_root.rglob("_resume_*.json")) + list(st_root.rglob("_result.json"))):
            txt = jf.read_text(encoding="utf-8", errors="ignore")
            ntxt = txt
            for old_s, new_s in repl_pairs:
                ntxt = ntxt.replace(old_s, new_s)
            if ntxt != txt:
                json_updates += 1
                if apply:
                    jf.write_text(ntxt, encoding="utf-8")
    print(f"  json files (_result.json / _resume_*.json) to update: {json_updates}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--apply", action="store_true")
    args = parser.parse_args()

    _rename_runs_tree(ROOT / "data" / "RoboSafeJanus-Model", "data/RoboSafeJanus-Model", args.apply)
    _rename_runs_tree(ROOT / "data" / "RoboSafeJanus-Wandb", "data/RoboSafeJanus-Wandb", args.apply)
    _migrate_checkpoints(args.apply)
    _migrate_eval_results(args.apply)
    print(f"\n[migrate_local_models_v2] {'DONE (applied)' if args.apply else 'DRY-RUN OK (no changes made)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
