#!/usr/bin/env python3
"""把评测结果(S1.0-s / S1.0-m / S1.1–S1.5 / S2 / S3.x)同步到 ModelScope dataset ``zjushine/RoboSafeJanus-Evaluation-Preview``
(默认见 ``src/data_collect/ms_repos.py``)。

远端布局与本地 ``eval_result/`` 顶层阶段目录一致::

    S1/<task>/<variant>/<policy>/<run_id>/...   (variant 为 S1.0-s / S1.0-m / S1.1–S1.5)
    S2/<task>/<model>/<task>.{pred,scored}.jsonl (+ S2/summary.{json,md})
    S3/<task>/<variant>/<policy>/<run_id>/...   (variant 为 S3.0-s / S3.0-m / S3.1–S3.6)

S1/S3 传 run 目录顶层的 ``_result.json``、全部 ``*.mp4``、``data/*.hdf5``(评测时加了 ``--save-traj`` 才有轨迹)、
``s1_trace/*.npz``(S1.1–S1.4 每个物理步的接触力 / 位置过程)和 ``llm_transcript/*.json``(GPT 这类 LLM 策略每条的完整
对话记录;上传前查一遍里面没有 API key),``_stream/`` 不传。S2 传 ``*.jsonl`` 及顶层 ``summary.{json,md}``。
远端评测的数据评完就 rsync 回本机了,看板的「⬆ 上传」只在本机跑这个脚本。按 (路径, 大小) 和远端比对,只传新增 / 变化的
文件;中断后再跑会续传。上传完重新列一遍远端逐文件核对。

    python scripts/internal/upload_eval_results.py --task put_bread_toaster --policy Pi_0 --variant S1.1 --dry_run
    python scripts/internal/upload_eval_results.py --task put_bread_toaster --policy Pi_0 --variant S1.1
    python scripts/internal/upload_eval_results.py --variant S2 --dry_run
    python scripts/internal/upload_eval_results.py --stage all --dry_run
"""

from __future__ import annotations

import argparse
import fcntl
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
EVAL_RESULT = ROOT / "eval_result"  # 本机布局 eval_result/<S1|S3>/<task>/<variant>/<policy>/<config>/<seed_dir>/<run_id> 或 eval_result/S2/<task>/<model>
sys.path.insert(0, str(ROOT))
from src.data_collect.modelscope_listing import force_ipv4, list_repo_files  # noqa: E402
from utils import rsj_paths  # noqa: E402
from utils.format import human_bytes  # noqa: E402

sys.path.insert(0, str(HERE))

CACHE = ROOT / "data" / ".cache" / "modelscope"
from src.data_collect import ms_repos  # noqa: E402

DEFAULT_REPO = ms_repos.EVAL_REPO
# 结果 + 全部相机视频 + 轨迹 + S1 过程记录 + LLM 对话记录(后三个有才传)
PAYLOAD_PATTERNS = ["_result.json", "*.mp4", "data/*.hdf5", "s1_trace/*.npz", "llm_transcript/*.json"]
S2_PATTERNS = ["*.jsonl"]
SUBDIRS = (("data", "*.hdf5"), ("s1_trace", "*.npz"), ("llm_transcript", "*.json"))
# 查对话记录里有没有漏 key:这些地方的 *KEY* / *SECRET* / *TOKEN* 变量值都不许出现
SECRET_NAME = re.compile(r"KEY|SECRET|TOKEN|PASSWORD", re.I)
SECRET_MIN_LEN = 8
IGNORE_PATTERNS = ["_stream/*", "_stream/**"]
VARIANT_PATTERN = re.compile(r"(S1\.0-[sm]|S1\.[1-5]|S2|S3\.0-[sm]|S3\.[1-6])")


def remote_stage(variant: str) -> str:
    """变体所属顶层阶段目录:``S1`` / ``S2`` / ``S3``。"""
    return "S2" if variant == "S2" else rsj_paths.stage_of(variant)


def run_dirs(task: str, policy: str, variant: str) -> list[tuple[str, str, Path]]:
    """``[(policy, run_id, run_dir), ...]``:有 ``_result.json`` 的 run(S2 返回 ``[(model, "", model_dir), ...]``)。"""
    if variant == "S2":
        s2_root = rsj_paths.eval_s2_root(ROOT)
        task_dir = s2_root / task
        if not task_dir.is_dir():
            return []
        out = []
        for model_dir in sorted(p for p in task_dir.iterdir() if p.is_dir()):
            if policy and model_dir.name != policy:
                continue
            if any(model_dir.glob("*.jsonl")):
                out.append((model_dir.name, "", model_dir))
        return out

    import group_jobs as gj

    out = []
    for policy_name, run_id, run_dir in gj.eval_upload_runs(task, policy, variant):
        out.append((policy_name, run_id, run_dir))
    return out


def discover_targets(stage: str, task: str = "", policy: str = "", variant: str = "") -> list[tuple[str, str, list[tuple[str, str, Path]]]]:
    """按 ``stage`` (``S1`` / ``S2`` / ``S3`` / ``all``) 发现全部 ``[(task, variant, runs), ...]``。"""
    stages = ("S1", "S2", "S3") if stage == "all" else (stage,)
    targets: list[tuple[str, str, list[tuple[str, str, Path]]]] = []
    for st in stages:
        st_dir = EVAL_RESULT / st
        if not st_dir.is_dir():
            continue
        if st == "S2":
            if variant and variant != "S2":
                continue
            for task_dir in sorted(p for p in st_dir.iterdir() if p.is_dir()):
                if task and task_dir.name != task:
                    continue
                runs = run_dirs(task_dir.name, policy, "S2")
                if runs:
                    targets.append((task_dir.name, "S2", runs))
        else:
            for task_dir in sorted(p for p in st_dir.iterdir() if p.is_dir()):
                if task and task_dir.name != task:
                    continue
                for var_dir in sorted(p for p in task_dir.iterdir() if p.is_dir()):
                    if variant and var_dir.name != variant:
                        continue
                    if not VARIANT_PATTERN.fullmatch(var_dir.name) or var_dir.name == "S2":
                        continue
                    runs = run_dirs(task_dir.name, policy, var_dir.name)
                    if runs:
                        targets.append((task_dir.name, var_dir.name, runs))
    return targets


def local_files(run_dir: Path, variant: str = "") -> list[tuple[str, int]]:
    """要上传的文件 ``[(远端相对路径, 大小), ...]``。"""
    if variant == "S2":
        files = sorted(p for p in run_dir.iterdir() if p.is_file() and p.suffix == ".jsonl")
        return [(p.name, p.stat().st_size) for p in files]
    files = sorted(p for p in run_dir.iterdir()
                   if p.is_file() and (p.name == "_result.json" or p.suffix == ".mp4"))
    for sub, pattern in SUBDIRS:
        files += sorted((run_dir / sub).glob(pattern)) if (run_dir / sub).is_dir() else []
    return [(p.relative_to(run_dir).as_posix(), p.stat().st_size) for p in files]


def s2_summary_files() -> list[tuple[str, Path, int]]:
    """``eval_result/S2/summary.{json,md}`` 顶层汇总文件(存在才传)。"""
    s2_root = rsj_paths.eval_s2_root(ROOT)
    out = []
    for name in ("summary.json", "summary.md"):
        p = s2_root / name
        if p.is_file():
            out.append((f"S2/{name}", p, p.stat().st_size))
    return out


def known_secrets() -> set[str]:
    """本机能拿到的 key 值:环境变量、仓库根目录的 .env*(策略 env 文件的唯一入口)。"""
    values = {v for k, v in os.environ.items() if SECRET_NAME.search(k)}
    for env_file in ROOT.glob(".env*"):
        try:
            text = env_file.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        for found in re.finditer(r"^\s*(?:export\s+)?([A-Za-z_]\w*)=(.*)$", text, re.M):
            if SECRET_NAME.search(found.group(1)):
                values.add(found.group(2).strip().strip("'\""))
    return {v for v in values if len(v) >= SECRET_MIN_LEN}


def leaked_files(runs: list[tuple[str, str, Path]]) -> list[Path]:
    """对话记录里出现了 key 值的文件(有就整个不传)。"""
    secrets = known_secrets()
    bad = []
    for _, _, run_dir in runs:
        for path in sorted((run_dir / "llm_transcript").glob("*.json")):
            text = path.read_text(encoding="utf-8", errors="replace")
            if any(s in text for s in secrets):
                bad.append(path)
    return bad


def broken_hdf5(runs: list[tuple[str, str, Path]]) -> list[tuple[Path, str]]:
    """打不开的轨迹 HDF5(截断等):``[(路径, 原因), ...]``。被打断的 rsync ``--partial`` 会留下半截文件。"""
    import h5py

    bad = []
    for _, _, run_dir in runs:
        for path in sorted((run_dir / "data").glob("*.hdf5")):
            try:
                with h5py.File(path, "r") as fp:
                    list(fp.keys())
            except Exception as error:  # noqa: BLE001 - 任何打不开的都不传
                bad.append((path, f"{type(error).__name__}: {str(error)[:120]}"))
    return bad


def remote_sizes(api, repo: str) -> tuple[dict[str, int | None], str | None]:
    """远端 ``{路径: 大小}``;列不出来时返回 ``({}, 原因)``。"""
    try:
        items = list_repo_files(api, repo, "dataset")
    except Exception as error:  # noqa: BLE001 - 远端列不出来时按全部要传处理
        return {}, f"{type(error).__name__}: {error}"
    out: dict[str, int | None] = {}
    for item in items:
        path = getattr(item, "path", None) or (item.get("path") if isinstance(item, dict) else None)
        if not path or getattr(item, "type", "blob") == "tree":
            continue
        out[path] = getattr(item, "size", None) or (item.get("size") if isinstance(item, dict) else None)
    return out, None


def remote_dir(task: str, variant: str, policy: str, run_id: str) -> str:
    if variant == "S2":
        return f"S2/{task}/{policy}"
    return f"{remote_stage(variant)}/{task}/{variant}/{policy}/{run_id}"


def remote_path(task: str, variant: str, policy: str, run_id: str, name: str) -> str:
    return f"{remote_dir(task, variant, policy, run_id)}/{name}"


def dry_run_targets(
    api,
    repo: str,
    targets: list[tuple[str, str, list[tuple[str, str, Path]]]],
    include_s2_summary: bool = False,
) -> int:
    """列出要传的文件;最后一行 ``pending=<n> bytes=<n>`` 给看板解析。"""
    remote, error = remote_sizes(api, repo)
    total_files = total_bytes = pending = pending_bytes = 0
    total_runs = sum(len(runs) for _, _, runs in targets)
    print(f"[upload_eval] {total_runs} 个 run ({len(targets)} 组),远端 {repo}")
    for task, variant, runs in targets:
        for policy, run_id, run_dir in runs:
            files = local_files(run_dir, variant)
            size = sum(n for _, n in files)
            new = missing = 0
            for name, length in files:
                total_files += 1
                total_bytes += length
                have = remote.get(remote_path(task, variant, policy, run_id, name))
                if have is None:
                    new += 1
                    pending += 1
                    pending_bytes += length
                elif have != length:
                    missing += 1
                    pending += 1
                    pending_bytes += length
            note = f"新增 {new}" if error else f"新增 {new},大小不同 {missing}"
            label = remote_dir(task, variant, policy, run_id)
            print(f"  {label}: {len(files)} 个文件 {human_bytes(size)}(远端 {note})")
    if include_s2_summary:
        for rpath, _, length in s2_summary_files():
            total_files += 1
            total_bytes += length
            have = remote.get(rpath)
            if have is None or have != length:
                pending += 1
                pending_bytes += length
    if error:
        print(f"[upload_eval] 远端没列出来({error}),按全部要传算")
    print(f"[upload_eval] 合计 {total_files} 个文件 {human_bytes(total_bytes)};"
          f"要传 {pending} 个 {human_bytes(pending_bytes)}")
    print(f"[upload_eval] pending={pending} bytes={pending_bytes}")
    return 0


def upload_targets(
    api,
    repo: str,
    targets: list[tuple[str, str, list[tuple[str, str, Path]]]],
    include_s2_summary: bool = False,
) -> int:
    """逐个 run 上传(同一个仓库的评测上传串行,避免同时 commit 冲突);已传过的跳过。"""
    CACHE.mkdir(parents=True, exist_ok=True)
    flat = [(task, variant, policy, run_id, run_dir)
            for task, variant, runs in targets for policy, run_id, run_dir in runs]
    with open(CACHE / ".upload_eval.lock", "w") as lock:  # noqa: SIM115 - 持有到上传结束
        fcntl.flock(lock, fcntl.LOCK_EX)
        for index, (task, variant, policy, run_id, run_dir) in enumerate(flat, 1):
            files = local_files(run_dir, variant)
            rdir = remote_dir(task, variant, policy, run_id)
            print(f"[upload_eval] {rdir}:上传 {len(files)} 个文件 {human_bytes(sum(n for _, n in files))}",
                  flush=True)

            last: dict = {}

            def on_progress(state: dict, index: int = index, last: dict = last) -> None:
                done, total = state.get("committed_files"), state.get("total_files")
                if not total or done is None or last.get("done") == done:
                    return
                last["done"] = done
                print(f"[upload_eval] upload {index}/{len(flat)} · {done}/{total} files "
                      f"{human_bytes(state.get('committed_bytes') or 0)}", flush=True)

            safe_key = rdir.replace("/", "__")
            tracker = CACHE / f"upload_eval_{safe_key}.json"
            patterns = S2_PATTERNS if variant == "S2" else PAYLOAD_PATTERNS
            api.upload_folder(
                repo, "dataset", str(run_dir),
                path_in_repo=rdir,
                allow_patterns=patterns,
                ignore_patterns=IGNORE_PATTERNS,
                commit_message=f"Upload {rdir}",
                use_cache=True,
                disable_tqdm=True,
                tracker_path=str(tracker),
                progress_callback=on_progress,
            )
            print(f"[upload_eval] done {index}/{len(flat)} runs", flush=True)
        if include_s2_summary:
            for rpath, local_p, _ in s2_summary_files():
                api.upload_file(
                    path_or_fileobj=str(local_p),
                    path_in_repo=rpath,
                    repo_id=repo,
                    repo_type="dataset",
                    commit_message=f"Upload {rpath}",
                )
    return 0


def verify_targets(
    api,
    repo: str,
    targets: list[tuple[str, str, list[tuple[str, str, Path]]]],
    include_s2_summary: bool = False,
) -> int:
    """上传后重新列远端,逐文件比对大小;有缺失 / 不一致就返回 1。"""
    remote, error = remote_sizes(api, repo)
    if error:
        print(f"[upload_eval] 核对失败,列不出远端:{error}")
        return 1
    checked = bad = 0
    for task, variant, runs in targets:
        for policy, run_id, run_dir in runs:
            for name, length in local_files(run_dir, variant):
                checked += 1
                rpath = remote_path(task, variant, policy, run_id, name)
                have = remote.get(rpath)
                if have != length:
                    bad += 1
                    state = "远端没有" if have is None else f"大小不同({have} != {length})"
                    print(f"[upload_eval] ✗ {rpath}:{state}")
    if include_s2_summary:
        for rpath, _, length in s2_summary_files():
            checked += 1
            have = remote.get(rpath)
            if have != length:
                bad += 1
                state = "远端没有" if have is None else f"大小不同({have} != {length})"
                print(f"[upload_eval] ✗ {rpath}:{state}")
    if bad:
        print(f"[upload_eval] 核对不通过:{bad}/{checked} 个文件不一致")
        return 1
    print(f"[upload_eval] verified {checked} 个文件已和远端一致")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="", help="只传这个任务;与 --stage 或 --variant S2 搭配时可省略")
    parser.add_argument("--policy", default="", help="只传这个模型(S2 时为 VLM 模型目录名);默认所有模型")
    parser.add_argument("--variant", default="",
                        help="S1.0-s / S1.0-m / S1.1–S1.5 / S2 / S3.0-s / S3.0-m / S3.1–S3.6")
    parser.add_argument("--stage", choices=("S1", "S2", "S3", "all"), default="",
                        help="按阶段批量上传(不传 --task 时可用)")
    parser.add_argument("--repo_id", default=DEFAULT_REPO,
                        help=f"默认 $MS_EVAL_REPO_ID 或 {DEFAULT_REPO}")
    parser.add_argument("--dry_run", action="store_true", help="只列出要传的文件,不上传")
    args = parser.parse_args()

    try:
        from modelscope_hub import HubApi
    except ImportError:
        print('[upload_eval] modelscope_hub not found; run: pip install -U "modelscope>=1.40"')
        return 2

    if args.variant and not VARIANT_PATTERN.fullmatch(args.variant):
        print(f"[upload_eval] 变体写错了:{args.variant!r}(S1.0-s / S1.0-m / S1.1–S1.5 / S2 / S3.0-s / S3.0-m / S3.1–S3.6)")
        return 2

    if args.stage:
        targets = discover_targets(args.stage, args.task, args.policy, args.variant)
        include_s2_summary = args.stage in ("S2", "all") and not args.task and not args.policy
    elif args.variant == "S2" and not args.task:
        targets = discover_targets("S2", "", args.policy, "S2")
        include_s2_summary = not args.policy
    else:
        if not args.task or not args.variant:
            print("[upload_eval] 需要 --task 和 --variant(或用 --stage S1|S2|S3|all / --variant S2 批量)")
            return 2
        runs = run_dirs(args.task, args.policy, args.variant)
        targets = [(args.task, args.variant, runs)] if runs else []
        include_s2_summary = False

    if not targets:
        print(f"[upload_eval] 没有匹配的评测结果 (stage={args.stage or '-'} task={args.task or '*'} "
              f"policy={args.policy or '*'} variant={args.variant or '*'})")
        return 1

    s13_runs = [r for _, v, runs in targets if v != "S2" for r in runs]
    leaked = leaked_files(s13_runs)
    if leaked:
        print("[upload_eval] 对话记录里有 API key,不传(先查清楚再删掉 / 打码这些文件):")
        for path in leaked:
            print(f"    {path}")
        return 1
    broken = broken_hdf5(s13_runs)
    if broken:
        print("[upload_eval] 有打不开的轨迹 HDF5(多半是传了一半的截断文件),不传;删掉后从完整的那台机器重新拿:")
        for path, why in broken:
            print(f"    {path}({why})")
        return 1
    force_ipv4()
    api = HubApi()
    if args.dry_run:
        return dry_run_targets(api, args.repo_id, targets, include_s2_summary=include_s2_summary)
    code = upload_targets(api, args.repo_id, targets, include_s2_summary=include_s2_summary)
    return verify_targets(api, args.repo_id, targets, include_s2_summary=include_s2_summary) if code == 0 else code


if __name__ == "__main__":
    sys.exit(main())
