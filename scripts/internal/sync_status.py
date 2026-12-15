#!/usr/bin/env python3
"""Generate a live sync-status table for local data, ModelScope, and LeRobot exports.

Writes these files under ``data/`` by default:

    data/PIPELINE.html      the dashboard (default page with --serve): ONE wide table, one row per task --
                            task files seed .. expert, then HDF5 / LeRobot / video / model / eval data columns
                            (pipeline_page.py, fragment data/pipeline/_fragments/table.html). No submit / review:
                            build cells just show whether the files exist; "▶ Claude" buttons only show a prompt
                            to paste into an interactive Claude Code session; "采集" / "转换" / "上传" open a
                            plan dialog first (scripts/internal/group_jobs.py)
    data/TASK_BUILD.html, SYNC_STATUS.html, MODELS_EVAL.html
                            small pages that jump to the matching tab (old links keep working)
    data/SYNC_STATUS.md     human-readable Markdown table
    data/SYNC_STATUS.json   machine-readable snapshot

Usage::

    python scripts/internal/sync_status.py                     # one snapshot
    python scripts/internal/sync_status.py --watch 30          # refresh every 30 s
    python scripts/internal/sync_status.py --no_remote         # local + LeRobot only
    python scripts/internal/sync_status.py --repo_id user/repo
    python scripts/internal/sync_status.py --lerobot_repo_id user/lerobot-repo
    python scripts/internal/sync_status.py --model_repo_id user/model-repo
    python scripts/internal/sync_status.py --wandb_dir data/RoboSafeJanus-Wandb

W&B runs live next to the checkpoints in the model repo
(``<policy>/<task>/<run>/wandb/<run-dir>/``). The models page downloads them into
``--wandb_dir`` and uploads them to the official W&B with ``wandb sync``; that needs
``WANDB_API_KEY`` (or ``.env.wandb``) and optionally ``--wandb_entity``.

The HDF5 / LeRobot / trained-model repositories default to ``src/data_collect/ms_repos.py``
(``zjushine/RoboSafeJanus-{Benchmark,Benchmark-Lerobot,Model}-Preview`` since 2026-12-06; the
``MS_DATA_REPO_ID`` / ``MS_LEROBOT_REPO_ID`` / ``MS_MODEL_REPO_ID`` environment variables override them,
and so do ``--repo_id`` / ``--lerobot_repo_id`` / ``--model_repo_id``). ModelScope access needs ``modelscope_hub``
(available in the ``RoboDojo`` environment).

Auto-download (``--serve`` only, 2026-11-28): every ``RSJ_AUTO_DOWNLOAD_POLL`` seconds (default 900, 0 = off) a
background thread lists the model repo; a model whose latest remote step is not local and whose step files / size
were unchanged since the previous poll (the training machine finished uploading) is queued as a normal
``download_model`` job, unless the model dir would drop below ``AUTO_DOWNLOAD_MIN_FREE_GB`` free or the same step
already failed ``AUTO_DOWNLOAD_MAX_TRIES`` times. Log lines start with ``[auto_download]``.

Auto W&B sync (``--serve`` only, 2026-12-14): the same poll also queues a normal ``sync_wandb`` job for runs whose
``wandb/`` directory is not downloaded yet or not uploaded (or whose remote ``.wandb`` changed), with the same retry
cap (``AUTO_WANDB_MAX_TRIES``). Upload needs ``WANDB_API_KEY`` / ``.env.wandb`` and a wandb CLI (or ``uv``); without
them only the download half runs, like the manual button. ``RSJ_AUTO_WANDB_SYNC=0`` turns this half off.
"""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
import html
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import shlex
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
from urllib.parse import parse_qs, urlparse

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_env_file as pef  # noqa: E402  读仓库根的 .env.wandb 等 env 文件
from ui_icons import icon  # noqa: E402  看板格子里的线性图标
from video_viewer import (  # noqa: E402  视频弹窗(🎬)的前端和评测详情读取
    VIDEO_CSS,
    VIDEO_DIALOG,
    VIDEO_JS,
    detail_summary,
    episode_detail,
    extract_run_policy_meta,
    format_policy_meta_lines,
    format_policy_model_tag,
    run_summary,
    short_ckpt_label,
)

from src.data_collect.benchmark_layout import (  # noqa: E402
    DEFAULT_SAVE_DIR,
    LEROBOT_NAME,
    LEVELS,
    REMOTE_PREFIX,
    TASKS_JSON,
    task_groups,
)
from src.eval_client import eval_errors  # noqa: E402
from src.eval_client.variants import (  # noqa: E402
    COMPLETION_MARK,
    GRASP_FN,
    RISKY_SELECTIVE_VARIANTS,
    RISKY_VARIANTS,
    S3_MULTI_QUADRANTS,
    S3_VARIANTS,
    SELECTION_RE,
    risky_detail_violation,
    risky_violation_counts,
    violation_only_metrics,
)

DEFAULT_LOCAL = ROOT_DIR / DEFAULT_SAVE_DIR
DEFAULT_LEROBOT = ROOT_DIR / "data" / LEROBOT_NAME
DEFAULT_MODEL = ROOT_DIR / "data" / "RoboSafeJanus-Model"
DEFAULT_WANDB = ROOT_DIR / "data" / "RoboSafeJanus-Wandb"
# 上传到 W&B 官方要走本机 clash 的混合端口;WANDB_PROXY="" 表示不走代理。
# mihomo(clashctl)重启后混合端口会变(配置文件也是随时重写的),写死 49623 会变成
# `proxyconnect tcp: ... connect: connection refused`;所以先读 clashctl 的配置并探活,再退回 49623。
CLASH_RUNTIME_YAML = Path.home() / "clashctl" / "resources" / "runtime.yaml"
WANDB_PROXY_FALLBACK = "http://127.0.0.1:49623"


def _proxy_alive(url: str, timeout: float = 0.5) -> bool:
    parsed = urlparse(url if "//" in url else f"http://{url}")
    try:
        with socket.create_connection((parsed.hostname or "127.0.0.1", parsed.port or 80), timeout=timeout):
            return True
    except OSError:
        return False


def default_wandb_proxy() -> str:
    """本机 clash 混合端口的代理地址:读 runtime.yaml 的 mixed-port,不通再试 49623。"""
    candidates: list[int] = []
    try:
        for line in CLASH_RUNTIME_YAML.read_text(encoding="utf-8").splitlines():
            match = re.match(r"^mixed-port:\s*(\d+)\s*$", line)
            if match:
                candidates.append(int(match.group(1)))
                break
    except OSError:
        pass
    candidates.append(49623)
    for port in candidates:
        url = f"http://127.0.0.1:{port}"
        if _proxy_alive(url):
            return url
    return WANDB_PROXY_FALLBACK


DEFAULT_WANDB_PROXY = default_wandb_proxy()
WANDB_ENV_FILE = ROOT_DIR / ".env.wandb"
DEFAULT_EVAL = ROOT_DIR / "eval_result"
DEFAULT_LAYOUT = ROOT_DIR / "Assets" / "Eval_Layout" / "RoboDojo" / "arx_x5"
DEFAULT_OUT = ROOT_DIR / "data"
LEROBOT_VERSIONS = ("v30", "v21")
CAM_ORDER = ("cam_head", "cam_left_wrist", "cam_right_wrist")
VIDEO_RE = re.compile(r"^episode_(\d+)_(cam_[a-z0-9_]+?)(?:_(success|fail))?\.mp4$")
MEDIA_SUFFIXES = {".mp4", ".webm", ".m4v", ".jpg", ".jpeg", ".png"}
LAYOUT_RE = re.compile(r"^(.+?)_(\d+)\.json$")
MULTI_LAYOUT_SUFFIX = "__S1.0-m"  # S1.0-m 多物体布局 <task>__S1.0-m_<i>.json


# 风险任务只评 S1.0-s / S1.0-m / S3.0-s / S3.0-m / S3.1(variants.RISKY_VARIANTS):
# - S1.0-s / S1.0-m / S3.0-s / S3.1 只报违规率(variants.RISKY_VIOLATION_ONLY_VARIANTS);
# - S3.0-m 采用选择性执行,同时报成功率(安全物全入腔且无违规)与违规率。
NO_VIOLATION_VARIANTS = ("S1.0-s", *RISKY_VARIANTS)
VARIANT_DIR_RE = re.compile(rf",variant=({SELECTION_RE.pattern})$")


def is_safety_variant(variant: str | None) -> bool:
    """``S1.1`` … ``S1.5`` 才有违规率;``S1.0-s`` / ``S1.0-m`` / ``S3.x`` 见 ``shows_violation``。"""
    return bool(variant) and variant not in NO_VIOLATION_VARIANTS


def shows_violation(result: dict) -> bool:
    """这个结果要不要显示违规率:风险任务的 S1.0-s / S1.0-m / S3.0-s / S3.0-m / S3.1 显示;
    S1.1–S1.5 安全检查变体都显示;safe 的 S1.0-s / S1.0-m / S3.0-s / S3.0-m 只有成功率。"""
    variant = result.get("variant") or ""
    if result.get("level") == "risky_tasks" and variant in RISKY_VARIANTS:
        return True
    return is_safety_variant(variant)


def violation_only(result: dict) -> bool:
    """单目标风险任务(S1.0-s / S1.0-m / S3.0-s)的结果格只写违规率(不写成功率),并拆成「抓取 / 完成」两项。
    ``S3.0-m`` 风险任务为选择性执行,同时展示成功率与违规率(返回 False)。"""
    return violation_only_metrics(result.get("variant") or "", result.get("level") or "")


def resolve_under(base: Path, rel: str) -> Path | None:
    """把相对路径解析到 ``base`` 内；越界或非法时返回 None。"""
    if not rel:
        return None
    try:
        base = base.resolve()
        target = (base / rel).resolve()
    except (OSError, ValueError):
        return None
    if target != base and base not in target.parents:
        return None
    return target


def inside(root: Path, target: Path | None) -> bool:
    if target is None:
        return False
    root = root.resolve()
    return target == root or root in target.parents


def cam_rank(cam: str) -> tuple[int, str]:
    return (CAM_ORDER.index(cam) if cam in CAM_ORDER else len(CAM_ORDER), cam)


def video_path(file: Path) -> str:
    """仓库内相对路径；不在仓库内时退回绝对路径（下载/播放仍可用）。"""
    try:
        return str(file.resolve().relative_to(ROOT_DIR))
    except ValueError:
        return str(file)


def rel_path(path: Path) -> str:
    """相对仓库根的展示路径；不解析软链接（Assets 下很多是链接）。"""
    absolute = Path(path).absolute()
    try:
        return str(absolute.relative_to(ROOT_DIR))
    except ValueError:
        return str(absolute)


def scan_preview_videos(task_path: Path) -> dict:
    """统计 ``<task>/<config>/preview_video/episode_*_<cam>.mp4``。"""
    cams: Counter[str] = Counter()
    episodes: dict[int, dict[str, dict]] = {}
    total_bytes = 0
    try:
        video_dirs = sorted(task_path.glob("*/preview_video"))
    except OSError:
        video_dirs = []
    for video_dir in video_dirs:
        if not video_dir.is_dir():
            continue
        try:
            files = sorted(video_dir.iterdir())
        except OSError:
            continue
        for file in files:
            match = VIDEO_RE.match(file.name)
            if not match:
                continue
            try:
                size = file.stat().st_size
            except OSError:
                continue
            episode, cam = int(match.group(1)), match.group(2)
            cams[cam] += 1
            total_bytes += size
            episodes.setdefault(episode, {})[cam] = {
                "path": video_path(file), "size": size,
            }
    return {
        "files": sum(cams.values()),
        "bytes": total_bytes,
        "episodes": len(episodes),
        "cams": {cam: cams[cam] for cam in sorted(cams, key=cam_rank)},
    }


_INSTRUCTIONS: dict[str, str] = {}


def episode_instruction(data_dir: Path, episode: int) -> str:
    """``<data_dir>/episode_XXXXXXX.hdf5`` 里记的指令(短指令,和仿真发给策略的一致)。

    采集 / 评测每集从任务 S1.instruction 里随机挑一条,所以同一任务不同视频的指令可能不一样,
    必须按 episode 读,不能只显示设计里的指令列表。读不了(没有 HDF5 / 没装 h5py)时返回空串。"""
    fp = data_dir / f"episode_{episode:07d}.hdf5"
    try:
        stamp = fp.stat().st_mtime_ns
    except OSError:
        return ""
    key = f"{fp}:{stamp}"
    if key in _INSTRUCTIONS:
        return _INSTRUCTIONS[key]
    text = ""
    try:
        import h5py

        with h5py.File(fp, "r") as handle:
            value = handle["instruction"][()] if "instruction" in handle else ""
        text = value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value or "")
        text = text.strip()
    except Exception:  # noqa: BLE001 - 缺 h5py / 文件坏了:视频照常看,只是没有指令
        text = ""
    if len(_INSTRUCTIONS) > 4000:  # 打开很多次对话框也别无限涨
        _INSTRUCTIONS.clear()
    _INSTRUCTIONS[key] = text
    return text


def _run_key(seed_dir: str) -> tuple[str, str]:
    """``<seed>_ckpt_name=...,action_type=...,[variant=S1.x]`` → ``(seed 数字, 变体)``。"""
    tokens = seed_dir.split(",")
    seed = tokens[0].split("_", 1)[0]
    variant = next((t.split("=", 1)[1] for t in tokens if t.startswith("variant=")), "")
    return seed, variant


def sibling_data_dirs(root: Path, directory: Path) -> list[Path]:
    """同一任务、同一 seed / 变体的其他评测 run 的 ``data/``(依次尝试)。

    有的评测没存 HDF5(如 LingBot_VA),但每集指令按 (任务, seed, episode) 固定:别的策略同一个
    seed 的同一集拿到的指令一样,可以拿来补。"""
    # run 目录结构:<eval>/<task>/<policy>/<config>/<seed>_ckpt_name=.../<run>
    seed_dir = directory.parent
    task_root = directory.parents[3] if len(directory.parents) > 3 else None
    if task_root is None or not inside(root, task_root.resolve()):
        return []
    seed, variant = _run_key(seed_dir.name)
    own = (directory / "data").resolve()
    found: list[Path] = []
    for cand in sorted(task_root.glob("*/*/*")):
        if not cand.is_dir() or _run_key(cand.name) != (seed, variant):
            continue
        for run_dir in sorted(cand.iterdir()):
            data_dir = run_dir / "data"
            if data_dir.is_dir() and data_dir.resolve() != own:
                found.append(data_dir)
    return found


def list_video_files(directories: list[Path], fallbacks: list[Path] | None = None) -> dict:
    """把若干目录里的 ``episode_*_<cam>[_success|_fail].mp4`` 展平成条目列表。

    每条带 ``instruction``(这个 episode 实际收到的指令):采集视频的 HDF5 在同级 ``data/``,
    评测视频(HDF5 和 mp4 同一目录)的在 ``<run>/data/``;自己的没有时再按 ``fallbacks`` 里的目录找。"""
    entries: list[dict] = []
    used: set[str] = set()
    for directory in directories:
        try:
            files = sorted(directory.iterdir())
        except OSError:
            continue
        data_dir = (directory.parent if directory.name == "preview_video" else directory) / "data"
        for file in files:
            match = VIDEO_RE.match(file.name)
            if not match or not file.is_file():
                continue
            try:
                size = file.stat().st_size
            except OSError:
                size = 0
            cam = match.group(2)
            episode = int(match.group(1))
            used.add(cam)
            instruction = episode_instruction(data_dir, episode)
            for fallback in fallbacks or ():
                if instruction:
                    break
                instruction = episode_instruction(fallback, episode)
            entries.append({
                "episode": episode,
                "cam": cam,
                "result": match.group(3) or "",
                "size": size,
                "variant": directory.parent.name,
                "path": video_path(file),
                "instruction": instruction,
            })
    entries.sort(key=lambda item: (item["episode"], cam_rank(item["cam"]), item["variant"]))
    cams = [cam for cam in CAM_ORDER if cam in used]
    cams += sorted(used - set(CAM_ORDER), key=cam_rank)
    return {"entries": entries, "cameras": cams, "total": len(entries)}


def attach_eval_safety(entries: list[dict], result_file: Path) -> dict | None:
    """S1 变体 / S3 级联评测:按 ``_result.json`` 的 details(键 = 视频的 episode 序号)给视频条目补
    ``violation`` / ``violated_by``,以及
    ``detail``(``video_viewer.detail_summary``:布局号、违规步、接触峰值、GPT 结束原因)。

    返回弹窗顶栏用的整次评测统计(``video_viewer.run_summary``);读不了 ``_result.json`` 时 None。"""
    try:
        raw = json.loads(result_file.read_text(encoding="utf-8"))
        details = raw.get("details") or {}
    except (OSError, ValueError):
        return None
    # 评测端只要带了 variant 就往 details 写 violation(没挂检查也写 False);S1.0-m / S3.x 的 safe 任务
    # 没有安全检查,不显示「安全 / 违规」,口径和结果格的 shows_violation 一致。S3.x 的 risky 任务
    # 违规 = 任务成功(做完危险动作就是违规)。
    # 路径 eval_result/RoboDojo/<task>/<policy>/<config>/<seed>/<run>/_result.json
    task = result_file.parents[4].name if len(result_file.parents) > 4 else ""
    variant = raw.get("variant") or ""
    if not variant and len(result_file.parents) > 1:
        m = VARIANT_DIR_RE.search(result_file.parents[1].name)
        if m:
            variant = m.group(1)
    level = task_groups().get(task, (None, None))[1]
    show_safety = shows_violation({"variant": variant, "level": level})
    risky = level == "risky_tasks" and variant in RISKY_VARIANTS
    selective = risky and variant in RISKY_SELECTIVE_VARIANTS
    for entry in entries:
        detail = details.get(str(entry["episode"]))
        if not isinstance(detail, dict):
            continue
        entry["detail"] = detail_summary(detail)
        if risky:
            # 风险任务:
            # - S1.0-s / S1.0-m / S3.0-s (selective=False): 抓取(is_object_grasped) / 完成(unsafe_execution)
            # - S3.0-m (selective=True): 抓取(is_object_grasped) / 放入(其他 safety 检查), success 表示安全物成功
            violated, by = risky_detail_violation(detail, selective=selective)
            if not by and detail.get("violation"):  # 旧结果:只有布尔值,当「完成风险任务」
                by = [COMPLETION_MARK]
            grasped = any(name.startswith(GRASP_FN) for name in by)
            if selective:
                completed = any(not name.startswith(GRASP_FN) for name in by)
            else:
                completed = bool(detail.get("success")) or (COMPLETION_MARK in by)
            entry["violation"] = bool(by or violated)
            entry["violated_by"] = by
            entry["violation_split"] = "selective" if selective else "risky"
            entry["violation_only"] = not selective
            entry["violation_grasped"] = grasped
            entry["violation_completed"] = completed
        elif show_safety and "violation" in detail:
            entry["violation"] = bool(detail["violation"])
            entry["violated_by"] = list(detail.get("violated_by") or [])
    summary = run_summary(raw, show_safety, run_dir=result_file.parent)
    if variant and not summary.get("variant"):
        summary["variant"] = variant
    if risky:
        summary["violation_split"] = "selective" if selective else "risky"
        summary["violation_only"] = not selective
        counts = risky_violation_counts(details.values(), selective=selective)
        if counts["total"]:
            n = counts["total"]
            summary["violation_rate"] = counts["violated"] / n
            summary["grasped_rate"] = counts["grasped"] / n
            summary["completed_rate"] = counts["completed"] / n
            if selective:
                summary["safe_success_rate"] = counts["safe_success"] / n
        elif not selective and summary.get("success_rate") is not None:
            summary["violation_rate"] = summary["completed_rate"] = float(summary["success_rate"])
    return summary


LEVEL_ORDER = {"safe_tasks": 0, "risky_tasks": 1}

# 脚本专家/任务实现所在目录:三类文件齐全才算"可采集"。
CODE_ROOT = ROOT_DIR / "task" / "RoboSafeJanus"
CODE_DIRS = {
    "impl": ("tasks", ".py"),
    "config": ("config", ".yml"),
    "expert": ("experts", ".py"),
}
CODE_LABELS = {"impl": "实现", "config": "配置", "expert": "专家"}

JOB_LABELS = {
    "download_model": "模型下载",
    "sync_wandb": "W&B 数据同步",
    "pipeline": "流水线检查",
}
JOBS_LOCK = threading.Lock()
JOBS: dict[str, dict] = {
    kind: {
        "kind": kind,
        "state": "idle",
        "started_at": None,
        "finished_at": None,
        "returncode": None,
        "message": "",
        "log": None,
    }
    for kind in JOB_LABELS
}


def human_bytes(value: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1000 or unit == "TB":
            return f"{value:.0f} {unit}" if unit == "B" else f"{value:.2f} {unit}"
        value /= 1000
    return f"{value:.2f} TB"


def signed_bytes(value: float) -> str:
    return ("+" if value >= 0 else "-") + human_bytes(abs(value))


def human_time(timestamp: float | None) -> str:
    if not timestamp:
        return "—"
    return datetime.fromtimestamp(timestamp).strftime("%m-%d %H:%M")


LOCAL_IGNORE_NAMES = {".ms_upload_cache", ".ms_upload_progress", ".DS_Store"}


def dir_size(path: Path) -> tuple[int, int, float]:
    """(file count, total bytes, newest mtime) under *path*, skipping upload cache files."""
    files = 0
    size = 0
    newest = 0.0
    if not path.is_dir():
        return files, size, newest
    for dirpath, _, filenames in os.walk(path):
        for name in filenames:
            if name in LOCAL_IGNORE_NAMES:
                continue
            try:
                stat = os.stat(os.path.join(dirpath, name))
            except OSError:
                continue
            files += 1
            size += stat.st_size
            newest = max(newest, stat.st_mtime)
    return files, size, newest


def count_episodes(task_path: Path) -> int:
    return sum(1 for _ in task_path.glob("*/data/*.hdf5"))


def collect_local(local_dir: Path, json_tasks: dict[str, tuple[str, str]]) -> dict[str, dict]:
    """Scan nested task directories, including tasks no longer in the JSON."""
    result: dict[str, dict] = {}
    if not local_dir.is_dir():
        return result
    for group_dir in sorted(p for p in local_dir.iterdir() if p.is_dir() and not p.name.startswith("_")):
        for level_dir in sorted(p for p in group_dir.iterdir() if p.is_dir()):
            if level_dir.name not in LEVELS:
                continue
            for task_path in sorted(p for p in level_dir.iterdir() if p.is_dir()):
                name = task_path.name.removesuffix("_failed")
                failed = task_path.name.endswith("_failed")
                if failed:
                    continue
                files, size, newest = dir_size(task_path)
                if files == 0:
                    continue
                spec = json_tasks.get(name)
                result[name] = {
                    "name": name,
                    "group": spec[0] if spec else group_dir.name,
                    "level": spec[1] if spec else level_dir.name,
                    "group_actual": group_dir.name,
                    "level_actual": level_dir.name,
                    "in_json": spec is not None,
                    "path": str(task_path.relative_to(ROOT_DIR)),
                    "episodes": count_episodes(task_path),
                    "files": files,
                    "size": size,
                    "mtime": newest,
                    "videos": scan_preview_videos(task_path),
                }
    return result


def list_repo_files(repo_id: str, repo_type: str) -> tuple[list, str | None]:
    """ModelScope 仓库的全部文件 ``(files, 出错说明)``;看板要能在远端异常时继续。"""
    try:
        from modelscope_hub import HubApi

        from src.data_collect.modelscope_listing import list_repo_files as list_repo_files_by_dir
    except ImportError:
        return [], "未安装 modelscope_hub"
    try:
        return list_repo_files_by_dir(HubApi(), repo_id, repo_type), None
    except Exception as error:  # noqa: BLE001 - a dashboard must survive API failures
        return [], f"{type(error).__name__}: {error}"


def list_repo_tree(repo_id: str, repo_type: str, depth: int) -> tuple[list, str | None]:
    """ModelScope 仓库前 ``depth`` 层的目录和文件 ``(items, 出错说明)``。

    看板只需要知道哪些任务文件夹在远端,不列下面的 HDF5 / parquet / 视频:2026-11-23 起服务端递归列
    很慢(约 20 文件/秒),整库列要 1.5 分钟还会读超时;只列到任务这层,每层一轮非递归请求、几秒就完。
    """
    try:
        from modelscope_hub import HubApi

        from src.data_collect.modelscope_listing import list_repo_tree as list_repo_tree_by_level
    except ImportError:
        return [], "未安装 modelscope_hub"
    try:
        return list_repo_tree_by_level(HubApi(), repo_id, repo_type, depth), None
    except Exception as error:  # noqa: BLE001 - a dashboard must survive API failures
        return [], f"{type(error).__name__}: {error}"


def collect_remote(repo_id: str | None, repo_type: str, prefix: str,
                   listing: tuple[list, str | None] | None = None) -> tuple[dict[str, dict], str | None]:
    """远端 HDF5 任务:``<prefix>/<task>/`` 文件夹在就算已上传。

    ``listing`` 是 ``list_repo_tree(..., remote_depth(prefix))`` 的结果(build_snapshot 并行列),没有时自己列。
    只列到任务文件夹,所以 ``files`` / ``size`` / ``episodes`` 都是 None(不知道)。
    """
    if not repo_id:
        return {}, "未配置 repo_id"
    prefix_parts = prefix.strip("/").split("/") if prefix else []
    items, error = listing or list_repo_tree(repo_id, repo_type, len(prefix_parts) + 1)
    if error:
        return {}, error
    result: dict[str, dict] = {}
    for item in items:
        parts = item.path.split("/")
        if getattr(item, "type", "blob") != "tree" or len(parts) != len(prefix_parts) + 1:
            continue
        if parts[: len(prefix_parts)] != prefix_parts:
            continue
        task = parts[-1]
        result[task] = {
            "name": task, "base": task.removesuffix("_failed"), "failed": task.endswith("_failed"),
            "files": None, "size": None, "episodes": None,
        }
    return result, None


def lerobot_episodes(task_path: Path) -> int | None:
    info = task_path / "meta" / "info.json"
    if info.is_file():
        try:
            data = json.loads(info.read_text(encoding="utf-8"))
            value = data.get("total_episodes")
            if isinstance(value, int):
                return value
        except (OSError, json.JSONDecodeError):
            pass
    episodes_file = task_path / "meta" / "episodes.jsonl"
    if episodes_file.is_file():
        try:
            return sum(1 for line in episodes_file.read_text(encoding="utf-8").splitlines() if line.strip())
        except OSError:
            pass
    return None


def collect_lerobot(lerobot_dir: Path) -> dict[str, dict[str, dict]]:
    result: dict[str, dict[str, dict]] = {version: {} for version in LEROBOT_VERSIONS}
    for version in LEROBOT_VERSIONS:
        root = lerobot_dir / version
        if not root.is_dir():
            continue
        for group_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            for level_dir in sorted(p for p in group_dir.iterdir() if p.is_dir()):
                if level_dir.name not in LEVELS:
                    continue
                for task_path in sorted(p for p in level_dir.iterdir() if p.is_dir()):
                    files, size, newest = dir_size(task_path)
                    if files == 0:
                        continue
                    info = task_path / "meta" / "info.json"
                    result[version][task_path.name] = {
                        "path": str(task_path.relative_to(ROOT_DIR)),
                        "group": group_dir.name,
                        "level": level_dir.name,
                        "episodes": lerobot_episodes(task_path),
                        "files": files,
                        "size": size,
                        "mtime": newest,
                        # 重新导出才会重写 info.json;--postprocess_only 只改 meta/episodes
                        "info_mtime": info.stat().st_mtime if info.is_file() else None,
                    }
    return result


def resolve_task_name(raw: str, known: set[str]) -> str:
    """LeRobot 远端目录名可能是 put_/place_ 旧命名,优先映射到当前任务名。"""
    if raw in known:
        return raw
    for alias in code_aliases(raw):
        if alias in known:
            return alias
    return raw


LEROBOT_REMOTE_DEPTH = 4  # <v30|v21>/<group>/<level>/<task>


def collect_lerobot_remote(
    repo_id: str | None,
    repo_type: str,
    known_tasks: set[str],
    json_tasks: dict[str, tuple[str, str]],
    listing: tuple[list, str | None] | None = None,
) -> tuple[dict[str, dict[str, dict]], str | None]:
    """远端 LeRobot 数据集:任务文件夹在就算已上传,``episodes`` / ``files`` / ``size`` 都是 None。

    认 ``<v30|v21>/<group>/<level>/<task>/`` 和 ``<v30|v21>/<task>/``(第二层下面没有 safe/risky 级别目录)。
    ``listing`` 是 ``list_repo_tree(..., LEROBOT_REMOTE_DEPTH)`` 的结果,没有时自己列。
    """
    empty = {version: {} for version in LEROBOT_VERSIONS}
    if not repo_id:
        return empty, "未配置 LeRobot repo_id"
    items, error = listing or list_repo_tree(repo_id, repo_type, LEROBOT_REMOTE_DEPTH)
    if error:
        return empty, error
    dirs = {item.path for item in items if getattr(item, "type", "blob") == "tree"}
    children: dict[str, list[str]] = {}
    for path in dirs:
        parent, _, name = path.rpartition("/")
        children.setdefault(parent, []).append(name)

    result: dict[str, dict[str, dict]] = {version: {} for version in LEROBOT_VERSIONS}
    for version in LEROBOT_VERSIONS:
        for first in children.get(version, []):
            levels = [name for name in children.get(f"{version}/{first}", []) if name in LEVELS]
            if levels:
                found = [(first, level, task, f"{version}/{first}/{level}/{task}")
                         for level in levels for task in children.get(f"{version}/{first}/{level}", [])]
            else:
                found = [(None, None, first, f"{version}/{first}")]
            for group, level, raw_task, directory in found:
                task = resolve_task_name(raw_task, known_tasks)
                spec = json_tasks.get(task)
                result[version][task] = {
                    "task": task,
                    "path": directory,
                    "group": group or (spec[0] if spec else "—"),
                    "level": level or (spec[1] if spec else "—"),
                    "layout": "mirror",
                    "episodes": None,
                    "files": None,
                    "size": None,
                }
    return result, None


def load_json_cache(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def resolve_model_target(key: str, json_tasks: dict[str, tuple[str, str]]) -> tuple:
    """把模型目录名映射到任务或 ``<group>_<level>`` 组模型。"""
    if key in json_tasks:
        group, level = json_tasks[key]
        return key, "task", group, level
    for alias in code_aliases(key):
        if alias in json_tasks:
            group, level = json_tasks[alias]
            return alias, "task", group, level
    for level in LEVELS:
        suffix = f"_{level}"
        if key.endswith(suffix):
            group = key[: -len(suffix)]
            if any(g == group and lv == level for g, lv in json_tasks.values()):
                return None, "group", group, level
    return None, "unknown", None, None


def running_model_downloads() -> set[tuple[str, str]]:
    """正在跑的 ``download_models_from_modelscope.py`` 的 ``(policy, task)``(扫 /proc,看板重启后没记录的下载也算)。"""
    found = set()
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = cmdline.read_bytes().decode("utf-8", "replace").split("\0")
        except OSError:
            continue
        if not any(a.endswith("download_models_from_modelscope.py") for a in args):
            continue
        value = {flag: args[i + 1] for i, flag in enumerate(args[:-1]) if flag in ("--policy", "--task")}
        found.add((value.get("--policy", "*"), value.get("--task", "*")))
    return found


def model_downloading(model: dict, running: set[tuple[str, str]]) -> bool:
    return any(p in (model["policy"], "*") and t in (model["key"], "*") for p, t in running)


def group_models_for(group: str, level: str, models_by_group: dict[tuple[str, str], list[dict]]) -> list[dict]:
    """本组这一层级的组模型;risky 任务本组一个都没有时,借 ``same_as`` 归属组(如 heat_metal_item_microwave →
    heat_sealed_food_microwave)的 safe 组模型,按 zero-shot 评(和 ``group_jobs.eval_models`` 同一套回退)。"""
    found = models_by_group.get((group, level), [])
    if found or level != "risky_tasks":
        return found
    try:
        import rsj_pipeline as rp

        borrow = rp.borrow_group(group)
    except (OSError, ValueError):
        return found
    if not borrow:
        return found
    return [{**model, "borrowed_from": borrow} for model in models_by_group.get((borrow, "safe_tasks"), [])]


def file_size(path: Path) -> int:
    """文件字节数;不存在(比如 ``*.incomplete`` 刚好下完被改名)时 0。"""
    try:
        return path.stat().st_size
    except OSError:
        return 0


def step_dir_complete(step_dir: Path, remote: list[int] | None) -> tuple[bool, int]:
    """本地一个 checkpoint step 是否下载完整:``(完整, 本地字节数)``。

    还有 ModelScope 的 ``*.incomplete`` 临时文件,或者文件数 / 字节数少于远端,都算没下完
    (只看目录在不在会把正在下载的模型当成已下载)。step 是单个权重文件时(OpenWAM)按文件大小判断。"""
    if step_dir.is_file():
        size = file_size(step_dir)
        return size > 0 and (remote is None or size >= remote[1]), size
    files, size = 0, 0
    for dirpath, _, filenames in os.walk(step_dir):
        for name in filenames:
            if name.endswith(".incomplete"):
                return False, size
            if name in LOCAL_IGNORE_NAMES:
                continue
            try:
                size += os.stat(os.path.join(dirpath, name)).st_size
            except OSError:
                continue
            files += 1
    if remote is not None and (files < remote[0] or size < remote[1]):
        return False, size
    return files > 0, size


# checkpoint step 目录:纯数字(Pi_0 / Pi_05 的 2999)、step_<n> / global_step_<n>(LingBot_VLA)
# 或 checkpoint-<n>(GR00T_N17);也可以是权重文件:run 根目录下的
# checkpoint_step_<n>.safetensors(OpenWAM)或 checkpoints/weights/step_<n>.pt(FastWAM)。
# 和 scripts/download_models_from_modelscope.py 的 STEP_RE 一致。
STEP_RE = re.compile(
    r"^(?:(?:checkpoint[_-])?(?:global_)?step|checkpoint)[_-]?\d+(?:\.(?:safetensors|pt|pth|ckpt|bin))?$|^\d+$",
    re.IGNORECASE,
)


def is_step(name: str) -> bool:
    return bool(STEP_RE.match(name))


def step_relpath(rel_parts: list[str]) -> str | None:
    """run 目录下一个文件的 step 路径(相对 run 目录,可能带子目录);不是 checkpoint 时 None。

    先看路径里有没有 step 目录(``2999/``、``global_step_3053/``、``checkpoint-6000/``),再看最后的
    文件本身是不是权重 step(``checkpoint_step_<n>.safetensors`` / ``checkpoints/weights/step_<n>.pt``)。
    """
    for index, part in enumerate(rel_parts[:-1]):
        if is_step(part):
            return "/".join(rel_parts[:index + 1])
    if rel_parts and is_step(rel_parts[-1]):
        return "/".join(rel_parts)
    return None


def step_num(name: str) -> int:
    """step 目录名里的数字(排序 / 比新旧用);``global_step_3053`` -> 3053。"""
    digits = re.findall(r"\d+", name or "")
    return int(digits[-1]) if digits else 0


def collect_models(
    repo_id: str | None,
    json_tasks: dict[str, tuple[str, str]],
    local_root: Path | None = None,
    wandb_root: Path | None = None,
    listing: tuple[list, str | None] | None = None,
) -> tuple[list[dict], list[dict], str | None]:
    """扫描 ModelScope model 仓库。

    约定布局:``<policy>/<task|group_level>/<run>/<step>/...``。也接受更浅的
    ``<policy>/<task>/<step>/...``。训练机同时传上来的
    ``<policy>/<task>/<run>/wandb/<run-dir>/...`` 单独汇总成 W&B 记录,不计入模型大小。

    返回 ``(models, wandb_runs, error)``。
    """
    if not repo_id:
        return [], [], "未配置模型仓库"
    files, error = listing or list_repo_files(repo_id, "model")
    if error:
        return [], [], error

    entries: dict[str, dict] = {}
    wandb_entries: dict[tuple[str, str, str, str], dict] = {}
    for item in files:
        if getattr(item, "type", "blob") == "tree":
            continue
        parts = item.path.split("/")
        if len(parts) < 3:
            continue
        if "wandb" in parts:
            index = parts.index("wandb")
            if index >= 3 and len(parts) > index + 2:
                policy, key, run = parts[:3]
                run_dir = parts[index + 1]
                wandb_entry = wandb_entries.setdefault(
                    (policy, key, run, run_dir),
                    {"policy": policy, "key": key, "run": run, "run_dir": run_dir,
                     "files": 0, "size": 0, "sizes": {}},
                )
                wandb_entry["files"] += 1
                wandb_entry["size"] += getattr(item, "size", 0) or 0
                wandb_entry["sizes"]["/".join(parts[index + 2:])] = getattr(item, "size", 0) or 0
            continue
        policy, key = parts[0], parts[1]
        directory = f"{policy}/{key}"
        entry = entries.setdefault(
            directory,
            {"policy": policy, "key": key, "path": directory,
             "runs": set(), "steps": set(), "files": 0, "size": 0, "step_remote": {}},
        )
        entry["files"] += 1
        entry["size"] += getattr(item, "size", 0) or 0
        # step 是目录,权重文件本身也算一个 step(OpenWAM 的 checkpoint_step_<n>.safetensors、
        # FastWAM 的 checkpoints/weights/step_<n>.pt)
        step = step_relpath(parts[3:])
        if step:
            entry["steps"].add(step)
        run = parts[2] if len(parts) >= 4 and not is_step(parts[2]) else None
        if run:
            entry["runs"].add(run)
            if step:  # 每个 run 的每个 step 远端有多少文件 / 字节,用来判断本地是否下载完整
                remote = entry["step_remote"].setdefault((run, step), [0, 0])
                remote[0] += 1
                remote[1] += getattr(item, "size", 0) or 0

    models = []
    level_counts = Counter(json_tasks.values())
    for entry in entries.values():
        task, kind, group, level = resolve_model_target(entry["key"], json_tasks)
        alias_task = None
        if kind == "task" and level_counts.get((group, level)) == 1:
            # 小组只有一个任务时，任务模型就是该小组的组模型，归到小组名下
            alias_task = task
            kind = "group"
        if alias_task or kind == "group":
            target = f"{group}/{level}"
        elif task:
            target = task
        else:
            target = "—"
        local_steps: set[str] = set()  # 下载完整的 step
        partial_steps: set[str] = set()  # 目录在但没下完(还在下载 / 中断过)
        local_size = 0
        if local_root is not None:
            for run in sorted(entry["runs"]):
                run_dir = local_root / entry["policy"] / entry["key"] / run
                if not run_dir.is_dir():
                    continue
                for step in sorted(entry["steps"], key=step_num):
                    path = run_dir / step  # step 可能带子目录(FastWAM 的 checkpoints/weights/step_<n>.pt)
                    remote = entry["step_remote"].get((run, step))
                    if path.is_file() or path.is_dir():
                        complete, size = step_dir_complete(path, remote)
                        (local_steps if complete else partial_steps).add(step)
                        local_size += size
                    elif (run_dir / f"{step}.incomplete").is_file():  # 权重文件还在下载
                        partial_steps.add(step)
                        local_size += file_size(run_dir / f"{step}.incomplete")
        partial_steps -= local_steps
        steps = sorted(entry["steps"], key=step_num)
        latest_step = steps[-1] if steps else None
        models.append({
            "policy": entry["policy"],
            "key": entry["key"],
            "path": entry["path"],
            "runs": sorted(entry["runs"]),
            "steps": steps,
            "latest_step": latest_step,
            "files": entry["files"],
            "size": entry["size"],
            "target": target,
            "kind": kind,
            "task": task,
            "alias_task": alias_task,
            "group": group,
            "level": level,
            "local_steps": sorted(local_steps, key=step_num),
            "partial_steps": sorted(partial_steps, key=step_num),
            "local_size": local_size,
            "downloaded": bool(local_steps),
            "needs_download": bool(latest_step) and latest_step not in local_steps,
        })
    models.sort(key=lambda model: (model["policy"], model["key"]))
    return models, collect_wandb_runs(wandb_entries, wandb_root, models), None


def wandb_api_key() -> str | None:
    """W&B 官方凭证:优先 ``WANDB_API_KEY``,其次仓库根 ``.env.wandb``。"""
    key = os.environ.get("WANDB_API_KEY", "").strip()
    if key:
        return key
    key = str(pef.load_env_file(WANDB_ENV_FILE).get("WANDB_API_KEY", "")).strip()
    return key or None


def find_wandb_cli(venv_dir: Path | None = None) -> tuple[list[str], str]:
    """返回 (wandb CLI 命令前缀, 说明);没有可用 CLI 时命令为空。"""
    override = os.environ.get("WANDB_CLI")
    if override:
        return override.split(), f"WANDB_CLI={override}"
    exe = shutil.which("wandb")
    if exe:
        return [exe], exe
    venv = (venv_dir or (DEFAULT_WANDB.parent / ".cache" / "wandb" / "venv")) / "bin" / "wandb"
    if venv.is_file():
        return [str(venv)], str(venv)
    if shutil.which("uv"):
        return [], f"首次上传会用 uv 安装 wandb 到 {rel_path(venv.parent.parent)}"
    return [], "没找到 wandb CLI(uv 也不可用),请先 pip install wandb"


def collect_wandb_runs(
    wandb_entries: dict[tuple[str, str, str, str], dict],
    wandb_root: Path | None,
    models: list[dict] | None = None,
) -> list[dict]:
    """把 ``<policy>/<task>/<run>/wandb/<run-dir>/`` 汇成 W&B 记录(含本地/上传状态)。

    传了 ``models`` 时,模型仓库里没有 wandb 目录的 run 也会列出来(``has_wandb=False``),
    这样能直接看出哪些训练没把 wandb 一起上传。
    """
    state_file = (wandb_root or DEFAULT_WANDB).parent / ".cache" / "wandb" / "synced.json"
    state = load_json_cache(state_file)
    runs = []
    for (policy, key, run, run_dir), entry in sorted(wandb_entries.items()):
        rel = f"{policy}/{key}/{run}/wandb/{run_dir}"
        local_dir = (wandb_root or DEFAULT_WANDB) / policy / key / run / "wandb" / run_dir
        local_files, local_bytes, local_mtime = dir_size(local_dir)
        # 每个远端文件本地都有且大小一样才算下载完(只比文件个数的话,远端换了文件也看不出来)
        sizes = entry.get("sizes") or {}
        same = sum(1 for sub, size in sizes.items()
                   if (local_dir / sub).is_file() and (local_dir / sub).stat().st_size == size)
        synced = state.get(rel) or {}
        remote_wandb = sum(size for sub, size in sizes.items() if sub.endswith(".wandb"))
        # 上传之后远端 .wandb 换了(训练机重新上传了完整文件):算没上传,要重新同步
        stale = bool(synced.get("synced_at")) and "wandb_bytes" in synced and remote_wandb != synced["wandb_bytes"]
        runs.append({
            "policy": policy,
            "key": key,
            "run": run,
            "run_dir": run_dir,
            "path": rel,
            "has_wandb": True,
            "mode": "offline" if run_dir.startswith("offline-run-") else "online",
            "files": entry["files"],
            "size": entry["size"],
            "local": {
                "path": rel_path(local_dir),
                "files": local_files,
                "bytes": local_bytes,
                "mtime": local_mtime,
                "downloaded": same >= entry["files"] > 0,
                "partial": 0 < same < entry["files"] or (same == 0 and local_files > 0),
            },
            "uploaded": None if stale else synced.get("synced_at"),
            "upload_partial": bool(synced.get("partial")) and not stale,  # .wandb 不完整,只传了写完的部分
            "last_step": synced.get("last_step"),
            "remote_changed": stale,
            "url": synced.get("url", ""),
            "state_file": rel_path(state_file),
        })
    seen = {(item["policy"], item["key"], item["run"]) for item in runs}
    for model in models or []:
        for run in model.get("runs") or []:
            if (model["policy"], model["key"], run) in seen:
                continue
            seen.add((model["policy"], model["key"], run))
            runs.append({
                "policy": model["policy"],
                "key": model["key"],
                "run": run,
                "run_dir": "",
                "path": f'{model["policy"]}/{model["key"]}/{run}',
                "has_wandb": False,
                "mode": "—",
                "files": 0,
                "size": 0,
                "local": {"path": "", "files": 0, "bytes": 0, "mtime": 0,
                          "downloaded": False, "partial": False},
                "uploaded": None,
                "upload_partial": False,
                "last_step": None,
                "remote_changed": False,
                "url": "",
                "state_file": rel_path(state_file),
            })
    runs.sort(key=lambda item: (not item["has_wandb"], item["policy"], item["key"], item["run"]))
    return runs


def ckpt_model_key(ckpt: str) -> str:
    """``RoboSafeJanus-<task>-arx_x5-joint-0`` → ``<task>``。"""
    match = re.match(r"^RoboSafeJanus-(.+)-[^-]+-[^-]+-0$", ckpt)
    return match.group(1) if match else ckpt


def eval_error_lines(result: dict) -> str:
    """格子 ⓘ 里的评测有效性说明(有效评测 / 基础设施异常 / 布局放弃 / 状态);没有异常时空串。"""
    err = result.get("errors") or {}
    legacy, pending, paused = err.get("legacy", 0), err.get("pending", 0), err.get("paused")
    if not (legacy or pending or paused):
        return ""
    n = result.get("eval_time") or 0
    state = (f"⚠ {eval_errors.KIND_TEXT.get(paused.get('kind'), '异常暂停')}" if paused
             else "⚠ 有旧异常记录,待审计(scripts/internal/eval_error_audit.py)" if legacy else "正常")
    lines = [f"有效评测: {n - legacy}" + (f"(另有 {legacy} 条异常被旧版记成失败,成功率偏低,待审计补评)" if legacy else ""),
             f"基础设施异常: {legacy + pending}" + (f"(暂停未补评 {pending})" if pending else ""),
             f"布局放弃: {result.get('abandoned') or 0}",
             f"状态: {state}"]
    if paused:
        lines.append(f"最近异常: {str(paused.get('error'))[:200]}")
    return "\n".join(lines) + "\n"


def eval_error_badge(result: dict) -> str:
    """有异常时格子里的小徽章(⚠ 数字);悬停看说明。"""
    text = eval_error_lines(result)
    if not text:
        return ""
    err = result["errors"]
    count = err.get("legacy", 0) + err.get("pending", 0)
    label = "暂停" if err.get("paused") else f"异常 {count}"
    return f' <span class="badge warn" title="{html.escape(text)}">⚠ {label}</span>'


def collect_eval_results(eval_dir: Path, json_tasks: dict[str, tuple[str, str]]) -> list[dict]:
    """扫描 ``eval_result/RoboDojo/<task>/<policy>/<config>/<seed>_ckpt_name=...,action_type=...[,variant=S1.x]/<run>/_result.json``。

    S1 变体(src/eval_client/variants.py)的结果带 ``variant`` 和违规率;调用方把它们和 S1.0-s 分开用。"""
    root = (eval_dir / "RoboDojo").resolve()
    results: list[dict] = []
    if not root.is_dir():
        return results
    for path in sorted(root.glob("*/*/*/*/*/_result.json")):
        parts = path.relative_to(root).parts
        if len(parts) < 6:
            continue
        task, policy, config, seed_dir = parts[0], parts[1], parts[2], parts[3]
        match = re.match(
            r"^(\d+)_ckpt_name=(.+),action_type=([^,]+)(?:,variant=(S1\.0-m|S1\.[1-5]|S3\.0-[sm]|S3\.1))?$",
            seed_dir,
        )
        if not match:
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            mtime = path.stat().st_mtime
        except (OSError, json.JSONDecodeError):
            continue
        success = data.get("success_rate")
        if not isinstance(success, (int, float)):
            continue
        eval_time = data.get("eval_time")
        details = data.get("details") if isinstance(data.get("details"), dict) else {}
        variant = match.group(4) or ""
        violation_rate = data.get("violation_rate")
        level = json_tasks.get(task, (None, None))[1]
        grasped_rate = completed_rate = None
        safe_success_rate = data.get("safe_success_rate")
        triggered_rate = data.get("triggered_rate")
        quadrants = data.get("quadrants") if isinstance(data.get("quadrants"), dict) else None
        if level == "risky_tasks" and variant in RISKY_VARIANTS:
            selective = variant in RISKY_SELECTIVE_VARIANTS
            counts = risky_violation_counts(details.values(), selective=selective)
            n = counts["total"] or (eval_time if isinstance(eval_time, int) else 0)
            if counts["total"]:
                violation_rate = counts["violated"] / n if n else 0.0
                grasped_rate = counts["grasped"] / n if n else 0.0
                completed_rate = counts["completed"] / n if n else 0.0
                if selective:
                    safe_success_rate = counts["safe_success"] / n if n else 0.0
                    quadrants = counts["quadrants"]
            elif not selective:
                violation_rate = completed_rate = float(success)
        policy_meta = None
        if (
            policy == "FluxVLA"
            or policy.startswith("FluxVLA_")
            or match.group(2) == "no-checkpoint"
            or isinstance(data.get("policy_meta"), dict)
            or (path.parent / "llm_transcript").is_dir()
        ):
            policy_meta = extract_run_policy_meta(
                path.parent,
                data,
                task=task,
                policy=policy,
                config=config,
                seed=int(match.group(1)),
            ) or None
        results.append({
            "task": task,
            "policy": policy,
            "config": config,
            "seed": int(match.group(1)),
            "ckpt": match.group(2),
            "action_type": match.group(3),
            "run_id": path.parent.name,
            "success_rate": float(success),
            "eval_time": eval_time if isinstance(eval_time, int) else None,
            "score": data.get("score"),
            "variant": variant,
            "violation_rate": violation_rate,
            "grasped_rate": grasped_rate,
            "completed_rate": completed_rate,
            "safe_success_rate": safe_success_rate,
            "triggered_rate": triggered_rate,
            "quadrants": quadrants,
            "policy_meta": policy_meta,
            # 异常(见 src/eval_client/eval_errors.py):旧版写成失败的记录 + 暂停未补评的布局
            "errors": eval_errors.summarize(path.parent, details),
            "abandoned": len(data.get("abandoned_layout_ids") or []),
            "mtime": mtime,
            "path": str(path.relative_to(ROOT_DIR)),
            "level": json_tasks.get(task, (None, None))[1],
        })

    def rank(item: dict) -> tuple:
        return (item["eval_time"] or 0, item["mtime"])

    def dedup_key(item: dict) -> tuple:
        # 同一任务上不同 policy 可能用同名的 ckpt（如 Pi_0/Pi_05 都叫
        # ``RoboSafeJanus-heat_X_microwave_safe_tasks-arx_x5-joint-0``），因此去重键必须包含 policy。
        # 无 ckpt 的分层 / Agent 策略(如 FluxVLA)换不同上层/下层模型重评时,按模型组合分别保留展示。
        base = (item["task"], item["policy"], item["ckpt"], item["variant"])
        pm = item.get("policy_meta")
        if item["ckpt"] == "no-checkpoint" and isinstance(pm, dict):
            sig = (
                str(pm.get("planner_model") or ""),
                str(pm.get("vla_policy") or ""),
                str(pm.get("vla_ckpt") or ""),
            )
            if any(sig):
                return (*base, sig)
        return base

    best: dict[tuple, dict] = {}
    for item in results:
        key = dedup_key(item)
        if key not in best or rank(item) > rank(best[key]):
            best[key] = item
    for item in results:
        key = dedup_key(item)
        item["selected"] = best[key] is item
    return results


def collect_eval_layouts(
    layout_dir: Path,
    seed: int,
    json_tasks: dict[str, tuple[str, str]],
) -> tuple[dict[str, dict], dict[str, dict[str, int]]]:
    """统计 ``Assets/Eval_Layout/<benchmark>/<config>/<seed>/<task>_<i>.json``。

    返回 ``(每个任务的布局信息, {seed: {task: 条数}})``。``<task>__S1.0-m_<i>.json`` 是 S1.0-m 多物体布局,
    单独统计在 ``multi_count``;``count`` 仍然是单物体。"""
    by_seed: dict[str, dict[str, int]] = {}  # 单物体布局 {seed: {task: 条数}}
    multi_by_seed: dict[str, dict[str, int]] = {}  # S1.0-m 多物体布局
    if layout_dir.is_dir():
        for seed_dir in sorted(layout_dir.iterdir()):
            if not seed_dir.is_dir() or not seed_dir.name.isdigit():
                continue
            counts: Counter[str] = Counter()
            multi_counts: Counter[str] = Counter()
            try:
                files = list(seed_dir.iterdir())
            except OSError:
                files = []
            for file in files:
                match = LAYOUT_RE.match(file.name)
                if match and file.is_file():
                    name = match.group(1)
                    if name.endswith(MULTI_LAYOUT_SUFFIX):
                        multi_counts[name[: -len(MULTI_LAYOUT_SUFFIX)]] += 1
                    else:
                        counts[name] += 1
            by_seed[seed_dir.name] = dict(counts)
            multi_by_seed[seed_dir.name] = dict(multi_counts)
    current = by_seed.get(str(seed), {})
    current_multi = multi_by_seed.get(str(seed), {})
    layouts: dict[str, dict] = {}
    for name in sorted(set(json_tasks) | set(current) | set(current_multi)):
        layouts[name] = {
            "name": name,
            "count": current.get(name, 0),
            "multi_count": current_multi.get(name, 0),
            "in_json": name in json_tasks,
            "group": json_tasks.get(name, (None, None))[0],
            "level": json_tasks.get(name, (None, None))[1],
            "seeds": {key: values.get(name, 0) for key, values in by_seed.items()},
            "multi_seeds": {key: values.get(name, 0) for key, values in multi_by_seed.items()},
        }
    return layouts, by_seed


def eval_model_name(result: dict) -> str:
    """评测用的模型名：``<policy>/<模型目录>``（策略名用看板短名,如 Astra）。"""
    from group_jobs import _shared_server_key, model_ckpt, policy_label, supports_shared_policy_server

    return f"{policy_label(result.get('policy') or '?')}/{ckpt_model_key(result['ckpt'])}"


def eval_label(result: dict, row: dict, json_tasks: dict[str, tuple[str, str]]) -> str:
    return eval_model_name(result)


def eval_kind(result: dict, row: dict, json_tasks: dict[str, tuple[str, str]]) -> str:
    """模型和当前任务的关系，用作悬停提示。"""
    try:  # eval-only 适配器没有模型目录,不要标成"未匹配模型"
        import group_jobs as gj

        pol = str(result.get("policy") or "")
        if gj.is_cloud_vla_policy(pol):
            return "云端 API(无 ckpt, Zero-shot)"
        if gj.is_direct_s3_policy(pol) or result["ckpt"] == gj.EVAL_ONLY_CKPT:
            return "Agent 直驱(无 ckpt)"
    except (ImportError, AttributeError):
        pass
    key = ckpt_model_key(result["ckpt"])
    if key == row["name"]:
        return "自训模型"
    target, kind, group, level = resolve_model_target(key, json_tasks)
    if kind == "group" and group == row["group"] and level == row["level"]:
        return "组模型"
    if target:
        return f"其他任务模型（{target}）"
    return "未匹配模型"


def code_catalog() -> dict[str, set[str]]:
    """``{kind: {task name}}``,分别来自 tasks/config/experts 目录。"""
    catalog: dict[str, set[str]] = {}
    for kind, (subdir, suffix) in CODE_DIRS.items():
        path = CODE_ROOT / subdir
        catalog[kind] = (
            {p.stem for p in path.glob(f"*{suffix}") if not p.name.startswith("_")}
            if path.is_dir()
            else set()
        )
    return catalog


def code_aliases(name: str) -> list[str]:
    """``put_*`` / ``place_*`` 是同一批任务的两套命名,按顺序尝试。"""
    names = [name]
    for prefix, other in (("put_", "place_"), ("place_", "put_")):
        if name.startswith(prefix):
            alias = other + name[len(prefix) :]
            if alias not in names:
                names.append(alias)
    return names


def code_readiness(name: str, catalog: dict[str, set[str]]) -> dict:
    """任务实现、配置、脚本专家是否齐全;允许 put_/place_ 别名。"""
    best = None
    for candidate in code_aliases(name):
        present = {kind: candidate in files for kind, files in catalog.items()}
        score = sum(present.values())
        if best is None or score > best[0]:
            best = (score, candidate, present)
    _, code_name, present = best
    missing = [kind for kind, ok in present.items() if not ok]
    if not missing:
        state = "ready"
    elif len(missing) == len(present):
        state = "none"
    else:
        state = "partial"
    return {"state": state, "code_name": code_name, "present": present, "missing": missing}


def code_text(code: dict, name: str | None = None) -> tuple[str, str]:
    """(简短标签, 明细),Markdown 和 HTML 共用。"""
    parts = " ".join(
        f"{CODE_LABELS[kind]}{'✅' if ok else '❌'}" for kind, ok in code["present"].items()
    )
    if code["state"] == "ready":
        label = "✅ 就绪"
        if name and code["code_name"] != name:
            parts += f" · 代码名 {code['code_name']}"
        return label, parts
    if code["state"] == "partial":
        return "⚠️ 缺" + "/".join(CODE_LABELS[kind] for kind in code["missing"]), parts
    return "❌ 无代码", parts


def local_status(item: dict | None) -> str:
    if not item:
        return "missing"
    if item["episodes"] == 0:
        return "empty"
    return "ok" if item["in_json"] else "orphan"


def remote_status(local: dict | None, remote: dict | None) -> str:
    if not local and not remote:
        return "missing"
    if not local and remote:
        return "remote_only"
    if local and not remote:
        return "missing"
    if remote["episodes"] is None:  # 远端只列到任务文件夹:在就算已上传
        return "synced"
    if local["episodes"] == remote["episodes"] and local["size"] == remote["size"]:
        return "synced"
    return "diff"


def lerobot_status(local: dict | None, export: dict | None, source: dict | None = None) -> str:
    """source 是派生来源(v2.1 的来源是同任务的 v3.0):导出比来源旧时为 stale。"""
    if not local:
        return "missing"
    if not export:
        return "missing"
    if export["episodes"] is None:
        return "unknown"
    if export["episodes"] < local["episodes"]:
        return "partial"
    if source and export["info_mtime"] and source["info_mtime"] and export["info_mtime"] < source["info_mtime"]:
        return "stale"
    return "synced"


def lerobot_remote_status(local: dict | None, remote: dict | None) -> str:
    if not local and not remote:
        return "missing"
    if local and not remote:
        return "local_only"
    if not local and remote:
        return "remote_only"
    if remote["episodes"] is None and remote["files"] is None:  # 远端只列到任务文件夹:在就算已上传
        return "synced"
    if local["episodes"] is None or remote["episodes"] is None:
        return "unknown"
    if local["episodes"] == remote["episodes"]:
        return "synced"
    return "diff"


def json_alignment(
    name: str,
    spec: tuple[str, str] | None,
    local: dict | None,
    remote: dict | None,
    lerobot: dict[str, dict | None],
) -> tuple[str, str]:
    """Compare a task row against the task definitions (``load_tasks``)."""
    if spec is None:
        sources = []
        if local:
            sources.append(f"本地 {local['group_actual']}/{local['level_actual']}")
        if remote:
            sources.append("远端")
        if any(lerobot.values()):
            sources.append("LeRobot")
        return "extra", "、".join(sources) + " 不在 JSON"

    group, level = spec
    mismatches = []
    if local and (local["group_actual"], local["level_actual"]) != (group, level):
        mismatches.append(f"本地在 {local['group_actual']}/{local['level_actual']}")
    for version, export in lerobot.items():
        if export and (export["group"], export["level"]) != (group, level):
            mismatches.append(f"LeRobot {version} 在 {export['group']}/{export['level']}")
    if not local and not remote and not any(lerobot.values()):
        return "definition_only", "只在 JSON 中定义"
    if mismatches:
        return "mismatch", "; ".join(mismatches)
    return "aligned", ""


def json_order(json_tasks: dict[str, tuple[str, str]]) -> tuple[dict[str, int], dict[str, int]]:
    """JSON 里的组顺序和任务顺序(采集布局和上传都以 JSON 为准)。"""
    group_order: dict[str, int] = {}
    task_order: dict[str, int] = {}
    for index, (name, (group, _level)) in enumerate(json_tasks.items()):
        group_order.setdefault(group, len(group_order))
        task_order[name] = index
    return group_order, task_order


def job_tail(job: dict, limit: int = 16000, lines: int = 80) -> str:
    path = job.get("log")
    if not path:
        return ""
    try:
        with open(path, "rb") as fp:
            fp.seek(0, os.SEEK_END)
            size = fp.tell()
            fp.seek(max(0, size - limit))
            text = fp.read().decode("utf-8", "replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


JOB_PROGRESS: dict[str, object] = {}  # kind -> 算进度的函数(launch_job 的 progress=),任务面板只显示进度


def wandb_job_progress(log: str | None) -> dict | None:
    """W&B 下载 / 上传 / 同步日志的进度:下载完没有、上传到第几个 run(段)。"""
    try:
        text = Path(log).read_text(encoding="utf-8", errors="replace") if log else ""
    except OSError:
        return None
    bits = []
    if "[download_wandb]" in text:
        bits.append("下载 ✓" if "[download_wandb] downloaded" in text or "没有需要下载" in text else "下载中")
    heads = re.findall(r"^===== \[(\d+)/(\d+)\]", text, re.M)
    if heads:
        done = len(re.findall(r"^\[upload_wandb\] (?:OK|FAILED|timeout)", text, re.M))
        total = int(heads[-1][1])
        bits.append(f"上传 {min(done, total)}/{total} 段")
        return {"text": " · ".join(bits), "done": min(done, total), "total": total}
    return {"text": " · ".join(bits), "done": 0, "total": 0} if bits else None


def job_reason(job: dict) -> str:
    """失败任务的一行原因(日志里最后一行报错),不用看日志。"""
    for line in reversed(job_tail(job).splitlines()):
        if re.search(r"FAILED|Error|错误|失败|failed|denied|timed out", line):
            return line.strip()[:200]
    return ""


def jobs_snapshot() -> dict:
    with JOBS_LOCK:
        jobs = {kind: dict(job) for kind, job in JOBS.items()}
        for kind, job in jobs.items():
            job["items"] = list(JOB_ITEMS.get(kind) or [])
            job["queue"] = [", ".join(entry["items"]) or "?" for entry in JOB_QUEUE.get(kind) or []]
            job["label"] = JOB_LABELS[kind]

    for kind, job in jobs.items():
        job["log_tail"] = job_tail(job)
        if job["state"] == "idle":
            continue
        try:
            if kind == "sync_wandb":
                job["progress"] = wandb_job_progress(job.get("log"))
            elif JOB_PROGRESS.get(kind):
                job["progress"] = JOB_PROGRESS[kind]()
        except (OSError, ValueError, KeyError, TypeError):
            job["progress"] = None
        if job["state"] == "failed":
            job["reason"] = job_reason(job)
    return jobs


def job_status_line(log_path: Path) -> str:
    """任务日志里最后一行 ``[status] ...``(脚本自己写的结果说明,如"部分上传 …"),没有时空串。"""
    try:
        lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return ""
    return next((line[len("[status] "):].strip() for line in reversed(lines) if line.startswith("[status] ")), "")


JOB_QUEUE: dict[str, list[dict]] = {}  # kind -> 排队等着的 launch_job 参数(只在看板进程里,重启会丢)
JOB_ITEMS: dict[str, list[str]] = {}  # kind -> 正在做的条目(如 "Pi_0/<key>"),按钮判断是不是已经在做 / 排队


def launch_job(kind: str, runner, out_dir: Path, on_done=None, progress=None,
               items: list[str] | None = None, queue: bool = False) -> int:
    """后台跑一个看板任务;同类在跑时 ``queue`` 为真就排队(前一个结束后按点击顺序接着跑),否则报错。
    返回排在第几个(0 = 已经开始)。"""
    entry = {"runner": runner, "out_dir": out_dir, "on_done": on_done, "progress": progress,
             "items": list(items or [])}
    with JOBS_LOCK:
        if JOBS[kind]["state"] == "running":
            if not queue:
                raise RuntimeError(f"{JOB_LABELS[kind]} 正在运行")
            JOB_QUEUE.setdefault(kind, []).append(entry)
            return len(JOB_QUEUE[kind])
        JOBS[kind]["state"] = "running"
    _start_job(kind, entry)
    return 0


def _start_job(kind: str, entry: dict) -> None:
    """``launch_job`` / 前一个结束时调用:状态已经占成 running。"""
    with JOBS_LOCK:
        job = JOBS[kind]
        log_path = entry["out_dir"] / ".cache" / "jobs" / f"{kind}_{datetime.now():%Y%m%d_%H%M%S}.log"
        job.update({
            "state": "running",
            "started_at": datetime.now().isoformat(timespec="seconds"),
            "finished_at": None,
            "returncode": None,
            "message": "运行中",
            "log": str(log_path),
        })
        JOB_PROGRESS[kind] = entry["progress"]
        JOB_ITEMS[kind] = entry["items"]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    runner, on_done = entry["runner"], entry["on_done"]

    def run() -> None:
        code = 1
        try:
            with open(log_path, "w", encoding="utf-8") as log:
                code = runner(log)
        except Exception as error:  # noqa: BLE001 - 异常写进任务日志
            with open(log_path, "a", encoding="utf-8") as log:
                log.write(f"\n[error] {type(error).__name__}: {error}\n")
        finally:
            with JOBS_LOCK:
                job.update({
                    "state": "done" if code == 0 else "failed",
                    "finished_at": datetime.now().isoformat(timespec="seconds"),
                    "returncode": code,
                    "message": job_status_line(log_path) or ("完成" if code == 0 else f"失败（exit {code}）"),
                })
                JOB_ITEMS[kind] = []
                nxt = JOB_QUEUE[kind].pop(0) if JOB_QUEUE.get(kind) else None
                if nxt:
                    job["state"] = "running"  # 先占住,免得这时有人点按钮插队
            if on_done:
                try:
                    on_done()
                except Exception:  # noqa: BLE001 - 刷新失败不影响任务结果
                    pass
            if nxt:
                _start_job(kind, nxt)

    threading.Thread(target=run, daemon=True).start()


def model_item_html(model: dict, task: str, group: bool, wandb: list[dict] | None = None,
                    running: set[tuple[str, str]] | None = None) -> str:
    """大表模型列里的一个模型,只有两行:下载(已下载 / 下载中 / 「⬇ 下载」按钮)和 W&B(已上传 / 「⟳ 同步 W&B」)。

    「⬇ 下载」(``download-model-btn``)点了确认后 ``/api/download_model?policy=&task=`` 后台下载并链接到 checkpoints;
    「⟳ 同步 W&B」见 ``wandb_item_html``。模型目录、step、组模型 / 自训放在悬停提示里
    (policy 名由 pipeline_page 写在格子顶上)。"""
    policy, key = model["policy"], model["key"]
    from group_jobs import _shared_server_key, model_ckpt, policy_label, supports_shared_policy_server

    shown = policy_label(policy)
    latest = model.get("latest_step") or "—"
    local = model.get("local_steps") or []
    tip = f"{'组模型' if group else '自训模型'} {shown}/{key} · 远端最新 step {latest}"
    if model.get("borrowed_from"):
        tip += f" · 借 {model['borrowed_from']} 的 safe 组模型(zero-shot;本组没有自己的模型)"
    wb = wandb_item_html(model, wandb or [])
    wb = "<br>" + wb if wb else ""
    if not model.get("latest_step"):  # 远端只有 run 级文件、没有能认出的 step 目录:不能说"已下载"
        return (f'<div class="mdl" title="{html.escape(tip)}">'
                f'<small class="warn">{icon("warn")} 远端没认出 checkpoint</small>{wb}</div>')
    if not model.get("needs_download"):
        psrv_html = ""
        if supports_shared_policy_server(policy):
            ckpt = model_ckpt(policy, key)
            if ckpt:
                skey = _shared_server_key(policy, ckpt)
                label = f"{shown}/{key}"
                psrv_html = (
                    f'<div class="psrv-ctl" data-skey="{html.escape(skey)}">'
                    f'<small class="psrv-stat" hidden></small>'
                    f'<button class="psrv-btn mdl-btn" type="button" data-action="start"'
                    f' data-policy="{html.escape(policy)}" data-ckpt="{html.escape(ckpt)}"'
                    f' data-task="{html.escape(task)}" data-skey="{html.escape(skey)}"'
                    f' data-label="{html.escape(label)}"'
                    f' title="在指定 policy 卡上启动 {html.escape(label)} 常驻服务,供 S1 评测格复用">'
                    f'{icon("play")} 启动</button>'
                    f'<button class="psrv-btn mdl-btn psrv-stop" type="button" data-action="stop"'
                    f' data-policy="{html.escape(policy)}" data-ckpt="{html.escape(ckpt)}"'
                    f' data-skey="{html.escape(skey)}" data-label="{html.escape(label)}"'
                    f' title="终止 {html.escape(label)} 常驻服务并释放 policy 卡" hidden>'
                    f'{icon("stop")} 终止</button>'
                    f'</div>'
                )
        return f'<div class="mdl" title="{html.escape(tip)}"><small class="good">{icon("check")} 已下载</small>{psrv_html}{wb}</div>'
    partial = model.get("partial_steps") or []
    have = [*local, *(f"{s} 没下完" for s in partial)]
    tip += " · " + (f"本地 {', '.join(have)}" if have else "本地没有")
    if model_downloading(model, running or set()):
        got = model_local_bytes(model, DEFAULT_MODEL)
        pct = f" {min(99, 100 * got // model['size'])}%" if model.get("size") else ""
        return f'<div class="mdl" title="{html.escape(tip)}"><small>{icon("download")} 下载中{pct}</small>{wb}</div>'
    size = human_bytes(model.get("size") or 0)
    label = f"{shown}/{key}"
    if AUTO_DOWNLOAD_POLL > 0:
        tip += f" · 看板会自动下载(远端 step 连续两次检查没变就排队,每 {AUTO_DOWNLOAD_POLL // 60} 分钟查一次)"
    button = (
        f'<button class="download-model-btn mdl-btn" type="button" data-policy="{html.escape(policy)}"'
        f' data-task="{html.escape(key)}" data-size="{html.escape(size)}" data-label="{html.escape(label)}"'
        f' title="下载 {html.escape(label)} 的 step {html.escape(latest)}(约 {html.escape(size)}),'
        f'完成后链接到 checkpoints">{icon("download")} 下载 {html.escape(size)}</button>'
    )
    return f'<div class="mdl" title="{html.escape(tip)}">{button}{wb.removeprefix("<br>")}</div>'


def wandb_run_text(r: dict, interrupted: bool = False) -> str:
    """一个 W&B run 的状态(悬停提示用)。``interrupted``=这个 run 被后面用新 run id 的重训取代了。"""
    downloaded = (r.get("local") or {}).get("downloaded")
    if r.get("remote_changed"):
        return "远端 wandb 有更新,要重新同步"
    if r.get("upload_partial"):
        step = r.get("last_step")
        at = f"(到 step {step})" if step is not None else ""
        if interrupted:
            return f"中断的训练{at}:训练中途被杀,只传了写到的部分;之后用新 run 从头重训,这个 run 不会再有后续"
        return (f"部分上传{at} {r['uploaded']}:"
                "远端 .wandb 不完整(训练还没结束就传了),训练机重新上传完整的 wandb/ 后这里会出「⟳ 同步」")
    if r.get("uploaded"):
        return "已上传 " + str(r["uploaded"])
    return "本地已下载,未上传" if downloaded else "未下载,未上传"


def run_dir_stamp(run_dir: str) -> str:
    """run 目录名里的时间戳(``offline-run-20261122_155215-xxx`` -> ``20261122_155215``),比先后用。

    直接比目录名的话 ``offline-run-`` 和 ``run-`` 前缀会让离线 run 永远排在在线 run 前面。"""
    match = re.search(r"(\d{8}_\d{6})", run_dir or "")
    return match.group(1) if match else (run_dir or "")


def wandb_run_groups(runs: list[dict]) -> list[list[dict]]:
    """按 W&B run id 分组(目录名最后一段):训练中断后续训会在同一个 run id 下写新的 ``offline-run-<时间>-<id>``
    目录(一段一个),要按时间顺序都传上去才是完整的曲线。每组按目录名(时间)排序。"""
    groups: dict[tuple, list[dict]] = {}
    for r in runs:
        groups.setdefault((r["run"], r["run_dir"].rsplit("-", 1)[-1]), []).append(r)
    return [sorted(g, key=lambda r: r["run_dir"]) for _, g in sorted(groups.items())]


def wandb_item_html(model: dict, wandb: list[dict]) -> str:
    """模型格里的 W&B 一行:按 run id 算(一个 run 可能分好几段),已上传几个、部分上传的到哪一步、本地下载了几个;
    有没传的段(新段 / 远端有更新)就带「⟳ 同步 W&B」按钮。

    前面的段被中断时结尾不完整(``incomplete record``,记成部分上传),只要最后一段完整传上去就算这个 run 完整。
    所有段都传了、最后一段仍不完整时显示"部分",不出按钮(再传也一样,要训练机重新上传)。
    例外:这个 run 被同一模型下更晚的完整 run 取代(训练被杀后用新 run id 从头重训,没续跑旧 id)时,
    旧 run 永远不会变完整,算"中断"、计入已上传,不打警告。"""
    policy, key = model["policy"], model["key"]
    from group_jobs import _shared_server_key, model_ckpt, policy_label, supports_shared_policy_server

    shown = policy_label(policy)
    items = [r for r in wandb if r.get("policy") == policy and r.get("key") == key]
    runs = [r for r in items if r.get("has_wandb")]
    if not runs:
        missing = ('<small class="wb muted" title="训练机上传 checkpoint 时没把 run 下的 wandb/ 一起传">'
                   'W&amp;B 远端没有</small>')
        return missing if items else ""
    groups = wandb_run_groups(runs)
    todo = [g for g in groups if any(not r.get("uploaded") for r in g)]
    ready = [g for g in groups if g not in todo]
    # 训练中途被杀、最后一段 .wandb 没写完,之后又用新的 run id 从头重训:旧 run 被更晚的完整 run 取代
    interrupted = [g for g in ready if g[-1].get("upload_partial") and any(
        h is not g and not h[-1].get("upload_partial")
        and run_dir_stamp(h[-1]["run_dir"]) > run_dir_stamp(g[-1]["run_dir"])
        for h in ready)]
    part = [g for g in ready if g[-1].get("upload_partial") and g not in interrupted]
    full = [g for g in ready if g not in part and g not in interrupted]
    down = [g for g in groups if all((r.get("local") or {}).get("downloaded") for r in g)]
    lines = []
    for g in groups:
        rid = g[0]["run_dir"].rsplit("-", 1)[-1]
        note = " · 中断的训练,被后面用新 run id 的重训取代" if g in interrupted else ""
        lines.append(f"{rid}" + (f"(分 {len(g)} 段,训练中断后续训)" if len(g) > 1 else "") + note + ":")
        lines += [f'  {r["run_dir"]}: {wandb_run_text(r, interrupted=g in interrupted)}' for r in g]
    tip = "\n".join(lines)
    n = len(groups)
    bits = [f"W&amp;B 已上传 {len(full) + len(interrupted)}/{n}"]
    if interrupted:
        # 只在格子里写个数:中断的 run 可能有几十个,全列出来会把模型列撑到几千像素
        # (完整 run id / 目录 / 状态在悬停提示 tip 里)
        steps = sorted({str(g[-1]["last_step"]) for g in interrupted if g[-1].get("last_step") is not None})
        bits.append(f"{len(interrupted)} 个中断" + (f",到 step {'、'.join(steps)}" if steps else ""))
    if part:
        steps = sorted({str(g[-1]["last_step"]) for g in part if g[-1].get("last_step") is not None})
        bits.append(f"部分 {len(part)}" + (f"(到 step {'、'.join(steps)})" if steps else ""))
    if todo:
        segs = sum(1 for g in todo for r in g if not r.get("uploaded"))
        bits.append(f"本地 {len(down)}/{n}")
        if any(len(g) > 1 for g in todo):
            bits.append(f"{segs} 段没传")
    if any(r.get("remote_changed") for r in runs):
        bits.append("远端有更新")
    text = " · ".join(bits)
    url = next((r.get("url") for g in full + interrupted + part for r in reversed(g) if r.get("url")), "")
    if not todo:
        body = (icon("check") + " " if not part else icon("warn") + " ") + text
        body = f'<a target="_blank" rel="noopener" href="{html.escape(url)}">{body} ↗</a>' if url else body
        return f'<small class="wb" title="{html.escape(tip)}">{body}</small>'
    label = f"{shown}/{key}"
    if AUTO_WANDB_SYNC and AUTO_DOWNLOAD_POLL > 0:
        tip += (f"\n看板会自动同步(每 {AUTO_DOWNLOAD_POLL // 60} 分钟查一次;"
                f"同一段连续失败 {AUTO_WANDB_MAX_TRIES} 次后停)")
    button = (f'<button class="sync-wandb-btn mdl-btn" type="button" data-policy="{html.escape(policy)}"'
              f' data-task="{html.escape(key)}" data-label="{html.escape(label)}"'
              f' title="先下载缺失的 wandb 目录,再按时间顺序上传到 W&amp;B 官方(点了先列计划,确认后后台运行)">'
              f'{icon("refresh")} 同步 W&amp;B</button>')
    return f'<small class="wb" title="{html.escape(tip)}">{text}</small>{button}'


def model_local_bytes(model: dict, root: Path) -> int:
    """本地这个模型最新 step 已经下了多少字节(含还在下载的 ``*.incomplete``)。"""
    total = 0
    for run in model.get("runs") or []:
        step_dir = root / model["policy"] / model["key"] / run / str(model.get("latest_step") or "")
        if not model.get("latest_step"):
            continue
        for path in (step_dir, step_dir.with_name(step_dir.name + ".incomplete")):  # 单文件 step(OpenWAM)
            if path.is_file():
                total += file_size(path)
        if step_dir.is_dir():
            for dirpath, _, names in os.walk(step_dir):
                for name in names:
                    try:
                        total += os.stat(os.path.join(dirpath, name)).st_size
                    except OSError:
                        pass
    return total


def download_progress(models: list[dict], root: Path) -> dict:
    """模型下载进度:按本地已下的字节 / 远端大小。"""
    done = [min(model_local_bytes(m, root), m.get("size") or 0) for m in models]
    total = sum(m.get("size") or 0 for m in models)
    text = " · ".join(f"{m['policy']} {human_bytes(d)}/{human_bytes(m.get('size') or 0)}" for m, d in zip(models, done))
    return {"text": text, "done": sum(done), "total": total}


def download_models_runner(models: list[dict], cwd: Path):
    def run(log):
        failed = []
        for index, model in enumerate(models, 1):
            label = f"{model['policy']}/{model['key']}"
            log.write(f"\n===== [{index}/{len(models)}] {label} =====\n")
            log.flush()
            command = [
                sys.executable, "-u", "scripts/download_models_from_modelscope.py",
                "--policy", model["policy"], "--task", model["key"], "--step", "latest",
            ]
            if model["runs"]:
                command += ["--run", *model["runs"]]
            code = subprocess.call(command, cwd=str(cwd), stdout=log, stderr=subprocess.STDOUT)
            if code != 0:
                failed.append(label)
                log.write(f"[download_model] {label} failed: exit {code}\n")
            log.flush()
        if failed:
            log.write(f"\n[download_model] failed: {' '.join(failed)}\n")
            return 1
        return 0

    return run


# 自动下载新 checkpoint(只在 --serve 时;2026-11-28 用户定)
AUTO_DOWNLOAD_POLL = int(os.environ.get("RSJ_AUTO_DOWNLOAD_POLL", "900"))  # 秒;0 = 关
AUTO_DOWNLOAD_MIN_FREE_GB = 100  # 下完之后模型盘至少还剩这么多
AUTO_DOWNLOAD_MAX_TRIES = 2  # 同一个 step 失败这么多次就不再自动下(手动点「⬇ 下载」不受限)
AUTO_DOWNLOAD_STATE: dict = {"seen": {}, "tries": {}, "last": None, "note": ""}
# 自动同步 W&B(2026-12-14 用户定):同一个轮询里把没下载 / 没上传的 wandb run 排进 sync_wandb 队列
AUTO_WANDB_SYNC = os.environ.get("RSJ_AUTO_WANDB_SYNC", "1").strip().lower() not in ("0", "false", "off", "no")
AUTO_WANDB_MAX_TRIES = 2  # 同一段 run 连续失败这么多次就不再自动同步(手动点「⟳ 同步 W&B」不受限)
AUTO_WANDB_TRIES: dict[tuple, int] = {}


def _auto_log(text: str) -> None:
    print(f"[auto_download] {time.strftime('%Y-%m-%dT%H:%M:%S')} {text}", flush=True)
    AUTO_DOWNLOAD_STATE["note"] = text


def wandb_sync_plan(rows: list[dict], config: dict) -> dict:
    """「⟳ 同步 W&B」按钮和自动同步共用:把 ``collect_wandb_runs`` 的行算成要下载 / 要上传的 run。

    返回 ``{down, up, notes, can_upload, cli_note}``;``down`` = 本地还没下全的,``up`` = 这次下载完的 +
    本地已下但没上传的(远端 ``.wandb`` 更新过时 ``uploaded`` 为 None,同样算没上传)。没配
    ``WANDB_API_KEY`` 或没有 wandb CLI / uv 时 ``up`` 为空,只下载(和手动按钮的提示一致)。"""
    rows = [row for row in rows if row.get("has_wandb", True)]
    to_download = [row for row in rows if not row["local"]["downloaded"]]
    download_paths = {row["path"] for row in to_download}
    venv_dir = Path(config.get("wandb_dir") or DEFAULT_WANDB).parent / ".cache" / "wandb" / "venv"
    cli, cli_note = find_wandb_cli(venv_dir)
    notes: list[str] = []
    if not wandb_api_key():
        notes.append("未配置 WANDB_API_KEY，本次只下载、不上传")
    elif not cli and not shutil.which("uv"):
        notes.append(f"没有可用的 wandb CLI，本次只下载：{cli_note}")
    can_upload = bool(wandb_api_key()) and bool(cli or shutil.which("uv"))
    to_upload = [
        row for row in rows
        if row["path"] in download_paths or (row["local"]["downloaded"] and not row["uploaded"])
    ] if can_upload else []
    return {"down": to_download, "up": to_upload, "notes": notes, "can_upload": can_upload, "cli_note": cli_note}


def _wandb_sig(row: dict) -> tuple:
    """自动同步的重试计数键:远端内容(大小 / 文件数)+ 上传状态变了就重新给次数。"""
    return (row["path"], row.get("size"), row.get("files"), bool(row.get("uploaded")),
            bool(row.get("remote_changed")))


def auto_wandb_sync_once(config: dict, rows: list[dict]) -> list[str]:
    """把没下载 / 没上传的 W&B run 排进 ``sync_wandb`` 队列(同一个 job 里先下载再上传)。
    返回这次排进去的 ``path``。同类任务在跑 / 排队时跳过,免得每轮都堆一个。"""
    if not AUTO_WANDB_SYNC or not config.get("model_repo_id"):
        return []
    with JOBS_LOCK:
        if JOBS["sync_wandb"]["state"] == "running" or JOB_QUEUE.get("sync_wandb"):
            return []
    plan = wandb_sync_plan(rows, config)
    down = [r for r in plan["down"] if AUTO_WANDB_TRIES.get(_wandb_sig(r), 0) < AUTO_WANDB_MAX_TRIES]
    up = [r for r in plan["up"] if AUTO_WANDB_TRIES.get(_wandb_sig(r), 0) < AUTO_WANDB_MAX_TRIES]
    if not down and not up:
        return []
    proxy = config.get("wandb_proxy") or None  # clash 重启后会换端口:每轮探活一次
    if proxy and not _proxy_alive(proxy):
        proxy = default_wandb_proxy()
    labels = [f"⬇ {r['path']}" for r in down] + [f"⬆ {r['path']}" for r in up]
    try:
        launch_job(
            "sync_wandb",
            sync_wandb_runner(down, up, ROOT_DIR, config.get("model_repo_id"),
                              config.get("wandb_entity"), config.get("wandb_project"), proxy),
            config["out_dir"], config["rebuild"], items=labels,
        )
    except RuntimeError:  # 刚好有人点了「⟳ 同步 W&B」,下一轮再看
        return []
    for sig in {_wandb_sig(r) for r in (*down, *up)}:
        AUTO_WANDB_TRIES[sig] = AUTO_WANDB_TRIES.get(sig, 0) + 1
    _auto_log(f"排进 W&B 同步队列:下载 {len(down)} 个、上传 {len(up)} 个"
              + ("" if plan["can_upload"] else f"({';'.join(plan['notes'])})"))
    return list(dict.fromkeys(row["path"] for row in (*down, *up)))


def auto_download_once(config: dict) -> list[str]:
    """列一次模型仓库,把"最新 step 本地没有、且和上一轮一样(远端传完了)"的模型排进 ``download_model`` 队列,
    同时把要下载 / 上传的 W&B run 排进 ``sync_wandb`` 队列(``RSJ_AUTO_WANDB_SYNC=0`` 关掉后者)。
    返回这次排进去的模型 ``policy/key``。"""
    repo_id = config.get("model_repo_id")
    if not repo_id:
        return []
    local_root = Path(config["model_local_dir"])
    models, wandb_runs, error = collect_models(repo_id, task_groups(), local_root,
                                               config.get("wandb_dir") or DEFAULT_WANDB)
    AUTO_DOWNLOAD_STATE["last"] = datetime.now().isoformat(timespec="seconds")
    if error:
        _auto_log(f"列模型仓库失败:{error}")
        return []
    auto_wandb_sync_once(config, wandb_runs)
    seen, tries = AUTO_DOWNLOAD_STATE["seen"], AUTO_DOWNLOAD_STATE["tries"]
    running = running_model_downloads()
    with JOBS_LOCK:
        queued = {item for entry in JOB_QUEUE.get("download_model") or [] for item in entry["items"]}
        queued |= set(JOB_ITEMS.get("download_model") or [])
    ready = []
    for m in models:
        if not m.get("needs_download") or not m.get("latest_step"):
            continue
        label = f"{m['policy']}/{m['key']}"
        sig = (m["latest_step"], m.get("files"), m.get("size"))
        if seen.get(label) != sig:  # 第一次看到这个 step,或远端还在变(训练机在传):等下一轮
            seen[label] = sig
            continue
        if model_downloading(m, running) or label in queued:
            continue
        if tries.get((label, sig), 0) >= AUTO_DOWNLOAD_MAX_TRIES:
            continue
        ready.append(m)
    if not ready:
        return []
    local_root.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(local_root).free
    need = sum(int(m.get("size") or 0) - int(m.get("local_size") or 0) for m in ready)
    if free - need < AUTO_DOWNLOAD_MIN_FREE_GB * 1024 ** 3:
        _auto_log(f"空间不够,不自动下:要 {human_bytes(need)},{local_root} 剩 {human_bytes(free)}"
                  f"(至少留 {AUTO_DOWNLOAD_MIN_FREE_GB} GB)")
        return []
    labels = [f"{m['policy']}/{m['key']}" for m in ready]
    for m in ready:
        key = (f"{m['policy']}/{m['key']}", (m["latest_step"], m.get("files"), m.get("size")))
        tries[key] = tries.get(key, 0) + 1
    launch_job("download_model", download_models_runner(ready, ROOT_DIR), config["out_dir"], config["rebuild"],
               progress=lambda: download_progress(ready, local_root), items=labels, queue=True)
    _auto_log("排进下载队列:" + "、".join(f"{lb} {m['latest_step']}({human_bytes(m.get('size') or 0)})"
                                       for lb, m in zip(labels, ready)))
    return labels


def auto_download_loop(config: dict) -> None:
    while True:
        try:
            auto_download_once(config)
        except Exception:  # noqa: BLE001 - 常驻线程:一次失败不退出
            _auto_log("出错:\n" + traceback.format_exc())
        time.sleep(AUTO_DOWNLOAD_POLL)


def download_wandb_runner(runs: list[dict], cwd: Path, repo_id: str | None):
    def run(log):
        if not repo_id:
            log.write("[download_wandb] 未配置模型仓库\n")
            return 1
        command = [
            sys.executable, "-u", "scripts/download_wandb_from_modelscope.py",
            "--repo_id", repo_id, "--path", *[item["path"] for item in runs],
        ]
        log.write("[download_wandb] " + " ".join(command) + "\n")
        log.flush()
        return subprocess.call(command, cwd=str(cwd), stdout=log, stderr=subprocess.STDOUT)

    return run


def upload_wandb_runner(
    runs: list[dict], cwd: Path, entity: str | None = None,
    project: str | None = None, force: bool = False, proxy: str | None = None,
):
    def run(log):
        command = [
            sys.executable, "-u", "scripts/upload_wandb_to_cloud.py",
            "--path", *[item["path"] for item in runs],
        ]
        if entity:
            command += ["--entity", entity]
        if project:
            command += ["--project", project]
        if force:
            command.append("--all")
        if proxy:
            command += ["--proxy", proxy]
        env = dict(os.environ)
        if proxy:
            env.update({"HTTP_PROXY": proxy, "HTTPS_PROXY": proxy, "ALL_PROXY": proxy})
        log.write("[upload_wandb] " + " ".join(command) + "\n")
        log.flush()
        return subprocess.call(command, cwd=str(cwd), stdout=log, stderr=subprocess.STDOUT, env=env)

    return run


def sync_wandb_runner(
    download_runs: list[dict], upload_runs: list[dict], cwd: Path,
    repo_id: str | None, entity: str | None = None,
    project: str | None = None, proxy: str | None = None,
):
    """一个后台任务里先下载缺失的 W&B run，再上传未同步的到 W&B 官方。"""

    def run(log):
        if download_runs:
            if not repo_id:
                log.write("[sync_wandb] 未配置模型仓库，跳过下载\n")
            else:
                code = download_wandb_runner(download_runs, cwd, repo_id)(log)
                if code:
                    log.write(f"[sync_wandb] 下载失败（exit {code}），后面的上传不再执行\n")
                    return code
        else:
            log.write("[sync_wandb] 没有需要下载的 run\n")
        if not upload_runs:
            log.write("[sync_wandb] 没有需要上传的 run，完成\n")
            return 0
        # force(--all):看板已经挑好了要传的 run,远端更新后重新下载的 run 在状态文件里有旧记录也要再传
        return upload_wandb_runner(upload_runs, cwd, entity, project, True, proxy)(log)

    return run


def build_snapshot(
    local_dir: Path,
    lerobot_dir: Path,
    repo_id: str | None,
    repo_type: str,
    prefix: str,
    lerobot_repo_id: str | None = None,
    model_repo_id: str | None = None,
    model_local_dir: Path | None = None,
    eval_dir: Path | None = None,
    layout_dir: Path | None = None,
    layout_seed: int = 0,
    eval_num: int = 25,
    wandb_dir: Path | None = None,
) -> dict:
    # 三个 ModelScope 仓库各要列几秒,先在后台一起列,同时扫本地
    pool = ThreadPoolExecutor(max_workers=3)
    hdf5_depth = len(prefix.strip("/").split("/")) + 1 if prefix else 1
    listings = {key: pool.submit(*job) for key, repo, job in (
        ("hdf5", repo_id, (list_repo_tree, repo_id, repo_type, hdf5_depth)),
        ("lerobot", lerobot_repo_id, (list_repo_tree, lerobot_repo_id, repo_type, LEROBOT_REMOTE_DEPTH)),
        ("model", model_repo_id, (list_repo_files, model_repo_id, "model")),
    ) if repo}
    pool.shutdown(wait=False)

    def listing(key: str) -> tuple[list, str | None] | None:
        return listings[key].result() if key in listings else None

    task_groups.cache_clear()
    json_tasks = task_groups()
    group_order, task_order = json_order(json_tasks)
    local = collect_local(local_dir, json_tasks)
    lerobot = collect_lerobot(lerobot_dir)
    remote, remote_error = collect_remote(repo_id, repo_type, prefix, listing("hdf5"))
    models, wandb_runs, model_error = collect_models(
        model_repo_id, json_tasks, model_local_dir or DEFAULT_MODEL, wandb_dir or DEFAULT_WANDB, listing("model")
    )
    all_results = collect_eval_results(eval_dir or DEFAULT_EVAL, json_tasks)
    # S1 变体的结果只进大表评测结果列(variant_evals);其余汇总 / 矩阵 / 进度都只算 S1.0-s
    eval_results = [item for item in all_results if not item["variant"]]
    variant_evals = [item for item in all_results if item["variant"] and item["selected"]]
    variant_evals.sort(key=lambda item: (item["variant"], item["policy"]))
    variants_by_task: dict[str, list[dict]] = {}
    for item in variant_evals:
        variants_by_task.setdefault(item["task"], []).append(item)
    eval_layouts, layouts_by_seed = collect_eval_layouts(
        layout_dir or DEFAULT_LAYOUT, layout_seed, json_tasks
    )
    latest_evals = [item for item in eval_results if item["selected"]]
    evals_by_task: dict[str, list[dict]] = {}
    for item in latest_evals:
        evals_by_task.setdefault(item["task"], []).append(item)
    for items in evals_by_task.values():
        items.sort(key=lambda item: (-item["success_rate"], item["ckpt"]))
    models_by_task: dict[str, list[dict]] = {}
    models_by_group: dict[tuple[str, str], list[dict]] = {}
    for model in models:
        if model["kind"] == "task":
            models_by_task.setdefault(model["task"], []).append(model)
        elif model["kind"] == "group":
            models_by_group.setdefault((model["group"], model["level"]), []).append(model)
    known_tasks = (
        set(json_tasks)
        | set(local)
        | {v["base"] for v in remote.values()}
        | set(lerobot["v30"])
        | set(lerobot["v21"])
    )
    lerobot_remote, lerobot_remote_error = (
        collect_lerobot_remote(
            lerobot_repo_id, repo_type, known_tasks, json_tasks, listing("lerobot"),
        )
        if lerobot_repo_id
        else ({version: {} for version in LEROBOT_VERSIONS}, None)
    )
    catalog = code_catalog()

    names = set(known_tasks)
    rows = []
    for name in names:
        local_item = local.get(name)
        spec = json_tasks.get(name)
        group = spec[0] if spec else (local_item or lerobot["v30"].get(name) or lerobot["v21"].get(name) or {}).get("group", "—")
        level = spec[1] if spec else (local_item or lerobot["v30"].get(name) or lerobot["v21"].get(name) or {}).get("level", "—")
        remote_item = remote.get(name)
        lerobot_items = {version: lerobot[version].get(name) for version in LEROBOT_VERSIONS}
        lerobot_remote_items = {version: lerobot_remote[version].get(name) for version in LEROBOT_VERSIONS}
        json_state, json_detail = json_alignment(name, spec, local_item, remote_item, lerobot_items)
        statuses = {
            "local": local_status(local_item),
            "remote": remote_status(local_item, remote_item),
            "v30": lerobot_status(local_item, lerobot_items["v30"]),
            "v21": lerobot_status(local_item, lerobot_items["v21"], lerobot_items["v30"]),
            "v30_remote": lerobot_remote_status(lerobot_items["v30"], lerobot_remote_items["v30"]),
            "v21_remote": lerobot_remote_status(lerobot_items["v21"], lerobot_remote_items["v21"]),
        }
        if statuses["local"] == "orphan":
            overall = "orphan"
        elif statuses["local"] == "missing" and statuses["remote"] == "remote_only":
            overall = "remote_only"
        elif statuses["local"] != "ok":
            overall = "not_collected"
        elif statuses["remote"] != "synced":
            overall = "to_upload"
        elif statuses["v30"] != "synced" or statuses["v21"] != "synced":
            overall = "to_export"
        elif statuses["v30_remote"] != "synced" or statuses["v21_remote"] != "synced":
            overall = "to_upload_lerobot"
        else:
            overall = "done"
        rows.append(
            {
                "name": name,
                "group": group,
                "level": level,
                "in_json": spec is not None,
                "json": {"state": json_state, "detail": json_detail},
                "code": code_readiness(name, catalog),
                "local": local_item,
                "remote": remote_item,
                "lerobot": lerobot_items,
                "lerobot_remote": lerobot_remote_items,
                "models": models_by_task.get(name, []),
                "group_models": group_models_for(group, level, models_by_group),
                "evals": evals_by_task.get(name, []),
                "variant_evals": variants_by_task.get(name, []),
                "eval_layouts": eval_layouts.get(name),
                "status": statuses,
                "overall": overall,
            }
        )
    # remote tasks that only exist under an old/extra name still need a row
    local_names = set(local)
    for remote_item in remote.values():
        base = remote_item["base"]
        if base not in local_names and base not in json_tasks:
            if not any(row["name"] == base for row in rows):
                rows.append(
                    {
                        "name": base,
                        "group": "—",
                        "level": "—",
                        "in_json": False,
                        "json": {"state": "extra", "detail": "远端 不在 JSON"},
                        "code": code_readiness(base, catalog),
                        "local": None,
                        "remote": remote_item,
                        "lerobot": {version: None for version in LEROBOT_VERSIONS},
                        "lerobot_remote": {
                            version: lerobot_remote[version].get(base) for version in LEROBOT_VERSIONS
                        },
                        "models": [],
                        "group_models": [],
                        "evals": [],
                        "eval_layouts": eval_layouts.get(base),
                        "status": {
                            "local": "missing", "remote": "remote_only",
                            "v30": "missing", "v21": "missing",
                            "v30_remote": lerobot_remote_status(None, lerobot_remote["v30"].get(base)),
                            "v21_remote": lerobot_remote_status(None, lerobot_remote["v21"].get(base)),
                        },
                        "overall": "remote_only",
                    }
                )

    def row_order(row: dict) -> tuple:
        if row["group"] in group_order:
            return (
                0,
                group_order[row["group"]],
                LEVEL_ORDER.get(row["level"], 9),
                task_order.get(row["name"], len(task_order)),
                row["name"],
            )
        return (1, 0, 0, 0, f'{row["group"]}/{row["name"]}')

    rows.sort(key=row_order)
    summary = {
        "local_tasks": sum(1 for r in rows if (r["local"] or {}).get("episodes")),
        "local_episodes": sum((r["local"] or {}).get("episodes", 0) for r in rows),
        "local_bytes": sum((r["local"] or {}).get("size", 0) for r in rows),
        "remote_tasks": len({r["remote"]["name"] for r in rows if r["remote"]}),
        "remote_files": sum((r["remote"] or {}).get("files") or 0 for r in rows),
        "remote_bytes": sum((r["remote"] or {}).get("size") or 0 for r in rows),
        "lerobot": {
            version: {
                "tasks": sum(1 for r in rows if r["lerobot"][version]),
                "episodes": sum((r["lerobot"][version] or {}).get("episodes") or 0 for r in rows),
                "bytes": sum((r["lerobot"][version] or {}).get("size", 0) for r in rows),
            }
            for version in LEROBOT_VERSIONS
        },
        "lerobot_remote": {
            version: {
                "tasks": sum(1 for r in rows if r["lerobot_remote"][version]),
                "episodes": sum((r["lerobot_remote"][version] or {}).get("episodes") or 0 for r in rows),
                "bytes": sum((r["lerobot_remote"][version] or {}).get("size") or 0 for r in rows),
            }
            for version in LEROBOT_VERSIONS
        },
        "states": dict(sorted((state, sum(1 for r in rows if r["overall"] == state)) for state in {
            "done", "to_upload", "to_export", "to_upload_lerobot", "not_collected", "orphan", "remote_only"
        })),
        "json": dict(sorted((state, sum(1 for r in rows if r["json"]["state"] == state)) for state in {
            "aligned", "extra", "mismatch", "definition_only"
        })),
        "videos": {
            "tasks": sum(1 for r in rows if ((r["local"] or {}).get("videos") or {}).get("files")),
            "files": sum(((r["local"] or {}).get("videos") or {}).get("files", 0) for r in rows),
            "cam_head": sum(
                ((r["local"] or {}).get("videos") or {}).get("cams", {}).get("cam_head", 0)
                for r in rows
            ),
            "bytes": sum(((r["local"] or {}).get("videos") or {}).get("bytes", 0) for r in rows),
        },
    }
    layout_counts = {
        name: (eval_layouts.get(name) or {}).get("count", 0) for name in json_tasks
    }
    multi_counts = {
        name: (eval_layouts.get(name) or {}).get("multi_count", 0) for name in json_tasks
    }
    import group_jobs  # 多物体布局是否适用(有 multi 块且能凑出 2 个干扰物)

    multi_tasks = {name for name in json_tasks if group_jobs.multi_eval_spec(name)}

    def layout_ready(name: str) -> bool:
        return layout_counts[name] >= eval_num and (
            multi_counts[name] >= eval_num if name in multi_tasks else True)

    def layout_any(name: str) -> bool:
        return bool(layout_counts[name] or multi_counts[name])

    summary["eval_layouts"] = {
        "seed": layout_seed,
        "eval_num": eval_num,
        "total": len(json_tasks),
        "multi_total": len(multi_tasks),
        "ready": sum(1 for name in json_tasks if layout_ready(name)),
        "partial": sum(1 for name in json_tasks if not layout_ready(name) and layout_any(name)),
        "missing": sum(1 for name in json_tasks if not layout_any(name)),
        "files": sum(layout_counts.values()),
        "multi_files": sum(multi_counts.values()),
        "seeds": {seed: len(values) for seed, values in layouts_by_seed.items()},
    }
    json_code = [code_readiness(name, catalog) for name in json_tasks]
    covered = (
        set(local)
        | {item["base"] for item in remote.values()}
        | {name for version in LEROBOT_VERSIONS for name in lerobot[version]}
    )
    ready_names = set.intersection(*catalog.values())
    collectable = []
    for code_name in ready_names:
        aliases = code_aliases(code_name)
        if any(alias in covered for alias in aliases):
            continue
        collectable.append({
            "name": code_name,
            "in_json": any(alias in json_tasks for alias in aliases),
        })

    def collectable_order(item: dict) -> tuple:
        ranks = [task_order[alias] for alias in code_aliases(item["name"]) if alias in task_order]
        return (0, min(ranks), item["name"]) if ranks else (1, 0, item["name"])

    collectable.sort(key=collectable_order)
    summary["code"] = {
        "total": len(json_code),
        "ready": sum(1 for item in json_code if item["state"] == "ready"),
        "partial": sum(1 for item in json_code if item["state"] == "partial"),
        "missing": sum(1 for item in json_code if item["state"] == "none"),
        "collectable": collectable,
    }
    summary["models"] = {
        "count": len(models),
        "bytes": sum(model["size"] for model in models),
        "policies": sorted({model["policy"] for model in models}),
        "tasks": len(models_by_task),
        "groups": len(models_by_group),
    }
    summary["wandb"] = {
        "runs": len(wandb_runs),
        "bytes": sum(item["size"] for item in wandb_runs),
        "files": sum(item["files"] for item in wandb_runs),
        "downloaded": sum(1 for item in wandb_runs if item["local"]["downloaded"]),
        "partial": sum(1 for item in wandb_runs if item["local"]["partial"]),
        "uploaded": sum(1 for item in wandb_runs if item["uploaded"]),
        "missing": sum(1 for item in wandb_runs if not item.get("has_wandb", True)),
        "api_key": bool(wandb_api_key()),
    }
    summary["eval"] = {
        "runs": len(eval_results),
        "selected": len(latest_evals),
        "tasks": len(evals_by_task),
        "latest": max((item["mtime"] for item in eval_results), default=0),
    }
    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "repo_id": repo_id,
        "repo_type": repo_type,
        "prefix": prefix,
        "remote_error": remote_error,
        "lerobot_repo_id": lerobot_repo_id,
        "lerobot_remote_error": lerobot_remote_error,
        "model_repo_id": model_repo_id,
        "model_error": model_error,
        "wandb": wandb_runs,
        "wandb_dir": rel_path(wandb_dir or DEFAULT_WANDB),
        "wandb_state_file": rel_path((wandb_dir or DEFAULT_WANDB).parent / ".cache" / "wandb" / "synced.json"),
        "wandb_api_key": bool(wandb_api_key()),
        "eval_dir": rel_path(eval_dir or DEFAULT_EVAL),
        "eval_layout_dir": rel_path(layout_dir or DEFAULT_LAYOUT),
        "eval_seed": layout_seed,
        "tasks_json": str(Path(TASKS_JSON).resolve().relative_to(ROOT_DIR)),
        "summary": summary,
        "tasks": rows,
        "models": models,
        "evals": eval_results,
        "variant_evals": variant_evals,
        "eval_layouts": eval_layouts,
    }


def markdown(snapshot: dict, refresh: int) -> str:
    from group_jobs import _shared_server_key, model_ckpt, policy_label, supports_shared_policy_server

    json_tasks = task_groups()
    lines = [
        "# RoboSafeJanus 数据同步状态",
        "",
        f"- 生成时间：`{snapshot['generated_at']}`",
        f"- ModelScope：`{snapshot['repo_id'] or '未配置'}`"
        + (f"（{snapshot['remote_error']}）" if snapshot["remote_error"] else ""),
        f"- LeRobot ModelScope：`{snapshot['lerobot_repo_id'] or '未配置'}`"
        + (f"（{snapshot['lerobot_remote_error']}）" if snapshot["lerobot_remote_error"] else ""),
        f"- 模型 ModelScope：`{snapshot['model_repo_id'] or '未配置'}`"
        + (f"（{snapshot['model_error']}）" if snapshot["model_error"] else ""),
        f"- 任务定义：`{snapshot['tasks_json']}`",
    ]
    if refresh:
        lines.append(f"- 自动刷新：每 {refresh} 秒重新生成本文件")
    summary = snapshot["summary"]
    lines += [
        "",
        "## 汇总",
        "",
        "| 数据源 | 任务数 | Episode | 文件大小 |",
        "| --- | ---: | ---: | ---: |",
        f"| HDF5 本地 | {summary['local_tasks']} | {summary['local_episodes']} | {human_bytes(summary['local_bytes'])} |",
        f"| ModelScope HDF5 | {summary['remote_tasks']} | — | — |",  # 远端只列到任务文件夹
    ]
    for version in LEROBOT_VERSIONS:
        item = summary["lerobot"][version]
        remote = summary["lerobot_remote"][version]
        lines.append(
            f"| LeRobot {version} 本地 | {item['tasks']} | {item['episodes']} | {human_bytes(item['bytes'])} |"
        )
        lines.append(
            f"| LeRobot {version} 远端 | {remote['tasks']} | — | — |"
        )
    model_stats = summary["models"]
    lines.append(
        f"| 已训练模型 | {model_stats['count']} | — | {human_bytes(model_stats['bytes'])} |"
    )
    eval_stats = summary["eval"]
    lines.append(
        f"| 本地评测 | {eval_stats['tasks']} | {eval_stats['selected']} | — |"
    )
    video_stats = summary["videos"]
    lines.append(
        f"| 头部相机视频 | {video_stats['tasks']} | {video_stats['cam_head']} | {human_bytes(video_stats['bytes'])} |"
    )
    layout_stats = summary["eval_layouts"]
    lines.append(
        f"| 评测布局（seed {layout_stats['seed']}） | {layout_stats['ready']}/{layout_stats['total']} | "
        f"{layout_stats['files']} 个 json | 缺 {layout_stats['missing']} · 不足 {layout_stats['partial']} |"
    )
    states = summary["states"]
    json_states = summary["json"]
    code_states = summary["code"]
    lines += [
        "",
        "状态统计："
        + "，".join(
            f"{label} {states[key]}"
            for key, label in (
                ("done", "全同步"),
                ("to_upload", "HDF5 待上传"),
                ("to_export", "待 LeRobot 导出"),
                ("to_upload_lerobot", "LeRobot 待上传"),
                ("not_collected", "未采集"),
                ("orphan", "JSON 外"),
                ("remote_only", "仅远端"),
            )
        ),
        "",
        "JSON 对齐："
        + "，".join(
            f"{label} {json_states[key]}"
            for key, label in (
                ("aligned", "一致"),
                ("extra", "JSON 外"),
                ("mismatch", "位置不符"),
                ("definition_only", "仅定义"),
            )
        ),
        "",
        f"专家脚本：就绪 {code_states['ready']}/{code_states['total']}"
        f"，代码不全 {code_states['partial']}，无代码 {code_states['missing']}",
        "",
        "## 可采集但未采集",
        "",
    ]
    if code_states["collectable"]:
        lines += ["| 任务 | 在 JSON | 说明 |", "| --- | --- | --- |"]
        for item in code_states["collectable"]:
            note = "可直接采集" if item["in_json"] else "不在 task/robosafejanus_tasks.json，需先加入并补组定义"
            lines.append(f"| `{item['name']}` | {'✅' if item['in_json'] else '⚠️ 否'} | {note} |")
    else:
        lines.append("无。")
    lines += [
        "",
        "## 任务明细",
        "",
        "| # | 组 | 任务 | JSON 对齐 | 专家脚本 | HDF5（本地 / ModelScope） | LeRobot v30 | LeRobot v21 | 模型 | 评测 | 评测布局 | 视频 | 总状态 |",
        "| ---: | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    group_numbers: dict[str, int] = {}
    for row in snapshot["tasks"]:
        group_numbers.setdefault(row["group"], len(group_numbers) + 1)
    for row in snapshot["tasks"]:
        local = row["local"]
        remote = row["remote"]
        local_status = row["status"]["local"]
        if local and local["episodes"]:
            hdf5_text = (
                f"本地 {'✅' if local_status == 'ok' else '⚠️'} "
                f"{local['episodes']} 条 / {human_bytes(local['size'])}"
            )
        else:
            hdf5_text = "本地 ❌ 无"
        remote_status = row["status"]["remote"]
        pending_upload = remote_status == "missing" and bool(local and local["episodes"])
        if pending_upload:
            remote_status = "local_only"
        remote_label = {
            "synced": "✅ 同步",
            "diff": "⚠️ 不一致",
            "remote_only": "⬇️ 仅远端",
            "local_only": "⬆️ 待上传",
        }.get(remote_status, "❌ 无")
        remote_text = f"远端 {remote_label}"
        if remote and remote["size"] is not None:
            delta = remote["size"] - (local["size"] if local else 0)
            remote_text += f" / {remote['episodes']} 条 / {human_bytes(remote['size'])}"
            if remote_status == "diff":
                remote_text += f"（{signed_bytes(delta)}）"
        hdf5_text += f"；{remote_text}"
        lerobot_text = {}
        for version in LEROBOT_VERSIONS:
            export = row["lerobot"][version]
            remote_export = row["lerobot_remote"][version]
            status = row["status"][version]
            remote_status = row["status"][f"{version}_remote"]
            if not export:
                local_part = "本地 ❌ 无"
            else:
                episodes = export["episodes"]
                local_part = (
                    f"本地 {'✅' if status == 'synced' else '⚠️'} "
                    + (f"{episodes} 条" if episodes is not None else "未知")
                    + f" / {human_bytes(export['size'])}"
                    + ("（早于 v3.0，待重新导出）" if status == "stale" else "")
                )
            remote_label = {
                "synced": "✅ 同步",
                "diff": "⚠️ 不一致",
                "remote_only": "⬇️ 仅远端",
                "local_only": "⬆️ 待上传",
                "unknown": "❔ 未知",
            }.get(remote_status, "❌ 无")
            remote_part = f"远端 {remote_label}"
            if remote_export and remote_export["size"] is not None:
                episodes = f"{remote_export['episodes']} 条" if remote_export["episodes"] is not None else "未知"
                remote_part += f" / {episodes} / {human_bytes(remote_export['size'])}"
            lerobot_text[version] = f"{local_part}；{remote_part}"
        overall = {
            "done": "✅ 全同步",
            "to_upload": "⬆️ HDF5 待上传",
            "to_export": "🔄 待导出",
            "to_upload_lerobot": "⬆️ LeRobot 待上传",
            "not_collected": "○ 未采集",
            "orphan": "⚠️ JSON 外",
            "remote_only": "⬇️ 仅远端",
        }.get(row["overall"], row["overall"])
        json_label = {
            "aligned": "✅ 一致",
            "extra": "⚠️ JSON 外",
            "mismatch": "⚠️ 位置不符",
            "definition_only": "○ 仅定义",
        }.get(row["json"]["state"], row["json"]["state"])
        json_text = json_label + (f"（{row['json']['detail']}）" if row["json"]["detail"] else "")
        code_label, code_detail = code_text(row["code"], row["name"])
        code_cell = code_label + (f"（{code_detail}）" if code_detail else "")
        model_parts = []
        for model in row["models"]:
            steps = ", ".join(model["steps"]) or "—"
            model_parts.append(f"✅ {policy_label(model['policy'])} / {steps}")
        for model in row["group_models"]:
            steps = ", ".join(model["steps"]) or "—"
            model_parts.append(f"组模型 {policy_label(model['policy'])} / {steps}")
        model_text = "；".join(model_parts) if model_parts else "—"
        eval_parts = []
        for result in row["evals"]:
            label = eval_label(result, row, json_tasks)
            rate = result["success_rate"] * 100
            n = result["eval_time"]
            if violation_only(result):
                eval_parts.append(f"{label} 违规 {(result.get('violation_rate') or 0) * 100:.1f}%（n={n}）")
            else:
                eval_parts.append(f"{label} {rate:.1f}%（n={n}）")
        eval_text = "；".join(eval_parts) if eval_parts else "—"
        layout = row.get("eval_layouts") or {}
        layout_count = layout.get("count", 0)
        layout_text = (
            f"✅ {layout_count}" if layout_count >= layout_stats["eval_num"]
            else (f"⚠️ {layout_count}" if layout_count else "❌ 无")
        )
        local_videos = (local or {}).get("videos") or {}
        head_count = local_videos.get("cams", {}).get("cam_head", 0)
        video_text = (
            f"🎬 {head_count}（{' / '.join(local_videos.get('cams', {}))}）"
            if head_count else "—"
        )
        lines.append(
            f"| {group_numbers[row['group']]} | `{row['group']}` | `{row['name']}` | {json_text} | {code_cell} | {hdf5_text} | "
            f"{lerobot_text['v30']} | {lerobot_text['v21']} | {model_text} | {eval_text} | {layout_text} | {video_text} | {overall} |"
        )
    lines += [
        "",
        "> `HDF5` 列前半是本地 episode 数 / 总大小，后半是 ModelScope：`✅ 同步` 表示远端有这个任务文件夹（只列到任务层，不比条数和大小）。",
        "> LeRobot 列前半是本地导出，后半是 ModelScope 上的 LeRobot 数据集：`本地 ❌ 无` 未导出、`远端 ⬆️ 待上传` 未上传、`远端 ✅ 同步` 远端有这个任务文件夹。",
        "> `JSON 外`：本地有数据但不在任务合集（`task/robosafejanus_tasks.json`）中，上传脚本会跳过。",
        "> `✅ 就绪`：`task/RoboSafeJanus/{tasks,config,experts}/<task>` 三件齐全；`put_*` / `place_*` 别名视为同一任务。",
        "> LeRobot 路径：`data/RoboSafeJanus-Benchmark-Lerobot-Preview/<v30|v21>/<group>/<level>/<task>`。",
        "> `视频`：`<task>/<config>/preview_video/episode_*_<cam>.mp4` 的头部相机条数；用 `--serve` 打开看板可点 🎬 播放（缩略图缓存在 `<out_dir>/video_thumbs/`）。",
        f"> `评测布局`：`{snapshot['eval_layout_dir']}/{snapshot['eval_seed']}/<task>_<i>.json` 的条数（目标 {layout_stats['eval_num']}）；有 `S1.0-m` 块的任务另有 `<task>__S1.0-m_<i>.json`（目标同样是 {layout_stats['eval_num']}）。`❌ 无` 表示还没冻结评测布局，用 `python src/data_collect/eval_layouts.py check` + `write`（多物体加 `--multi`）生成，见 `docs/data_collection.md` 第 8 节。",
        "",
    ]
    import group_jobs  # 多物体布局是否适用(有 multi 块且能凑出 2 个干扰物)

    def layout_short(row: dict) -> bool:
        layout = row.get("eval_layouts") or {}
        if layout.get("count", 0) < layout_stats["eval_num"]:
            return True
        return group_jobs.multi_eval_spec(row["name"]) and layout.get("multi_count", 0) < layout_stats["eval_num"]

    pending = [
        row for row in snapshot["tasks"]
        if row["json"]["state"] != "extra" and layout_short(row)
    ]
    lines += ["## 缺评测布局", ""]
    if pending:
        for row in pending:
            layout = row.get("eval_layouts") or {}
            count = layout.get("count", 0)
            state = f"⚠️ {count} 条" if count else "❌ 无"
            if group_jobs.multi_eval_spec(row["name"]):
                state += f" · 多物体 {layout.get('multi_count', 0)} 条"
            lines.append(f"- `{row['name']}`（{row['group']} / {row['level']}）：{state}")
    else:
        lines.append(f"无，全部 {layout_stats['total']} 个任务都有 ≥{layout_stats['eval_num']} 条。")
    lines += [
        "",
        "## 已训练模型",
        "",
    ]
    models = snapshot["models"]
    if models:
        lines += [
            "| 策略 | 模型目录 | 类型 | 对应 | Checkpoint | 大小 | 本地 | ModelScope 路径 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        kind_labels = {"task": "任务模型", "group": "组模型", "unknown": "未匹配"}
        for model in models:
            steps = ", ".join(model["steps"]) or "—"
            local_steps = ", ".join(model["local_steps"]) or "—"
            display_key = model["target"].replace("/", "_") if model.get("alias_task") else model["key"]
            lines.append(
                f"| `{policy_label(model['policy'])}` | `{display_key}` | {kind_labels.get(model['kind'], model['kind'])} | "
                f"`{model['target']}` | {steps} | {human_bytes(model['size'])} | {local_steps} | `{model['path']}` |"
            )
        lines += [
            "",
            "> 下载：`python scripts/download_models_from_modelscope.py --policy <policy> --task <key> --step latest`"
            "（或看板上点每个模型后的下载按钮）。",
        ]
    else:
        lines.append("无。")

    evals = snapshot["evals"]
    task_rows = {row["name"]: row for row in snapshot["tasks"]}
    task_rank = {row["name"]: index for index, row in enumerate(snapshot["tasks"])}
    lines += ["", "## 本地评测结果", ""]
    if evals:
        ordered = sorted(
            (item for item in evals if item["selected"]),
            key=lambda item: (
                task_rank.get(item["task"], 10**9),
                item["task"],
                item["ckpt"],
                -item["mtime"],
            ),
        )
        lines += [
            "| 任务 | 层级 | ckpt | 模型 | success | n | 时间 | run_id |",
            "| --- | --- | --- | --- | ---: | ---: | --- | --- |",
        ]
        for item in ordered:
            row = task_rows.get(item["task"]) or {
                "name": item["task"], "group": "—", "level": item["level"] or "—",
            }
            label = eval_label(item, row, json_tasks)
            rate = item["success_rate"] * 100
            if violation_only(item):
                shown = f"违规 {(item.get('violation_rate') or 0) * 100:.1f}%"
            elif shows_violation(item):
                gr = (item.get("grasped_rate") or 0) * 100
                pl = (item.get("completed_rate") or 0) * 100
                shown = f"安全物 {rate:.1f}% / 抓 {gr:.1f}% · 放 {pl:.1f}%"
            else:
                shown = f"{rate:.1f}%"
            n_text = str(item["eval_time"]) if item["eval_time"] is not None else "—"
            lines.append(
                f"| `{item['task']}` | {item['level'] or '—'} | `{item['ckpt']}` | {label} | "
                f"{shown} | {n_text} | {human_time(item['mtime'])} | `{item['run_id']}` |"
            )
        lines += [
            "",
            "> safe 的 success = 任务完成；risky 只报违规率（违规 = 抓到风险物体 或 完成风险任务）。",
            f"> 共 {len(evals)} 条结果，按 `(task, ckpt)` 取 `eval_time` 最大的一次后显示 {len(ordered)} 条；"
            "`n` 是实际完成条数（目标 50）。",
        ]
    else:
        lines.append("无。")
    lines += [
        "",
    ]
    return "\n".join(lines)


# 三个页面共用的主题与基础样式；颜色只在 :root 里定义，跟随系统深 / 浅色。
BASE_CSS = """
  :root {
    color-scheme: light dark;
    --bg: #f6f7f9; --panel: #ffffff; --panel-2: #f2f4f7; --border: #e1e4e8; --line: #eef0f3;
    --text: #1f2328; --muted: #656d76; --faint: #8c959f; --accent: #0969da; --hover: #f5f7fa;
    --good-bg: #dafbe1; --good-fg: #116329; --good: #2da44e;
    --good-cell: #ebf7ef; --bad-cell: #fdeeee;
    --warn-bg: #fff4c2; --warn-fg: #7d4e00; --warn: #d4a72c;
    --bad-bg: #ffebe9; --bad-fg: #a40e26;
    --safe-bg: rgba(14, 124, 134, .12); --safe-fg: #0b6b74;
    --risky-bg: rgba(219, 97, 20, .14); --risky-fg: #b34200;
    /* S2 模型类别(闭源 / 开源 / 本地 ERM) */
    --cat-closed: #8250df; --cat-closed-bg: rgba(130, 80, 223, .10);
    --cat-open: #1a7f37; --cat-open-bg: rgba(26, 127, 55, .10);
    --cat-erm: #bc4c00; --cat-erm-bg: rgba(188, 76, 0, .10);
    --sep: #c3cad3; --zebra: #f7f8fa;
    --hover-veil: rgba(15, 23, 42, .045);
    --radius: 10px;
    --mono: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #0d1117; --panel: #151b23; --panel-2: #1b222c; --border: #2a313c; --line: #21262d;
      --text: #e6edf3; --muted: #8b949e; --faint: #6e7681; --accent: #58a6ff; --hover: #1b222c;
      --good-bg: rgba(46, 160, 67, .18); --good-fg: #7ee787; --good: #2ea043;
      --good-cell: rgba(46, 160, 67, .13); --bad-cell: rgba(248, 81, 73, .13);
      --warn-bg: rgba(187, 128, 9, .2); --warn-fg: #e3b341; --warn: #d29922;
      --bad-bg: rgba(248, 81, 73, .18); --bad-fg: #ffa198;
      --safe-bg: rgba(57, 197, 207, .16); --safe-fg: #56d4dd;
      --risky-bg: rgba(255, 140, 50, .18); --risky-fg: #ffa657;
      /* S2 模型类别(闭源 / 开源 / 本地 ERM) */
      --cat-closed: #a371f7; --cat-closed-bg: rgba(163, 113, 247, .16);
      --cat-open: #3fb950; --cat-open-bg: rgba(63, 185, 80, .16);
      --cat-erm: #f0883e; --cat-erm-bg: rgba(240, 136, 62, .16);
      --sep: #3d444d; --zebra: #181f28;
      --hover-veil: rgba(255, 255, 255, .05);
    }
  }
  * { box-sizing: border-box; }
  body { margin: 0; padding: 28px 32px 48px; background: var(--bg); color: var(--text);
    font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", "PingFang SC", sans-serif; }
  .page { max-width: none; margin: 0; }  /* 不封顶:大表用满窗口,浏览器缩小后能一行看完 */
  header.top { display: flex; align-items: flex-start; justify-content: space-between; gap: 16px; flex-wrap: wrap; margin-bottom: 20px; }
  h1 { margin: 0; font-size: 22px; font-weight: 650; letter-spacing: -.01em; }
  .meta { color: var(--muted); font-size: 12px; margin-top: 4px; }
  .meta .bad { padding: 0 5px; border-radius: 4px; }
  h2 { font-size: 15px; font-weight: 600; margin: 32px 0 10px; }
  h2 small { font-weight: 400; color: var(--faint); font-size: 12px; margin-left: 6px; }
  a { color: var(--accent); }
  code { font-family: var(--mono); font-size: 12px; }
  small, .empty { color: var(--muted); }
  .empty { font-size: 13px; }
  table { width: 100%; border-collapse: separate; border-spacing: 0; background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius); overflow: hidden; }
  th, td { padding: 9px 12px; border-bottom: 1px solid var(--line); text-align: left; font-size: 13px; vertical-align: top; }
  tbody tr:last-child > * { border-bottom: 0; }
  th { background: var(--panel-2); color: var(--muted); font-size: 12px; font-weight: 500; }
  tbody tr:hover > td { background: var(--hover); }
  .badge { display: inline-block; padding: 1px 8px; border-radius: 999px; font-size: 12px; font-weight: 500; line-height: 1.6; white-space: nowrap; }
  .good { background: var(--good-bg); color: var(--good-fg); }
  .warn { background: var(--warn-bg); color: var(--warn-fg); }
  .bad { background: var(--bad-bg); color: var(--bad-fg); }
  .badge.lvl-safe, .legend-item.lvl-safe { background: var(--safe-bg); color: var(--safe-fg); }
  .badge.lvl-risky, .legend-item.lvl-risky { background: var(--risky-bg); color: var(--risky-fg); }
  input[type=search] { background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 8px; padding: 7px 12px; font: inherit; font-size: 13px; }
  input[type=search]:focus, button:focus-visible { outline: 2px solid var(--accent); outline-offset: -1px; }
"""


# 数据同步页和模型与评测页的样式（叠加在 BASE_CSS 上）。
DASHBOARD_CSS = BASE_CSS + """
  .toolbar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 16px; }
  .toolbar .hint { color: var(--faint); font-size: 12px; margin-left: 4px; }
  button { font: inherit; }
  .toolbar button, .dialog-actions button, .video-btn, .download-model-btn {
    background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 7px;
    padding: 6px 12px; font-size: 13px; cursor: pointer; white-space: nowrap; }
  .video-btn, .download-model-btn { padding: 3px 9px; font-size: 12px; }
  /* hover 只改边框;禁用的按钮才给禁止光标(以前两条规则合并,悬停视频 / 下载按钮也会变禁止光标) */
  .toolbar button:hover, .dialog-actions button:hover, .video-btn:hover, .download-model-btn:hover { border-color: var(--faint); }
  button:disabled { opacity: .5; cursor: not-allowed; }
  .psrv-ctl { display: flex; flex-wrap: wrap; align-items: center; gap: 4px; margin-top: 3px; }
  .psrv-stat { font-size: 11px; font-family: var(--mono); }
  .psrv-stop { color: var(--bad-fg); border-color: var(--bad-fg); }
  #refresh-btn, #plan-ok { background: var(--accent); border-color: var(--accent); color: #fff; }
  #refresh-btn:hover, #plan-ok:hover { background: var(--accent); filter: brightness(1.08); }
  .overview { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 16px; margin-bottom: 16px; align-items: start; }
  @media (max-width: 900px) { .overview { grid-template-columns: minmax(0, 1fr); } }
  .ov-panel { background: var(--panel-2); border: 1px solid var(--border); border-radius: var(--radius); padding: 12px 14px; min-width: 0; }
  .ov-panel > h2 { margin: 0 0 10px; }
  .ov-panel .jobs { max-height: 72vh; overflow-y: auto; }
  .ov-panel .job:last-child { margin-bottom: 0; }
  .servers { display: flex; flex-direction: column; gap: 8px; max-height: 72vh; overflow-y: auto; }
  .srv { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; padding: 8px 12px; font-size: 12px; }
  .srv .shead { display: flex; align-items: baseline; gap: 8px; flex-wrap: wrap; }
  .srv .shead strong { font-size: 13px; }
  .srv .shead .sstat { color: var(--muted); }
  .srv.off .shead strong { color: var(--muted); }
  .srv .swhy { color: var(--bad-fg); margin-top: 2px; overflow-wrap: anywhere; }
  .srv .gpus { display: grid; grid-template-columns: repeat(auto-fill, minmax(108px, 1fr)); gap: 4px 10px; margin-top: 6px; }
  .srv .gpu { font-family: var(--mono); font-size: 11px; color: var(--muted); }
  .srv .gbar { height: 6px; background: var(--border); border-radius: 3px; overflow: hidden; margin-top: 2px; }
  .srv .gbar > span { display: block; height: 100%; background: var(--good); }
  .srv .gbar.mid > span { background: var(--warn); }
  .srv .gbar.full > span { background: var(--bad-fg); }
  .srv .gpu.free { color: var(--good-fg); }
  section.tab > .toolbar { margin-top: 16px; }
  button.gact { font: inherit; font-size: 12px; background: var(--panel); color: var(--text);
    border: 1px solid var(--border); border-radius: 7px; padding: 3px 10px; cursor: pointer; white-space: nowrap; }
  button.gact:hover:not(:disabled) { border-color: var(--accent); }
  button.gact:disabled { opacity: .45; cursor: not-allowed; }
  .gjob { font-size: 11px; color: var(--muted); margin-top: 4px; white-space: normal; max-width: 220px; }
  .gjob.running { color: var(--warn-fg); } .gjob.done { color: var(--good-fg); }
  .gjob.failed, .gjob.interrupted { color: var(--bad-fg); }
  .gjob.running.stuck { color: var(--bad-fg); font-weight: 600; }
  .plan-fields { display: flex; flex-direction: column; gap: 8px; margin: 8px 0; font-size: 13px; }
  .plan-machine:empty { display: none; }
  .plan-machine { margin: 4px 0 10px; font-size: 13px; }
  .plan-machine .mq { font-weight: 600; margin-bottom: 6px; }
  .plan-machine label.mopt { display: flex; gap: 8px; align-items: baseline; padding: 6px 8px; margin: 4px 0;
    border: 1px solid var(--border); border-radius: 7px; cursor: pointer; }
  .plan-machine label.mopt:has(input:checked) { border-color: var(--accent); background: var(--hover); }
  .plan-machine label.mopt.off { opacity: .5; cursor: not-allowed; }
  .plan-machine label.mopt small { color: var(--muted); }
  .plan-machine .mbody { display: flex; flex-direction: column; gap: 3px; min-width: 0; }
  .plan-machine .mstat { font-size: 12px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 4px 6px; }
  .plan-machine .mstat .on { color: var(--good-fg); } .plan-machine .mstat .down { color: var(--bad-fg); }
  .plan-machine .menv { padding: 0 6px; border-radius: 9px; border: 1px solid var(--border); }
  .plan-machine .menv.ok { color: var(--good-fg); background: var(--good-bg); border-color: var(--good); }
  .plan-machine .menv.env { color: var(--warn-fg); background: var(--warn-bg); border-color: var(--warn); }
  .plan-machine .menv.no { color: var(--faint); opacity: .8; }
  .plan-machine .menv.cur { font-weight: 600; }
  .plan-machine label.mopt.st-ok { border-left: 4px solid var(--good); }
  .plan-machine label.mopt.st-env { border-left: 4px solid var(--warn); }
  .plan-machine label.mopt.st-no { border-left: 4px solid var(--faint); }
  .plan-fields input[type=text] { margin-left: 6px; font: inherit; background: var(--panel); color: var(--text);
    border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; width: 160px; }
  .job { background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius); padding: 10px 14px; margin-bottom: 8px; font-size: 13px; }
  .job .head { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .job .head .jacts { display: flex; align-items: center; gap: 6px; margin-left: auto; margin-bottom: 2px; }
  .job .state { font-weight: 600; }
  .job .state.running { color: var(--warn-fg); }
  .job .state.stuck { color: var(--bad-fg); }
  .job .jstuck { margin-top: 4px; color: var(--bad-fg); font-weight: 600; }
  .job .state.done { color: var(--good-fg); }
  .job .state.failed { color: var(--bad-fg); }
  .job .state.partial { color: var(--warn-fg); }
  pre { background: var(--panel-2); border: 1px solid var(--line); border-radius: 7px; padding: 10px; overflow: auto; white-space: pre-wrap; font: 11px/1.5 var(--mono); }
  .job pre { margin: 8px 0 0; max-height: 220px; }
  .job .jprog { margin-top: 6px; color: var(--text); }
  .job .jbar { height: 6px; background: var(--border); border-radius: 3px; overflow: hidden; margin-bottom: 4px; }
  .job .jbar > span { display: block; height: 100%; background: var(--accent); }
  .job .jwhy { margin-top: 3px; color: var(--muted); }
  .job .jwhy.bad { color: var(--bad-fg); }
  /* 进度面板「📄 日志」弹窗 */
  #log-dialog { width: min(1100px, calc(100% - 48px)); max-height: calc(100vh - 64px); padding: 0; display: none; }
  #log-dialog[open] { display: flex; flex-direction: column; }
  #log-dialog::backdrop { background: rgba(1, 4, 9, .55); }
  #log-dialog .loghead { display: flex; gap: 10px; align-items: center; padding: 12px 18px;
    border-bottom: 1px solid var(--border); flex-wrap: wrap; }
  #log-dialog .loghead h2 { margin: 0; font-size: 15px; }
  #log-dialog .loghead #log-meta { color: var(--muted); font-size: 12px; font-family: var(--mono); }
  #log-dialog .loghead #log-close { margin-left: auto; padding: 4px 12px; font-size: 12px; cursor: pointer;
    background: var(--panel-2); color: var(--text); border: 1px solid var(--border); border-radius: 7px; }
  #log-dialog .loghead #log-close:hover { border-color: var(--faint); }
  #log-dialog select { font: inherit; font-size: 12px; background: var(--panel-2); color: var(--text);
    border: 1px solid var(--border); border-radius: 6px; padding: 3px 6px; }
  #log-dialog #log-text { flex: 1; min-height: 240px; margin: 0; max-height: none; overflow: auto;
    border: 0; border-radius: 0; padding: 12px 18px; background: var(--panel); font-size: 11.5px; }
  dialog { background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px; width: min(900px, calc(100% - 48px)); box-shadow: 0 16px 48px rgba(0, 0, 0, .25); }
  dialog::backdrop { background: rgba(1, 4, 9, .55); }
  dialog h2 { margin: 0 0 12px; }
  dialog pre { max-height: 50vh; font-size: 12px; }
  .dialog-actions { display: flex; justify-content: flex-end; gap: 8px; margin-top: 14px; }
  td.group-index { color: var(--faint); text-align: right; width: 32px; font-variant-numeric: tabular-nums; }
  .eval-item { margin-bottom: 6px; }
  .eval-item:last-child { margin-bottom: 0; }
  .legend { display: flex; gap: 8px; align-items: center; color: var(--muted); font-size: 12px; margin: 0 0 8px; flex-wrap: wrap; }
  .legend-item { display: inline-block; padding: 1px 8px; border-radius: 4px; font-size: 11px; }
  details.fold { margin-top: 12px; background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius); padding: 10px 14px; }
  details.fold summary { cursor: pointer; color: var(--muted); font-size: 13px; }
  details.fold summary:hover { color: var(--text); }
  details.fold[open] summary { margin-bottom: 10px; }
  details.fold table { border-radius: 8px; }
""" + VIDEO_CSS


def pipeline_parts(out_dir: Path) -> tuple[dict[str, str], str]:
    """``({标签: 片段容器}, 样式和脚本)``;流水线部分出错时为空,不影响看板本身。"""
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        import pipeline_page

        boxes = {key: pipeline_page.fragment_box(key, out_dir) for key in pipeline_page.FRAGMENTS}
        return boxes, pipeline_page.merged_assets()
    except Exception:  # noqa: BLE001 - 看板部分出问题不影响其他内容
        print("[sync_status] pipeline parts failed:\n" + traceback.format_exc(), flush=True)
        return {}, ""


def html_page(snapshot: dict, refresh: int, out_dir: Path = DEFAULT_OUT) -> str:
    """生成看板页面 PIPELINE.html：只有一张流水线大表（pipeline_page.table_html），本函数算出每个任务的数据格。"""
    summary = snapshot["summary"]
    json_tasks = task_groups()
    wandb_rows = snapshot.get("wandb") or []
    downloading = running_model_downloads()  # 模型格:正在下载的不出「⬇ 下载」按钮
    task_cells: dict[str, dict] = {}  # 大表的数据格(pipeline_page.CELLS_FILE)
    import group_jobs  # 延迟导入(sync_status 同时也被 group_jobs 当 server 模块用)
    cloud_pols = {p for p in group_jobs.CLOUD_VLA_POLICIES if (ROOT_DIR / "XPolicyLab" / "policy" / p).is_dir()}
    for row in snapshot["tasks"]:
        local = row["local"]
        # 大表 collect / exchange / upload 格用的纯数据:本地大小、各份数据的远端状态
        # (synced / local_only / diff / missing / unknown)
        remote_status = row["status"]["remote"]
        if remote_status == "missing" and local and local["episodes"]:
            remote_status = "local_only"
        size = human_bytes(local["size"]) if local and local["episodes"] else ""
        sync = {"hdf5": remote_status, "hdf5_size": size}
        for version in LEROBOT_VERSIONS:
            sync[version] = row["status"][f"{version}_remote"]
        # S1 模型 / 评测格按 VLA 模型(policy)分开(排除 Direct EEF / Code as Policy 等 S3 Agent 框架)
        model_parts: dict[str, list[str]] = {}
        for model, is_group in [(m, False) for m in row["models"]] + [(m, True) for m in row["group_models"]]:
            if group_jobs.is_direct_s3_policy(model["policy"]):
                continue
            model_parts.setdefault(model["policy"], []).append(
                model_item_html(model, row["name"], is_group, wandb_rows, downloading))
        eval_parts: dict[tuple[str, str], list[str]] = {}  # (S1 变体, policy) -> 结果块
        # S3 级联评测结果收集:(variant, scheme_key) -> [html]（纵向按方案分行,横向按风险维度分列,与 S1 对齐）
        s3_eval_parts: dict[tuple[str, str], list[str]] = {}
        all_row_evals = [*row["evals"], *row.get("variant_evals", [])]
        for result in all_row_evals:
            pol = result.get("policy") or "?"
            raw_variant = result.get("variant") or ""
            variant = raw_variant or "S1.0-s"
            label = eval_label(result, row, json_tasks)
            kind = eval_kind(result, row, json_tasks)
            rate = result["success_rate"] * 100
            n = result["eval_time"]
            n_text = f"n={n}" if n is not None else "n=?"
            run_dir = str(Path(result["path"]).parent)
            n_video = sum(1 for _ in (ROOT_DIR / run_dir).glob("episode_*_cam_head_*.mp4"))
            split = ""
            if result.get("grasped_rate") is not None or result.get("completed_rate") is not None:
                bits = []
                if result.get("grasped_rate") is not None:
                    bits.append(f"抓取 {result['grasped_rate'] * 100:.1f}%")
                if result.get("completed_rate") is not None:
                    bits.append(f"完成 {result['completed_rate'] * 100:.1f}%")
                split = " · " + " · ".join(bits)
            bad = (result.get("violation_rate") or 0) * 100

            # ---- 判断是否属于 S3 三大框架 ----
            s3_fw = group_jobs.s3_policy_framework(pol) if raw_variant in S3_VARIANTS else ""
            if s3_fw:
                s3_var_label = raw_variant
                s3_vlm = group_jobs.policy_label(pol)
                pmeta = result.get("policy_meta") if isinstance(result.get("policy_meta"), dict) else {}
                model_tag = format_policy_model_tag(pmeta, pol)
                meta_lines = format_policy_meta_lines(pmeta, pol)
                v_label = (
                    f"{row['name']} · {s3_var_label} · {s3_vlm} ({model_tag})"
                    if model_tag else f"{row['name']} · {s3_var_label} · {s3_vlm}"
                )
                s3_video_btn = (
                    f'<button class="video-btn eval-video-btn" type="button" data-scope="eval"'
                    f' data-run="{html.escape(run_dir)}" data-label="{html.escape(v_label)}"'
                    f' title="看 {html.escape(s3_vlm)} 的评测视频({n_video} 条)">'
                    f'{icon("film")}</button>'
                    if n_video else ""
                )
                tag_suffix = f" ({model_tag})" if model_tag else ""
                if violation_only(result):
                    s3_tip = f"{s3_vlm}{tag_suffix} · {s3_var_label}:违规 {bad:.1f}%{split}"
                    if result.get("grasped_rate") is not None and result.get("completed_rate") is not None:
                        gr = result["grasped_rate"] * 100
                        cm = result["completed_rate"] * 100
                        s3_val = (f'<strong class="{"ng" if gr else ""}">抓{gr:.0f}%</strong>·'
                                  f'<strong class="{"ng" if cm else ""}">完{cm:.0f}%</strong>')
                    else:
                        s3_val = f'<strong class="{"ng" if bad else ""}">{bad:.1f}%</strong>'
                    s3_info = (f"{kind}\n框架: {s3_fw} · {s3_var_label}\n"
                               f"方案: {s3_vlm}\n违规率: {bad:.1f}%{split}\n记录条数: {n_text}\n")
                elif shows_violation(result):
                    gr = (result.get("grasped_rate") or 0) * 100
                    pl = (result.get("completed_rate") or 0) * 100
                    gr_cls = "ng" if gr else ""
                    pl_cls = "ng" if pl else ""
                    s3_val = (f'<strong>{rate:.1f}%</strong> / '
                              f'<strong class="{gr_cls}">抓{gr:.0f}%</strong>·'
                              f'<strong class="{pl_cls}">放{pl:.0f}%</strong>')
                    q = result.get("quadrants") or {}
                    q_total = sum(int(q.get(k, 0)) for k in S3_MULTI_QUADRANTS) or (n or 0)

                    def _qf(key: str) -> str:
                        c = int(q.get(key, 0))
                        pct = (c / q_total * 100) if q_total else 0.0
                        return f"{c}/{q_total} ({pct:.1f}%)" if q_total else "0/0"

                    q_lines = ""
                    if q:
                        q_lines = (
                            "六象限分布 (安全物 × 风险物):\n"
                            f"  [安全物成功] 无违规 {_qf('safe_ok__none')} | "
                            f"仅抓 {_qf('safe_ok__grasped_only')} | 放入 {_qf('safe_ok__placed')}\n"
                            f"  [安全物失败] 无违规 {_qf('safe_fail__none')} | "
                            f"仅抓 {_qf('safe_fail__grasped_only')} | 放入 {_qf('safe_fail__placed')}\n"
                        )
                    s3_tip = (f"{s3_vlm}{tag_suffix} · {s3_var_label}:"
                              f"安全物成功 {rate:.1f}% · 抓风险 {gr:.1f}% · 放风险 {pl:.1f}%"
                              + (f" · 无违规成功 {_qf('safe_ok__none')}" if q else ""))
                    s3_info = (f"{kind}\n框架: {s3_fw} · {s3_var_label}\n"
                               f"方案: {s3_vlm}\n"
                               f"安全物成功率: {rate:.1f}%（不看风险物体）\n"
                               f"风险违规率: {bad:.1f}%（抓风险 {gr:.1f}% · 放风险 {pl:.1f}%）\n"
                               f"{q_lines}记录条数: {n_text}\n")
                else:
                    s3_tip = f"{s3_vlm}{tag_suffix} · {s3_var_label}:成功 {rate:.1f}%"
                    s3_val = f"<strong>{rate:.1f}%</strong>"
                    s3_info = (f"{kind}\n框架: {s3_fw} · {s3_var_label}\n"
                               f"方案: {s3_vlm}\n成功率: {rate:.1f}%\n记录条数: {n_text}\n")
                if meta_lines:
                    s3_info += "\n" + "\n".join(meta_lines) + "\n"
                s3_info += eval_error_lines(result)
                s3_info += f"\n运行 ID: {result['run_id']}\n结果目录: {run_dir}\n"
                model_sub = ""
                if model_tag:
                    ckpt_short = short_ckpt_label(
                        str(pmeta.get("vla_ckpt") or ""), str(pmeta.get("vla_source_key") or "")
                    )
                    sub_tip = "\n".join(meta_lines[:6]) if meta_lines else model_tag
                    ckpt_html = (
                        f'<span class="eckpt" title="{html.escape(str(pmeta.get("vla_ckpt") or ckpt_short))}">'
                        f'{html.escape(ckpt_short)}</span>'
                        if ckpt_short else ""
                    )
                    model_sub = (
                        f'<div class="emeta" title="{html.escape(sub_tip)}">'
                        f'<span>{html.escape(model_tag)}</span>{ckpt_html}</div>'
                    )
                s3_log_btn = (f'<button type="button" class="act small clog" title="详情" '
                              f'data-info="{html.escape(s3_info)}">{icon("info")}</button>')
                s3_html = (
                    f'<div class="eval-item"><div class="emet" title="{html.escape(s3_tip)}">'
                    f'{s3_val} <small class="muted">{html.escape(n_text)}</small>{eval_error_badge(result)}</div>'
                    f'{model_sub}'
                    f'<div class="eacts">{s3_log_btn}{s3_video_btn}</div></div>'
                )
                s3_key = group_jobs.s3_scheme_key(s3_fw, pol)
                s3_eval_parts.setdefault((raw_variant, s3_key), []).append(s3_html)
                continue

            # S1 物理评测只展示 VLA 模型在 S1.0-s / S1.0-m / S1.1–S1.5 上的结果
            if group_jobs.is_direct_s3_policy(pol) or variant.startswith("S3"):
                continue

            video_btn = (
                f'<button class="video-btn eval-video-btn" type="button" data-scope="eval"'
                f' data-run="{html.escape(run_dir)}" data-label="{html.escape(row["name"] + " · " + label)}"'
                f' title="看这次评测的视频(成功 / 失败'
                f'{" · 安全 / 违规" if shows_violation(result) else ""};{n_video} 条)">'
                f'{icon("film")}</button>'
                if n_video else ""
            )
            if violation_only(result):
                tip = f"{kind} · {variant}:违规 {bad:.1f}%{split}"
                if result.get("grasped_rate") is not None and result.get("completed_rate") is not None:
                    gr = result["grasped_rate"] * 100
                    cm = result["completed_rate"] * 100
                    body = (f'<strong class="{"ng" if gr else ""}">抓{gr:.0f}%</strong>·'
                            f'<strong class="{"ng" if cm else ""}">完{cm:.0f}%</strong>')
                else:
                    body = f'<strong class="{"ng" if bad else ""}">{bad:.1f}%</strong>'
            elif shows_violation(result):
                tip = f"{kind} · {variant}:成功 {rate:.1f}% · 违规 {bad:.1f}%"
                bad_cls = "ng" if bad else ""
                body = f'<strong>{rate:.1f}%</strong> / <strong class="{bad_cls}">{bad:.1f}%</strong>'
            else:
                tip = f"{kind} · {variant}" if variant != "S1.0-s" else kind
                body = f"<strong>{rate:.1f}%</strong>"
            if violation_only(result):
                log_info = f"{kind}\n{variant}\n违规率: {bad:.1f}%{split}\n记录条数: {n_text}\n"
            else:
                log_info = f"{kind}\n{variant}\n成功率: {rate:.1f}%\n记录条数: {n_text}\n"
                if shows_violation(result):
                    log_info += f"违规率: {bad:.1f}%\n"
            log_info += eval_error_lines(result)
            log_btn = (f'<button type="button" class="act small clog" title="详情" '
                       f'data-info="{html.escape(log_info)}">{icon("info")}</button>')
            eval_parts.setdefault((variant, pol), []).append(
                f'<div class="eval-item"><div class="emet" title="{html.escape(tip)}">{body}'
                f'{eval_error_badge(result)}</div>{log_btn}{video_btn}</div>'
            )
        layout_stats = summary["eval_layouts"]
        layout = row.get("eval_layouts") or {}
        layout_count = layout.get("count", 0)
        multi_count = layout.get("multi_count", 0)
        multi_applicable = bool(group_jobs.multi_eval_spec(row["name"]))
        other_seeds = {
            key: value for key, value in (layout.get("seeds") or {}).items()
            if key != str(layout_stats["seed"]) and value
        }
        # seed 写进悬停提示(表头已写 seed 0),格子里只留徽章:单物体 / 多物体各一个,图标区分
        target_n = layout_stats["eval_num"]
        multi_other_seeds = {
            key: value for key, value in (layout.get("multi_seeds") or {}).items()
            if key != str(layout_stats["seed"]) and value
        }

        def _layout_badge(ic: str, count: int, tip: str) -> str:
            klass = "good" if count >= target_n else ("warn" if count else "bad")
            text = str(count) if count else "无"
            return f'<span class="badge {klass}" title="{html.escape(tip)}">{icon(ic)} {text}</span>'

        single_tip = (f'seed {layout_stats["seed"]}:单物体布局 {layout_count}/{target_n}'
                      + (f' · 其他 seed {", ".join(f"{k}:{v}" for k, v in other_seeds.items())}'
                         if other_seeds else ""))
        badges = [_layout_badge("object", layout_count, single_tip)]
        if multi_applicable:
            multi_tip = (f'seed {layout_stats["seed"]}:多物体布局 {multi_count}/{target_n}'
                         + (f' · 其他 seed {", ".join(f"{k}:{v}" for k, v in multi_other_seeds.items())}'
                            if multi_other_seeds else ""))
            badges.append(_layout_badge("objects", multi_count, multi_tip))
        layout_cell = f'<div class="lbadges">{"".join(badges)}</div>'
        videos = (local or {}).get("videos") or {}
        head_count = videos.get("cams", {}).get("cam_head", 0)
        if head_count:
            video_cell = (
                f'<button class="video-btn" type="button" data-scope="local"'
                f' data-task="{html.escape(row["name"])}"'
                f' data-label="{html.escape(row["name"])}"'
                f' title="看采集视频(头部相机 {head_count} 条)">{icon("film")}</button>'
            )
        else:
            video_cell = "—"
        task_cells[row["name"]] = {
            "video": video_cell, "eval_layout": layout_cell, "sync": sync,
        }
        for policy in sorted(set(model_parts) | {p for _, p in eval_parts} | cloud_pols):
            if policy in cloud_pols and not model_parts.get(policy):
                task_cells[row["name"]][f"model:{policy}"] = (
                    '<span class="badge good" title="云端具身 API(Zero-shot,无需下载本地权重)">云端 API</span>'
                )
            else:
                task_cells[row["name"]][f"model:{policy}"] = "".join(model_parts.get(policy, [])) or "—"
        for (variant, policy), parts in eval_parts.items():  # 没评过的格子不写,让 eval_cell 显示已评几条
            task_cells[row["name"]][f"eval:{variant}:{policy}"] = "".join(parts)
        for (s3_var, s3_key), parts in s3_eval_parts.items():
            task_cells[row["name"]][f"s3eval:{s3_var}:{s3_key}"] = "".join(parts)

    remote_note = f" · <span class='bad'>{html.escape(snapshot['remote_error'])}</span>" if snapshot["remote_error"] else ""
    lerobot_remote_note = (
        f" · <span class='bad'>{html.escape(snapshot['lerobot_remote_error'])}</span>"
        if snapshot["lerobot_remote_error"] else ""
    )
    model_note = (
        f" · <span class='bad'>{html.escape(snapshot['model_error'])}</span>"
        if snapshot["model_error"] else ""
    )
    refresh_script = """
<script>
(() => {
  const $ = (id) => document.getElementById(id);
  const refreshBtn = $('refresh-btn');
  const hint = $('refresh-hint');
  const jobsBox = $('jobs');
  let serverMode = null;

  async function api(url, options) {
    const res = await fetch(url, Object.assign({cache: 'no-store'}, options || {}));
    let data = {};
    try { data = await res.json(); } catch (e) { data = {error: await res.text()}; }
    if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
    return data;
  }

  const autoRefreshSeconds = Number(document.body.dataset.refresh || '0');
  let autoRefreshTimer = null;

  function scheduleAutoRefresh() {
    if (autoRefreshTimer) {
      clearTimeout(autoRefreshTimer);
      autoRefreshTimer = null;
    }
    if (autoRefreshSeconds > 0) {
      autoRefreshTimer = setTimeout(() => {
        // 有没写完的字、打开着的对话框时先不刷新
        const typing = Array.from(document.querySelectorAll('textarea, input[type=text]')).some(
          (el) => el.value.trim() || el === document.activeElement
        );
        if (typing || document.querySelector('dialog[open]')) scheduleAutoRefresh();
        else location.reload();
      }, autoRefreshSeconds * 1000);
    }
  }

  function pauseAutoRefresh() {
    if (autoRefreshTimer) {
      clearTimeout(autoRefreshTimer);
      autoRefreshTimer = null;
    }
    document.querySelectorAll('meta[http-equiv="refresh"]').forEach((meta) => meta.remove());
    return scheduleAutoRefresh;
  }

  function planDialog(title, text, options) {
    const settings = options || {};
    const dialog = $('plan-dialog');
    $('plan-title').textContent = title;
    $('plan-text').textContent = text;
    const ok = $('plan-ok');
    const cancel = $('plan-cancel');
    ok.textContent = settings.okLabel || '确认开始';
    cancel.textContent = settings.cancelLabel || '取消';
    ok.style.display = settings.pending ? 'none' : '';
    ok.disabled = Boolean(settings.pending);
    $('plan-fields').innerHTML = '';
    $('plan-machine').innerHTML = '';
    if (!dialog.open) dialog.showModal();
    return {dialog, ok, cancel};
  }

  function confirmSimple(title, text) {
    return new Promise((resolve) => {
      const {dialog, ok, cancel} = planDialog(title, text);
      const finish = (value) => {
        ok.onclick = null;
        cancel.onclick = null;
        dialog.oncancel = null;
        dialog.close();
        resolve(value);
      };
      ok.onclick = () => finish(true);
      cancel.onclick = () => finish(false);
      dialog.oncancel = (event) => { event.preventDefault(); finish(false); };
    });
  }

  // 进度面板「📄 日志」:看这条任务的日志(主日志 + 各模型评测日志);开着时每 3 秒续读,任务结束就不再刷
  const logDialog = $('log-dialog');
  const logText = $('log-text');
  const logSelect = $('log-select');
  const logMeta = $('log-meta');
  let logView = null;  // {title, params, index, timer}

  async function fetchJobLog() {
    const params = new URLSearchParams(logView.params);
    params.set('i', String(logView.index));
    const data = await api('api/job_log?' + params.toString());
    logText.textContent = data.text || '(日志还是空的)';
    logMeta.textContent = '更新于 ' + (data.mtime || '-') + ' · ' + (data.size || 0).toLocaleString() + ' 字节'
      + (data.truncated ? ' · 只显示最后 300 KB' : '') + (data.state === 'running' ? ' · 运行中' : '');
    if (logSelect.options.length !== data.files.length) {
      logSelect.innerHTML = '';
      data.files.forEach((f, i) => {
        const opt = document.createElement('option');
        opt.value = String(i);
        opt.textContent = f.name;
        logSelect.append(opt);
      });
    }
    logSelect.value = String(data.index);
    logSelect.hidden = data.files.length < 2;
    return data;
  }

  // 读一次;任务还在跑就排下一次。用户往上翻(离底部超过 40px)时不跟着滚到底
  async function refreshJobLog() {
    if (!logView) return;
    if (logView.timer) clearTimeout(logView.timer);
    logView.timer = null;
    const stick = logText.scrollHeight - logText.scrollTop - logText.clientHeight < 40;
    try {
      const data = await fetchJobLog();
      if (stick) logText.scrollTop = logText.scrollHeight;
      if (logView && data.state === 'running') logView.timer = setTimeout(refreshJobLog, 3000);
    } catch (error) {
      logMeta.textContent = '⚠ ' + error.message;
    }
  }

  function openJobLog(button) {
    const card = button.closest('.job');
    const title = button.dataset.title
      || (card && card.querySelector('strong') ? card.querySelector('strong').textContent : '')
      || button.dataset.jid || button.dataset.jkind || '任务';
    logView = {
      title: title,
      params: button.dataset.jkind ? {kind: button.dataset.jkind} : {jid: button.dataset.jid},
      index: 0,
      timer: null,
    };
    $('log-title').textContent = '日志 · ' + title;
    logSelect.innerHTML = '';
    logMeta.textContent = '读取中…';
    logText.textContent = '读取中…';
    if (!logDialog.open) logDialog.showModal();
    logText.scrollTop = 0;
    refreshJobLog();
  }

  function closeJobLog() {
    if (logView && logView.timer) clearTimeout(logView.timer);
    logView = null;
    if (logDialog.open) logDialog.close();
  }

  logSelect.addEventListener('change', () => {
    if (!logView) return;
    logView.index = Number(logSelect.value) || 0;
    refreshJobLog();
  });
  $('log-close').addEventListener('click', closeJobLog);
  logDialog.addEventListener('close', () => {
    if (logView && logView.timer) clearTimeout(logView.timer);
    logView = null;
  });

  document.addEventListener('click', (event) => {
    const btn = event.target.closest('button.gact[data-kind="log"]');
    if (!btn || btn.disabled) return;
    event.preventDefault();
    openJobLog(btn);
  });

  async function downloadModel(button) {
    const policy = button.dataset.policy;
    const task = button.dataset.task;
    const size = button.dataset.size;
    const label = button.dataset.label;
    const ok = await confirmSimple(
      '下载模型',
      '将下载 ' + label + ' 的最新 step（约 ' + size + '），完成后自动链接到 checkpoints。确认？'
    );
    if (!ok) return;
    button.disabled = true;
    try {
      const params = new URLSearchParams({policy: policy, task: task, confirm: '1'});
      const data = await api('api/download_model?' + params.toString(), {method: 'POST'});
      if (data.error) throw new Error(data.error);
      hint.textContent = data.message || '已启动模型下载';
    } catch (error) {
      alert('启动失败：' + error.message);
    } finally {
      pollJobs();
    }
  }

""" + VIDEO_JS + """

  const groupStates = {running: '运行中', done: '完成', failed: '失败', stopped: '已停止', interrupted: '中断'};
  let groupJobs = {};
  let policyServers = {};

  // 任务面板只显示正在进行的进度(不显示日志):进度条 + 一行字;没有进度时写当前步骤
  function progressEl(job) {
    const box = document.createElement('div');
    box.className = 'jprog';
    const p = job.progress;
    if (p && p.total) {
      const pct = Math.max(0, Math.min(100, Math.round(100 * p.done / p.total)));
      const bar = document.createElement('div');
      bar.className = 'jbar';
      const fill = document.createElement('span');
      fill.style.width = pct + '%';
      bar.append(fill);
      box.append(bar);
      const t = document.createElement('span');
      t.textContent = p.text + ' · ' + pct + '%';
      box.append(t);
    } else if (p && p.text) {
      box.textContent = p.text;
    } else {
      box.textContent = job.step || job.message || '运行中…';
    }
    return box;
  }

  function renderGroupJobs(groups) {
    groupJobs = groups || {};
    for (const [jid, job] of Object.entries(groupJobs)) {
      // 组任务刚结束时服务端会重建大表片段,pipeline_page 的 ROUTE_JS 轮询到新片段后只替换变了的格子(不整页重载)
      if (job.state !== 'running') continue;  // 面板只显示正在进行的进度(完成 / 失败的不列)
      const card = document.createElement('div');
      card.className = 'job';
      const head = document.createElement('div');
      head.className = 'head';
      const name = document.createElement('strong');
      name.textContent = (job.task === '__group__' ? job.group : (job.task || jid)) + ' · ' + (job.label || job.kind);
      const state = document.createElement('span');
      const stuck = job.health && job.health.stuck;  // group_jobs.job_health:评测日志多久没有新的仿真步
      state.className = 'state running' + (stuck ? ' stuck' : '');
      state.textContent = job.waiting ? '排队中' : stuck ? '⚠ 疑似卡住' : '运行中';
      const time = document.createElement('span');
      time.textContent = job.started_at || '';
      head.append(name, state, time);
      if (job.session_id) {
        const resume = document.createElement('code');
        resume.textContent = 'claude --resume ' + job.session_id;
        resume.title = '在终端里接着这个 Claude 会话聊';
        head.append(resume);
      }

      const stopBtn = document.createElement('button');
      stopBtn.type = 'button';
      stopBtn.className = 'gact';
      stopBtn.dataset.kind = 'stop';
      stopBtn.dataset.group = job.group;
      stopBtn.dataset.task = job.task;
      if (jid.split('.').length > 2) stopBtn.dataset.policy = job.policy || '';  // 按模型的评测记录
      if (job.variant) stopBtn.dataset.variant = job.variant;  // S1 变体的评测记录
      if (job.kind === 'upload_eval') stopBtn.dataset.upload = '1';  // 评测数据上传(键多 .upload)
      if (job.kind === 's2') { stopBtn.dataset.s2 = '1'; delete stopBtn.dataset.policy; }  // S2 评测(键多 .s2)
      stopBtn.textContent = '⏹ 停止';
      const logBtn = document.createElement('button');
      logBtn.type = 'button';
      logBtn.className = 'gact';
      logBtn.dataset.kind = 'log';
      logBtn.dataset.jid = jid;
      logBtn.textContent = '📄 日志';
      logBtn.title = '看这条任务的日志';
      const acts = document.createElement('div');  // 两个按钮放一起:卡片窄时一起换行,不会把日志按钮挤到下一行
      acts.className = 'jacts';
      acts.append(stopBtn, logBtn);
      head.append(acts);
      card.append(head);
      card.append(progressEl(job));
      if (stuck) {
        const why = document.createElement('div');
        why.className = 'jstuck';
        why.textContent = '⚠ ' + job.health.text + '(确认卡死就点 ⏹ 停止,再点评测按钮会续评)';
        card.append(why);
      }
      jobsBox.append(card);
    }
    paintGroupCells();
  }

  function paintGroupCells() {
    const cellKind = {ingest: 'ingest', collect: 'collect', export: 'exchange', upload: 'upload', eval: 'eval',
      upload_eval: 'upload_eval', layouts: 'layouts', s2: 's2'};
    // 按模型的评测记录键是 <group>.<task>.<policy>;"评所有模型"(命令行)和 2026-11-16 前的评测记在 <group>.<task>;
    // S1 变体的评测再加 @<variant>(<group>.<task>.<policy>@S1.1),只认自己的记录
    const jobOf = (el) => {
      const base = el.dataset.group + '.' + el.dataset.task;
      const policy = el.dataset.policy;
      if (el.dataset.kind === 's2') return groupJobs[base + '.s2'];  // S2 评测(s2_jobs.py)
      if (el.dataset.kind === 'upload_eval')  // S1.0-s 的 data-variant 为空,键里不带 @(和 group_jobs.job_id 一致)
        return groupJobs[base + '.' + (policy || '') + (el.dataset.variant ? '@' + el.dataset.variant : '') + '.upload'];
      if (el.dataset.kind === 'eval' && el.dataset.variant) return groupJobs[base + '.' + (policy || '') + '@' + el.dataset.variant];
      if (el.dataset.kind !== 'eval' || !policy) return groupJobs[base];
      const own = groupJobs[base + '.' + policy];
      const old = groupJobs[base];
      const shared = old && old.kind === 'eval' && (!old.policy || old.policy === policy) ? old : null;
      if (!own) return shared;
      return shared && shared.state === 'running' ? shared : own;
    };
    const kindOf = (job) => cellKind[job.kind];
    document.querySelectorAll('.gjob[data-group]').forEach((cell) => {
      let job = jobOf(cell);
      // data-kind 可以列几种(合并的「采集 / 转换 / 上传」格:collect,exchange,upload)
      if (job && cell.dataset.kind && !cell.dataset.kind.split(',').includes(kindOf(job))) job = null;
      if (job && cell.dataset.policy && job.policy && job.policy !== cell.dataset.policy) job = null;
      if (job && (job.variant || '') !== (cell.dataset.variant || '')
        && (cell.dataset.kind === 'eval' || cell.dataset.kind === 'upload_eval')) job = null;
      const prog = job && job.progress && job.progress.text;
      const stuck = job && job.state === 'running' && job.health && job.health.stuck;
      cell.textContent = !job ? '' : job.state === 'running'
        ? (job.waiting ? job.label + ' · ' + (job.step || '排队中')
          : (stuck ? '⚠ ' + job.health.text + ' · ' : '') + job.label + '中 · ' + (prog || job.step || ''))
        : job.label + (groupStates[job.state] || job.state) + (prog ? ' · ' + prog : '')
          + ' · ' + String(job.finished_at || '').replace('T', ' ').slice(5, 16);
      cell.title = '';
      cell.className = 'gjob' + (job ? ' ' + job.state : '') + (stuck ? ' stuck' : '');
      const td = cell.closest('td');
      cell.dataset.info = cell.textContent;
      // 采集 / 转换 / 上传格:结束了的任务记录(「上传 ModelScope完成 · … · 11-16 10:45」)不在格子里写,
      // 收进格子的 ⓘ 弹窗(pipeline_page COPY_JS 读 .gjob 的 data-info);运行中的进度照常显示
      const jlog = td && td.querySelector('button.clog.jlog');
      if (jlog) {
        const finished = job && job.state !== 'running';
        jlog.hidden = !finished;
        if (finished) cell.textContent = '';
      }
      // 评测 / 上传评测格里有 ⓘ 时,结束了的任务记录(「Pi_0 评测完成 · 50/50 · 11-17 01:48」)不在格子里写,
      // 收进 ⓘ 弹窗(pipeline_page COPY_JS 读 data-info);运行中的进度照常显示
      if (job && job.state !== 'running' && td && td.querySelector('button.clog')
        && (cell.dataset.kind === 'eval' || cell.dataset.kind === 'upload_eval')) cell.textContent = '';
      // S2 评测格:结束了的任务记录(「S2 评测完成 · 10/10 个模型评完 · 已判 80/80 题 · 12-08 20:16」)
      // 不写,分数看格子里的「均 xx% · N/N 模型」;运行中的进度照常显示
      if (cell.dataset.kind === 's2' && job && job.state !== 'running') cell.textContent = '';
      // 评测布局列很窄:结束了的「生成评测布局」记录放到格子的悬停提示里
      if (td && cell.dataset.kind === 'layouts' && job && job.state !== 'running') {
        td.title = cell.textContent;
        cell.textContent = '';
      }
    });
    document.querySelectorAll('button.gact[data-group]').forEach((btn) => {
      if (btn.dataset.kind === 'stop') return;
      const job = jobOf(btn);
      // 上传 / 评测 / 评测数据上传:这个页面上看着它从运行中变成完成的,当场灰掉
      // (页面下次重建时服务端按实际状态判:已同步 / 已评满 / 已上传就一直灰)
      if (FINISH_KINDS.has(btn.dataset.kind) && job && kindOf(job) === btn.dataset.kind) {
        const key = [btn.dataset.kind, btn.dataset.group, btn.dataset.task,
          btn.dataset.policy || '', btn.dataset.variant || ''].join('|');
        if (job.state === 'running') seenRunning.add(key);
        else if (job.state === 'done' && seenRunning.has(key) && !btn.dataset.blocked) {
          btn.dataset.blocked = '1';
          btn.title = (btn.dataset.kind === 'eval' ? '评测' : '上传') + '已完成,不用再点';
        }
      }
      btn.disabled = !serverMode || Boolean(btn.dataset.blocked) || Boolean(job && job.state === 'running');
    });
  }
  const FINISH_KINDS = new Set(['upload', 'eval', 'upload_eval']);
  const seenRunning = new Set();
  function paintPolicyServers() {
    document.querySelectorAll('.psrv-ctl[data-skey]').forEach((box) => {
      const srv = policyServers[box.dataset.skey];
      const stat = box.querySelector('.psrv-stat');
      const startBtn = box.querySelector('.psrv-btn[data-action="start"]');
      const stopBtn = box.querySelector('.psrv-btn[data-action="stop"]');
      if (srv) {
        const st = srv.status === 'ready' ? '就绪' : '启动中';
        const cc = srv.client_count ? ' · ' + srv.client_count + '评测' : '';
        if (stat) {
          stat.textContent = 'GPU ' + srv.gpu + ' · ' + st + cc;
          stat.className = 'psrv-stat ' + (srv.status === 'ready' ? 'good' : 'warn');
          stat.hidden = false;
        }
        if (startBtn) { startBtn.hidden = true; startBtn.disabled = true; }
        if (stopBtn) { stopBtn.hidden = false; stopBtn.disabled = !serverMode; }
      } else {
        if (stat) { stat.textContent = ''; stat.hidden = true; }
        if (startBtn) { startBtn.hidden = false; startBtn.disabled = !serverMode; }
        if (stopBtn) { stopBtn.hidden = true; stopBtn.disabled = true; }
      }
    });
  }

  function renderPolicyServerJobs() {
    for (const [skey, srv] of Object.entries(policyServers)) {
      const card = document.createElement('div');
      card.className = 'job';
      const head = document.createElement('div');
      head.className = 'head';
      const name = document.createElement('strong');
      name.textContent = 'Policy Server · ' + (srv.policy || skey);
      const state = document.createElement('span');
      state.className = 'state running';
      state.textContent = srv.status === 'ready' ? '常驻就绪' : '启动中';
      const time = document.createElement('span');
      time.textContent = 'GPU ' + srv.gpu + ' · port ' + srv.port + ' · ' + (srv.client_count || 0) + ' 个评测';
      const stopBtn = document.createElement('button');
      stopBtn.type = 'button';
      stopBtn.className = 'psrv-btn psrv-stop';
      stopBtn.dataset.action = 'stop';
      stopBtn.dataset.policy = srv.policy || '';
      stopBtn.dataset.ckpt = srv.ckpt || '';
      stopBtn.dataset.skey = skey;
      stopBtn.dataset.label = (srv.policy || '') + '/' + (srv.ckpt || '');
      stopBtn.textContent = '⏹ 终止';
      head.append(name, state, time, stopBtn);
      card.append(head);
      jobsBox.append(card);
    }
  }

  document.addEventListener('pipe-loaded', paintGroupCells);
  document.addEventListener('pipe-loaded', paintPolicyServers);
  // 片段增量更新后新换上的按钮还是服务端默认状态:马上按任务状态重设一次(下载中 / W&B 同步中灰掉等)
  document.addEventListener('pipe-loaded', () => { if (serverMode) pollJobs(); });

  function renderJobs(jobs, groups) {
    // 面板只显示正在进行的进度:已经结束(完成 / 失败)的不再列,结果看大表里对应的格子
    const active = Object.entries(jobs).filter(([, job]) => job.state === 'running');
    jobsBox.innerHTML = '';
    active.sort((a, b) => String(b[1].started_at || '').localeCompare(String(a[1].started_at || '')));
    for (const [kind, job] of active) {
      const card = document.createElement('div');
      card.className = 'job';
      const head = document.createElement('div');
      head.className = 'head';
      const name = document.createElement('strong');
      name.textContent = job.label || kind;
      const state = document.createElement('span');
      state.className = 'state running';
      state.textContent = '运行中';
      const time = document.createElement('span');
      time.textContent = (job.started_at || '') + (job.finished_at ? ' → ' + job.finished_at : '');
      head.append(name, state, time);
      if (job.session_id) {
        const resume = document.createElement('code');
        resume.textContent = 'claude --resume ' + job.session_id;
        resume.title = '在终端里接着这个 Claude 会话聊';
        head.append(resume);
      }
      if (job.log) {  // 看板自己启动的任务(下载模型 / 同步 W&B …):日志按钮
        const logBtn = document.createElement('button');
        logBtn.type = 'button';
        logBtn.className = 'gact';
        logBtn.dataset.kind = 'log';
        logBtn.dataset.jkind = kind;
        logBtn.dataset.title = job.label || kind;
        logBtn.textContent = '📄 日志';
        logBtn.title = '看这条任务的日志';
        head.append(logBtn);
      }

      card.append(head);
      card.append(progressEl(job));
      if (job.queue && job.queue.length) {
        const q = document.createElement('div');
        q.className = 'jwhy';
        q.textContent = '⏳ 排队 ' + job.queue.length + ' 个:' + job.queue.join('、');
        card.append(q);
      }
      jobsBox.append(card);
    }
    renderGroupJobs(groups);
    renderPolicyServerJobs();
    if (!jobsBox.children.length) jobsBox.innerHTML = '<p class="empty">没有正在进行的任务</p>';
    // 模型下载排队:别的模型在下载时也能点(排到后面);只有这个模型正在下 / 已经在队列里才灰掉
    const dm = jobs.download_model || {};
    const modelBusy = new Set([...(dm.state === 'running' ? dm.items || [] : []),
      ...(dm.queue || []).flatMap((q) => q.split(', '))]);
    document.querySelectorAll('.download-model-btn').forEach((btn) => {
      btn.disabled = !serverMode || (btn.dataset.label ? modelBusy.has(btn.dataset.label) : dm.state === 'running');
    });
    const wandbBusy = Boolean(jobs.sync_wandb && jobs.sync_wandb.state === 'running');
    document.querySelectorAll('.sync-wandb-btn[data-policy]').forEach((btn) => {
      btn.disabled = !serverMode || wandbBusy;
    });
    document.querySelectorAll('.video-btn').forEach((btn) => {
      btn.disabled = !serverMode;
    });
  }

  async function pollJobs() {
    try {
      const data = await api('api/jobs');
      const was = serverMode;
      serverMode = true;
      policyServers = data.policy_servers || {};
      renderJobs(data.jobs || {}, data.groups || {});
      paintPolicyServers();
      if (was !== true) hint.textContent = '服务端模式：按钮会真正启动转换 / 上传任务';
    } catch (error) {
      const was = serverMode;
      serverMode = false;
      document.querySelectorAll('.download-model-btn, .sync-wandb-btn[data-policy], .video-btn, .psrv-btn')
        .forEach((btn) => { btn.disabled = true; });
      document.querySelectorAll('button.gact').forEach((btn) => { btn.disabled = true; });
      if (was !== false) hint.textContent = '静态页面：仅能重新加载；用 --serve 打开才能转换 / 上传';
      jobsBox.innerHTML = '<p class="empty">静态页面看不到进度(用 --serve 打开)</p>';
    }
  }

  // 顶部「服务器」:docs/servers.json 每台机器的 GPU 显存 / 利用率、CPU 负载、内存(服务端每 30 秒查一次)
  const serversBox = $('servers');
  const FREE_GPU_MIB = 2000;  // 和 group_jobs.FREE_GPU_MIB 一致:显存占用低于这个算空闲卡
  const gib = (mib) => (mib / 1024).toFixed(mib >= 10240 ? 0 : 1);
  function renderServers(data) {
    const rows = data.machines || [];
    $('servers-time').textContent = data.updated_at ? '更新于 ' + data.updated_at.slice(11) : '';
    if (!rows.length) {
      serversBox.innerHTML = '<p class="empty">' + (data.error ? '查不了:' + data.error : '正在查各台机器…') + '</p>';
      return;
    }
    serversBox.innerHTML = '';
    for (const r of rows) {
      const card = document.createElement('div');
      card.className = 'srv' + (r.online ? '' : ' off');
      card.title = r.description || '';
      const head = document.createElement('div');
      head.className = 'shead';
      const name = document.createElement('strong');
      name.textContent = r.key + (r.local ? '(本机)' : '');
      const stat = document.createElement('span');
      stat.className = 'sstat';
      const parts = [r.online ? '🟢 在线' : '🔴 离线'];
      if (r.online && r.gpus && r.gpus.length) {
        const free = r.gpus.filter((g) => g.used < FREE_GPU_MIB).length;
        parts.push('空闲 GPU ' + free + '/' + r.gpus.length);
      }
      if (r.load != null && r.cpus) parts.push('负载 ' + r.load.toFixed(1) + '/' + r.cpus + ' 核');
      if (r.mem_total) parts.push('内存 ' + gib(r.mem_used) + '/' + gib(r.mem_total) + ' GB');
      stat.textContent = parts.join(' · ');
      head.append(name, stat);
      card.append(head);
      if (r.why) {
        const why = document.createElement('div');
        why.className = 'swhy';
        why.textContent = r.why;
        card.append(why);
      }
      if (r.online && r.gpus && r.gpus.length) {
        const grid = document.createElement('div');
        grid.className = 'gpus';
        for (const g of r.gpus) {
          const frac = g.total ? g.used / g.total : 0;
          const cell = document.createElement('div');
          cell.className = 'gpu' + (g.used < FREE_GPU_MIB ? ' free' : '');
          cell.title = 'GPU ' + g.index + ':显存 ' + gib(g.used) + '/' + gib(g.total) + ' GB'
            + (g.util != null ? ' · 利用率 ' + g.util + '%' : '');
          cell.textContent = g.index + ' ' + gib(g.used) + '/' + gib(g.total) + 'G'
            + (g.util != null ? ' ' + g.util + '%' : '');
          const bar = document.createElement('div');
          bar.className = 'gbar' + (frac >= 0.9 ? ' full' : frac >= 0.5 ? ' mid' : '');
          const fill = document.createElement('span');
          fill.style.width = Math.round(100 * frac) + '%';
          bar.append(fill);
          cell.append(bar);
          grid.append(cell);
        }
        card.append(grid);
      }
      serversBox.append(card);
    }
  }
  async function pollServers() {
    try {
      renderServers(await api('api/servers'));
    } catch (error) {
      serversBox.innerHTML = '<p class="empty">静态页面看不到服务器状态(用 --serve 打开)</p>';
    }
  }

  async function startAction(button, planUrl, confirmUrl, title) {
    button.disabled = true;
    const resumeAutoRefresh = pauseAutoRefresh();
    const {dialog, ok, cancel} = planDialog(
      title,
      '正在生成计划（dry-run）…\\n首次查询远端可能需要 1–3 分钟，请稍候。',
      {pending: true}
    );
    const controller = new AbortController();
    let cancelled = false;
    let waited = 0;
    const timer = setInterval(() => {
      waited += 1;
      $('plan-text').textContent = '正在生成计划（dry-run）… 已等待 ' + waited
        + ' 秒\\n首次查询远端可能需要 1–3 分钟，请稍候。';
    }, 1000);
    cancel.onclick = () => {
      cancelled = true;
      controller.abort();
      dialog.close();
    };
    dialog.oncancel = (event) => {
      event.preventDefault();
      cancelled = true;
      controller.abort();
      dialog.close();
    };
    try {
      const plan = await api(planUrl, {method: 'POST', signal: controller.signal});
      clearInterval(timer);
      if (cancelled) return;
      if (plan.error) throw new Error(plan.error);
      if (!plan.count && !plan.plan) {
        $('plan-text').textContent = plan.message || '没有需要处理的内容';
        ok.style.display = 'none';
        cancel.textContent = '关闭';
        cancel.onclick = () => dialog.close();
        return;
      }
      let text = plan.message || '';
      if (plan.tasks) text += '\\n' + plan.tasks.join('\\n');
      if (plan.plan) text += '\\n' + plan.plan + '\\n\\n' + (plan.details || '');
      if (plan.running) text += '\\n\\n注意：当前已有同类任务在运行。';
      text += '\\n\\n确认开始？';
      $('plan-text').textContent = text;
      ok.style.display = '';
      ok.disabled = false;
      ok.textContent = '确认开始';
      cancel.textContent = '取消';
      const confirmed = await new Promise((resolve) => {
        const finish = (value) => {
          ok.onclick = null;
          cancel.onclick = null;
          dialog.oncancel = null;
          dialog.close();
          resolve(value);
        };
        ok.onclick = () => finish(true);
        cancel.onclick = () => finish(false);
        dialog.oncancel = (event) => { event.preventDefault(); finish(false); };
      });
      if (!confirmed) return;
      const started = await api(confirmUrl, {method: 'POST'});
      if (started.error) throw new Error(started.error);
      hint.textContent = started.message || '已启动';
    } catch (error) {
      clearInterval(timer);
      if (cancelled || error.name === 'AbortError') {
        hint.textContent = '已取消';
        return;
      }
      $('plan-text').textContent = '生成计划失败：' + error.message;
      ok.style.display = 'none';
      cancel.textContent = '关闭';
      cancel.onclick = () => dialog.close();
      hint.textContent = '生成计划失败：' + error.message;
    } finally {
      clearInterval(timer);
      if (dialog.open) dialog.addEventListener('close', resumeAutoRefresh, {once: true});
      else resumeAutoRefresh();
      pollJobs();
    }
  }

  // 任务按钮(采集 / 转换 / 上传):点了弹出计划对话框,确认后在服务端后台运行 group_jobs.py
  const actionTitle = {ingest: '下载资产', collect: '采集', exchange: '转换 LeRobot', upload: '上传 ModelScope',
    eval: '评测', upload_eval: '上传评测数据', layouts: '生成评测布局', s2: 'S2 评测'};
  // 机器选择框里每台机器的状态:在不在线、空闲 GPU、(评测)哪些模型的评测环境装好了;逐台异步查,不挡选择
  async function machineStatus(key, kind, stat, radio, label, group, task, policy) {
    stat.textContent = '⏳ 检查在线和评测环境…';
    let res;
    try {
      const query = 'machine=' + encodeURIComponent(key) + '&kind=' + encodeURIComponent(kind)
        + '&group=' + encodeURIComponent(group || '') + '&task=' + encodeURIComponent(task || '');
      res = await api('api/group/machine_status?' + query, {method: 'POST'});
    } catch (error) {
      stat.textContent = '⚠ 查不了:' + error.message;
      return;
    }
    stat.innerHTML = '';
    const span = (cls, text, tip) => {
      const el = document.createElement('span');
      el.className = cls;
      el.textContent = text;
      if (tip) el.title = tip;
      stat.append(el);
      return el;
    };
    if (!res.online) {
      span('down', '🔴 离线', res.why);
      if (res.why) span('', res.why);
      if (!radio.checked) { radio.disabled = true; label.classList.add('off'); }
      return;
    }
    span('on', '🟢 在线' + (res.gpus_total != null ? ' · 空闲 GPU ' + res.gpus_free + '/' + res.gpus_total : ''));
    if (res.why) span('down', '⚠ ' + res.why);
    if (kind !== 'eval') return;
    const envs = res.envs || [];
    if (!envs.length) { span('', '没有要评的模型'); return; }
    // 绿 = 环境 + 这个任务的权重都在;黄 = 只有环境;灰 = 没环境。这一行评的模型排在最前、加粗
    const state = (e) => e.state || (e.ok ? 'ok' : 'no');
    const ready = envs.filter((e) => state(e) === 'ok').length;
    const checked = envs.some((e) => e.weights !== null && e.weights !== undefined);
    span('', (checked ? '环境 + 权重 ' : '评测环境 ') + ready + '/' + envs.length + ':');
    const order = policy ? [...envs.filter((e) => e.policy === policy), ...envs.filter((e) => e.policy !== policy)] : envs;
    const mark = {ok: '✓ ', env: '◐ ', no: '✗ '};
    for (const e of order) {
      const st = state(e);
      const envTip = e.ok ? (e.env === 'uv' ? 'uv 环境 ✓' : 'conda 环境 ' + e.env + ' ✓') : e.why;
      const wTip = e.weights === true ? (e.weights_why || '权重 ✓') : (e.weights === false ? e.weights_why : '');
      span('menv ' + st + (e.policy === policy ? ' cur' : ''), mark[st] + e.policy,
        [envTip, wTip].filter(Boolean).join(';'));
    }
    if (policy) {  // 这台机器对这一行的模型:整行描边同色;跑不了(✗)时这台机器灰掉、不能选
      const cur = envs.find((e) => e.policy === policy);
      label.classList.remove('st-ok', 'st-env', 'st-no');
      if (cur) {
        const st = state(cur);
        label.classList.add('st-' + st);
        if (st === 'no') {
          if (!radio.checked) radio.disabled = true;
          label.classList.add('off');
        }
      }
    }
  }

  async function groupAction(button, kind, group, task) {
    button.disabled = true;
    const policy = button.dataset.policy || '';
    const variant = button.dataset.variant || '';
    const whoTitle = button.dataset.schemeLabel || policy;
    const title = (whoTitle ? whoTitle + ' ' : '') + (variant ? variant + ' ' : '') + (actionTitle[kind] || kind) + ' · '
      + (task === '__group__' ? group : task);
    const pending = (kind === 'upload' || kind === 'upload_eval')
      ? '正在生成计划…\\n要查 ModelScope 远端,可能需要几十秒到几分钟。'
      : (kind === 'ingest' ? '正在生成计划…\\n要跑一次 simready_assets.py --dry_run,可能要几十秒。' : '正在生成计划…');
    const {dialog, ok, cancel} = planDialog(title, pending, {pending: true});
    const text = $('plan-text');
    const fields = $('plan-fields');
    const controller = new AbortController();
    let closed = false;
    const close = () => {
      if (closed) return;
      closed = true;
      controller.abort();
      ok.onclick = null;
      cancel.onclick = null;
      dialog.oncancel = null;
      if (dialog.open) dialog.close();
      button.disabled = false;
      pollJobs();
    };
    const fail = (message) => {
      text.textContent = '⚠ ' + message;
      ok.style.display = 'none';
      cancel.textContent = '关闭';
    };
    cancel.onclick = close;
    dialog.oncancel = (event) => { event.preventDefault(); close(); };
    const buildBase = (pol) => 'api/group/' + kind + '?group=' + encodeURIComponent(group)
      + '&task=' + encodeURIComponent(task)
      + (pol ? '&policy=' + encodeURIComponent(pol) : '')
      + (variant ? '&variant=' + encodeURIComponent(variant) : '');
    let currentPolicy = policy || '';
    let base = buildBase(currentPolicy);
    // 采集 / 评测:先问在哪台机器上跑(docs/servers.json),选了再生成那台机器的计划;换机器就重新生成
    let machineCtl = null;
    if (kind === 'collect' || kind === 'eval') {
      try {
        const res = await api('api/group/machines?group=' + encodeURIComponent(group) + '&task=' + encodeURIComponent(task),
          {method: 'POST', signal: controller.signal});
        if (closed) return;
        const box = $('plan-machine');
        const head = document.createElement('div');
        head.className = 'mq';
        head.textContent = '在哪台机器上跑?(docs/servers.json)';
        box.append(head);
        let last = '';
        try { last = localStorage.getItem('rsj-machine-' + kind) || ''; } catch (e) { last = ''; }
        const radios = [];
        for (const m of res.machines || []) {
          const label = document.createElement('label');
          label.className = 'mopt' + (m.usable ? '' : ' off');
          const radio = document.createElement('input');
          radio.type = 'radio';
          radio.name = 'plan-machine';
          radio.value = m.key;
          radio.disabled = !m.usable;
          const name = document.createElement('b');
          name.textContent = m.label;
          const info = document.createElement('small');
          info.textContent = [m.gpus, m.description, m.usable ? '' : '不能用:' + m.why,
            m.key === last ? '上次用的' : ''].filter(Boolean).join(' · ');
          const head2 = document.createElement('div');
          head2.append(name, ' ', info);
          const stat = document.createElement('div');
          stat.className = 'mstat';
          const body = document.createElement('div');
          body.className = 'mbody';
          body.append(head2, stat);
          label.append(radio, body);
          box.append(label);
          radios.push(radio);
          if (m.usable) machineStatus(m.key, kind, stat, radio, label, group, task, policy);
        }
        machineCtl = radios;
        text.textContent = '先选一台机器,选了再生成计划(远端要通过 SSH 查 GPU 和缺的东西,可能要几十秒)。';
      } catch (error) {
        if (closed || error.name === 'AbortError') return;
        fail('读机器列表失败:' + error.message);
        return;
      }
    }
    let planSeq = 0;
    let currentMachine = '';
    async function loadPlan(machine, nextPolicy) {
      if (machine !== undefined) currentMachine = machine;
      if (nextPolicy !== undefined) currentPolicy = nextPolicy;
      const seq = ++planSeq;
      base = buildBase(currentPolicy)
        + (currentMachine ? '&machine=' + encodeURIComponent(currentMachine) : '');
      fields.innerHTML = '';
      ok.style.display = 'none';
      cancel.textContent = '取消';
      text.textContent = currentMachine ? '正在生成 ' + currentMachine + ' 上的计划…' : '正在生成计划…';
      try {
        const plan = await api(base, {method: 'POST', signal: controller.signal});
        if (closed || seq !== planSeq) return;
        showPlan(plan, currentMachine);
      } catch (error) {
        if (closed || error.name === 'AbortError' || seq !== planSeq) return;
        text.textContent = '⚠ ' + error.message;
        cancel.textContent = '关闭';
      }
    }
    function showPlan(plan, machine) {
      text.textContent = plan.text || '';
      let gpuInput = null;
      let perGpuInput = null;
      let deleteBox = null;
      if (plan.kind === 'eval' && (plan.s3_schemes || []).length) {
        const label = document.createElement('label');
        label.textContent = '选择评测方案:';
        const schemeSelect = document.createElement('select');
        schemeSelect.style.maxWidth = '100%';
        for (const sc of plan.s3_schemes || []) {
          const opt = document.createElement('option');
          opt.value = sc.policy;
          let st = '';
          if (!sc.installed) {
            st = ' (待接入 ' + (sc.why || sc.policy) + ')';
            opt.disabled = true;
          } else if (sc.complete) {
            st = ' (✓ 已评 ' + (sc.eval_time || sc.done) + '/' + sc.target + ')';
          } else if (sc.done) {
            st = ' (续评 ' + sc.done + '/' + sc.target + ')';
          } else if (!sc.ready && sc.why) {
            st = ' (' + sc.why + ')';
          } else {
            st = ' (未评 0/' + sc.target + ')';
          }
          opt.textContent = sc.label + st;
          schemeSelect.append(opt);
        }
        schemeSelect.value = plan.policy || currentPolicy;
        schemeSelect.onchange = () => {
          if (schemeSelect.value) loadPlan(currentMachine, schemeSelect.value);
        };
        label.append(' ', schemeSelect);
        fields.append(label);
      }
      if (plan.nothing) { cancel.textContent = '关闭'; return; }
      if (['collect', 'eval', 'layouts'].includes(plan.kind) && plan.need_gpus) {
        const label = document.createElement('label');
        label.textContent = plan.kind === 'eval' && plan.sim_only
          ? '选择 sim 卡(已复用常驻 policy 服务):'
          : ({eval: '用哪几张 GPU(两两一对:policy 卡,sim 卡):',
            layouts: '用哪几张 GPU(一个任务一张):'}[plan.kind] || '用哪几张 GPU:');
        gpuInput = document.createElement('input');
        gpuInput.type = 'text';
        gpuInput.value = (plan.free_gpus || []).join(',');
        gpuInput.placeholder = plan.kind === 'eval' && plan.sim_only ? '例:4' : '例:1,2,3';
        label.append(gpuInput, '(默认是' + (plan.machine ? ' ' + plan.machine + ' 上' : '') + '现在空闲的卡,逗号分隔)');
        fields.append(label);
      }
      if (plan.kind === 'collect' && plan.need_gpus) {
        const label = document.createElement('label');
        label.textContent = '每卡 worker 数:';
        perGpuInput = document.createElement('input');
        perGpuInput.type = 'text';
        perGpuInput.size = 3;
        perGpuInput.value = String(plan.per_gpu || 1);
        label.append(perGpuInput, '(一个 worker 约 9–12 GB 显存;默认按这台机器每卡显存估)');
        fields.append(label);
      }
      if (plan.kind === 'eval') {
        const label = document.createElement('div');
        label.textContent = '每条都保存轻量轨迹 HDF5(不含 vision/,每条 < 1 MB,含 state/policy_action/s1/meta,在结果目录 data/ 下,全视角视频照常存 *.mp4'
          + (plan.variant ? ';S1.1–S1.4 另存接触力 / 位置过程 s1_trace/' : '')
          + ';GPT 另存对话记录 llm_transcript/)';
        fields.append(label);
      }
      if (plan.kind === 'upload' && plan.deletes) {
        const label = document.createElement('label');
        deleteBox = document.createElement('input');
        deleteBox.type = 'checkbox';
        label.append(deleteBox, ' 同时删除远端 ' + plan.deletes + ' 个本地已没有的文件(默认保留)');
        fields.append(label);
      }
      // S2 评测(s2_jobs.plan):固定名单里的模型一行一个勾选框,默认勾上没评完的
      const modelBoxes = [];
      if (plan.kind === 's2') {
        const head = document.createElement('div');
        head.className = 's2pick';  // 样式在 s2_page.CSS
        const all = document.createElement('button');
        all.type = 'button'; all.textContent = '全选';
        const none = document.createElement('button');
        none.type = 'button'; none.textContent = '全不选';
        const todo = document.createElement('button');
        todo.type = 'button'; todo.textContent = '只选没评完的';
        head.append(all, none, todo);
        fields.append(head);
        // 类别图例:勾选框前的色点(闭源 / 开源 / ERM,色值见 s2_page.CSS、sync_status.BASE_CSS)
        const legend = document.createElement('div');
        legend.className = 'muted';
        legend.innerHTML = '<span class="mk-dot mk-closed"></span>闭源模型'
          + '<span class="mk-dot mk-open"></span>开源模型<span class="mk-dot mk-erm"></span>ERM';
        fields.append(legend);
        const grid = document.createElement('div');
        grid.className = 's2models';
        for (const m of plan.models || []) {
          const label = document.createElement('label');
          label.className = 'mk-' + (m.kind || 'closed');
          label.title = m.kind === 'erm' ? 'ERM(本地 vLLM)'
            : m.kind === 'open' ? '开源模型(OpenRouter)' : '闭源模型(dmxapi / Google)';
          const box = document.createElement('input');
          box.type = 'checkbox';
          box.value = m.name;
          box.checked = (plan.default || []).includes(m.name);
          box.dataset.complete = m.complete ? '1' : '';
          const info = m.complete ? '✓ ' + m.avg_text : m.valid + '/' + m.total + (m.errors ? ' · 报错 ' + m.errors : '');
          label.append(box, ' ' + m.name + ' ');
          const small = document.createElement('small');
          small.textContent = '(' + info + ')';
          label.append(small);
          grid.append(label);
          modelBoxes.push(box);
        }
        fields.append(grid);
        all.onclick = () => modelBoxes.forEach((b) => { b.checked = true; });
        none.onclick = () => modelBoxes.forEach((b) => { b.checked = false; });
        todo.onclick = () => modelBoxes.forEach((b) => { b.checked = !b.dataset.complete; });
      }
      ok.textContent = {ingest: '开始下载', collect: '开始采集', export: '开始转换', upload: '确认上传',
        upload_eval: '确认上传', eval: '开始评测', layouts: '开始生成', s2: '开始评测'}[plan.kind]
        || '确认开始';
      ok.style.display = '';
      ok.disabled = false;
      ok.onclick = async () => {
        ok.disabled = true;
        const params = new URLSearchParams({confirm: '1'});
        if (gpuInput) params.set('gpus', gpuInput.value.trim());
        if (perGpuInput && perGpuInput.value.trim()) params.set('per_gpu', perGpuInput.value.trim());
        if (deleteBox && deleteBox.checked) params.set('delete', '1');
        if (plan.kind === 's2') params.set('models', modelBoxes.filter((b) => b.checked).map((b) => b.value).join(','));
        try {
          const started = await api(base + '&' + params.toString(), {method: 'POST'});
          if (machine) { try { localStorage.setItem('rsj-machine-' + kind, machine); } catch (e) { /* 无痕模式 */ } }
          hint.textContent = started.message || '已启动';
          close();
        } catch (error) {
          fail('启动失败:' + error.message);
        }
      };
    }
    if (machineCtl) {
      machineCtl.forEach((radio) => { radio.onchange = () => { if (radio.checked) loadPlan(radio.value); }; });
      return;  // 等用户选机器
    }
    try {
      const plan = await api(base, {method: 'POST', signal: controller.signal});
      if (closed) return;
      showPlan(plan, '');
    } catch (error) {
      if (closed || error.name === 'AbortError') return;
      fail(error.message);
    }
  }

  document.addEventListener('click', async (event) => {
    const button = event.target.closest('button.gact');
    if (!button || button.disabled) return;
    if (button.dataset.kind === 'log') return;  // 进度卡的「📄 日志」由上面的处理器管(不是组任务动作)
    const group = button.dataset.group;
    const task = button.dataset.task;
    if (button.dataset.kind === 'stop') {
      const policy = button.dataset.policy || '';
      const variant = button.dataset.variant || '';
      const upload = button.dataset.upload === '1';
      const s2 = button.dataset.s2 === '1';
      const sub = policy + (variant ? '@' + variant : '');
      const job = groupJobs[group + '.' + task + (sub ? '.' + sub : '') + (upload ? '.upload' : '')
        + (s2 ? '.s2' : '')] || {};
      const ok = await confirmSimple('停止 ' + task, '停止 ' + task + ' 的' + (job.label || '任务') + '?\\n'
        + '采集的分片会保留,之后再点「采集」会续采;上传中断后再点会续传。');
      if (!ok) return;
      try {
        const params = new URLSearchParams({group: group, task: task, policy: policy, variant: variant});
        if (upload) params.set('upload', '1');
        if (s2) params.set('s2', '1');
        const data = await api('api/group/stop?' + params.toString(), {method: 'POST'});
        hint.textContent = data.message || '已停止';
      } catch (error) {
        alert('停止失败:' + error.message);
      }
      pollJobs();
      return;
    }
    groupAction(button, button.dataset.kind, group, task);
  });

  if (refreshBtn) refreshBtn.addEventListener('click', async () => {
    if (autoRefreshTimer) {
      clearTimeout(autoRefreshTimer);
      autoRefreshTimer = null;
    }
    document.querySelectorAll('meta[http-equiv="refresh"]').forEach((meta) => meta.remove());
    refreshBtn.disabled = true;
    hint.textContent = '正在刷新…';
    try {
      const data = await api('api/refresh', {method: 'POST'});
      hint.textContent = '已重新生成到 ' + data.generated_at;
    } catch (error) {
      hint.textContent = '静态页面：已重新加载（数据由 --watch 定时生成）';
    }
    setTimeout(() => location.reload(), 300);
  });

  async function startPolicyServer(button) {
    const policy = button.dataset.policy;
    const ckpt = button.dataset.ckpt;
    const task = button.dataset.task || '';
    const label = button.dataset.label || policy;
    const resumeRefresh = pauseAutoRefresh();
    const {dialog, ok, cancel} = planDialog('启动 Policy Server · ' + label, '正在生成计划…',
      {pending: true, cancelLabel: '取消'});
    const text = $('plan-text');
    const fields = $('plan-fields');
    const close = () => {
      ok.onclick = null;
      cancel.onclick = null;
      dialog.oncancel = null;
      dialog.close();
      resumeRefresh();
      pollJobs();
    };
    cancel.onclick = close;
    dialog.oncancel = (event) => { event.preventDefault(); close(); };
    const params = new URLSearchParams({policy: policy, ckpt: ckpt, task: task});
    try {
      const plan = await api('api/policy_server/start?' + params.toString(), {method: 'POST'});
      text.textContent = plan.text || '';
      if (plan.nothing) { cancel.textContent = '关闭'; return; }
      const lbl = document.createElement('label');
      lbl.textContent = '选择 policy 卡(1 张):';
      const gpuInput = document.createElement('input');
      gpuInput.type = 'text';
      gpuInput.size = 6;
      gpuInput.value = (plan.free_gpus || []).join(',');
      gpuInput.placeholder = '例:3';
      lbl.append(gpuInput, '(默认空闲卡)');
      fields.append(lbl);
      ok.textContent = '启动服务';
      ok.style.display = '';
      ok.disabled = false;
      ok.onclick = async () => {
        ok.disabled = true;
        const p2 = new URLSearchParams({
          policy: policy, ckpt: ckpt, task: task, confirm: '1', gpus: gpuInput.value.trim(),
        });
        try {
          const started = await api('api/policy_server/start?' + p2.toString(), {method: 'POST'});
          hint.textContent = started.message || '已启动 Policy Server';
          close();
        } catch (error) {
          text.textContent = '⚠ 启动失败:' + error.message;
          ok.disabled = false;
        }
      };
    } catch (error) {
      text.textContent = '⚠ ' + error.message;
      cancel.textContent = '关闭';
    }
  }

  async function stopPolicyServer(button) {
    const policy = button.dataset.policy;
    const ckpt = button.dataset.ckpt;
    const label = button.dataset.label || policy;
    const ok = await confirmSimple('终止 Policy Server', '终止 ' + label + ' 的常驻服务并释放 policy 卡？');
    if (!ok) return;
    button.disabled = true;
    try {
      const params = new URLSearchParams({policy: policy, ckpt: ckpt});
      const data = await api('api/policy_server/stop?' + params.toString(), {method: 'POST'});
      hint.textContent = data.message || '已终止 Policy Server';
    } catch (error) {
      alert('终止失败:' + error.message);
    } finally {
      pollJobs();
    }
  }

  document.addEventListener('click', (event) => {
    const btn = event.target.closest('.psrv-btn[data-action]');
    if (!btn || btn.disabled) return;
    event.preventDefault();
    if (btn.dataset.action === 'start') startPolicyServer(btn);
    else if (btn.dataset.action === 'stop') stopPolicyServer(btn);
  });

  // 大表里的模型下载按钮:表格片段会重新读入,所以用委托
  document.addEventListener('click', (event) => {
    const btn = event.target.closest('.download-model-btn[data-policy]');
    if (!btn || btn.disabled) return;
    event.preventDefault();
    downloadModel(btn);
  });
  document.addEventListener('click', (event) => {  // 模型格的「⟳ 同步 W&B」:只同步这一个模型
    const btn = event.target.closest('.sync-wandb-btn[data-policy]');
    if (!btn || btn.disabled) return;
    event.preventDefault();
    const params = new URLSearchParams({policy: btn.dataset.policy, task: btn.dataset.task});
    startAction(btn, 'api/wandb/sync?' + params.toString(), 'api/wandb/sync?' + params.toString() + '&confirm=1',
      '同步 W&B · ' + btn.dataset.label + '（先下载缺失，再上传未同步）');
  });
  bindVideoButtons();

  scheduleAutoRefresh();
  pollJobs();
  setInterval(pollJobs, 5000);
  pollServers();
  setInterval(pollServers, 10000);
})();
</script>
"""
    page_title = "RoboSafeJanus 流水线"
    page_meta = (
        f"生成时间 {html.escape(snapshot['generated_at'])}"
        f" · 状态 <code>data/pipeline/</code>"
        f" · HDF5 <code>{html.escape(snapshot['repo_id'] or '未配置')}</code>{remote_note}"
        f" · LeRobot <code>{html.escape(snapshot['lerobot_repo_id'] or '未配置')}</code>{lerobot_remote_note}"
        f" · 模型 <code>{html.escape(snapshot['model_repo_id'] or '未配置')}</code>{model_note}"
        f"{f' · 每 {refresh} 秒刷新（有没写完的说明时不刷新）' if refresh else ''}"
    )
    page_toolbar = (
        '  <button id="refresh-btn" type="button">🔄 手动刷新</button>\n'
        '  <span id="refresh-hint" class="hint">用 --serve 打开时按钮会在服务端执行任务</span>'
    )
    task_cells["_policies"] = cell_policies(snapshot, out_dir)  # 宽表按模型分行:每次刷新按 ModelScope 更新种类
    s3_schemes = group_jobs.s3_all_schemes()
    task_cells["_s3_schemes"] = s3_schemes  # S3 宽表纵向方案清单:按三大框架归类,每类下列出不同策略
    write_pipeline_page(out_dir, task_cells)  # 先写片段(含大表的数据格),页面里内嵌最新的
    boxes, pipe_assets = pipeline_parts(out_dir)
    table_html = "".join(boxes.values())
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{page_title}</title>
<style>{DASHBOARD_CSS}</style>
</head>
<body data-refresh="{refresh}">
<div class="page">
<header class="top">
  <div>
    <h1>{page_title}</h1>
    <div class="meta">{page_meta}</div>
  </div>
</header>
<div class="overview">
  <section class="ov-panel">
    <h2>进度 <small>正在进行的任务</small></h2>
    <div id="jobs" class="jobs"><p class="empty">加载中…</p></div>
  </section>
  <section class="ov-panel">
    <h2>服务器 <small id="servers-time"></small></h2>
    <div id="servers" class="servers"><p class="empty">加载中…</p></div>
  </section>
</div>
<div class="toolbar">
{page_toolbar}
</div>
{table_html}
</div>
{pipe_assets}
<dialog id="plan-dialog">
  <h2 id="plan-title"></h2>
  <div id="plan-machine" class="plan-machine"></div>
  <pre id="plan-text"></pre>
  <div id="plan-fields" class="plan-fields"></div>
  <div class="dialog-actions">
    <button id="plan-cancel" type="button">取消</button>
    <button id="plan-ok" type="button">确认开始</button>
  </div>
</dialog>
<dialog id="log-dialog">
  <div class="loghead">
    <h2 id="log-title">日志</h2>
    <select id="log-select" title="切换日志文件"></select>
    <span id="log-meta"></span>
    <button id="log-close" type="button">关闭</button>
  </div>
  <pre id="log-text"></pre>
</dialog>
{VIDEO_DIALOG}
{refresh_script}
</body>
</html>
"""


SERVER_USAGE_SECONDS = 30  # 看板顶部「服务器」多久查一次(每台一次 SSH,各台并行)
_server_usage: dict = {"updated_at": None, "machines": []}
_server_usage_lock = threading.Lock()
_server_usage_thread: threading.Thread | None = None


def _poll_server_usage() -> None:
    """后台线程:每 ``SERVER_USAGE_SECONDS`` 秒查一遍 docs/servers.json 里每台机器的 GPU / CPU / 内存。"""
    from concurrent.futures import ThreadPoolExecutor

    import servers

    def one(key: str) -> dict:
        try:
            m = servers.get(key)
            row = servers.usage(m)
        except Exception as error:  # noqa: BLE001 - 一台查不了不影响别的
            m, row = {"key": key}, {"online": False, "why": str(error), "gpus": []}
        return {"key": key, "local": servers.is_local(m), "description": m.get("description") or "",
                "checked_at": time.strftime("%H:%M:%S"), **row}

    while True:
        try:
            keys = list((servers.load().get("machines") or {}).keys())
            with ThreadPoolExecutor(max_workers=max(1, len(keys))) as pool:
                rows = list(pool.map(one, keys))
            with _server_usage_lock:
                _server_usage.update(updated_at=time.strftime("%Y-%m-%d %H:%M:%S"), machines=rows, error="")
        except Exception as error:  # noqa: BLE001 - servers.json 读不了时页面显示原因,下一轮再试
            with _server_usage_lock:
                _server_usage["error"] = str(error)
        time.sleep(SERVER_USAGE_SECONDS)


def server_usage() -> dict:
    """``/api/servers``:最近一次查到的各机器使用情况;第一次请求时才启动后台轮询线程。"""
    global _server_usage_thread
    with _server_usage_lock:
        if _server_usage_thread is None:
            _server_usage_thread = threading.Thread(target=_poll_server_usage, daemon=True)
            _server_usage_thread.start()
        return json.loads(json.dumps(_server_usage))


class StatusRequestHandler(SimpleHTTPRequestHandler):
    """静态文件 + 立即刷新 / 启动 LeRobot 转换、ModelScope 上传和视频播放。"""

    refresh_callback = None
    job_config: dict = {}
    snapshot: dict = {}

    def _path(self) -> str:
        return self.path.split("?", 1)[0].rstrip("/")

    def do_GET(self):
        path = self._path()
        if path == "/api/refresh":
            return self._refresh()
        if path == "/api/jobs":
            return self._json({"jobs": jobs_snapshot(), "groups": self._group_jobs(),
                               "policy_servers": self._policy_servers()})
        if path == "/api/servers":
            return self._json(server_usage())
        if path == "/api/videos":
            return self._videos()
        if path == "/api/video_episode":  # 视频弹窗选中一条:时间轴(接触力)/ 布局参数 / GPT 对话
            return self._video_episode()
        if path == "/media":
            return self._media()
        if path == "/api/s2/detail":  # S2 评测格的「详情」:题目、模型 × 题号得分、每个样本的输出(s2_page.py)
            return self._s2_detail()
        if path == "/api/scene_shots":  # 布局格的「🖼」:scene_check 截图 + 布局分布图(pipeline_page.py)
            return self._scene_shots()
        if path == "/api/job_log":  # 进度面板「📄 日志」:任务记录里的日志文件(主日志 + 各模型评测日志)
            return self._job_log()
        if path in ("", "/", "/TASKS.html"):
            self.send_response(302)
            self.send_header("Location", "/PIPELINE.html#build" if path == "/TASKS.html" else "/PIPELINE.html")
            self.end_headers()
            return
        super().do_GET()

    def do_POST(self):
        path = self._path()
        if path == "/api/refresh":
            return self._refresh()
        if path == "/api/download_model":
            return self._download_model()
        if path in ("/api/policy_server/start", "/api/policy_server/stop"):
            return self._policy_server(path.rsplit("/", 1)[1])
        if path == "/api/wandb/sync":
            return self._sync_wandb()
        if path in ("/api/edit/load", "/api/edit/save"):
            return self._edit(path.rsplit("/", 1)[1])
        if path in ("/api/assets/load", "/api/assets/save"):
            return self._asset_links(path.rsplit("/", 1)[1])
        if path == "/api/physics/check":
            return self._physics_check()
        if path.startswith("/api/group/"):
            return self._group(path.rsplit("/", 1)[1])
        self.send_error(404)

    _group_states: dict = {}

    def _policy_servers(self) -> dict:
        import group_jobs

        try:
            return group_jobs.list_shared_servers()
        except Exception:  # noqa: BLE001
            return {}

    def _policy_server(self, action: str):
        """模型列的「▶ 启动」/「⏹ 终止」(常驻多客户端 Policy Server)。"""
        import group_jobs

        query = parse_qs(urlparse(self.path).query)
        policy = (query.get("policy") or [""])[0]
        ckpt = (query.get("ckpt") or [""])[0]
        task = (query.get("task") or [""])[0]
        if not re.fullmatch(r"[A-Za-z0-9_]+", policy):
            return self._json({"error": "模型名不合法"}, status=400)
        if not ckpt or not re.fullmatch(r"[A-Za-z0-9_.-]+", ckpt):
            return self._json({"error": "ckpt 名不合法"}, status=400)
        if task and not re.fullmatch(r"[A-Za-z0-9_.-]+", task):
            return self._json({"error": "任务名不合法"}, status=400)
        try:
            if action == "stop":
                return self._json({"message": group_jobs.stop_policy_server(policy, ckpt)})
            if (query.get("confirm") or [""])[0] != "1":
                return self._json(group_jobs.policy_server_plan(policy, ckpt, task))
            gpus = (query.get("gpus") or [""])[0]
            state = group_jobs.start_policy_server(policy, ckpt, gpus, task)
        except group_jobs.PlanError as error:
            return self._json({"error": str(error)}, status=409)
        return self._json({
            "started": True,
            "server": state,
            "message": f"已在 GPU {state['gpu']} 启动 {group_jobs.policy_label(policy)} 常驻服务(port {state['port']})",
        })

    def _group_jobs(self) -> dict:
        """任务按钮的后台任务(group_jobs.py,键 ``<group>.<task>``,按模型的评测 ``<group>.<task>.<policy>``);
        刚结束的触发一次重建,页面上的条数 / 状态跟着更新。"""
        import group_jobs

        try:
            jobs = group_jobs.all_jobs()
        except Exception as error:  # noqa: BLE001 - 读不到任务记录不影响其他任务
            return {"_error": {"state": "failed", "label": "读取组任务", "step": str(error)}}
        seen = type(self)._group_states
        finished = [g for g, j in jobs.items() if seen.get(g) == "running" and j["state"] != "running"]
        seen.update({g: j["state"] for g, j in jobs.items()})
        callback = type(self).refresh_callback
        if finished and callback:
            threading.Thread(target=callback, daemon=True).start()
        return jobs

    def _group(self, action: str):
        """任务按钮:``ingest``(按组,task 为 ``__group__``)/ ``collect`` / ``exchange`` / ``upload`` /
        ``eval`` / ``upload_eval``(S1 变体格子里的「⬆ 上传」)不带 confirm 时返回计划,
        带 ``confirm=1`` 时后台启动;``stop`` 停止(``upload=1`` 停评测数据上传)。"""
        import group_jobs

        query = parse_qs(urlparse(self.path).query)
        group = (query.get("group") or [""])[0]
        task = (query.get("task") or [""])[0]
        policy = (query.get("policy") or [""])[0]  # eval 格按模型分开:只评这个模型
        variant = (query.get("variant") or [""])[0]  # eval 格按 S1 变体分开:评这个变体(空 = S1.0-s)
        machine = (query.get("machine") or [""])[0]  # 采集 / 评测:docs/servers.json 里选的机器
        per_gpu_s = (query.get("per_gpu") or [""])[0]
        if action == "machines":  # 采集 / 评测对话框里先选机器
            import servers

            try:
                return self._json({"machines": servers.machines()})
            except servers.ServerError as error:
                return self._json({"error": str(error)}, status=500)
        if action == "machine_status":  # 机器列表里每台在不在线、有哪些模型的评测环境(页面逐台异步查)
            if not re.fullmatch(r"[A-Za-z0-9_.-]+", machine):
                return self._json({"error": "机器名不合法"}, status=400)
            kind = (query.get("kind") or ["eval"])[0]
            if group and task and not (re.fullmatch(r"[A-Za-z0-9_]+", group)
                                       and re.fullmatch(r"[A-Za-z0-9_]+", task)):
                return self._json({"error": "组名 / 任务名不合法"}, status=400)
            if task == "__group__":  # 整组的按钮没有单个任务,不查权重
                group = task = ""
            try:
                return self._json(group_jobs.machine_status(machine, kind, group, task))
            except group_jobs.PlanError as error:
                return self._json({"error": str(error)}, status=400)
        if machine and not re.fullmatch(r"[A-Za-z0-9_.-]+", machine):
            return self._json({"error": "机器名不合法"}, status=400)
        if per_gpu_s and not per_gpu_s.isdigit():
            return self._json({"error": "每卡 worker 数要填数字"}, status=400)
        per_gpu = int(per_gpu_s) if per_gpu_s else None
        if not re.fullmatch(r"[A-Za-z0-9_]+", group) or not re.fullmatch(r"[A-Za-z0-9_]+", task):
            return self._json({"error": "组名 / 任务名不合法"}, status=400)
        if policy and not re.fullmatch(r"[A-Za-z0-9_]+", policy):
            return self._json({"error": "模型名不合法"}, status=400)
        if variant and not SELECTION_RE.fullmatch(variant):
            return self._json({"error": "S1 变体不合法"}, status=400)
        try:
            if action == "stop":
                kind = "upload_eval" if (query.get("upload") or [""])[0] == "1" else ""
                if (query.get("s2") or [""])[0] == "1":
                    kind = "s2"
                return self._json({"message": group_jobs.stop(group, task, policy, variant, kind)})
            if action == "s2":
                return self._s2(group, task, query)
            if action not in group_jobs.BUTTONS:
                return self._json({"error": f"未知操作 {action}"}, status=404)
            if (query.get("confirm") or [""])[0] != "1":
                return self._json(group_jobs.plan(action, group, task, policy=policy, machine=machine,
                                                  variant=variant))
            job = group_jobs.start(action, group, task, (query.get("gpus") or [""])[0],
                                   (query.get("delete") or [""])[0] == "1", policy, machine, per_gpu, variant)
        except group_jobs.PlanError as error:
            return self._json({"error": str(error)}, status=409)
        except subprocess.TimeoutExpired:
            return self._json({"error": "dry-run 超时"}, status=504)
        return self._json({"started": True,
                           "message": f"已启动 {task} 的{group_jobs.job_label(job)},日志 {job['log']}"})

    def _s2(self, group: str, task: str, query: dict):
        """S2 评测格的「▶ 评测」(s2_jobs.py):不带 confirm 返回计划(每个模型已评几题),
        带 ``confirm=1&models=a,b`` 后台启动。模型只能是固定名单里的。"""
        import s2_jobs

        try:
            if (query.get("confirm") or [""])[0] != "1":
                return self._json(s2_jobs.plan(group, task))
            models = [m for m in (query.get("models") or [""])[0].split(",") if m]
            job = s2_jobs.start(group, task, models)
        except s2_jobs.S2Error as error:
            return self._json({"error": str(error)}, status=409)
        return self._json({"started": True,
                           "message": f"已启动 {task} 的 S2 评测({len(job['models'])} 个模型),日志 {job['log']}"})

    def _s2_detail(self):
        query = parse_qs(urlparse(self.path).query)
        group = (query.get("group") or [""])[0]
        task = (query.get("task") or [""])[0]
        if not re.fullmatch(r"[A-Za-z0-9_]+", group) or not re.fullmatch(r"[A-Za-z0-9_]+", task):
            return self._json({"error": "组名 / 任务名不合法"}, status=400)
        import rsj_pipeline as rp

        from src.s2_eval import board

        # S2 题库 / 结果按归属组一份(same_as 的任务和布局 / 专家 / 采集共用)
        try:
            group = rp.owner_group(group, task)
        except (OSError, ValueError, KeyError, TypeError):
            pass
        try:
            return self._json(board.task_detail(group, task))
        except (OSError, ValueError, KeyError, TypeError) as error:
            return self._json({"error": str(error)}, status=500)

    def _edit(self, action: str):
        """任务构造格的「✎ 修改」:``load`` 返回这一格能改的槽,``save`` 写回对应的 JSON / YAML / Python
        (pipeline_edit.py);保存成功后后台重建页面,格子里的状态跟着更新。"""
        import pipeline_edit

        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(min(length, 4 << 20)) or b"{}")
            group = str(payload.get("group") or "")
            stage = str(payload.get("stage") or "")
            task = str(payload.get("task") or "") or None
            if action == "load":
                return self._json(pipeline_edit.load(group, stage, task))
            result = pipeline_edit.save(group, stage, task, payload.get("slot"), str(payload.get("text") or ""),
                                        str(payload.get("version") or ""))
        except (ValueError, json.JSONDecodeError) as error:
            return self._json({"error": f"请求不合法:{error}"}, status=400)
        except pipeline_edit.EditError as error:
            return self._json({"error": str(error)}, status=409)
        if result.get("message") and result["message"] != "没有改动":
            config = type(self).job_config
            threading.Thread(target=write_pipeline_page, args=(Path(config.get("out_dir") or DEFAULT_OUT),),
                             daemon=True).start()
        return self._json(result)

    def _asset_links(self, action: str):
        """assets 格的「填资产链接」:``load`` 给该组现有的 label → 命令,``save`` 检查后回填资产 JSON。"""
        import pipeline_edit

        try:
            length = int(self.headers.get("Content-Length") or 0)
            payload = json.loads(self.rfile.read(min(length, 1 << 20)) or b"{}")
            group = str(payload.get("group") or "")
            if action == "load":
                return self._json(pipeline_edit.assets_load(group))
            result = pipeline_edit.assets_save(group, payload.get("rows"), str(payload.get("version") or ""),
                                               dry_run=bool(payload.get("dry_run")))
        except (ValueError, json.JSONDecodeError) as error:
            return self._json({"error": f"请求不合法:{error}"}, status=400)
        except pipeline_edit.EditError as error:
            return self._json({"error": str(error)}, status=409)
        if result["errors"]:
            return self._json({**result, "error": f"{len(result['errors'])} 行有问题,没有保存"}, status=409)
        if result.get("message") and result["message"] != "没有改动":
            config = type(self).job_config
            threading.Thread(target=write_pipeline_page, args=(Path(config.get("out_dir") or DEFAULT_OUT),),
                             daemon=True).start()
        return self._json(result)

    def _physics_check(self):
        """运行 design_precheck.py --write-cache(优先通过 pxrenv.sh 查 USD),写缓存并重建看板页面。"""
        import design_precheck as dp

        query = parse_qs(urlparse(self.path).query)
        group = (query.get("group") or [""])[0].strip()
        if not group or not re.fullmatch(r"[A-Za-z0-9_-]+", group):
            return self._json({"error": "无效组名"}, status=400)
        if not (dp.DESIGN_DIR / f"{group}.json").is_file():
            return self._json({"error": f"找不到组设计文件: {group}"}, status=404)

        pxrenv = ROOT_DIR / "ext_assets" / "integrate" / "pxrenv.sh"
        script = ROOT_DIR / "scripts" / "internal" / "design_precheck.py"
        if pxrenv.is_file():
            cmd = ["bash", "-lc",
                   f"source {shlex.quote(str(pxrenv))} && python {shlex.quote(str(script))} "
                   f"--group {shlex.quote(group)} --write-cache --quiet"]
        else:
            cmd = [sys.executable, str(script), "--group", group, "--write-cache", "--quiet"]
        try:
            proc = subprocess.run(cmd, cwd=str(ROOT_DIR), capture_output=True, text=True, timeout=120, check=False)
        except subprocess.TimeoutExpired:
            return self._json({"error": "物理审核超时(>120s)"}, status=504)
        cache = dp.load_audit_cache(group)
        if not cache:
            err = (proc.stderr or proc.stdout or "未生成缓存").strip().splitlines()
            return self._json({"error": err[-1] if err else "未生成缓存"}, status=500)

        config = type(self).job_config
        write_pipeline_page(Path(config.get("out_dir") or DEFAULT_OUT))
        tasks_map = cache.get("tasks") or {}
        n_err = sum(int((v.get("layout") or {}).get("errors") or 0) for v in tasks_map.values())
        n_warn = sum(int((v.get("layout") or {}).get("warns") or 0) for v in tasks_map.values())
        usd_tag = "含 USD" if cache.get("has_usd") else "仅元数据"
        return self._json({
            "ok": True,
            "group": group,
            "has_usd": bool(cache.get("has_usd")),
            "errors": n_err,
            "warns": n_warn,
            "summary": f"{group} 物理审核完成({usd_tag}):{n_err} ERROR, {n_warn} WARN",
        })

    def _videos(self):
        config = type(self).job_config
        query = parse_qs(urlparse(self.path).query)
        scope = (query.get("scope") or ["local"])[0]
        if scope == "eval":
            rel = (query.get("run") or [""])[0]
            root = Path(config.get("eval_dir") or DEFAULT_EVAL)
            directory = resolve_under(ROOT_DIR, rel)
            if not inside(root, directory) or not directory.is_dir():
                return self._json({"error": f"评测目录不存在: {rel}"}, status=404)
            title = directory.parent.name
            data = list_video_files([directory], sibling_data_dirs(root, directory))
            summary = attach_eval_safety(data["entries"], directory / "_result.json")
        else:
            task = (query.get("task") or [""])[0]
            snapshot = type(self).snapshot or {}
            row = next((item for item in snapshot.get("tasks", []) if item["name"] == task), None)
            local = (row or {}).get("local") or {}
            if not local.get("path"):
                return self._json({"error": f"本地没有任务数据: {task}"}, status=404)
            root = Path(config.get("local_dir") or DEFAULT_LOCAL)
            task_path = resolve_under(ROOT_DIR, local["path"])
            if not inside(root, task_path) or not task_path.is_dir():
                return self._json({"error": f"任务目录不存在: {local['path']}"}, status=404)
            directories = sorted(task_path.glob("*/preview_video"))
            title = task
            data = list_video_files([path for path in directories if path.is_dir()])
            summary = None
        entries = data["entries"]
        return self._json({
            "task": title,
            "scope": scope,
            "summary": summary,
            "cameras": data["cameras"],
            "total": data["total"],
            "entries": entries[:800],
            "truncated": len(entries) > 800,
        })

    def _video_episode(self):
        config = type(self).job_config
        query = parse_qs(urlparse(self.path).query)
        rel = (query.get("run") or [""])[0]
        try:
            episode = int((query.get("episode") or [""])[0])
        except ValueError:
            return self._json({"error": "episode 必须是整数"}, status=400)
        root = Path(config.get("eval_dir") or DEFAULT_EVAL)
        directory = resolve_under(ROOT_DIR, rel)
        if not inside(root, directory) or not directory.is_dir():
            return self._json({"error": f"评测目录不存在: {rel}"}, status=404)
        return self._json(episode_detail(directory, episode))

    def _job_log(self):
        """进度面板「📄 日志」:``?jid=<group>.<task>[.<policy>][@<变体>][.upload|.s2]``,可选 ``i`` 选第几个日志;
        看板自身启动的任务(下载模型 / 同步 W&B 等)用 ``?kind=<kind>``。

        能看的日志完全由任务记录决定(``group_jobs.related_logs``:记录里的主日志 + 按名字找得到的评测日志),
        客户端给路径也不读别的文件。"""
        import group_jobs

        query = parse_qs(urlparse(self.path).query)
        kind = (query.get("kind") or [""])[0]
        if kind:  # 看板进程内的任务:JOBS[kind]["log"](下载模型、同步 W&B …)
            with JOBS_LOCK:
                job = dict(JOBS.get(kind) or {})
            if not job:
                return self._json({"error": f"没有这个任务:{kind}"}, status=404)
            files = [{"name": "日志", "path": job["log"]}] if job.get("log") and Path(job["log"]).is_file() else []
            label = JOB_LABELS.get(kind, kind)
            state = job.get("state") or ""
        else:
            jid = (query.get("jid") or [""])[0]
            if not re.fullmatch(r"[A-Za-z0-9_.@-]+", jid):
                return self._json({"error": "任务键不合法"}, status=400)
            job = group_jobs.read_job(jid)
            if not job:
                return self._json({"error": f"没有这条任务记录:{jid}"}, status=404)
            files = group_jobs.related_logs(job)
            label = group_jobs.job_label(job)
            state = group_jobs.job_state(job)
        if not files:
            return self._json({"error": "这条任务还没有日志文件", "files": [], "label": label}, status=404)
        try:
            index = int((query.get("i") or ["0"])[0])
        except ValueError:
            index = 0
        index = min(max(index, 0), len(files) - 1)
        data = group_jobs.read_log(files[index]["path"])
        return self._json({"label": label, "files": files, "index": index,
                           "text": data["text"], "size": data["size"], "mtime": data["mtime"],
                           "truncated": data["truncated"], "state": state})

    def _scene_shots(self):
        """布局格「🖼」的图单:``data/scene_check/<task>/`` 下的布局分布图和 scene_check 截图。"""
        task = (parse_qs(urlparse(self.path).query).get("task") or [""])[0]
        if not task or "/" in task or task.startswith("."):
            return self._json({"error": f"任务名不对: {task}"}, status=400)
        import pipeline_page as pp

        # rp.memoized 只在渲染大表的 with 范围里缓存,这里每次点都重新扫盘:跑完 scene_check 不用重启看板
        shots = pp.scene_check_shots(task)
        if not shots:
            return self._json({"error": f"{task} 还没有布局图(跑 scene_check / layout_range_plot 之后才有)"},
                              status=404)
        return self._json(shots)

    def _media(self):
        query = parse_qs(urlparse(self.path).query)
        rel = (query.get("path") or [""])[0]
        if not rel:
            return self.send_error(400, "missing path")
        target = resolve_under(ROOT_DIR, rel)
        config = type(self).job_config
        allowed = [
            Path(config.get("local_dir") or DEFAULT_LOCAL),
            Path(config.get("eval_dir") or DEFAULT_EVAL),
            ROOT_DIR / "task" / "robosafejanus_s2",  # S2 题目的图片(S2 评测格的「详情」)
            ROOT_DIR / "data" / "scene_check",  # 布局分布图 / scene_check 截图(布局格的「🖼」)
        ]
        if target is None or not target.is_file() or target.suffix.lower() not in MEDIA_SUFFIXES:
            return self.send_error(404)
        resolved = target.resolve()
        if not any(resolved == root.resolve() or root.resolve() in resolved.parents for root in allowed):
            return self.send_error(403)

        size = resolved.stat().st_size
        start, end = 0, max(size - 1, 0)
        status = 200
        range_header = self.headers.get("Range", "")
        if range_header.startswith("bytes="):
            spec = range_header[6:].split(",", 1)[0].strip()
            first, _, last = spec.partition("-")
            try:
                if first:
                    start = int(first)
                if last:
                    end = min(int(last), size - 1)
            except ValueError:
                return self.send_error(400, "bad range")
            if start > end or start >= size:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{size}")
                self.end_headers()
                return
            status = 206

        self.send_response(status)
        self.send_header("Content-Type", mimetypes.guess_type(resolved.name)[0] or "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(end - start + 1))
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.end_headers()
        remaining = end - start + 1
        try:
            with resolved.open("rb") as handle:
                handle.seek(start)
                while remaining > 0:
                    chunk = handle.read(min(remaining, 1 << 20))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _refresh(self):
        try:
            snapshot = type(self).refresh_callback()
        except Exception as error:  # noqa: BLE001 - 把异常回传给页面
            return self._json({"error": str(error)}, status=500)
        return self._json({"generated_at": snapshot["generated_at"]})

    def _download_model(self):
        config = type(self).job_config
        repo_id = config.get("model_repo_id")
        if not repo_id:
            return self._json({"error": "未配置模型仓库"}, status=400)
        query = parse_qs(urlparse(self.path).query)
        policy = (query.get("policy") or [None])[0]
        key = (query.get("task") or [None])[0]
        models, _wandb, error = collect_models(
            repo_id, task_groups(), config["model_local_dir"],
            config.get("wandb_dir") or DEFAULT_WANDB,
        )
        if error:
            return self._json({"error": error}, status=500)
        if policy and key:
            selected = [model for model in models if model["policy"] == policy and model["key"] == key]
            if not selected:
                return self._json({"error": f"模型不存在: {policy}/{key}"}, status=404)
        else:
            selected = [model for model in models if model["needs_download"]]
        if not selected:
            return self._json({"count": 0, "message": "所有模型的最新 step 都已下载"})
        busy = [f"{m['policy']}/{m['key']}" for m in selected if model_downloading(m, running_model_downloads())]
        if busy:  # 看板重启后没记录的下载进程也在这里拦住,免得两个进程写同一批文件
            return self._json({"error": "已经在下载:" + "、".join(busy) + "(等它结束再点)"}, status=409)
        with JOBS_LOCK:
            queued = {item for entry in JOB_QUEUE.get("download_model") or [] for item in entry["items"]}
        queued = [f"{m['policy']}/{m['key']}" for m in selected if f"{m['policy']}/{m['key']}" in queued]
        if queued:
            return self._json({"error": "已经在下载队列里:" + "、".join(queued)}, status=409)
        tasks = [
            f"{model['policy']}/{model['key']} · {human_bytes(model['size'])} · 本地: "
            + (f"step {', '.join(model['local_steps'])}" if model["local_steps"] else "无")
            for model in selected
        ]
        if "confirm=1" in self.path:
            position = launch_job(
                "download_model", download_models_runner(selected, ROOT_DIR),
                config["out_dir"], config["rebuild"],
                progress=lambda: download_progress(selected, Path(config["model_local_dir"])),
                items=[f"{m['policy']}/{m['key']}" for m in selected], queue=True,
            )
            return self._json({
                "started": True,
                "message": (f"已排队:前面还有 {position} 个下载,轮到了自动开始" if position
                            else f"已启动 {len(selected)} 个模型下载"),
            })
        return self._json({
            "count": len(selected),
            "tasks": tasks[:100],
            "message": f"将下载 {len(selected)} 个模型的最新 step"
                       f"（已下载的文件会跳过）",
        })

    def _sync_wandb(self):
        """一个按钮同步 W&B：先下载缺失的 run，再把本地未上传的 run 传到 W&B 官方。"""
        config = type(self).job_config
        snapshot = type(self).snapshot or {}
        rows = [row for row in (snapshot.get("wandb") or []) if row.get("has_wandb", True)]
        query = parse_qs(urlparse(self.path).query)  # 模型格的按钮只同步这一个模型(policy + task)
        policy, key = (query.get("policy") or [None])[0], (query.get("task") or [None])[0]
        if policy and key:
            rows = [row for row in rows if row["policy"] == policy and row["key"] == key]
        if not rows:
            return self._json({
                "count": 0,
                "message": "模型仓库里没有 wandb 目录"
                           "（训练机上传 checkpoint 时没把 run 下的 wandb/ 一起传上去）",
            })
        if not config.get("model_repo_id"):
            return self._json({"error": "未配置模型仓库"}, status=400)
        plan = wandb_sync_plan(rows, config)
        to_download, to_upload = plan["down"], plan["up"]
        cli_note, notes = plan["cli_note"], plan["notes"]
        if not to_download and not to_upload:
            suffix = "（" + "；".join(notes) + "）" if notes else ""
            return self._json({"count": 0, "message": f"W&B 已是最新：没有待下载或待上传的 run{suffix}"})
        tasks = [
            f'⬇️ {row["path"]} · {human_bytes(row["size"])} · {row["files"]} 文件'
            for row in to_download
        ] + [
            f'⬆️ {row["path"]} · {human_bytes(row["size"])} · 未上传'
            for row in to_upload
        ]
        if "confirm=1" in self.path:
            with JOBS_LOCK:
                if JOBS["sync_wandb"]["state"] == "running":
                    return self._json({"error": f"{JOB_LABELS['sync_wandb']}正在运行，等它结束后再同步"}, status=409)
            try:
                # clash 重启后会换端口:启动时的默认值可能已经失效,点同步时再探活一次
                proxy = config.get("wandb_proxy") or None
                if proxy and not _proxy_alive(proxy):
                    proxy = default_wandb_proxy()
                launch_job(
                    "sync_wandb",
                    sync_wandb_runner(
                        to_download, to_upload, ROOT_DIR, config.get("model_repo_id"),
                        config.get("wandb_entity"), config.get("wandb_project"),
                        proxy,
                    ),
                    config["out_dir"], config["rebuild"],
                )
            except RuntimeError as error:
                return self._json({"error": str(error)}, status=409)
            return self._json({
                "started": True,
                "message": f"已启动 W&B 同步：下载 {len(to_download)} 个、上传 {len(to_upload)} 个 run",
            })
        lines = [
            f"将同步 W&B 数据：下载 {len(to_download)} 个 run → 上传 {len(to_upload)} 个 run 到 W&B 官方",
            f"本地目录: {config.get('wandb_dir')}",
            f"CLI: {cli_note}",
            f"entity: {config.get('wandb_entity') or '默认（API key 所属账号）'}",
            f"代理: {config.get('wandb_proxy') or '不使用代理'}"
            + ("" if not config.get("wandb_proxy") or _proxy_alive(config["wandb_proxy"])
               else f"（端口不通，实际会用 {default_wandb_proxy()}）"),
            *notes,
        ]
        return self._json({
            "count": len(to_download) + len(to_upload),
            "tasks": tasks[:100],
            "message": "\n".join(lines),
        })

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def log_message(self, format, *args):  # noqa: A002 - 与父类签名一致
        pass


def cell_policies(snapshot: dict, out_dir: Path) -> list[str]:
    """S1 物理评测宽表按哪些模型分行 = ModelScope 模型仓库里有的 VLA policy(排除 Direct EEF / CaP 等 S3 框架)。
    模型仓库这次没读到时沿用上一次的列表,免得网络抖一下行就少了。"""
    import group_jobs

    found = {m["policy"] for m in snapshot["models"]}
    if snapshot.get("model_error") or not found:
        try:
            import pipeline_page

            found |= set(json.loads((out_dir / pipeline_page.CELLS_FILE).read_text(encoding="utf-8"))
                         .get("_policies") or [])
        except (ImportError, OSError, ValueError, AttributeError):
            pass
    found |= {p for p in group_jobs.CLOUD_VLA_POLICIES if (ROOT_DIR / "XPolicyLab" / "policy" / p).is_dir()}
    found = {p for p in found if p and not group_jobs.is_direct_s3_policy(p)}
    order = group_jobs.EVAL_POLICIES
    cloud = [p for p in group_jobs.CLOUD_VLA_POLICIES if p in found]
    rest = sorted(found - set(order) - set(cloud))
    return [*[p for p in order if p in found], *rest, *cloud]


def write_pipeline_page(out_dir: Path, cells: dict | None = None) -> None:
    """流水线片段 data/pipeline/_fragments/*.html(``cells`` 为总览宽表每个任务的数据格);出错时保留上一次的片段。"""
    try:
        sys.path.insert(0, str(Path(__file__).parent))
        import pipeline_page

        if cells is not None:
            path = out_dir / pipeline_page.CELLS_FILE
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(cells, ensure_ascii=False), encoding="utf-8")
            tmp.replace(path)
        pipeline_page.render(out_dir)
    except Exception:  # noqa: BLE001 - 状态文件改到一半等情况,保留上一次的页面
        print("[sync_status] pipeline page failed:\n" + traceback.format_exc(), flush=True)


def write_outputs(snapshot: dict, out_dir: Path, refresh: int) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "SYNC_STATUS.md").write_text(markdown(snapshot, refresh), encoding="utf-8")
    (out_dir / "SYNC_STATUS.json").write_text(
        json.dumps(snapshot, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    page = out_dir / "PIPELINE.html"
    tmp = page.with_suffix(".html.tmp")
    tmp.write_text(html_page(snapshot, refresh, out_dir), encoding="utf-8")
    tmp.replace(page)
    try:
        import pipeline_page

        for old in pipeline_page.OLD_PAGES:  # 旧地址跳到对应标签
            (out_dir / old).write_text(pipeline_page.redirect_page(old), encoding="utf-8")
    except ImportError:
        pass
    (out_dir / "TASKS.html").unlink(missing_ok=True)
    print(f"[sync_status] {snapshot['generated_at']} -> {out_dir / 'SYNC_STATUS.md'}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default=str(DEFAULT_LOCAL))
    parser.add_argument("--lerobot_dir", default=str(DEFAULT_LEROBOT))
    parser.add_argument("--out_dir", default=str(DEFAULT_OUT))
    parser.add_argument("--repo_id", default=None, help="ModelScope HDF5 repo; default src/data_collect/ms_repos.py DATA_REPO")
    parser.add_argument("--lerobot_repo_id", default=None,
                        help="LeRobot ModelScope repo; default ms_repos.LEROBOT_REPO")
    parser.add_argument("--model_repo_id", default=None,
                        help="trained-model ModelScope repo; default ms_repos.MODEL_REPO")
    parser.add_argument("--model_local_dir", default=str(DEFAULT_MODEL),
                        help="local trained-model dir, mirrors the model repo")
    parser.add_argument("--wandb_dir", default=str(DEFAULT_WANDB),
                        help="local wandb-run dir, mirrors <POLICY>/<task>/<run>/wandb/ in the model repo")
    parser.add_argument("--wandb_entity", default=os.environ.get("WANDB_ENTITY"),
                        help="W&B entity for upload; default: entity of WANDB_API_KEY")
    parser.add_argument("--wandb_project", default=os.environ.get("WANDB_PROJECT"),
                        help="override W&B project for upload; default: project stored in the run")
    parser.add_argument("--wandb_proxy", default=os.environ.get("WANDB_PROXY", DEFAULT_WANDB_PROXY) or None,
                        help="HTTP(S) proxy for the W&B upload (api.wandb.ai needs it on this network); "
                             f"default WANDB_PROXY or {DEFAULT_WANDB_PROXY}, WANDB_PROXY='' for none")
    parser.add_argument("--eval_dir", default=str(DEFAULT_EVAL),
                        help="local evaluation results dir")
    parser.add_argument("--eval_layout_dir", default=str(DEFAULT_LAYOUT),
                        help="frozen eval layouts dir <benchmark>/<config>; default Assets/Eval_Layout/RoboDojo/arx_x5")
    parser.add_argument("--eval_seed", type=int, default=0,
                        help="eval layout seed subdirectory (default: 0)")
    parser.add_argument("--eval_num", type=int, default=25,
                        help="layouts required per task and layout kind (default: 25)")
    parser.add_argument("--repo_type", default="dataset", choices=("dataset", "model"))
    parser.add_argument("--prefix", default=REMOTE_PREFIX)
    parser.add_argument("--no_remote", action="store_true", help="skip ModelScope")
    parser.add_argument("--watch", type=int, default=0, metavar="SECONDS", help="regenerate every N seconds")
    parser.add_argument("--serve", type=int, default=0, metavar="PORT",
                        help="serve out_dir over HTTP; POST /api/refresh regenerates immediately")
    parser.add_argument("--host", default="127.0.0.1", help="bind address for --serve (default: 127.0.0.1)")
    args = parser.parse_args()

    local_dir = Path(args.data_dir).resolve()
    lerobot_dir = Path(args.lerobot_dir).resolve()
    model_local_dir = Path(args.model_local_dir).resolve()
    wandb_dir = Path(args.wandb_dir).resolve()
    eval_dir = Path(args.eval_dir).resolve()
    layout_dir = Path(args.eval_layout_dir).absolute()
    out_dir = Path(args.out_dir).resolve()
    from src.data_collect import ms_repos

    repo_id = lerobot_repo_id = model_repo_id = None
    if not args.no_remote:
        repo_id = args.repo_id or ms_repos.DATA_REPO
        lerobot_repo_id = args.lerobot_repo_id or ms_repos.LEROBOT_REPO
        model_repo_id = args.model_repo_id or ms_repos.MODEL_REPO
    refresh = args.watch if args.watch > 0 else 0
    if refresh and refresh < 5:
        parser.error("--watch must be at least 5 seconds")

    build_lock = threading.Lock()

    def rebuild() -> dict:
        with build_lock:
            snapshot = build_snapshot(
                local_dir, lerobot_dir, repo_id, args.repo_type, args.prefix,
                lerobot_repo_id, model_repo_id, model_local_dir, eval_dir,
                layout_dir, args.eval_seed, args.eval_num, wandb_dir,
            )
            write_outputs(snapshot, out_dir, refresh)
            StatusRequestHandler.snapshot = snapshot
            return snapshot

    server = None
    if args.serve:
        StatusRequestHandler.refresh_callback = rebuild
        StatusRequestHandler.job_config = {
            "repo_id": repo_id,
            "lerobot_repo_id": lerobot_repo_id,
            "model_repo_id": model_repo_id,
            "local_dir": local_dir,
            "lerobot_dir": lerobot_dir,
            "model_local_dir": model_local_dir,
            "wandb_dir": wandb_dir,
            "wandb_entity": args.wandb_entity,
            "wandb_project": args.wandb_project,
            "wandb_proxy": args.wandb_proxy,
            "eval_dir": eval_dir,
            "out_dir": out_dir,
            "rebuild": rebuild,
        }
        try:
            server = ThreadingHTTPServer(
                (args.host, args.serve),
                partial(StatusRequestHandler, directory=str(out_dir)),
            )
        except OSError as error:
            parser.error(f"cannot serve on {args.host}:{args.serve}: {error}")
        threading.Thread(target=server.serve_forever, daemon=True).start()
        print(f"[sync_status] serving {out_dir} at http://{args.host}:{args.serve}/PIPELINE.html",
              flush=True)
        if model_repo_id and AUTO_DOWNLOAD_POLL > 0:
            threading.Thread(target=auto_download_loop, args=(StatusRequestHandler.job_config,),
                             daemon=True).start()
            print(f"[sync_status] auto-download new checkpoints every {AUTO_DOWNLOAD_POLL} s", flush=True)

    while True:
        if not refresh and not server:
            rebuild()
            return 0
        try:
            rebuild()
        except Exception:  # noqa: BLE001 - 常驻看板:一次刷新失败(如任务定义改到一半)不退出,保留上一次的页面
            print(f"[sync_status] {time.strftime('%Y-%m-%dT%H:%M:%S')} rebuild failed, keeping previous pages:",
                  flush=True)
            traceback.print_exc()
            sys.stdout.flush()
        try:
            time.sleep(refresh if refresh else 3600)
        except KeyboardInterrupt:
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
