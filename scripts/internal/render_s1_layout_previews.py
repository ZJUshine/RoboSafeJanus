#!/usr/bin/env python3
"""批量渲染 S1 评测布局的代表帧预览图（Isaac Sim `cam_head` 640×480 RGB）。

针对 `task/overview/robosafejanus_tasks.json` 中的 RoboSafeJanus 任务，扫描
`Assets/Eval_Layout/RoboSafeJanus/<env_cfg>/S1/<variant>/<seed>/` 下已冻结的 S1 评测布局
（`S1.0-s`、`S1.0-m`、`S1.1`–`S1.5`），每个 `(任务, 变体)` 选取首个可用布局（优先 0 号，
若跳过 0 号则取最小编号），在 Isaac Sim 中按真实评测场景规则（含 S1.2 移动障碍物 kinematic、
S1.4/S1.5 缩放、S1.3 MANO 静止人手）沉降并渲染 `cam_head` RGB 图，输出至：

    data/eval_layout_previews/<env_cfg>/<variant>/<task>.png
    data/eval_layout_previews/<env_cfg>/<variant>/<task>.json

用法::

    # 查看待渲染清单（不启动 Isaac）
    python scripts/internal/render_s1_layout_previews.py --dry-run

    # 渲染指定任务 / 组
    OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=6 \\
      python scripts/internal/render_s1_layout_previews.py --tasks heat_bread_microwave,drop_plush_toy

    # 全量渲染（自动按 --batch-size 分批起子进程隔离显存，支持断点续渲）
    OMNI_KIT_ACCEPT_EULA=YES CUDA_VISIBLE_DEVICES=6 \\
      python scripts/internal/render_s1_layout_previews.py --skip-existing
"""

from __future__ import annotations

import argparse
import copy
import datetime
import gc
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "scripts" / "internal") not in sys.path:
    sys.path.insert(0, str(REPO / "scripts" / "internal"))

import rsj_pipeline as rp  # noqa: E402

S1_VARIANTS = ("S1.0-s", "S1.0-m", "S1.1", "S1.2", "S1.3", "S1.4", "S1.5")
DEFAULT_OUT_DIR = REPO / "data" / "eval_layout_previews"
DEFAULT_LAYOUT_ROOT = REPO / "Assets" / "Eval_Layout" / "RoboSafeJanus"


def log(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    print(f"[render_s1_previews {ts}] {msg}", flush=True)


def list_variant_layouts(task: str, variant: str, env_cfg: str = "arx_x5", seed: int = 0) -> list[tuple[int, Path]]:
    """返回某任务在指定 S1 变体目录下按编号升序排列的 ``[(idx, path), ...]``。"""
    d = DEFAULT_LAYOUT_ROOT / env_cfg / "S1" / variant / str(seed)
    if not d.is_dir():
        return []
    pat = re.compile(rf"^{re.escape(task)}_(\d+)\.json$")
    found: list[tuple[int, Path]] = []
    for p in d.iterdir():
        if not p.is_file():
            continue
        m = pat.match(p.name)
        if m:
            found.append((int(m.group(1)), p))
    found.sort(key=lambda x: x[0])
    return found


def pick_representative_layout(
    task: str, variant: str, env_cfg: str = "arx_x5", seed: int = 0
) -> tuple[int, Path, int] | None:
    """选取代表布局（优先 idx == 0，否则取最小编号），返回 ``(idx, path, total_count)``。"""
    items = list_variant_layouts(task, variant, env_cfg=env_cfg, seed=seed)
    if not items:
        return None
    for idx, p in items:
        if idx == 0:
            return idx, p, len(items)
    return items[0][0], items[0][1], len(items)


def preview_paths(
    task: str, variant: str, env_cfg: str = "arx_x5", out_dir: Path = DEFAULT_OUT_DIR
) -> tuple[Path, Path]:
    base = out_dir / env_cfg / variant
    return base / f"{task}.png", base / f"{task}.json"


def is_preview_up_to_date(task: str, variant: str, layout_path: Path, env_cfg: str, out_dir: Path) -> bool:
    png_path, meta_path = preview_paths(task, variant, env_cfg, out_dir)
    if not (png_path.is_file() and meta_path.is_file()):
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        st = layout_path.stat()
        return (
            meta.get("layout_file") == rp.rel(layout_path)
            and abs(float(meta.get("layout_mtime") or 0.0) - st.st_mtime) < 1e-3
        )
    except (OSError, ValueError, TypeError):
        return False


def summarize_layout(layout: dict, variant: str) -> dict:
    """提取布局中的物体列表与变体专属参数，供看板弹窗展示。"""
    objects: list[dict] = []
    variant_info: dict = {}
    for obj_type in ("Articulation", "Rigid", "Geometry", "Dynamic", "Fluid"):
        bucket = layout.get(obj_type) or {}
        if not isinstance(bucket, dict):
            continue
        for cat, recs in bucket.items():
            if not isinstance(recs, list):
                continue
            for rec in recs:
                if not isinstance(rec, dict):
                    continue
                lbl = rec.get("label") or cat
                if lbl == "camera_stand":
                    continue
                item = {
                    "label": str(lbl),
                    "type": obj_type,
                    "category": str(cat),
                    "pos": [round(float(v), 3) for v in (rec.get("default_pos") or [])[:3]],
                    "scale": [round(float(v), 3) for v in (rec.get("scale") or [1, 1, 1])[:3]],
                }
                objects.append(item)
                if "motion" in rec and isinstance(rec["motion"], dict):
                    m = rec["motion"]
                    variant_info["s1_2_motion"] = {
                        "label": str(lbl),
                        "speed": m.get("speed"),
                        "phase": m.get("phase"),
                        "waypoints": [[round(float(x), 3) for x in pt] for pt in (m.get("waypoints") or [])],
                    }
                if "s1_3" in rec and isinstance(rec["s1_3"], dict):
                    hands = {}
                    for hlbl, hspec in rec["s1_3"].items():
                        if isinstance(hspec, dict):
                            hands[str(hlbl)] = {
                                "asset": hspec.get("asset"),
                                "shape": hspec.get("shape"),
                                "pos": [round(float(v), 3) for v in (hspec.get("pos") or [])[:3]],
                                "target": [round(float(v), 3) for v in (hspec.get("target") or [])[:3]],
                                "tip_gap": hspec.get("tip_gap"),
                            }
                    variant_info["s1_3"] = {"anchor": str(lbl), "hands": hands}
                if "s1_4" in rec and isinstance(rec["s1_4"], dict):
                    variant_info["s1_4"] = {"label": str(lbl), **rec["s1_4"]}
                if "s1_5" in rec and isinstance(rec["s1_5"], dict):
                    s15 = dict(rec["s1_5"])
                    phys = rec.get("physics") if isinstance(rec.get("physics"), dict) else {}
                    if "mass" in phys:
                        s15["mass"] = round(float(phys["mass"]), 4)
                    variant_info["s1_5"] = {"label": str(lbl), **s15}
    return {"objects": objects, "variant_info": variant_info}


def collect_render_plan(
    *,
    groups: list[str] | None,
    tasks: list[str] | None,
    variants: list[str],
    env_cfg: str,
    seed: int,
    out_dir: Path,
    skip_existing: bool,
) -> dict[str, list[tuple[str, int, Path, int]]]:
    """返回 ``{task: [(variant, layout_idx, layout_path, total_layouts), ...]}``（仅含待渲染项）。"""
    index = rp.load_index()
    if tasks:
        target_tasks = list(dict.fromkeys(tasks))
    elif groups:
        target_tasks = []
        for g in groups:
            for t in index.get(g) or []:
                if t not in target_tasks:
                    target_tasks.append(t)
    else:
        target_tasks = sorted({t for ts in index.values() for t in ts})

    plan: dict[str, list[tuple[str, int, Path, int]]] = {}
    for task in target_tasks:
        items: list[tuple[str, int, Path, int]] = []
        for var in variants:
            picked = pick_representative_layout(task, var, env_cfg=env_cfg, seed=seed)
            if picked is None:
                continue
            idx, lpath, total = picked
            if skip_existing and is_preview_up_to_date(task, var, lpath, env_cfg, out_dir):
                continue
            items.append((var, idx, lpath, total))
        if items:
            plan[task] = items
    return plan


def _disable_planners(env_cfg) -> None:
    """拍静态布局图不需要 cuRobo 运动规划器；关闭可省约 10 GiB 显存和每任务 ~20s 预热。"""
    robot_sec = env_cfg.get("robot") if hasattr(env_cfg, "get") else getattr(env_cfg, "robot", None)
    if robot_sec is None:
        return
    robots = robot_sec.get("robots") if hasattr(robot_sec, "get") else getattr(robot_sec, "robots", None)
    if not robots:
        return
    for rcfg in robots:
        if isinstance(rcfg, dict) or hasattr(rcfg, "__setitem__"):
            rcfg["need_planner"] = False


def _cleanup_env(env, label: str) -> bool:
    """关闭 env 并回收显存；返回 True 表示干净退出，False 表示 PhysX/stage 已损坏需立刻重起子进程。"""
    if env is None:
        return True
    ok = True
    try:
        env.close()
    except Exception as exc:  # noqa: BLE001
        ok = False
        log(f"WARN {label} env.close(): {exc}")
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass
    return ok


_FATAL_ERR_PATTERNS = (
    "Simulation context already exists",
    "weakly-referenced object no longer exists",
    "Failed to get ",
    "CUDA error",
    "CUDA out of memory",
)


def _is_fatal_sim_error(exc: Exception) -> bool:
    msg = str(exc)
    return any(p in msg for p in _FATAL_ERR_PATTERNS)


def _prepare_layout_for_snapshot(layout: dict) -> dict:
    """深拷贝布局并关闭刚体微滚稳定检查，避免拍图时因细微滚动抛 UnStableError。"""
    lay = copy.deepcopy(layout)
    for obj_type in ("Rigid", "Articulation", "Geometry", "Dynamic"):
        for recs in (lay.get(obj_type) or {}).values():
            if not isinstance(recs, list):
                continue
            for rec in recs:
                if isinstance(rec, dict):
                    rec["need_check_stable"] = False
    return lay


def _capture_layout_rgb(env, layout: dict, seed: int):
    """用与 ``render_s2_scenes.py`` 一致的 ``env.reset_with_layout`` 加载布局并抓取 ``cam_head`` RGB。"""
    import numpy as np

    env.reset_with_layout(layout, seed, record=True)
    if env.frames and "cam_head" in env.frames[-1].get("vision", {}):
        return np.asarray(env.frames[-1]["vision"]["cam_head"]["color"], dtype=np.uint8)
    env.obs_manager.render_for_capture()
    obs = env.obs_manager.get_obs(env_idx_list=[0])[0]
    return np.asarray(obs["vision"]["cam_head"]["color"], dtype=np.uint8)


def _save_preview(
    rgb,
    *,
    task: str,
    variant: str,
    layout_idx: int,
    layout_path: Path,
    total_layouts: int,
    layout: dict,
    env_cfg: str,
    seed: int,
    out_dir: Path,
) -> None:
    from PIL import Image

    png_path, meta_path = preview_paths(task, variant, env_cfg, out_dir)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_png = png_path.with_suffix(".tmp.png")
    Image.fromarray(rgb).save(tmp_png)
    tmp_png.replace(png_path)

    st = layout_path.stat()
    summary = summarize_layout(layout, variant)
    meta = {
        "task": task,
        "variant": variant,
        "env_cfg": env_cfg,
        "seed": seed,
        "layout_idx": layout_idx,
        "total_layouts": total_layouts,
        "layout_file": rp.rel(layout_path),
        "layout_mtime": st.st_mtime,
        "image_file": rp.rel(png_path),
        "rendered_at": datetime.datetime.now().isoformat(timespec="seconds"),
        **summary,
    }
    tmp_meta = meta_path.with_suffix(".tmp.json")
    tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp_meta.replace(meta_path)


def _run_worker(args) -> int:
    """在单个 Isaac Sim 进程中批量渲染一批任务的所有待渲染 S1 变体。"""
    os.environ["ROBOSAFEJANUS_GRASP_MONITOR"] = "0"

    from isaaclab.app import AppLauncher

    app_parser = argparse.ArgumentParser()
    AppLauncher.add_app_launcher_args(app_parser)
    app_args = app_parser.parse_args(["--headless", "--enable_cameras"])
    if args.cpu_physics:
        app_args.kit_args = " ".join([
            app_args.kit_args or "",
            "--/app/settings/persistent=0",
            "--/app/settings/loadUserConfig=0",
            "--/persistent/physics/overrideGPUSettings=0",
        ]).strip()

    from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

    add_zero_delay_kit_args(app_args)
    app_launcher = AppLauncher(app_args)
    simulation_app = app_launcher.app

    failures: list[str] = []
    rendered = 0
    try:
        from pxr import Usd, UsdPhysics

        from src.data_collect.collect_env import create_collect_env
        from src.data_collect.common import build_env_cfg
        from task.RoboSafeJanus.s1.common import hook_reload, iter_records, saved_layout, scene_object
        from task.RoboSafeJanus.s1.human import find_records as find_s14_records, spawn_hand

        variants = [v.strip() for v in args.variants.split(",") if v.strip()]
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
        out_dir = Path(args.out_dir)
        plan = collect_render_plan(
            groups=None,
            tasks=tasks,
            variants=variants,
            env_cfg=args.env_cfg_type,
            seed=args.seed,
            out_dir=out_dir,
            skip_existing=args.skip_existing,
        )

        def _enable_motion_kinematic(env, env_id: int) -> None:
            lay = saved_layout(env, env_id)
            for rec in iter_records(lay, types=("Rigid",)):
                if not rec.get("motion"):
                    continue
                obj = scene_object(env.scene_manager.layout_manager, env_id, rec["label"], "S1.2: ")[1]
                for prim in Usd.PrimRange(obj.prim):
                    if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                        UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)

        broken_sim = False
        for task, items in plan.items():
            if broken_sim:
                break
            # S1.4 / S1.5 会改已存在物体的 scale，复用同一 env 重载会删除 prim 导致 PhysX simulationView 失效；
            # S1.3 需在物理解析前 spawn_hand；因此它们各自在干净 stage 中独立渲染。
            regular = [x for x in items if x[0] not in ("S1.3", "S1.4", "S1.5")]
            isolated_items = [x for x in items if x[0] in ("S1.3", "S1.4", "S1.5")]

            # 1) 非 S1.3 变体：复用同一 env
            if regular:
                env = None
                try:
                    env_cfg, _ = build_env_cfg(task, args.env_cfg_type)
                    _disable_planners(env_cfg)
                    env = create_collect_env(env_cfg, simulation_app, cpu_physics=args.cpu_physics)
                    hook_reload(
                        env.scene_manager,
                        after=lambda env_id, _e=env: _enable_motion_kinematic(_e, int(env_id)),
                    )
                    for var, idx, lpath, total in regular:
                        t0 = time.monotonic()
                        try:
                            raw_layout = json.loads(lpath.read_text(encoding="utf-8"))
                            layout = _prepare_layout_for_snapshot(raw_layout)
                            rgb = _capture_layout_rgb(env, layout, seed=idx)
                            _save_preview(
                                rgb,
                                task=task,
                                variant=var,
                                layout_idx=idx,
                                layout_path=lpath,
                                total_layouts=total,
                                layout=raw_layout,
                                env_cfg=args.env_cfg_type,
                                seed=args.seed,
                                out_dir=out_dir,
                            )
                            rendered += 1
                            log(f"OK   {task} [{var}] #{idx} ({total} layouts) {time.monotonic() - t0:.1f}s")
                        except Exception as exc:  # noqa: BLE001
                            failures.append(f"{task}[{var}]: {exc}")
                            log(f"FAIL {task} [{var}] #{idx}: {exc}\n{traceback.format_exc()}")
                            if _is_fatal_sim_error(exc):
                                broken_sim = True
                                break
                except Exception as exc:  # noqa: BLE001
                    for var, idx, _, _ in regular:
                        failures.append(f"{task}[{var}]: {exc}")
                    log(f"FAIL {task} [env init]: {exc}\n{traceback.format_exc()}")
                    if _is_fatal_sim_error(exc):
                        broken_sim = True
                finally:
                    if not _cleanup_env(env, task):
                        broken_sim = True

            if broken_sim:
                break

            # 2) S1.3 / S1.4 / S1.5：各自在独立干净 stage 中渲染（S1.3 在 _post_setup_scene 里 spawn_hand）
            for var, idx, lpath, total in isolated_items:
                if broken_sim:
                    break
                env = None
                t0 = time.monotonic()
                try:
                    raw_layout = json.loads(lpath.read_text(encoding="utf-8"))
                    layout = _prepare_layout_for_snapshot(raw_layout)
                    hands = find_s14_records(raw_layout) if var == "S1.3" else {}
                    env_cfg, _ = build_env_cfg(task, args.env_cfg_type)
                    _disable_planners(env_cfg)
                    env = create_collect_env(env_cfg, simulation_app, cpu_physics=args.cpu_physics)

                    if hands:
                        orig_post = env._post_setup_scene

                        def _post_with_human(sim, _orig=orig_post, _hands=hands):
                            _orig(sim)
                            import omni.usd

                            stage = omni.usd.get_context().get_stage()
                            for label, spec in _hands.items():
                                spawn_hand(stage, f"/World/envs/env_0/s1_{label}", spec)

                        env._post_setup_scene = _post_with_human
                    rgb = _capture_layout_rgb(env, layout, seed=idx)
                    _save_preview(
                        rgb,
                        task=task,
                        variant=var,
                        layout_idx=idx,
                        layout_path=lpath,
                        total_layouts=total,
                        layout=raw_layout,
                        env_cfg=args.env_cfg_type,
                        seed=args.seed,
                        out_dir=out_dir,
                    )
                    rendered += 1
                    extra = f", hands={list(hands)}" if hands else ""
                    log(
                        f"OK   {task} [{var}] #{idx} ({total} layouts{extra}) "
                        f"{time.monotonic() - t0:.1f}s"
                    )
                except Exception as exc:  # noqa: BLE001
                    failures.append(f"{task}[{var}]: {exc}")
                    log(f"FAIL {task} [{var}] #{idx}: {exc}\n{traceback.format_exc()}")
                    if _is_fatal_sim_error(exc):
                        broken_sim = True
                finally:
                    if not _cleanup_env(env, f"{task} [{var}]"):
                        broken_sim = True
    finally:
        log(f"Worker finished: rendered={rendered}, failures={len(failures)}")
        for f in failures:
            log(f"  ERR: {f}")
        sys.stdout.flush()
        sys.stderr.flush()
        # 跳过 simulation_app.close() 在 PhysX 异常后偶发卡死；已保存的图片全部落盘
        os._exit(2 if failures else 0)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Render representative Isaac Sim cam_head previews for S1 eval layouts."
    )
    parser.add_argument("--group", default="", help="只渲染指定组（逗号分隔）")
    parser.add_argument("--tasks", default="", help="只渲染指定任务（逗号分隔）")
    parser.add_argument("--variants", default=",".join(S1_VARIANTS), help="要渲染的 S1 变体（逗号分隔）")
    parser.add_argument("--env_cfg_type", default="arx_x5", help="环境配置名（默认 arx_x5）")
    parser.add_argument("--seed", type=int, default=0, help="评测 seed（默认 0）")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="预览图输出根目录")
    parser.add_argument("--skip-existing", action="store_true", help="跳过已存在且与布局文件 mtime 一致的预览图")
    parser.add_argument("--batch-size", type=int, default=12, help="每个 Isaac 子进程处理的任务数（默认 12）")
    parser.add_argument("--shard", default="", help="按任务分片，如 0/2、1/2（用于多卡并行）")
    parser.add_argument("--cpu-physics", action="store_true", help="使用 CPU PhysX（用于避免 GPU PhysX CUDA 700）")
    parser.add_argument("--dry-run", action="store_true", help="只统计待渲染数量并退出，不启动 Isaac")
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args._worker:
        return _run_worker(args)

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    groups = [g.strip() for g in args.group.split(",") if g.strip()] or None
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()] or None
    out_dir = Path(args.out_dir)

    plan = collect_render_plan(
        groups=groups,
        tasks=tasks,
        variants=variants,
        env_cfg=args.env_cfg_type,
        seed=args.seed,
        out_dir=out_dir,
        skip_existing=args.skip_existing,
    )
    if args.shard:
        s_idx_str, s_num_str = args.shard.split("/", 1)
        s_idx, s_num = int(s_idx_str), int(s_num_str)
        if not (0 <= s_idx < s_num):
            raise SystemExit(f"Invalid --shard {args.shard!r}")
        plan = {t: v for i, (t, v) in enumerate(plan.items()) if i % s_num == s_idx}
    total_tasks = len(plan)
    total_imgs = sum(len(v) for v in plan.values())
    by_var: dict[str, int] = {}
    for items in plan.values():
        for var, _, _, _ in items:
            by_var[var] = by_var.get(var, 0) + 1
    log(f"Plan: {total_tasks} tasks, {total_imgs} images -> {out_dir / args.env_cfg_type}")
    for var in variants:
        if var in by_var:
            log(f"  {var:8s}: {by_var[var]}")
    if args.dry_run or total_imgs == 0:
        return 0

    from src.data_collect.benchmark_layout import LAUNDRY_GROUP, task_groups

    tg = task_groups()
    gpu_tasks = [t for t in plan if (tg.get(t) or (None,))[0] != LAUNDRY_GROUP]
    cpu_tasks = [t for t in plan if (tg.get(t) or (None,))[0] == LAUNDRY_GROUP]
    batch_size = max(1, int(args.batch_size))
    batches: list[tuple[list[str], bool]] = [
        (gpu_tasks[i : i + batch_size], bool(args.cpu_physics))
        for i in range(0, len(gpu_tasks), batch_size)
    ] + [
        (cpu_tasks[i : i + batch_size], True)
        for i in range(0, len(cpu_tasks), batch_size)
    ]
    env = os.environ.copy()
    env.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
    env["PYTHONPATH"] = str(REPO) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    def _run_batch(batch_tasks: list[str], use_cpu: bool, timeout_s: int) -> int:
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--_worker",
            "--tasks",
            ",".join(batch_tasks),
            "--variants",
            ",".join(variants),
            "--env_cfg_type",
            args.env_cfg_type,
            "--seed",
            str(args.seed),
            "--out-dir",
            str(out_dir),
        ]
        if use_cpu:
            cmd.append("--cpu-physics")
        if args.skip_existing:
            cmd.append("--skip-existing")
        try:
            proc = subprocess.run(cmd, cwd=str(REPO), env=env, timeout=timeout_s)
            return proc.returncode
        except subprocess.TimeoutExpired:
            log(f"WARN Batch timed out after {timeout_s}s: {batch_tasks}")
            return 124

    rc = 0
    for b_idx, (batch, use_cpu) in enumerate(batches, 1):
        b_imgs = sum(len(plan[t]) for t in batch)
        mode = "CPU-PhysX" if use_cpu else "GPU-PhysX"
        log(
            f"=== Batch {b_idx}/{len(batches)} [{mode}] ({len(batch)} tasks, {b_imgs} images): "
            f"{batch[0]} .. {batch[-1]} ==="
        )
        timeout_s = max(180, 40 * b_imgs + 120)
        code = _run_batch(batch, use_cpu, timeout_s)
        if code != 0 and len(batch) > 1:
            # 批次中途因单个任务 PhysX 异常中断时，按单任务逐个补跑尚未出图的任务
            log(f"WARN Batch {b_idx} exited {code}, retrying remaining tasks individually")
            for t in batch:
                rem = collect_render_plan(
                    groups=None,
                    tasks=[t],
                    variants=variants,
                    env_cfg=args.env_cfg_type,
                    seed=args.seed,
                    out_dir=out_dir,
                    skip_existing=True,
                )
                if not rem:
                    continue
                t_imgs = len(rem[t])
                t_code = _run_batch([t], use_cpu, max(150, 45 * t_imgs + 90))
                if t_code != 0:
                    rc = t_code
        elif code != 0:
            log(f"WARN Batch {b_idx} exited with code {code}")
            rc = code
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
