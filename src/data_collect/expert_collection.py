"""基于 cuRobo 的脚本专家数据采集,参照 RoboTwin 的 collect_data.py。

对每个 seed:采样一个布局,运行该任务的专家(``task/RoboSafeJanus/experts/<task>.py`` 中的
``play_once(env)``),只有通过任务自身的 ``run_reward`` 判定才保留该 episode,
并写成 XPolicyLab HDF5 + mp4 预览视频。

输出::

    <save_dir>/<task>/<config>/         (本数据根目录下为 <group>/<safe_tasks|risky_tasks>/<task>/,
                                         见 src/data_collect/benchmark_layout.py)
        data/episode_0000000.hdf5
        preview_video/episode_0000000_<camera>.mp4   每路相机一个(cam_head、cam_left_wrist 等)
        layout/episode_0000000.json     本条使用的布局,用于重放 / 调试
        seed.txt                        已成功的 seed(续采位置)
        collect_info.json               成功 / 失败次数统计

使用 --keep_failed 时,失败的尝试写到同级的 ``<task>_failed`` 目录,结构相同::

    <save_dir>/<task>_failed/<config>/
        data/ preview_video/ layout/    HDF5 额外带 meta/{success,fail_type,fail_reason,seed}
        fail_info.jsonl                 每条保留的失败尝试一行
"""

import argparse
from collections import Counter
from concurrent.futures import Future, ThreadPoolExecutor
import glob
import importlib
import json
import logging
import os
from pathlib import Path
import sys
import traceback

from isaaclab.app import AppLauncher
import numpy as np

from src.data_collect.benchmark_layout import DEFAULT_SAVE_DIR, LAUNDRY_GROUP, task_groups

# 命令行参数;AppLauncher 的参数(--headless、--enable_cameras 等)也一并注册
parser = argparse.ArgumentParser()
parser.add_argument("--task_name", type=str, required=True)
parser.add_argument("--expert", type=str, default=None, help="experts/<name>.py to run (default: task_name)")
parser.add_argument("--env_cfg_type", type=str, default="arx_x5", help="env_cfg/<name>.yml (robot/camera/obs)")
parser.add_argument("--episode_num", type=int, default=50, help="successful episodes to collect")
parser.add_argument("--start_seed", type=int, default=100000, help="first layout seed; kept away from eval seeds")
parser.add_argument("--max_tries", type=int, default=0, help="stop after this many attempts (0 = 10 x episode_num)")
parser.add_argument("--save_dir", type=str, default=DEFAULT_SAVE_DIR)
parser.add_argument(
    "--layout_source",
    choices=("random", "eval"),
    default="random",
    help="random: sample new layouts from the task YAML; eval: replay Assets/Eval_Layout (debug only, test leakage)",
)
parser.add_argument("--layout_template", type=str, default=None, help="task name or json whose fixtures to reuse")
parser.add_argument(
    "--no_multi",
    action="store_true",
    help="debug only: drop the distractors. By default a task with a multi block (design file) mixes 1 / 2 / 3 "
    "objects by multi.mix (0-2 distractors from that block at random spots in multi.area); an episode also fails "
    "if a distractor moved > --distractor_tol",
)
parser.add_argument(
    "--multi_quota",
    type=str,
    default="",
    help="episodes per distractor count in this save dir, e.g. 0:20,1:40,2:40 (sum = --episode_num; already "
    "saved episodes count). Default: --episode_num split by the design's multi.mix",
)
parser.add_argument("--distractor_tol", type=float, default=0.02, help="max distractor xy / z shift (m)")
parser.add_argument("--no_video", action="store_true")
parser.add_argument("--save_fail_video", action="store_true", help="also save videos of failed attempts (debugging)")
parser.add_argument(
    "--keep_failed",
    action="store_true",
    help="also save failed attempts (except unstable layouts) under <task>_failed/, with fail_type / fail_reason",
)
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

from env.camera_manager.capture.render_sync import add_zero_delay_kit_args  # noqa: E402
from env.global_configs import BENCHMARK  # noqa: E402

# 必须先启动 Isaac Sim 应用,之后才能导入依赖它的模块
task_group, _ = task_groups().get(args_cli.task_name, (None, None))
cpu_physics = task_group == LAUNDRY_GROUP
if cpu_physics:
    # 这组使用 CPU PhysX 和独立 Kit 配置;默认 GPU PhysX 在场景重置时报 CUDA 700。
    kit_args = [
        args_cli.kit_args or "",
        "--/app/settings/persistent=0",
        "--/app/settings/loadUserConfig=0",
        "--/persistent/physics/overrideGPUSettings=0",
    ]
    if log_dir := os.environ.get("ROBOSAFEJANUS_COLLECT_ISAAC_LOG_DIR"):
        kit_args.append(f"--/app/userConfigPath={Path(log_dir) / 'kit.json'}")
    args_cli.kit_args = " ".join(kit_args).strip()
add_zero_delay_kit_args(args_cli)
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from src.data_collect.benchmark_layout import (  # noqa: E402
    format_quota,
    multi_next,
    multi_quota,
    multi_spec,
    multi_tiers,
    parse_quota,
    task_dir,
)
from src.data_collect.collect_env import PlanFailError, create_collect_env  # noqa: E402
from src.data_collect.common import (  # noqa: E402
    build_env_cfg,
    make_layout_getter,
    make_multi_layout_getter,
    snapshot_episode,
    write_episode_snapshot,
)
from src.data_collect.hdf5_writer import write_video  # noqa: E402
from utils.cluttered_generator import UnStableError  # noqa: E402
from utils.contact_processing import enable_contact_processing  # noqa: E402

# 两指接触判据(env.is_grasped)要读 PhysX 接触力,补丁必须在建仿真之前打。2026-12-07 实测只影响接触上报,
# 不影响动力学:同一批 seed 打 / 不打补丁的关节角与物体位姿逐帧完全一致(data/debug/20261207_mw_hazelnut/)。
enable_contact_processing()


def load_expert(task_name):
    """导入 ``task/<BENCHMARK>/experts/<task_name>.py`` 并返回其中的 ``play_once``。"""
    module = importlib.import_module(f"task.{BENCHMARK}.experts.{task_name}")
    if not hasattr(module, "play_once"):
        raise AttributeError(f"task/{BENCHMARK}/experts/{task_name}.py must define play_once(env)")
    return module.play_once


def main():
    # Isaac 已经配置了 root logger,所以只给专家所在的 ``task`` 命名空间单独挂 handler。
    expert_log = logging.getLogger("task")
    expert_log.setLevel(os.environ.get("ROBOSAFEJANUS_COLLECT_LOG", "WARNING"))
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter("[%(name)s] %(message)s"))
    expert_log.addHandler(handler)
    expert_log.propagate = False
    task_name, cfg_name = args_cli.task_name, args_cli.env_cfg_type
    play_once = load_expert(args_cli.expert or task_name)
    env_cfg, collect_cfg = build_env_cfg(task_name, cfg_name)
    freq = int(collect_cfg["observation"].get("collect_freq", 25))

    get_layout = make_layout_getter(
        env_cfg, collect_cfg, task_name, args_cli.layout_source, template=args_cli.layout_template
    )
    distractors, spec = [], None if args_cli.no_multi else multi_spec(task_name)
    if spec:
        get_layout, distractors = make_multi_layout_getter(get_layout, env_cfg, task_name, cfg_name)

    def _atomic_write_text(path: str, text: str) -> None:
        tmp = f"{path}.tmp"
        with open(tmp, "w") as fp:
            fp.write(text)
        os.replace(tmp, path)

    # 续采:seed.txt 记录已成功的 seed,从最大成功 seed 的下一个开始
    save_path = os.path.join(task_dir(args_cli.save_dir, task_name), collect_cfg["config_name"])
    os.makedirs(save_path, exist_ok=True)
    seed_file = os.path.join(save_path, "seed.txt")
    seed_list = []
    if os.path.exists(seed_file):
        seed_list = [int(s) for s in open(seed_file).read().split()]
    seed = max(seed_list) + 1 if seed_list else args_cli.start_seed
    # 失败的 seed 不会出现在 seed.txt 中;分块重启时借助 next_seed.txt 把它们也跳过。
    next_seed_file = os.path.join(save_path, "next_seed.txt")
    if os.path.exists(next_seed_file):
        seed = max(seed, int(open(next_seed_file).read()))
    # 若上一进程在某个 seed 执行中途崩溃或超时被强杀,inflight_seed.txt 会残留该 seed:跳过它避免死循环。
    inflight_file = os.path.join(save_path, "inflight_seed.txt")
    crashed_prev = 0
    if os.path.exists(inflight_file):
        try:
            inflight = int(open(inflight_file).read().strip())
        except ValueError:
            inflight = -1
        os.remove(inflight_file)
        if inflight >= seed:
            print(
                f"\033[93m[collect] previous process died on seed={inflight}; skipping to {inflight + 1}\033[0m",
                flush=True,
            )
            seed = inflight + 1
            _atomic_write_text(next_seed_file, str(seed))
            crashed_prev = 1
    info_path = os.path.join(save_path, "collect_info.json")
    prev_info = {}
    if os.path.exists(info_path):
        try:
            prev_info = json.load(open(info_path))
        except (OSError, ValueError):
            prev_info = {}
    prev_tries = int(prev_info.get("tries_total", prev_info.get("tries_this_run", 0))) + crashed_prev
    prev_fail = int(prev_info.get("fail_total", prev_info.get("fail_this_run", 0))) + crashed_prev
    prev_fail_types = Counter(prev_info.get("fail_types_total") or prev_info.get("fail_types_this_run") or {})
    if crashed_prev:
        prev_fail_types["crash_or_hang"] += 1
    suc_num, fail_num, tries = len(seed_list), 0, 0
    # 多物体:各档(干扰物个数)条数精确按配额,已存的条从 layout/ 里数;每条挑完成比例最低的那档
    quota, tiers_done = {}, {}
    if spec:
        quota = parse_quota(args_cli.multi_quota) if args_cli.multi_quota else \
            multi_quota(spec["mix"], args_cli.episode_num)
        if sum(quota.values()) != args_cli.episode_num or set(quota) - set(spec["mix"]):
            sys.exit(f"[collect] --multi_quota {format_quota(quota)} must sum to --episode_num "
                     f"{args_cli.episode_num} over distractor counts {sorted(spec['mix'])}")
        tiers_done = multi_tiers(os.path.join(save_path, "layout"), spec)
    max_tries = args_cli.max_tries or 10 * args_cli.episode_num
    fail_path = os.path.join(task_dir(args_cli.save_dir, task_name) + "_failed", collect_cfg["config_name"])
    fail_saved = 0
    fail_total = len(glob.glob(os.path.join(fail_path, "data", "*.hdf5"))) if args_cli.keep_failed else 0
    fail_types = Counter()
    print(f"[collect] task={task_name} target={args_cli.episode_num} resume_from={suc_num} seed={seed}"
          + (f" quota={format_quota(quota)} have={format_quota(tiers_done)} distractors={distractors}"
             if spec else ""))

    def _save_success_bg(snap: dict, ep_idx: int, name: str, ep_seed: int, next_s: int) -> None:
        n = write_episode_snapshot(snap, save_path, name, freq, video=not args_cli.no_video)
        seed_list.append(ep_seed)
        _atomic_write_text(seed_file, " ".join(map(str, seed_list)))
        _atomic_write_text(next_seed_file, str(next_s))
        print(f"\033[92m[collect] episode {ep_idx} saved (seed={ep_seed}, {n} steps)\033[0m", flush=True)

    def _save_failed_bg(snap: dict, name: str, ep_seed: int, meta: dict, next_s: int) -> bool:
        try:
            n = write_episode_snapshot(snap, fail_path, name, freq, video=not args_cli.no_video, meta=meta)
        except Exception as e:
            print(f"[collect] could not save failed seed={ep_seed}: {type(e).__name__}: {e}", flush=True)
            _atomic_write_text(next_seed_file, str(next_s))
            return False
        os.makedirs(fail_path, exist_ok=True)
        with open(os.path.join(fail_path, "fail_info.jsonl"), "a") as fp:
            fp.write(json.dumps({"episode": name, "steps": n, **meta}) + "\n")
        _atomic_write_text(next_seed_file, str(next_s))
        print(f"[collect] failed attempt kept as {task_name}_failed/{name} ({meta['fail_type']}, {n} steps)",
              flush=True)
        return True

    env = create_collect_env(env_cfg, simulation_app, cpu_physics=cpu_physics)
    broken = []
    # 单线程后台落盘(JPEG 压缩 + MP4 编码 + HDF5 写入与下一局物理/规划重叠);队列深度限为 1,避免多占内存
    save_executor = ThreadPoolExecutor(max_workers=1)
    pending_save: Future | None = None
    pending_kind = ""
    try:
        while suc_num < args_cli.episode_num and tries < max_tries:
            tries += 1
            # 失败分类:unstable(布局不稳)/ plan_failed(规划失败)/ expert_error(专家异常)/ check_failed(判定未过)
            reason, fail_type, started = "", "", False
            tier = multi_next(quota, tiers_done) if spec else None
            if spec and tier is None:
                print(f"[collect] every multi quota is full ({format_quota(tiers_done)}); stopping")
                break
            _atomic_write_text(inflight_file, str(seed))
            try:
                layout = get_layout(seed, tier) if spec else get_layout(seed)
                env.reset_with_layout(layout, seed)
                started = True
                start_xyz = {d: env.get_obj_pose(d)[:3] for d in getattr(get_layout, "last", [])}
                play_once(env)
                ok = env.check_success()
                if not ok:
                    fail_type, reason = "check_failed", f"success check failed: {env.failed_checks()}"
                # 多物体:干扰物被碰歪 / 抓起(水平或竖直位移超过 --distractor_tol)的 episode 不要
                moved = {d: env.get_obj_pose(d)[:3] - p for d, p in start_xyz.items()}
                moved = {d: v for d, v in moved.items()
                         if np.linalg.norm(v[:2]) > args_cli.distractor_tol or abs(v[2]) > args_cli.distractor_tol}
                if ok and moved:
                    ok, fail_type = False, "distractor_moved"
                    moved_text = ", ".join(f"{d} {np.round(v, 3).tolist()}" for d, v in moved.items())
                    reason = f"distractor moved: {moved_text}"
            except UnStableError as e:
                ok, fail_type, reason = False, "unstable", f"{type(e).__name__}: {e}"
            except PlanFailError as e:
                ok, fail_type, reason = False, "plan_failed", f"{type(e).__name__}: {e}"
            except Exception as e:
                ok, fail_type, reason = False, "expert_error", f"{type(e).__name__}: {e}"
                traceback.print_exc()

            next_seed = seed + 1
            if ok:
                if pending_save is not None:
                    res = pending_save.result()
                    if pending_kind == "fail" and res:
                        fail_saved += 1
                    pending_save, pending_kind = None, ""
                ep_idx = suc_num
                name = f"episode_{ep_idx:07d}"
                snap = snapshot_episode(env, layout, seed)
                suc_num += 1
                if spec:
                    tiers_done[tier] = tiers_done.get(tier, 0) + 1
                pending_save = save_executor.submit(_save_success_bg, snap, ep_idx, name, seed, next_seed)
                pending_kind = "ok"
            else:
                fail_num += 1
                fail_types[fail_type] += 1
                # 若本次尝试没能通过 reset,env.frames 里还是上一次尝试的帧,所以要检查 started。
                if args_cli.save_fail_video and started and len(env.frames) >= 2:
                    for cam in env.frames[0]["vision"]:
                        path = os.path.join(save_path, "video_fail", f"seed_{seed}_{cam}.mp4")
                        try:
                            write_video(env.frames[:-1], path, freq, camera=cam)
                        except Exception as e:
                            print(f"[collect] could not write fail video {path}: {e}", flush=True)
                print(f"\033[91m[collect] seed={seed} failed: {reason}\033[0m")
                if args_cli.keep_failed and started and fail_type != "unstable" and len(env.frames) >= 2:
                    if pending_save is not None:
                        res = pending_save.result()
                        if pending_kind == "fail" and res:
                            fail_saved += 1
                        pending_save, pending_kind = None, ""
                    name = f"episode_{fail_total:07d}"
                    fail_total += 1
                    meta = {"success": False, "fail_type": fail_type, "fail_reason": reason, "seed": seed}
                    snap = snapshot_episode(env, layout, seed)
                    pending_save = save_executor.submit(_save_failed_bg, snap, name, seed, meta, next_seed)
                    pending_kind = "fail"
                elif pending_save is None:
                    # 没有在途落盘任务时直接写 next_seed.txt;有在途落盘时由后台线程按序写,避免越过未落盘的成功 seed
                    _atomic_write_text(next_seed_file, str(next_seed))
            if pending_save is not None and pending_save.done():
                res = pending_save.result()
                if pending_kind == "fail" and res:
                    fail_saved += 1
                pending_save, pending_kind = None, ""
                _atomic_write_text(next_seed_file, str(next_seed))
            if os.path.exists(inflight_file):
                os.remove(inflight_file)
            seed = next_seed
            # 物理状态坏了(articulation 炸了)就退出,让 collect_data.sh 换新进程续采;不然后面每次 reset 都失败
            broken = env.broken_robots()
            if broken:
                print(
                    f"\033[91m[collect] physics state broken ({', '.join(broken)}); exiting for a fresh process\033[0m"
                )
                break
        if pending_save is not None:
            res = pending_save.result()
            if pending_kind == "fail" and res:
                fail_saved += 1
            pending_save, pending_kind = None, ""
            _atomic_write_text(next_seed_file, str(seed))
    finally:
        save_executor.shutdown(wait=True)
        total_fail_types = dict(prev_fail_types + fail_types)
        info = {
            "success": len(seed_list),
            "fail_this_run": fail_num,
            "tries_this_run": tries,
            "fail_types_this_run": dict(fail_types),
            "fail_total": prev_fail + fail_num,
            "tries_total": prev_tries + tries,
            "fail_types_total": total_fail_types,
        }
        if args_cli.keep_failed:
            info["failed_saved_this_run"] = fail_saved
            info["failed_saved_total"] = len(glob.glob(os.path.join(fail_path, "data", "*.hdf5")))
        _atomic_write_text(info_path, json.dumps(info, indent=2))
    print(
        f"[collect] done: {len(seed_list)}/{args_cli.episode_num} episodes, "
        f"{fail_num} failures in {tries} tries (cumulative {prev_fail + fail_num}/{prev_tries + tries})"
    )
    if broken:
        # 坏掉的物理状态下关 Isaac 可能卡住;结果都已写盘,直接以非 0 退出,collect_data.sh 会换新进程续采
        sys.stdout.flush()
        os._exit(3)
    env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
