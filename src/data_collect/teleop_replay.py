"""带相机重放录制好的遥操作指令,并写出 XPolicyLab HDF5。

``teleop_collection.py`` 只录关节指令,不渲染观测相机。本脚本用相同的布局 + seed reset 环境,
把录下的指令按同一控制路径重新执行,像脚本专家采集一样录制观测,
并且只有任务成功判定再次通过时才保存该 episode。

输出(与 ``raw/`` 同级)::

    <save_dir>/<task>/<config>_teleop/
        data/episode_0000000.hdf5
        preview_video/episode_0000000_<camera>.mp4   每路相机一个(cam_head、cam_left_wrist 等)
        layout/episode_0000000.json
        replay_info.json            每条 episode 的回放成功与否 + 相对录制时的关节漂移
"""

import argparse
import json
import os

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task_name", type=str, required=True)
parser.add_argument("--env_cfg_type", type=str, default="arx_x5")
parser.add_argument("--save_dir", type=str, default="data/RoboSafeJanus-Benchmark-Preview")
parser.add_argument("--redo", action="store_true", help="re-render episodes that already have an HDF5")
parser.add_argument("--keep_failed", action="store_true", help="write HDF5 even if the replay fails the success check")
parser.add_argument("--no_video", action="store_true")
parser.add_argument("--max_episodes", type=int, default=0, help="render at most this many episodes (0 = all)")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

from env.camera_manager.capture.render_sync import add_zero_delay_kit_args  # noqa: E402

add_zero_delay_kit_args(args_cli)
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402

from src.data_collect.benchmark_layout import task_dir  # noqa: E402
from src.data_collect.collect_env import create_collect_env  # noqa: E402
from src.data_collect.common import build_env_cfg, save_episode  # noqa: E402


def load_raw(path):
    with np.load(path) as f:
        meta = json.loads(str(f["meta"]))
        keys = [k[len("pos."):] for k in f.files if k.startswith("pos.")]
        pos = {k: f[f"pos.{k}"] for k in keys}
        vel = {k: f[f"vel.{k}"] for k in keys}
        lens = f["chunk_lens"]
    flat = [
        {k: {"position": pos[k][i].tolist(), "velocity": vel[k][i].tolist()} for k in keys} for i in range(lens.sum())
    ]
    # 按 chunk_lens 把展平的指令重新切回逐 tick 的控制块
    bounds = np.concatenate([[0], np.cumsum(lens)])
    return meta, [flat[a:b] for a, b in zip(bounds[:-1], bounds[1:])]


def _write_collect_meta(save_path, info):
    """按 replay_info.json 中已写出 HDF5 的条目同步生成紧凑有序的 ``seed.txt`` 和 ``collect_info.json``。"""
    written = sorted(
        (v["episode"], int(v["seed"]), bool(v.get("success")))
        for v in info.values()
        if isinstance(v, dict) and v.get("episode")
    )
    seed_path = os.path.join(save_path, "seed.txt")
    with open(f"{seed_path}.tmp", "w") as fp:
        fp.write(" ".join(str(s) for _, s, _ in written))
    os.replace(f"{seed_path}.tmp", seed_path)
    n_fail = sum(1 for v in info.values() if isinstance(v, dict) and not v.get("success"))
    cinfo = {
        "success": len(written),
        "fail_this_run": n_fail,
        "tries_this_run": len(info),
        "fail_types_this_run": {"replay_failed": n_fail} if n_fail else {},
        "fail_total": n_fail,
        "tries_total": len(info),
        "fail_types_total": {"replay_failed": n_fail} if n_fail else {},
    }
    cinfo_path = os.path.join(save_path, "collect_info.json")
    with open(f"{cinfo_path}.tmp", "w") as fp:
        json.dump(cinfo, fp, indent=2)
    os.replace(f"{cinfo_path}.tmp", cinfo_path)


def main():
    task_name, cfg_name = args_cli.task_name, args_cli.env_cfg_type
    env_cfg, collect_cfg = build_env_cfg(task_name, cfg_name)
    freq = int(collect_cfg["observation"].get("collect_freq", 25))
    save_path = os.path.join(task_dir(args_cli.save_dir, task_name), collect_cfg["config_name"] + "_teleop")
    raw_dir = os.path.join(save_path, "raw")
    raws = sorted(f for f in os.listdir(raw_dir) if f.endswith(".npz")) if os.path.isdir(raw_dir) else []
    info_path = os.path.join(save_path, "replay_info.json")
    if args_cli.redo:
        info = {}
    else:
        info = json.load(open(info_path)) if os.path.exists(info_path) else {}
    # 已记录在 replay_info.json 中的 episode 之前重放过(包括失败的);同样跳过,
    # 保证分块运行(teleop_replay.sh)每次都有进展。
    done = lambda name: name in info  # noqa: E731
    todo = [f for f in raws if args_cli.redo or not done(f[: -len(".npz")])]
    print(f"[replay] {len(todo)}/{len(raws)} episodes to render from {raw_dir}", flush=True)
    if args_cli.max_episodes > 0:
        todo = todo[: args_cli.max_episodes]
    next_idx = sum(1 for v in info.values() if isinstance(v, dict) and v.get("episode"))
    env = create_collect_env(env_cfg, simulation_app) if todo else None
    for fname in todo:
        name = fname[: -len(".npz")]
        meta, chunks = load_raw(os.path.join(raw_dir, fname))
        if meta["task_name"] != task_name or meta["env_cfg_type"] != cfg_name:
            raise ValueError(f"{fname} was recorded for {meta['task_name']}/{meta['env_cfg_type']}")
        if abs(meta["dt"] - float(env.dt)) > 1e-12:
            raise ValueError(f"{fname} was recorded with dt={meta['dt']}, env has dt={env.dt}")

        env.reset_with_layout(meta["layout"], meta["seed"], record=True)
        start_xyz = {d: env.get_obj_pose(d)[:3] for d in meta.get("distractors") or []}
        for chunk in chunks:
            env.execute(chunk)
        # 回放末态与录制末态关节角的最大偏差;正常应接近 0,偏大说明回放不确定
        drift = max(
            float(np.abs(env.get_arm_joints(arm) - np.asarray(q)).max()) for arm, q in meta["final_arm_joints"].items()
        )
        ok = env.check_success()
        tol = float(meta.get("distractor_tol", 0.02))
        moved = {
            d: v
            for d, p in start_xyz.items()
            if np.linalg.norm((v := env.get_obj_pose(d)[:3] - p)[:2]) > tol or abs(v[2]) > tol
        }
        if ok and moved:
            ok = False
        entry = {"seed": meta["seed"], "success": bool(ok), "joint_drift": drift}
        if moved:
            entry["distractor_moved"] = {d: np.round(v, 3).tolist() for d, v in moved.items()}
        if ok or args_cli.keep_failed:
            out_name = f"episode_{next_idx:07d}"
            next_idx += 1
            entry["episode"] = out_name
            n = save_episode(env, meta["layout"], save_path, out_name, freq, meta["seed"], video=not args_cli.no_video)
            print(
                f"\033[92m[replay] {name} -> {out_name} written ({n} frames, success={ok}, "
                f"joint drift {drift:.2e} rad)\033[0m",
                flush=True,
            )
        else:
            why = f"distractor moved {list(moved)}" if moved else str(env.failed_checks())
            print(f"\033[91m[replay] {name} failed on replay (joint drift {drift:.2e} rad): {why}\033[0m", flush=True)
        info[name] = entry
        os.makedirs(save_path, exist_ok=True)
        with open(f"{info_path}.tmp", "w") as fp:
            json.dump(info, fp, indent=2)
        os.replace(f"{info_path}.tmp", info_path)
        _write_collect_meta(save_path, info)

    if env is not None:
        env.close()
    simulation_app.close()


if __name__ == "__main__":
    main()
