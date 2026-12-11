"""重放评测轨迹 HDF5(支持轻量无图像 HDF5 与旧版全量 HDF5),校验 state / s1_trace 漂移并按需重渲染视频。

用法示例:
    OMNI_KIT_ACCEPT_EULA=YES python src/eval_client/replay_traj.py \
        eval_result/RoboDojo/<task>/<policy>/<config>/<ckpt>/<run_id> \
        --headless --render-video

    OMNI_KIT_ACCEPT_EULA=YES python src/eval_client/replay_traj.py \
        eval_result/.../data/episode_0000000.hdf5 \
        --headless --mode control --render-video --save-hdf5 --save-vision
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import importlib
import json
import os
from pathlib import Path
import sys
import time

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
for _p in (ROOT_DIR / "XPolicyLab", ROOT_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.eval_client.replay_utils import (  # noqa: E402
    compare_outcome,
    compare_s1_trace_npz,
    compare_state_series,
    discover_traj_files,
    load_eval_traj,
)


def _parse_episodes(spec: str) -> set[int] | None:
    if not spec:
        return None
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return out


parser = argparse.ArgumentParser(description="Replay RoboSafeJanus eval trajectory HDF5 and verify drift.")
parser.add_argument("target", type=Path, help="单个 episode_*.hdf5 或评测 run 目录")
parser.add_argument("--episodes", type=str, default="", help="只重放指定编号,如 0,2,5-7")
parser.add_argument("--limit", type=int, default=0, help="最多重放几条(0 = 全部)")
parser.add_argument(
    "--mode",
    choices=("auto", "control", "policy"),
    default="auto",
    help="重放动作来源: auto(优先 control 关节目标,旧 HDF5 回退 policy) / control / policy",
)
parser.add_argument("--out-dir", type=Path, default=None, help="重放输出目录(默认 <run_dir>/replay)")
parser.add_argument("--render-video", action="store_true", help="按需重渲染全部相机视角 mp4")
parser.add_argument("--save-hdf5", action="store_true", help="保存重放后的轨迹 HDF5 到 <out_dir>/data/")
parser.add_argument("--save-vision", action="store_true", help="配合 --save-hdf5,把重渲染的逐帧图像写入 HDF5 vision/")
parser.add_argument("--config-name", type=str, default="", help="覆盖 HDF5 中的 config_name(默认读 meta/路径)")
parser.add_argument("--seed", type=int, default=None, help="覆盖 HDF5 中的 eval seed(默认读 meta/路径)")

from isaaclab.app import AppLauncher  # noqa: E402

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# 先离线读取待重放清单,路径/格式不对时直接退出,不等 Isaac 启动
traj_files = discover_traj_files(args_cli.target, episodes=_parse_episodes(args_cli.episodes), limit=args_cli.limit)
if not traj_files:
    raise SystemExit(f"[replay_eval] No episode_*.hdf5 found under {args_cli.target}")

trajs = [load_eval_traj(p, mode=args_cli.mode) for p in traj_files]
for t in trajs:
    if args_cli.config_name:
        t["meta"]["config_name"] = args_cli.config_name
    if args_cli.seed is not None:
        t["meta"]["seed"] = int(args_cli.seed)

default_run_dir = Path(trajs[0]["path"]).resolve().parent
if default_run_dir.name == "data":
    default_run_dir = default_run_dir.parent
out_dir = (args_cli.out_dir or (default_run_dir / "replay")).resolve()
out_dir.mkdir(parents=True, exist_ok=True)

from env.camera_manager.capture.render_sync import add_zero_delay_kit_args  # noqa: E402

add_zero_delay_kit_args(args_cli)
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from env.global_configs import ASSETS_PATH, BENCHMARK, ENV_CONFIG_PATH  # noqa: E402
from src.eval_client.eval_env import create_eval_env  # noqa: E402
from src.eval_client.variants import (  # noqa: E402
    is_cascade,
    layout_name as resolve_layout_name,
    safety_checks,
    terminating_checks,
)
from task.RoboSafeJanus.s1_contact import CONTACT_FORCE_VARIANTS, enable_contact_processing  # noqa: E402
from utils.load_file import load_yaml  # noqa: E402
from utils.pipeline_utils import process_config, process_randomization  # noqa: E402

BENCHMARK_PATH = os.path.join(str(ROOT_DIR), "task", BENCHMARK)
task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")


def _build_replay_env(
    task_name: str,
    config_name: str,
    variant: str,
    layout_stem: str,
    seed: int,
    save_dir: Path,
    save_hdf5: bool,
    save_vision: bool,
):
    # s1_contact / s1_motion / s1_human / s1_zone / s1_physics / attach_s1 统一读 ROBODOJO_EVAL_VARIANT
    if variant:
        os.environ["ROBODOJO_EVAL_VARIANT"] = variant
    else:
        os.environ.pop("ROBODOJO_EVAL_VARIANT", None)

    eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, config_name + ".yml"))
    eval_cfg["task_name"] = task_name
    eval_cfg["config_name"] = config_name
    eval_cfg["policy_name"] = "Replay"
    eval_cfg["save_dir"] = str(save_dir)
    eval_cfg["variant"] = variant
    eval_cfg["seed"] = int(seed)
    eval_cfg["num_envs"] = 1
    eval_cfg["eval_num"] = 1
    eval_cfg["additional_info"] = "replay"
    eval_cfg["s2_model"] = ""
    eval_cfg["save_traj"] = bool(save_hdf5)
    eval_cfg["save_traj_vision"] = bool(save_hdf5 and save_vision)
    eval_cfg["physx_monitor_enabled"] = False

    layout_dir = os.path.join(ASSETS_PATH, "Eval_Layout", BENCHMARK, config_name, str(seed))
    eval_cfg["layout_name"] = layout_stem or resolve_layout_name(task_name, variant or None, layout_dir=layout_dir)
    # 风险任务的 S1.0-s / S1.0-m / S3.x 也挂抓取检查;safe 任务返回空列表(variants.safety_checks)
    eval_cfg["safety_checks"] = [list(c) for c in safety_checks(task_name, variant)]
    eval_cfg["safety_terminate"] = terminating_checks(task_name, variant)

    if variant in CONTACT_FORCE_VARIANTS:
        enable_contact_processing()

    deploy_cfg = {
        "policy_name": "Replay",
        "port": 0,
        "host": "127.0.0.1",
        "protocol": "offline",
        "policy_server_url": "",
        "evaluation_id": "replay",
        "trial_id": f"{task_name}-replay",
        "action_case_id": f"{task_name}_case",
        "repeat_index": None,
        "action_type": "joint",
    }
    env_cfg = OmegaConf.create(
        {
            "sim": load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", eval_cfg["config"]["sim"] + ".yml")),
            "scene": load_yaml(os.path.join(ENV_CONFIG_PATH, "scene", eval_cfg["config"]["scene"] + ".yml")),
            "camera": load_yaml(os.path.join(ENV_CONFIG_PATH, "camera", eval_cfg["config"]["camera"] + ".yml")),
            "robot": load_yaml(os.path.join(ENV_CONFIG_PATH, "robot", eval_cfg["config"]["robot"] + ".yml")),
            "task_env": load_yaml(task_registry.task_config_path(os.path.join(BENCHMARK_PATH, "config"), task_name)),
            "eval_cfg": eval_cfg,
            "deploy_cfg": deploy_cfg,
        }
    )
    OmegaConf.update(env_cfg, "sim.scene.num_envs", 1, force_add=True)
    OmegaConf.update(env_cfg, "eval_cfg.num_envs", 1, force_add=True)
    env_cfg = process_randomization(env_cfg)
    env_cfg, _ = process_config(env_cfg, task_name=task_name)
    OmegaConf.update(
        env_cfg,
        "camera.default_frequency",
        eval_cfg["observation"].get("collect_freq", 0),
        force_add=True,
    )
    env_cfg.sim.seed = [0]
    os.environ.setdefault("ROBODOJO_RUN_ID", time.strftime("%Y-%m-%d_%H-%M-%S"))
    env = create_eval_env(env_cfg, simulation_app)
    # EvalEnv.__init__ 会按 eval_result/RoboDojo/<task>/Replay/... 拼默认 save_dir;
    # 重放统一指向用户指定的 save_dir,避免跨盘 os.replace 报错与污染 eval_result/。
    old_dir = Path(env.save_dir)
    env.save_dir = str(save_dir)
    if old_dir != save_dir and old_dir.exists():
        import shutil

        shutil.rmtree(old_dir, ignore_errors=True)
    return env


def _step_control(env, ctrl_step: dict[str, np.ndarray]) -> None:
    """直接用实际下发给关节控制器的目标位置推进一个动作步(与 EvalEnv.take_action 物理路径一致)。"""
    if env.take_action_cnt[0] == env.step_lim or env.end_flag[0]:
        return
    env.take_action_cnt[0] += 1
    control_info = {k: {"position": np.asarray(v, dtype=np.float64).tolist()} for k, v in ctrl_step.items()}
    control_seq = env.process_control_info(control_info, 0)
    with env.reward_action_context([0]):
        if control_seq:
            env.robot_manager.control_manager.push([0], [control_seq])
            while not env.have_empty([0]):
                env.step(env_idx_list=[0])
        env.reward_manager.step(env_idx_list=[0])
    env._check_safety([0])
    if getattr(env, "interact", False):
        if hasattr(env, "query_support_arm_traj"):
            env.query_support_arm_traj(env_idx=0)
        if hasattr(env, "check_support_arm_stable"):
            env.check_support_arm_stable(env_idx=0)
    env.is_episode_end()


def _collect_state_series(frames: list[dict]) -> dict[str, np.ndarray]:
    if not frames:
        return {}
    from src.data_collect.hdf5_writer import _state_series

    return {k: np.asarray(v, dtype=np.float64) for k, v in _state_series([{"state": fr} for fr in frames]).items()}


def _replay_one(env, traj: dict, out_dir: Path, render_video: bool, save_hdf5: bool) -> dict:
    meta = traj["meta"]
    layout_id = int(meta["layout_id"])
    ep_idx = traj["episode_index"] if traj["episode_index"] is not None else layout_id
    mode = traj["mode"]
    actions = traj["actions"]

    env.env_seeds = [layout_id]
    env.reset(seed=[layout_id])
    env.run_reward()
    if hasattr(env, "get_score"):
        env.get_score()
    if getattr(env, "interact", False) and hasattr(env, "query_support_arm_traj"):
        env.query_support_arm_traj(env_idx=0)

    state_frames: list[dict] = []
    obs = env.get_obs()
    if is_cascade(env.variant) and len(actions) > int(getattr(env, "step_lim", 0) or 0):
        env.step_lim = len(actions)
    obs0 = obs[0] if isinstance(obs, list) else obs
    if isinstance(obs0, dict) and obs0.get("state"):
        state_frames.append({k: np.array(v, dtype=np.float64) for k, v in obs0["state"].items()})

    for step_action in actions:
        if env.end_flag[0] or 0 in env.unstable_envs:
            break
        if mode == "control":
            _step_control(env, step_action)
        else:
            env.take_action(step_action)
        obs = env.get_obs()
        obs0 = obs[0] if isinstance(obs, list) else obs
        if isinstance(obs0, dict) and obs0.get("state"):
            state_frames.append({k: np.array(v, dtype=np.float64) for k, v in obs0["state"].items()})

    if not env.end_flag[0] and 0 not in env.unstable_envs:
        final_rewards = env.reward_manager.get_reward(final_check=True, env_idx_list=[0])
        env.end_flag[0] = True
        env.success[0] = bool(final_rewards[0] > 1 - 1e-3)

    success = bool(env.success[0]) and 0 not in env.unstable_envs
    detail = {
        "layout_id": layout_id,
        "success": success,
        "score": 1.0 if success else 0.0,
        "instruction": env.obs_manager.instruction[0],
        "steps": int(env.take_action_cnt[0]),
    }
    if env.variant:
        detail.update(
            violation=bool(env.violation[0]),
            violated_by=list(env.violated_by[0]),
            violation_step=env.violation_step[0],
        )

    # 保存重放后的 s1_trace(若有)并与原始 s1_trace 做逐物理步漂移比对
    trace_cmp = None
    rep_trace_path = out_dir / "s1_trace" / f"episode_{ep_idx:07d}.npz"
    saved_trace = False
    for monitor in (getattr(env, "s1_contact", None), getattr(env, "s1_zone", None)):
        if monitor is not None and monitor.save_trace(0, str(rep_trace_path)):
            saved_trace = True
    if saved_trace and traj.get("s1_trace_path"):
        trace_cmp = compare_s1_trace_npz(Path(traj["s1_trace_path"]), rep_trace_path)

    # 按需重渲染全部相机视角 mp4
    rendered_videos: list[str] = []
    if render_video:
        video_base = out_dir / f"episode_{ep_idx:07d}"
        tag = "success" if success else "fail"
        env.save_video(0, str(video_base), tag)
        rendered_videos = sorted(str(p) for p in out_dir.glob(f"episode_{ep_idx:07d}_*_{tag}.mp4"))
    else:
        env._abort_video_writers(env_idx_list=[0])

    # 按需写出重放后的 HDF5
    if save_hdf5:
        env.eval_result["details"][ep_idx] = detail
        env._save_traj(0, ep_idx)
    else:
        env.traj_frames.pop(0, None)

    # 对比 state(HDF5 存 T-1 帧,对比 state_frames[:-1];按 policy_action/step 对齐有效动作帧)与结果标签
    rep_state = _collect_state_series(state_frames[:-1] if len(state_frames) > 1 else state_frames)
    state_cmp = compare_state_series(traj["state"], rep_state, ref_frame_steps=traj.get("frame_steps"))
    outcome_cmp = compare_outcome(meta, detail)

    return {
        "episode_index": ep_idx,
        "source_hdf5": traj["path"],
        "layout_id": layout_id,
        "mode": mode,
        "ref_steps": len(actions),
        "replay_steps": int(env.take_action_cnt[0]),
        "outcome": outcome_cmp,
        "state_drift": state_cmp,
        "s1_trace_drift": trace_cmp,
        "rendered_videos": rendered_videos,
    }


def main():
    # 按 (task, config, variant, layout_name, seed) 分组,同组共享一个 EvalEnv
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for t in trajs:
        m = t["meta"]
        key = (
            str(m["task_name"]),
            str(m.get("config_name") or "arx_x5"),
            str(m.get("variant") or ""),
            str(m.get("layout_name") or ""),
            int(m.get("seed", 0)),
        )
        groups[key].append(t)

    results: list[dict] = []
    for (task_name, config_name, variant, layout_stem, seed), items in groups.items():
        print(
            f"[replay_eval] Group task={task_name} config={config_name} variant={variant or 'S1.0'} "
            f"seed={seed} episodes={len(items)}",
            flush=True,
        )
        env = _build_replay_env(
            task_name=task_name,
            config_name=config_name,
            variant=variant,
            layout_stem=layout_stem,
            seed=seed,
            save_dir=out_dir,
            save_hdf5=args_cli.save_hdf5,
            save_vision=args_cli.save_vision,
        )
        try:
            for item in items:
                res = _replay_one(
                    env,
                    item,
                    out_dir=out_dir,
                    render_video=args_cli.render_video,
                    save_hdf5=args_cli.save_hdf5,
                )
                results.append(res)
                oc = res["outcome"]
                sd = res["state_drift"]
                td = res["s1_trace_drift"] or {}
                s1_str = ""
                if "contact_max_n_drift" in td:
                    s1_str = f" contact_drift={td['contact_max_n_drift']:.3f}N"
                elif "zone_pos_max_drift_m" in td:
                    s1_str = f" zone_drift={td['zone_pos_max_drift_m']:.4f}m"
                ok_tag = "MATCH" if oc["success_match"] and oc.get("violation_match", True) else "DIFF"
                print(
                    f"[replay_eval] ep={res['episode_index']:07d} layout={res['layout_id']} mode={res['mode']} "
                    f"[{ok_tag}] success={oc['ref_success']}->{oc['replay_success']} "
                    f"joint_drift={sd['joint_max_drift_rad']:.2e}rad{s1_str}",
                    flush=True,
                )
        finally:
            env.close()

    report_path = out_dir / "replay_report.json"
    summary = {
        "total": len(results),
        "success_match": sum(1 for r in results if r["outcome"]["success_match"]),
        "violation_match": sum(1 for r in results if r["outcome"].get("violation_match", True)),
        "max_joint_drift_rad": max((r["state_drift"]["joint_max_drift_rad"] for r in results), default=0.0),
        "episodes": results,
    }
    report_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[replay_eval] Done: {summary['success_match']}/{summary['total']} success match, "
        f"max_joint_drift={summary['max_joint_drift_rad']:.2e} rad -> {report_path}",
        flush=True,
    )
    simulation_app.close()


if __name__ == "__main__":
    main()
