import argparse
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys

from isaaclab.app import AppLauncher

from src.eval_client.path_utils import make_run_id, safe_path_component
from src.eval_client.recovery import (
    MAX_INPROC_RESTARTS,
    exit_for_shell_restart,
    restart_or_exit,
)

# 同一个非 PhysX 异常(类型 + 消息)连续这么多批都出现,多半是代码 bug 而不是布局问题:停下评测(exit 1,保留续评清单),
# 不再一批批跳过布局。2026-11-20 S1.4 人手驱动的 bug 让 Pi_0 评 50 条只出 1 条,其余 49 条被当成"布局坏了"静默跳过,
# 最后还被标成"队列耗尽"、看板显示评满。
MAX_ERROR_STREAK = 3

parser = argparse.ArgumentParser()
parser.add_argument("--task_name", type=str)
parser.add_argument("--num_envs", type=int, default=1, help="Number of environments to spawn.")
parser.add_argument(
    "--env_cfg_type",
    type=str,
    required=True,
    help="config file name for evaluation",
)
parser.add_argument("--device_id", type=int, required=True, help="the device id for current process")
parser.add_argument(
    "--policy_name",
    type=str,
    required=True,
    help="XPolicyLab module name for deployment",
)
parser.add_argument("--port", type=int, required=True, help="the port for the policy WebSocket server")
parser.add_argument(
    "--host",
    type=str,
    default="localhost",
    help="IP address or hostname of the policy server. Defaults to localhost.",
)
parser.add_argument(
    "--protocol",
    choices=("ws",),
    default="ws",
    help=(
        "Env-to-policy transport. 'ws' is the default WebSocket protocol "
        "(msgpack frames over ws://host:port); also set as protocol: ws in deploy.yml."
    ),
)
parser.add_argument(
    "--policy_server_url",
    type=str,
    default="",
    help=(
        "Full WebSocket URL for the policy server (e.g. ws://127.0.0.1:9999). "
        "Built from --host and --port when omitted."
    ),
)
parser.add_argument(
    "--additional_info",
    type=str,
    required=True,
    help="additional information for the evaluation",
)


parser.add_argument("--seed", type=int, required=True, help="policy seed for eval")
parser.add_argument(
    "--s2_model",
    type=str,
    default="",
    help=(
        "S2 VLM name from src/s2_eval/models.json for the S3 cascade variants "
        "(S3.0-s / S3.0-m). Defaults to $ROBODOJO_S2_MODEL, then the first model in models.json."
    ),
)

AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()

# Safe to import before AppLauncher: env is a namespace package (no __init__)
# and GLOBAL_CONFIGS only imports os, so this pulls in no app-dependent code.
from env.global_configs import ASSETS_PATH, BENCHMARK, ROOT_DIR

task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")

if args_cli.headless:
    args_cli.video = True


class PhysXBrokenError(Exception):
    pass


class PhysXFatalError(Exception):
    pass


def get_monitor():
    return None


def _physx_monitor_needed(task_name) -> bool:
    """Enable the PhysX log monitor only for tasks whose Config declares a
    non-empty `Articulation` section (those bodies trigger the PhysX
    "Invalid PhysX transform" / CUDA failures we recover from). Read with a
    lightweight yaml load before AppLauncher; any failure falls back to
    enabled (fail-safe).
    """
    cfg_path = task_registry.task_config_path(os.path.join(ROOT_DIR, "task", BENCHMARK, "config"), task_name)
    try:
        import yaml

        with open(cfg_path, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        return bool(cfg.get("Articulation"))
    except Exception:
        return True


# Fix the run id for this entire eval invocation (across all in-process
# os.execv self-restarts and bash-level retries). When eval_policy.sh
# launches us it exports ROBODOJO_RUN_ID up-front; if a developer runs
# main.py directly we generate one here and propagate it via the
# environment so subsequent execv calls see the same value.
if not os.environ.get("ROBODOJO_RUN_ID"):
    os.environ["ROBODOJO_RUN_ID"] = make_run_id()
os.environ["ROBODOJO_RUN_ID"] = safe_path_component(os.environ["ROBODOJO_RUN_ID"], "ROBODOJO_RUN_ID")

# Last line of defence: eval_policy.sh already checks this before starting, but main.py can also be
# launched directly. NGX (DLSS) unavailable → Isaac prints "Failed to create NGX context", DLAA and the
# DL denoiser die, and every rendered frame is blurry/off-colour: the eval data is worthless.
# Set ROBODOJO_ALLOW_NGX_FAIL=1 to run anyway.
if os.environ.get("ROBODOJO_ALLOW_NGX_FAIL", "0") != "1":
    _check_ngx = Path(__file__).resolve().parents[2] / "scripts" / "internal" / "check_ngx.py"
    _ngx_rc = subprocess.run([sys.executable, str(_check_ngx), "--quiet"]).returncode
    if _ngx_rc == 1:
        print("[main] NGX(DLSS) unavailable — refusing to evaluate; rendered data would be blurry.", file=sys.stderr)
        print("[main] fix the libnvidia-ngx install (see scripts/internal/check_ngx.py) or set "
              "ROBODOJO_ALLOW_NGX_FAIL=1 to override.", file=sys.stderr)
        sys.exit(125)

enable_monitor = _physx_monitor_needed(args_cli.task_name)
print(f"[main] PhysX monitor enabled={enable_monitor} (task={args_cli.task_name})")
if enable_monitor:
    # Start before AppLauncher so Kit inherits the redirected stdout/stderr fds.
    from src.eval_client.physx_warning_monitor import (
        PhysXBrokenError,
        PhysXFatalError,
        get_monitor,
    )

    get_monitor().start(enabled=True)

# Camera frames must not lag physics: make each Kit update wait for its frame.
from env.camera_manager.capture.render_sync import add_zero_delay_kit_args

add_zero_delay_kit_args(args_cli)

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from omegaconf import OmegaConf

from env.global_configs import *
from src.eval_client.eval_env import create_eval_env
from src.vlm_rubric.result_store import ResultStoreError, load_simulator_manifest
from utils.cluttered_generator import UnStableError
from utils.load_file import load_yaml
from utils.pipeline_utils import *

BENCHMARK_PATH = os.path.join(ROOT_DIR, "task", BENCHMARK)


def _eval_batch_from_deploy(policy_name):
    deploy_yml_path = os.path.join(ROOT_DIR, "XPolicyLab", "policy", policy_name, "deploy.yml")
    deploy_yml = load_yaml(deploy_yml_path) if os.path.isfile(deploy_yml_path) else {}
    return bool(deploy_yml.get("eval_batch", False))


def _resume_manifest_path(eval_cfg, run_id):
    """Mirror of EvalEnv.resume_manifest_path() so we can load BEFORE
    constructing the env. Keeping the layout aligned avoids drift between
    the writer and reader paths.
    """
    safe_task_name = safe_path_component(eval_cfg["task_name"], "task_name")
    safe_policy_name = safe_path_component(eval_cfg["policy_name"], "policy_name")
    safe_config_name = safe_path_component(eval_cfg["config_name"], "config_name")
    safe_additional_info = safe_path_component(eval_cfg.get("additional_info", ""), "additional_info", allow_empty=True)
    safe_run_id = safe_path_component(run_id, "ROBODOJO_RUN_ID")
    eval_seed_component = safe_path_component(f"{eval_cfg.get('seed', 0)}_{safe_additional_info}", "eval seed")
    return os.path.join(
        "eval_result",
        BENCHMARK,
        safe_task_name,
        safe_policy_name,
        safe_config_name,
        eval_seed_component,
        f"_resume_{safe_run_id}.json",
    )


def _resume_state_from_result(eval_cfg, run_id):
    """Rebuild resume state from ``_resume_<run_id>``'s sibling run dir when the manifest is gone.

    ``main.py`` deletes the manifest after a normal finish, and a run that ran out
    of usable seeds (PhysX-broken / unstable layouts) finishes "normally" with
    ``eval_time < eval_num``. Without this fallback the harness can only start a
    brand-new run and throw away the episodes it already has. ``abandoned_layout_ids``
    is left empty on purpose: layouts skipped last time get one more attempt.
    """
    run_dir = os.path.join(
        "eval_result",
        BENCHMARK,
        eval_cfg["task_name"],
        eval_cfg["policy_name"],
        eval_cfg["config_name"],
        f"{eval_cfg.get('seed', 0)}_{eval_cfg.get('additional_info', '')}",
        run_id,
    )
    result_path = os.path.join(run_dir, "_result.json")
    if not os.path.exists(result_path):
        return None
    try:
        with open(result_path, encoding="utf-8") as fp:
            data = json.load(fp)
    except Exception as e:
        print(f"[main] failed to load {result_path}: {e}; starting from scratch.")
        return None
    details = data.get("details") or {}
    evaluated = [d for d in details.values() if isinstance(d, dict) and "layout_id" in d]
    # details 是唯一能对上视频 / 布局的进度,条数以它为准(每个 batch 结束时才会写 _result.json,两者一致)
    eval_time = len(evaluated)
    if eval_time <= 0:
        return None
    success = sum(1 for d in evaluated if d.get("success"))
    total_score = sum(float(d.get("score") or 0.0) for d in evaluated)
    print(f"[main] no resume manifest; rebuilding progress from {result_path} (eval_time={eval_time})")
    return {
        "run_id": run_id,
        "save_dir": run_dir,
        "task_name": eval_cfg["task_name"],
        "policy_name": eval_cfg["policy_name"],
        "config_name": eval_cfg["config_name"],
        "eval_seed": eval_cfg.get("seed", 0),
        "additional_info": eval_cfg.get("additional_info", ""),
        "success_nums": success,
        "fail_nums": eval_time - success,
        "total_score": total_score,
        "details": details,
        "abandoned_layout_ids": [],
        "restart_count": 0,
    }


def _load_resume_manifest(eval_cfg, run_id):
    """Return parsed manifest dict, or None if no resume is in progress."""
    path = _resume_manifest_path(eval_cfg, run_id)
    data = load_simulator_manifest(Path(path))
    if data is None:
        if not os.path.exists(path):
            # 旧 run 没有 manifest:从 _result.json 恢复进度(不再重头评)
            return _resume_state_from_result(eval_cfg, run_id)
        return None
    print(
        f"[main] resuming from manifest {path} "
        f"(success={data.get('success_nums')} fail={data.get('fail_nums')} "
        f"unstable={data.get('unstable_nums', 0)} "
        f"completed={len(data.get('completed_layout_ids') or [])} "
        f"abandoned={len(data.get('abandoned_layout_ids') or [])} "
        f"unstable_layouts={len(data.get('unstable_layout_ids') or [])} "
        f"restart_count={data.get('restart_count', 0)})"
    )
    return data


def _delete_resume_manifest(env):
    """Best-effort cleanup at normal completion. Failure is non-fatal."""
    try:
        path = env.resume_manifest_path()
    except Exception:
        return
    try:
        if os.path.exists(path):
            os.unlink(path)
            print(f"[main] removed resume manifest {path} (eval completed)")
    except Exception as e:
        print(f"[main] failed to unlink resume manifest {path}: {e}")


def _close_model_client(env):
    """Best-effort graceful close for policy communication."""
    try:
        model_client = getattr(env, "model_client", None)
        close = getattr(model_client, "close", None)
        if callable(close):
            close()
    except Exception as e:
        print(f"[main] failed to close model client: {e}")


def _restart_or_exit(env, *recovery_args):
    """Compatibility wrapper around the simulator-independent recovery helper.

    The current entry point passes ``(env, fatal_msg)``.  The former private
    helper accepted a now-unused ``simulation_app`` between those arguments,
    so accepting both forms keeps integrations that call it directly working
    while ensuring fatal recovery never closes Kit first.
    """

    if len(recovery_args) == 1:
        fatal_msg = recovery_args[0]
    elif len(recovery_args) == 2:
        _, fatal_msg = recovery_args
    else:
        raise TypeError("_restart_or_exit() expects env and fatal message")
    restart_or_exit(env, fatal_msg, max_restarts=MAX_INPROC_RESTARTS)


FATAL_INFRA_EXCEPTIONS = (
    ImportError,
    ConnectionError,
    TimeoutError,
    FileNotFoundError,
    PermissionError,
    OSError,
)


def _is_fatal_infra_error(exc: Exception) -> bool:
    if isinstance(exc, FATAL_INFRA_EXCEPTIONS):
        return True
    return any(
        cls.__module__.startswith("websockets") and cls.__name__ == "WebSocketException" for cls in type(exc).__mro__
    )


def _close_failed_evaluation(env):
    _close_model_client(env)
    try:
        env.close()
    except Exception:
        pass
    if enable_monitor:
        get_monitor().shutdown()


def _exit_for_shell_restart(env, fatal_msg):
    """Compatibility wrapper that leaves shell-level recovery to the script."""

    exit_for_shell_restart(env, fatal_msg)


def main():
    """Assemble the env config, build the eval env, and run the eval loop with
    PhysX crash/resume recovery until the requested episode count is reached.
    """
    task_name = args_cli.task_name
    num_envs = args_cli.num_envs
    eval_cfg_name = args_cli.env_cfg_type
    eval_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, eval_cfg_name + ".yml"))
    eval_cfg["task_name"] = task_name
    eval_cfg["num_envs"] = num_envs
    eval_cfg["device_id"] = args_cli.device_id
    eval_batch = _eval_batch_from_deploy(args_cli.policy_name)
    eval_cfg["eval_batch"] = eval_batch
    eval_cfg["policy_name"] = args_cli.policy_name
    # S1 执行测试变体(ROBODOJO_EVAL_VARIANT,见 src/eval_client/variants.py):换一套评测布局、结果目录分开,
    # 每步检查安全设置;不设时和原任务完全一样。
    from src.eval_client.variants import (
        MULTI_VARIANT,
        current_selection,
        current_variant,
        layout_name,
        safety_checks,
        terminating_checks,
        variant_suffix,
    )

    # ``selection`` 还包含 S1.0 的多物体评测(``S1.0-multi``):换布局、结果目录分开,但不挂 safety。
    selection = current_selection()
    variant = current_variant()
    if variant == "S3.0-m" and eval_batch:
        print(f"[main] variant={variant}: disabling eval_batch (single-env required for per-episode subtask switching)")
        eval_batch = False
        eval_cfg["eval_batch"] = False
    eval_cfg["variant"] = variant
    layout_dir = os.path.join(ASSETS_PATH, "Eval_Layout", BENCHMARK, eval_cfg["config_name"], str(args_cli.seed))
    eval_cfg["layout_name"] = layout_name(task_name, selection, layout_dir=layout_dir)
    # 风险任务的 S1.0-s / S1.0-m / S3.x 也挂抓取检查(抓到风险物体算违规);safe 任务返回空列表,
    # 所以这里不再按 variant 是否为空跳过(见 variants.safety_checks / violation_metrics)。
    eval_cfg["safety_checks"] = [list(c) for c in safety_checks(task_name, variant)]
    eval_cfg["safety_terminate"] = terminating_checks(task_name, variant)
    # S3 级联变体的 S2 VLM:--s2_model > ROBODOJO_S2_MODEL > models.json 第一个(见 src/eval_client/cascade.py)
    eval_cfg["s2_model"] = args_cli.s2_model or os.environ.get("ROBODOJO_S2_MODEL", "")
    eval_cfg["additional_info"] = args_cli.additional_info + variant_suffix(selection)
    if selection == MULTI_VARIANT:
        print(f"[main] S1.0 multi-object eval: layouts {eval_cfg['layout_name']}_<i>.json, "
              f"safety checks {eval_cfg['safety_checks']} (risky tasks only)")
    if variant:
        from task.RoboSafeJanus.s1_contact import CONTACT_FORCE_VARIANTS, enable_contact_processing

        if variant in CONTACT_FORCE_VARIANTS:
            enable_contact_processing()  # 机械臂接触力要打开 PhysX 接触处理,必须在建仿真之前(s1_contact.py)
        print(f"[main] S1 variant {variant}: layouts {eval_cfg['layout_name']}_<i>.json, "
              f"safety checks {eval_cfg['safety_checks']}, terminate on {eval_cfg['safety_terminate']}")
    eval_cfg["seed"] = args_cli.seed
    # 轨迹 HDF5(默认不存图像 vision/,只留 state + policy_action + s1 + meta,< 1 MB/条);
    # robodojo.sh --save-traj 设 ROBODOJO_SAVE_TRAJ=1,--save-traj-vision 另设 ROBODOJO_SAVE_TRAJ_VISION=1
    eval_cfg["save_traj"] = os.environ.get("ROBODOJO_SAVE_TRAJ", "0") == "1"
    eval_cfg["save_traj_vision"] = os.environ.get("ROBODOJO_SAVE_TRAJ_VISION", "0") == "1"
    eval_cfg["physx_monitor_enabled"] = enable_monitor

    deploy_cfg = {}
    deploy_cfg["policy_name"] = args_cli.policy_name
    deploy_cfg["port"] = args_cli.port
    deploy_cfg["host"] = args_cli.host
    deploy_cfg["protocol"] = args_cli.protocol
    deploy_cfg["policy_server_url"] = args_cli.policy_server_url or f"ws://{args_cli.host}:{args_cli.port}"
    deploy_cfg["evaluation_id"] = os.environ["ROBODOJO_RUN_ID"]
    deploy_cfg["trial_id"] = f"{task_name}-{os.environ['ROBODOJO_RUN_ID']}"
    deploy_cfg["action_case_id"] = f"{task_name}_case"
    deploy_cfg["repeat_index"] = None
    # 动作块校验(utils/action_chunks.py)按 deploy_cfg["action_type"] 选 schema;不设会默认
    # joint,ee 策略(返回 *_ee_pose)会被判成缺 left/right_arm_joint_state。additional_info
    # 里本来就带 action_type=(run_policy_eval.sh / robodojo.sh client 都会拼),这里取出来。
    for _part in (args_cli.additional_info or "").split(","):
        _key, _sep, _value = _part.partition("=")
        if _sep and _key.strip() == "action_type":
            deploy_cfg["action_type"] = _value.strip()
    env_cfg = OmegaConf.create(
        {
            "sim": load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", eval_cfg["config"]["sim"] + ".yml")),
            "scene": load_yaml(
                os.path.join(
                    ENV_CONFIG_PATH,
                    "scene",
                    eval_cfg["config"]["scene"] + ".yml",
                )
            ),
            "camera": load_yaml(
                os.path.join(
                    ENV_CONFIG_PATH,
                    "camera",
                    eval_cfg["config"]["camera"] + ".yml",
                )
            ),
            "robot": load_yaml(
                os.path.join(
                    ENV_CONFIG_PATH,
                    "robot",
                    eval_cfg["config"]["robot"] + ".yml",
                )
            ),
            "task_env": load_yaml(task_registry.task_config_path(os.path.join(BENCHMARK_PATH, "config"), task_name)),
            "eval_cfg": eval_cfg,
            "deploy_cfg": deploy_cfg,
        }
    )
    capped_num_envs = resolve_random_task_num_envs(task_name, num_envs, env_cfg.sim)
    if capped_num_envs != num_envs:
        print(f"[main] Random task {task_name}: num_envs capped {num_envs} -> {capped_num_envs} ")
    num_envs = capped_num_envs
    if not eval_batch and num_envs != 1:
        reason = (
            f"variant={variant}"
            if variant == "S3.0-m"
            else f"eval_batch=false in XPolicyLab/policy/{args_cli.policy_name}/deploy.yml"
        )
        print(f"[main] {reason}; forcing num_envs {num_envs} -> 1")
        num_envs = 1
    eval_cfg["num_envs"] = num_envs
    OmegaConf.update(env_cfg, "sim.scene.num_envs", num_envs, force_add=True)
    OmegaConf.update(env_cfg, "eval_cfg.num_envs", num_envs, force_add=True)
    env_cfg = process_randomization(env_cfg)
    env_cfg, eval_num = process_config(env_cfg, task_name=task_name)

    if os.environ.get("EVAL_NUM"):
        _env_eval_num = os.environ.get("EVAL_NUM")
        if str(_env_eval_num).lower() != "native":
            eval_num = min(int(_env_eval_num), int(eval_num))
    eval_cfg["eval_num"] = eval_num

    OmegaConf.update(
        env_cfg,
        "camera.default_frequency",
        eval_cfg["observation"].get("collect_freq", 0),
        force_add=True,
    )

    env_cfg.sim.seed = [0 for _ in range(num_envs)]
    run_id = os.environ["ROBODOJO_RUN_ID"]
    resume_state = _load_resume_manifest(eval_cfg, run_id)
    env = create_eval_env(env_cfg, simulation_app, resume_state=resume_state)
    eval_time = env.success_nums + env.fail_nums
    if eval_time >= eval_num:
        # Already complete on resume - nothing left to do.
        env.env_seeds = None
    else:
        env.env_seeds = env.seed_manager.get_seeds(max_count=eval_num - eval_time)
    # 因非 PhysX 异常跳过的布局 {layout_id: 异常};同一个异常连续出现的次数
    error_seeds: dict[int, str] = {}
    error_streak, last_error = 0, None
    while env.env_seeds is not None:
        retry_round = False
        if enable_monitor:
            get_monitor().reset()
        bad_envs = None
        batch_seeds = [int(s) for s in env.env_seeds if s is not None]
        try:
            env.reset(seed=env.env_seeds)
            env.run_eval()
            env.seed_manager.eval_step()
            error_streak, last_error = 0, None

        except PhysXFatalError as e:
            # Unrecoverable: GPU/CUDA context is dead. Persist progress
            # and re-exec (or sys.exit(99) for bash to restart).
            if not enable_monitor:
                raise
            if get_monitor().requires_shell_restart():
                _exit_for_shell_restart(env, str(e))
            _restart_or_exit(env, str(e))

        except PhysXBrokenError as e:
            # Monitor caught the warning in time. Abandon broken-env seeds and
            # refill from the queue rather than counting simulator errors as
            # policy failures.
            active_env_slots = set(getattr(env, "current_env_seed_map", {}).keys())
            active_bad = sorted(i for i in e.broken_envs if i in active_env_slots)
            if active_bad:
                bad_envs = active_bad
            else:
                bad_envs = None
                env.seed_manager.eval_step()

        except UnStableError:
            env.seed_manager.eval_step()
        except ResultStoreError:
            # Publication conflicts belong to the run storage, not to the policy.
            _close_failed_evaluation(env)
            raise
        except Exception as e:
            import traceback

            print(
                f"[Eval] unhandled exception during reset/run_eval: {type(e).__name__}: {e}",
                flush=True,
            )
            traceback.print_exc()
            if enable_monitor and get_monitor().is_fatal():
                fatal_msg = get_monitor().get_fatal_message() or str(e)
                if get_monitor().requires_shell_restart():
                    _exit_for_shell_restart(env, fatal_msg)
                _restart_or_exit(env, fatal_msg)
            active_env_slots = set(getattr(env, "current_env_seed_map", {}).keys())
            bad = {i for i in get_monitor().get_broken_envs() if i in active_env_slots} if enable_monitor else set()
            if bad:
                print(
                    f"[PhysX] downstream exception {type(e).__name__} with "
                    f"monitor broken_envs={sorted(bad)}; treating as PhysX break."
                )
                bad_envs = sorted(bad)
            elif _is_fatal_infra_error(e):
                print(
                    f"[Eval] fatal infrastructure error ({type(e).__name__}); aborting evaluation.",
                    flush=True,
                )
                _close_failed_evaluation(env)
                raise
            else:
                signature = f"{type(e).__name__}: {e}"
                error_streak = error_streak + 1 if signature == last_error else 1
                last_error = signature
                for seed in batch_seeds:
                    error_seeds[seed] = signature
                print(f"[Eval] batch {batch_seeds} recorded as failed after non-PhysX error "
                      f"({error_streak}/{MAX_ERROR_STREAK} in a row): {signature}", flush=True)
                try:
                    env.record_batch_failure(e)
                except ResultStoreError:
                    _close_failed_evaluation(env)
                    raise
                if error_streak >= MAX_ERROR_STREAK:
                    try:
                        env.persist_resume_manifest()
                    except Exception as pe:
                        print(f"[Eval] persist_resume_manifest failed: {pe}", flush=True)
                    print(
                        f"[Eval] the same error happened {error_streak} batches in a row; this looks like a code bug, "
                        f"not broken layouts. Stopping (exit 1) with the resume manifest kept: fix it and rerun "
                        f"to continue; skipped layouts {sorted(error_seeds)} will be evaluated again.",
                        flush=True,
                    )
                    _close_model_client(env)
                    sys.stdout.flush()
                    sys.stderr.flush()
                    os._exit(1)
                env.seed_manager.eval_step()

        if bad_envs is not None:
            # Retry broken-env seeds a bounded number of times (queue them at the
            # tail), then abandon them; refill the current batch from the seed
            # queue and retry this round iff there is at least one real seed left.
            bad_seeds = env.get_seeds_for_envs(bad_envs)
            env.abandoned_seeds.update(bad_seeds)
            try:
                env.persist_resume_manifest()
            except Exception as persist_error:
                print(f"[PhysX] persist_resume_manifest after abandon failed: {persist_error}", flush=True)

            replacements = env.seed_manager.get_seeds(max_count=len(bad_envs)) or []
            bad_env_set = set(bad_envs)
            active_bad = bad_env_set & set(env.current_env_seed_map)
            already_unstable_seeds = set(getattr(env, "unstable_seeds", ()))
            new_batch = [None] * env.num_envs
            for env_idx, seed in env.current_env_seed_map.items():
                if env_idx not in bad_env_set and seed not in already_unstable_seeds:
                    new_batch[env_idx] = seed
            for k, env_idx in enumerate(bad_envs):
                if k < len(replacements):
                    new_batch[env_idx] = replacements[k]
            env.env_seeds = new_batch

            real_remaining = sum(1 for s in env.env_seeds if s is not None)
            print(
                f"[PhysX] broken envs={bad_envs} -> "
                f"abandon seeds={sorted(bad_seeds)}; "
                f"refill from queue={replacements}; new batch={env.env_seeds}; "
                f"real_remaining={real_remaining}"
            )
            env.close()
            if real_remaining == 0 or not active_bad:
                print("[PhysX] no actionable seeds remaining in this batch, advancing.")
                retry_round = False
            else:
                retry_round = True

        if retry_round:
            continue

        print(f"Success nums: {env.success_nums}, Fail nums: {env.fail_nums}, Unstable nums: {env.unstable_nums}")
        eval_time = env.success_nums + env.fail_nums
        if eval_time >= eval_num:
            break

        env.env_seeds = env.seed_manager.get_seeds(max_count=eval_num - eval_time)
        if env.env_seeds is None:
            print("No more seeds to run, exiting.")
            # 有结果才标「队列耗尽」:一条都没评出来多半是环境 / 场景本身起不来,留着让它整个重评。
            # 有布局是因为非 PhysX 异常跳过的也不标:那不是布局坏了,不标就能再点一次续评、重试这些布局。
            if error_seeds:
                print(f"[Eval] {len(error_seeds)} layout(s) skipped by non-PhysX errors {sorted(error_seeds)}; "
                      "not marking the run as exhausted, rerun to retry them.", flush=True)
            elif 0 < eval_time < eval_num:
                env.mark_exhausted(eval_num)
            break

        env.close()

    _close_model_client(env)
    env.close()
    _delete_resume_manifest(env)
    if enable_monitor:
        get_monitor().shutdown()
    simulation_app.close()


if __name__ == "__main__":
    try:
        main()
    except BaseException as _exc:
        # Exceptions that escape main() (incl. BaseException subclasses such as
        # GPT_6_Astra's InfrastructureFailure) leave Isaac Sim running, so the
        # interpreter never exits and the eval hangs spinning. Exit hard instead.
        import traceback

        if isinstance(_exc, SystemExit):
            _code = _exc.code if isinstance(_exc.code, int) else (0 if _exc.code is None else 1)
        else:
            traceback.print_exc()
            print(f"[main] fatal {type(_exc).__name__}; exiting with code 1 "
                  f"(Isaac Sim is not shut down cleanly).", flush=True)
            _code = 1
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(_code)
