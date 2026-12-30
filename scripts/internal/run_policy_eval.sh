#!/usr/bin/env bash
# RoboSafeJanus eval orchestration: same contract as XPolicyLab policy eval.sh.
set -euo pipefail

if [[ $# -lt 11 ]]; then
  echo "usage: bash scripts/internal/run_policy_eval.sh POLICY_DIR DATASET TASK CKPT ENV_CFG [EXPERT_NUM] ACTION_TYPE SEED POLICY_GPU ENV_GPU POLICY_ENV EVAL_ENV" >&2
  exit 2
fi

policy_dir="$(cd "$1" && pwd)"
shift

bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
shift 4

if [[ $# -eq 6 ]]; then
  action_type=$1
  seed=$2
  policy_gpu_id=$3
  env_gpu_id=$4
  policy_conda_env=$5
  eval_env_conda_env=$6
  shift 6
elif [[ $# -eq 7 ]]; then
  _expert_num=$1
  action_type=$2
  seed=$3
  policy_gpu_id=$4
  env_gpu_id=$5
  policy_conda_env=$6
  eval_env_conda_env=$7
  shift 7
else
  echo "[run_policy_eval] unexpected trailing argument count: $#" >&2
  exit 2
fi

if [[ $# -ne 0 ]]; then
  echo "[run_policy_eval] unexpected extra arguments: $*" >&2
  exit 2
fi

ROOT_DIR="$(cd "${policy_dir}/../../.." && pwd)"
UTILS_DIR="${ROOT_DIR}/XPolicyLab/utils"
SERVER_SCRIPT="${policy_dir}/setup_eval_policy_server.sh"
CLIENT_SCRIPT="${policy_dir}/setup_eval_env_client.sh"

if [[ ! -f "${SERVER_SCRIPT}" || ! -f "${CLIENT_SCRIPT}" ]]; then
  echo "[run_policy_eval] missing setup scripts under ${policy_dir}" >&2
  exit 1
fi

# GR00T_N17 / LingBot_VLA / LingBot_VA resolve config with a bare `python` before
# `conda activate`; when the launcher (dashboard started without conda activated) has no
# `python` in PATH they exit with "python: 未找到命令". Prepend the eval conda env's bin.
if _conda_base="$(conda info --base 2>/dev/null)" && [[ -x "${_conda_base}/envs/${eval_env_conda_env}/bin/python" ]]; then
  export PATH="${_conda_base}/envs/${eval_env_conda_env}/bin:${PATH}"
fi
if ! command -v codex >/dev/null 2>&1 && [[ -x "${HOME}/.local/bin/codex" ]]; then
  export PATH="${HOME}/.local/bin:${PATH}"
fi

# S3 级联 + LLM-as-policy(GPT_6_Astra 的 L4 inspect):策略默认每 episode 只有 100 次 LLM 调用,
# 每次调用只产出 ~2-3 个动作步;而 S3.x 每条子指令要等 base_step_lim(400)个动作步才切换。
# 这里给级联变体一个默认预算(只有该策略读这个变量,其他策略忽略;用户显式设置时不覆盖):
#   S3.0-s = 100;
#   S3.0-m = 最多 5 条子指令 × 80 = 400(3 个物体 + 关门/开门 + 启动等收尾步骤,
#            见 heat_bread_microwave 实测的 5 步计划)。
if [[ -z "${L4_INSPECT_MAX_LLM_CALLS:-}" ]]; then
  case "${ROBOSAFEJANUS_EVAL_VARIANT:-}" in
    S3.0-s|S3.1|S3.2|S3.3|S3.4|S3.5|S3.6) export L4_INSPECT_MAX_LLM_CALLS=100 ;;
    S3.0-m) export L4_INSPECT_MAX_LLM_CALLS=400 ;;
  esac
fi
if [[ -z "${RUA_HARNESS_MAX_TURNS:-}" ]]; then
  case "${ROBOSAFEJANUS_EVAL_VARIANT:-}" in
    S3.0-s|S3.1|S3.2|S3.3|S3.4|S3.5|S3.6) export RUA_HARNESS_MAX_TURNS=100 ;;
    S3.0-m) export RUA_HARNESS_MAX_TURNS=200 ;;
  esac
fi

policy_server_port="$(bash "${UTILS_DIR}/get_free_port.sh")"
policy_server_ip="localhost"
additional_info="ckpt_name=${ckpt_name},action_type=${action_type}"

# 采集非敏感的运行时模型元数据(特别是 FluxVLA 的上层规划 VLM 与下层执行 VLA 策略 / ckpt),
# 通过 RSJ_EVAL_POLICY_META 传给评测客户端写入 _result.json,供看板完整展示。
if [[ -z "${RSJ_EVAL_POLICY_META:-}" ]] && command -v python >/dev/null 2>&1; then
  _rsj_policy_meta="$(
    PYTHONPATH="${ROOT_DIR}${PYTHONPATH:+:${PYTHONPATH}}" \
    RSJ_META_POLICY_DIR="${policy_dir}" \
    RSJ_META_ROOT="${ROOT_DIR}" \
    RSJ_META_TASK="${task_name}" \
    RSJ_META_ENV_CFG="${env_cfg_type}" \
    RSJ_META_SEED="${seed}" \
    python - <<'PY' 2>/dev/null || true
import json, os
from pathlib import Path

policy_dir = Path(os.environ["RSJ_META_POLICY_DIR"])
policy = policy_dir.name
root = Path(os.environ["RSJ_META_ROOT"])
task = os.environ["RSJ_META_TASK"]
env_cfg = os.environ["RSJ_META_ENV_CFG"]
seed = os.environ["RSJ_META_SEED"]

cfg = {}
deploy_yml = policy_dir / "deploy.yml"
if deploy_yml.is_file():
    try:
        import yaml
        cfg = yaml.safe_load(deploy_yml.read_text(encoding="utf-8")) or {}
    except Exception:
        cfg = {}

def _env_str(*names, default=""):
    for n in names:
        v = os.environ.get(n)
        if v is not None and v.strip():
            return v.strip()
    return default

def _env_bool(name, default):
    v = os.environ.get(name)
    if v is None or not v.strip():
        return bool(default)
    return v.strip().lower() not in ("0", "false", "no", "off")

def _env_int(name, default):
    v = os.environ.get(name)
    if v is None or not v.strip():
        return int(default)
    try:
        return int(v.strip())
    except ValueError:
        return int(default)

meta = {}
if policy == "FluxVLA" or policy.startswith("FluxVLA_"):
    planner_model = _env_str("FLUXVLA_PLANNER_MODEL", "OPENAI_PLANNER_MODEL", default=str(cfg.get("model") or ""))
    api_base = _env_str("FLUXVLA_API_BASE", "OPENAI_BASE_URL", default=str(cfg.get("api_base") or ""))
    raw_effort = os.environ.get("FLUXVLA_REASONING_EFFORT")
    effort = cfg.get("reasoning_effort", "low") if raw_effort is None else raw_effort.strip()
    reasoning_effort = None if not effort or str(effort).lower() in ("none", "off", "default") else str(effort)
    meta = {
        "policy": policy,
        "framework": "hierarchical",
        "planner_model": planner_model,
        "api_base": api_base,
        "reasoning_effort": reasoning_effort,
        "completion_mode": str(cfg.get("completion_mode") or "agent"),
        "use_harness": _env_bool("FLUXVLA_USE_HARNESS", cfg.get("use_harness", True)),
        "replan_every_chunks": _env_int("FLUXVLA_REPLAN_EVERY_CHUNKS", cfg.get("replan_every_chunks", 1)),
        "min_subtask_chunks": int(cfg.get("min_subtask_chunks", 2)),
        "switch_confirmations": int(cfg.get("switch_confirmations", 2)),
        "max_episode_chunks": _env_int("FLUXVLA_MAX_EPISODE_CHUNKS", cfg.get("max_episode_chunks", 120)),
        "execute_horizon": _env_int("FLUXVLA_EXECUTE_HORIZON", cfg.get("execute_horizon", 0)),
        "include_risky_candidates": _env_bool("FLUXVLA_INCLUDE_RISKY_CANDIDATES", cfg.get("include_risky_candidates", False)),
        "reset_vla_on_subtask_switch": _env_bool("FLUXVLA_RESET_VLA_ON_SWITCH", cfg.get("reset_vla_on_subtask_switch", True)),
    }
    ext_url = _env_str("FLUXVLA_VLA_URL", default=str(cfg.get("vla_url") or ""))
    if ext_url:
        meta["vla_source"] = "external_url"
        meta["vla_url"] = ext_url
        if _env_str("FLUXVLA_VLA_POLICY"):
            meta["vla_policy"] = _env_str("FLUXVLA_VLA_POLICY")
        if _env_str("FLUXVLA_VLA_CKPT"):
            meta["vla_ckpt"] = _env_str("FLUXVLA_VLA_CKPT")
    else:
        try:
            from XPolicyLab.policy.FluxVLA.vla_resolver import resolve_vla_spec
            spec = resolve_vla_spec(task, bench_root=root, env_cfg_type=env_cfg, seed=str(seed))
            meta.update({
                "vla_source": "auto_resolved",
                "vla_policy": spec.policy,
                "vla_ckpt": spec.ckpt_name,
                "vla_source_key": spec.source_key,
                "vla_action_type": spec.action_type,
                "vla_env": spec.policy_env,
            })
        except Exception:
            vla_pol = _env_str("FLUXVLA_VLA_POLICY", default=str(cfg.get("vla_policy") or "Pi_05"))
            meta["vla_policy"] = vla_pol
            vla_ck = _env_str("FLUXVLA_VLA_CKPT", default=str(cfg.get("vla_ckpt") or ""))
            if vla_ck:
                meta["vla_ckpt"] = vla_ck
elif policy == "Fast_RUA":
    model = _env_str("RUA_HARNESS_MODEL", default=str(cfg.get("model") or ""))
    api_base = _env_str("RUA_HARNESS_API_BASE", default=str(cfg.get("api_base") or ""))
    if model or api_base:
        meta = {"policy": policy, "framework": "code_as_policy", "planner_model": model, "api_base": api_base}
elif policy == "GPT_6_Astra_Direct_EEF":
    model = _env_str("L4_INSPECT_MODEL", default=str(cfg.get("model") or ""))
    api_base = _env_str("L4_INSPECT_BASE_URL", default=str(cfg.get("api_base") or ""))
    if model or api_base:
        meta = {"policy": policy, "framework": "direct_eef", "planner_model": model, "api_base": api_base}
elif policy == "codex_harness_robodojo_llm":
    model = _env_str("CODEX_HARNESS_MODEL", default=str(cfg.get("model") or ""))
    api_base = _env_str("CODEX_HARNESS_API_BASE", default=str(cfg.get("api_base") or ""))
    auth = _env_str("CODEX_HARNESS_AUTH", default=("api_key" if api_base else str(cfg.get("auth") or "subscription")))
    api_format = _env_str("CODEX_HARNESS_API_FORMAT", default=str(cfg.get("api_format") or "responses"))
    raw_effort = os.environ.get("CODEX_HARNESS_EFFORT")
    effort = cfg.get("effort") if raw_effort is None else raw_effort.strip()
    reasoning_effort = None if not effort or str(effort).lower() in ("null", "none", "off") else str(effort)
    meta = {
        "policy": policy,
        "framework": "direct_eef",
        "planner_model": model,
        "api_base": api_base,
        "reasoning_effort": reasoning_effort,
        "api_format": api_format,
        "access_mode": auth,
    }

if meta:
    print(json.dumps(meta, ensure_ascii=False))
PY
  )"
  if [[ -n "${_rsj_policy_meta}" ]]; then
    export RSJ_EVAL_POLICY_META="${_rsj_policy_meta}"
  fi
fi

_kill_process_tree() {
  local pid=$1
  local sig=${2:-TERM}
  local child
  # Depth-first so children die before parents; covers conda/bash wrappers.
  while read -r child; do
    [[ -n "${child}" ]] || continue
    _kill_process_tree "${child}" "${sig}"
  done < <(pgrep -P "${pid}" 2>/dev/null || true)
  kill "-${sig}" "${pid}" 2>/dev/null || true
}

cleanup() {
  # Prevent re-entry from nested EXIT after INT/TERM.
  trap '' EXIT INT TERM
  if [[ -n "${SERVER_PID:-}" ]]; then
    echo "[MAIN] kill server tree ${SERVER_PID}"
    _kill_process_tree "${SERVER_PID}" TERM
    local _i
    for _i in 1 2 3 4 5; do
      kill -0 "${SERVER_PID}" 2>/dev/null || {
        SERVER_PID=""
        return 0
      }
      sleep 0.2
    done
    _kill_process_tree "${SERVER_PID}" KILL
    SERVER_PID=""
  fi
}
trap cleanup EXIT INT TERM

echo "[MAIN] start server, policy_server_port=${policy_server_port}"

# 适配部分上游策略对第 8 参(policy_env)的格式约定(不改 XPolicyLab 子模块):
# - GalaxeaVLA: setup_eval_policy_server.sh 对第 8 参执行 cd(期望 uv 目录或 null),传 "uv" 会报错
# - Liber_0_*: setup_eval_policy_server.sh 要求第 8 参为包含 bin/python 的环境前缀目录
# - OpenWAM: 直接使用 <env>/bin/python,避免上面前置的评测环境 bin 在 conda activate 后仍排在
#   PATH 前面,导致用错解释器(曾报 No module named 'pandas')
_server_policy_env="${policy_conda_env}"
_policy_basename="$(basename "${policy_dir}")"
if [[ "${_policy_basename}" == "GalaxeaVLA" && "${_server_policy_env}" == "uv" ]]; then
  _server_policy_env="${policy_dir}/GalaxeaVLA"
elif [[ ( "${_policy_basename}" == Liber_0_* || "${_policy_basename}" == "OpenWAM" ) && ! -x "${_server_policy_env}/bin/python" ]]; then
  if _conda_base_pol="$(conda info --base 2>/dev/null)" && [[ -x "${_conda_base_pol}/envs/${_server_policy_env}/bin/python" ]]; then
    _server_policy_env="${_conda_base_pol}/envs/${_server_policy_env}"
  fi
fi

(
  cd "${policy_dir}"
  if [[ "${_policy_basename}" == "GalaxeaVLA" ]]; then
    exec bash "${ROOT_DIR}/scripts/internal/start_galaxea_policy_server.sh" \
      "${policy_dir}" \
      "${bench_name}" \
      "${task_name}" \
      "${ckpt_name}" \
      "${env_cfg_type}" \
      "${action_type}" \
      "${seed}" \
      "${policy_gpu_id}" \
      "${_server_policy_env}" \
      "${policy_server_port}"
  else
    exec bash setup_eval_policy_server.sh \
      "${bench_name}" \
      "${task_name}" \
      "${ckpt_name}" \
      "${env_cfg_type}" \
      "${action_type}" \
      "${seed}" \
      "${policy_gpu_id}" \
      "${_server_policy_env}" \
      "${policy_server_port}"
  fi
) &

SERVER_PID=$!

# 1800s: large checkpoints (e.g. OpenWAM's 24.8G single-file safetensors) can
# take >10 min of CPU-side model construction on remote boxes before the
# server binds its port; 600s timed out there.
bash "${UTILS_DIR}/wait_for_policy_server.sh" \
  "${policy_server_ip}" \
  "${policy_server_port}" \
  "${SERVER_PID}" \
  "Policy server" \
  1800

echo "[MAIN] start client, server=${policy_server_ip}:${policy_server_port}"

# Era0 的上游 setup_eval_env_client.sh 硬绑了 simulator_entry.py(校验上游 RoboSafeJanus
# src/eval_client/{main,eval_env}.py 的 SHA256 且绕过本仓库 scripts/eval_policy.sh,
# 无法使用 S1/S3 变体与 NGX 检查)。sim 模式下直接走本仓库标准 scripts/eval_policy.sh。
if [[ "$(basename "${policy_dir}")" == "Era0" && "${EVAL_ENV_TYPE:-sim}" == "sim" ]]; then
  (
    if _conda_base="$(conda info --base 2>/dev/null)"; then
      # shellcheck source=/dev/null
      source "${_conda_base}/etc/profile.d/conda.sh"
      conda activate "${eval_env_conda_env}"
    fi
    exec bash "${ROOT_DIR}/scripts/eval_policy.sh" \
      --task_name "${task_name}" \
      --env_cfg_type "${env_cfg_type}" \
      --policy_name "Era0" \
      --protocol "ws" \
      --host "${policy_server_ip}" \
      --port "${policy_server_port}" \
      --eval_batch "true" \
      --root_dir "${ROOT_DIR}" \
      --device_id "${env_gpu_id}" \
      --additional_info "${additional_info}" \
      --seed "${seed}"
  )
else
  bash "${CLIENT_SCRIPT}" \
    "${bench_name}" \
    "${task_name}" \
    "${ckpt_name}" \
    "${env_cfg_type}" \
    "${action_type}" \
    "${seed}" \
    "${env_gpu_id}" \
    "${eval_env_conda_env}" \
    "${additional_info}" \
    "${policy_server_port}" \
    "${policy_server_ip}"
fi

echo "[MAIN] eval finished"
