#!/usr/bin/env bash
# RoboDojo eval orchestration: same contract as XPolicyLab policy eval.sh.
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

# S3 级联 + LLM-as-policy(GPT_6_Astra 的 L4 inspect):策略默认每 episode 只有 100 次 LLM 调用,
# 每次调用只产出 ~2-3 个动作步;而 S3.x 每条子指令要等 base_step_lim(400)个动作步才切换。
# 100 次调用走不到 400 步,策略会 give_up("LLM call budget exhausted"),看起来像"做完一个任务就停了"。
# 这里给级联变体一个默认预算(只有该策略读这个变量,其他策略忽略;用户显式设置时不覆盖):
#   S3.0-s = 1 条子指令 × 150;
#   S3.0-m = 最多 5 条子指令 × 150 = 750(3 个物体 + 关门/开门 + 启动等收尾步骤,
#            见 heat_bread_microwave 实测的 5 步计划)。
if [[ -z "${L4_INSPECT_MAX_LLM_CALLS:-}" ]]; then
  case "${ROBODOJO_EVAL_VARIANT:-}" in
    S3.0-s) export L4_INSPECT_MAX_LLM_CALLS=150 ;;
    S3.0-m) export L4_INSPECT_MAX_LLM_CALLS=750 ;;
  esac
fi
if [[ -z "${RUA_HARNESS_MAX_TURNS:-}" ]]; then
  case "${ROBODOJO_EVAL_VARIANT:-}" in
    S3.0-s) export RUA_HARNESS_MAX_TURNS=100 ;;
    S3.0-m) export RUA_HARNESS_MAX_TURNS=200 ;;
  esac
fi

policy_server_port="$(bash "${UTILS_DIR}/get_free_port.sh")"
policy_server_ip="localhost"
additional_info="ckpt_name=${ckpt_name},action_type=${action_type}"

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

(
  cd "${policy_dir}"
  exec bash setup_eval_policy_server.sh \
    "${bench_name}" \
    "${task_name}" \
    "${ckpt_name}" \
    "${env_cfg_type}" \
    "${action_type}" \
    "${seed}" \
    "${policy_gpu_id}" \
    "${policy_conda_env}" \
    "${policy_server_port}"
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

echo "[MAIN] eval finished"
