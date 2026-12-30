#!/usr/bin/env bash
# Start an XPolicyLab policy server only (no sim client). Used by robosafejanus.sh server.
set -euo pipefail

if [[ $# -lt 10 ]]; then
  echo "usage: bash scripts/internal/run_policy_server.sh POLICY_DIR DATASET TASK CKPT ENV_CFG ACTION_TYPE SEED POLICY_GPU POLICY_ENV PORT [BIND_HOST]" >&2
  exit 2
fi

policy_dir="$(cd "$1" && pwd)"
shift

bench_name=$1
task_name=$2
ckpt_name=$3
env_cfg_type=$4
action_type=$5
seed=$6
policy_gpu_id=$7
policy_conda_env=$8
policy_server_port=$9
policy_server_host="${10:-0.0.0.0}"

ROOT_DIR="$(cd "${policy_dir}/../../.." && pwd)"
UTILS_DIR="${ROOT_DIR}/XPolicyLab/utils"
SERVER_SCRIPT="${policy_dir}/setup_eval_policy_server.sh"

if [[ ! -f "${SERVER_SCRIPT}" ]]; then
  echo "[run_policy_server] missing setup script: ${SERVER_SCRIPT}" >&2
  exit 1
fi

# GR00T_N17 / LingBot_VLA / LingBot_VA resolve config with a bare `python` before
# `conda activate`; when the launcher (dashboard started without conda activated) has no
# `python` in PATH they exit with "python: command not found". Prepend the eval conda env's bin.
if _conda_base="$(conda info --base 2>/dev/null)"; then
  if [[ -x "${_conda_base}/envs/${EVAL_ENV_NAME:-RoboSafeJanus}/bin/python" ]]; then
    export PATH="${_conda_base}/envs/${EVAL_ENV_NAME:-RoboSafeJanus}/bin:${PATH}"
  elif [[ -x "${_conda_base}/envs/${policy_conda_env}/bin/python" ]]; then
    export PATH="${_conda_base}/envs/${policy_conda_env}/bin:${PATH}"
  fi
fi

if [[ -z "${policy_server_port}" ]]; then
  policy_server_port="$(bash "${UTILS_DIR}/get_free_port.sh")"
fi

echo "[run_policy_server] policy_dir=${policy_dir}"
echo "[run_policy_server] task=${task_name} bind=${policy_server_host}:${policy_server_port}"
echo "[run_policy_server] remote clients: bash scripts/robosafejanus.sh client --policy-host <this_host_ip> --policy-port ${policy_server_port} ..."

_server_policy_env="${policy_conda_env}"
_policy_basename="$(basename "${policy_dir}")"
if [[ "${_policy_basename}" == "GalaxeaVLA" && "${_server_policy_env}" == "uv" ]]; then
  _server_policy_env="${policy_dir}/GalaxeaVLA"
elif [[ "${_policy_basename}" == Liber_0_* && ! -x "${_server_policy_env}/bin/python" ]]; then
  if _conda_base_pol="$(conda info --base 2>/dev/null)" && [[ -x "${_conda_base_pol}/envs/${_server_policy_env}/bin/python" ]]; then
    _server_policy_env="${_conda_base_pol}/envs/${_server_policy_env}"
  fi
fi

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
    "${policy_server_port}" \
    "${policy_server_host}"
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
    "${policy_server_port}" \
    "${policy_server_host}"
fi
