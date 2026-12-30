#!/usr/bin/env bash
# RoboSafeJanus wrapper for starting the GalaxeaVLA policy server without
# modifying the XPolicyLab/ submodule, adding optional GALAXEA_REPLAN_STEPS
# override (default null = full 32-step chunk, matching deploy.yml).
set -euo pipefail

if [[ $# -lt 10 ]]; then
  echo "usage: bash scripts/internal/start_galaxea_policy_server.sh POLICY_DIR BENCH TASK CKPT ENV_CFG ACTION_TYPE SEED POLICY_GPU POLICY_UV_ENV_PATH PORT [HOST]" >&2
  exit 2
fi

SCRIPT_DIR="$(cd "$1" && pwd)"
bench_name=$2
task_name=$3
ckpt_name=$4
env_cfg_type=$5
action_type=$6
seed=$7
policy_gpu_id=$8
policy_uv_env_path=$9
policy_server_port=${10}
policy_server_host=${11:-localhost}

export CUDA_VISIBLE_DEVICES="${policy_gpu_id}"
echo -e "\033[33m[SERVER] GPU=${policy_gpu_id} host=${policy_server_host} port=${policy_server_port}\033[0m"

XPL_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
BENCH_ROOT="$(cd "${XPL_ROOT}/.." && pwd)"
UTILS_DIR="${XPL_ROOT}/utils"
policy_name="$(basename "${SCRIPT_DIR}")"
yaml_file="${SCRIPT_DIR}/deploy.yml"

ADAPTER_DIR="${SCRIPT_DIR}/GalaxeaVLA/xpolicylab_adapter"
# shellcheck source=/dev/null
source "${ADAPTER_DIR}/_artifact_paths.sh"

_resolve_run_root() {
    local root="$1"
    if [[ -f "${root}/dataset_stats.json" || -d "${root}/checkpoints" ]]; then
        echo "${root}"
        return 0
    fi
    local latest=""
    local run_dir
    for run_dir in "${root}"/*/; do
        [[ -d "${run_dir}" ]] || continue
        if [[ -f "${run_dir}/dataset_stats.json" || -d "${run_dir}/checkpoints" ]]; then
            latest="${run_dir%/}"
        fi
    done
    if [[ -n "${latest}" ]]; then
        echo "${latest}"
    else
        echo "${root}"
    fi
}

ckpt_run_id="${GALAXEA_CKPT_RUN_ID:-$(xpolicylab_ckpt_run_id "${bench_name}" "${ckpt_name}" "${env_cfg_type}" "${action_type}" "${seed}")}"

ckpt_path="$(xpolicylab_resolve_ckpt_dir "${SCRIPT_DIR}" "${bench_name}" "${ckpt_name}" \
    "${env_cfg_type}" "${action_type}" "${seed}")"
if [[ ! -d "${ckpt_path}" ]]; then
    echo -e "\033[31m[SERVER] ckpt not found: ${ckpt_path}\033[0m" >&2
    echo -e "\033[31m[SERVER] (eval args: dataset=${bench_name} ckpt_name=${ckpt_name} env=${env_cfg_type} action=${action_type} seed=${seed})\033[0m" >&2
    exit 1
fi
ckpt_path="$(cd "${ckpt_path}" && pwd)"
ckpt_path="$(_resolve_run_root "${ckpt_path}")"
ckpt_path="$(cd "${ckpt_path}" && pwd)"
echo -e "\033[33m[SERVER] ckpt_run_id=${ckpt_run_id}\033[0m"
echo -e "\033[33m[SERVER] ckpt_path=${ckpt_path}\033[0m"

if [[ "${action_type}" != "joint" ]]; then
    echo -e "\033[31m[SERVER] GalaxeaVLA only supports action_type=joint, got '${action_type}'\033[0m" >&2
    exit 1
fi

read -r task_config_name paligemma_path < <(SCRIPT_DIR="${SCRIPT_DIR}" YAML_FILE="${yaml_file}" python3 - <<'PY'
import os
import yaml

script_dir = os.environ["SCRIPT_DIR"]
yaml_file = os.environ["YAML_FILE"]
with open(yaml_file, "r", encoding="utf-8") as f:
    cfg = yaml.safe_load(f) or {}

task_config_name = cfg.get("task_config_name") or "real/g0plus_xpolicylab_finetune"
paligemma_path = (
    cfg.get("paligemma_path")
    or os.environ.get("GALAXEA_PALIGEMMA_PATH")
    or os.path.join(script_dir, "weights/paligemma-3b-pt-224")
)
print(task_config_name, paligemma_path)
PY
)
if [[ "${paligemma_path}" != /* ]]; then
    paligemma_path="${SCRIPT_DIR}/${paligemma_path}"
fi
echo -e "\033[33m[SERVER] task_config_name=${task_config_name}\033[0m"
echo -e "\033[33m[SERVER] paligemma_path=${paligemma_path}\033[0m"

replan_steps="${GALAXEA_REPLAN_STEPS:-null}"
extra_overrides=()
if [[ -n "${replan_steps}" && "${replan_steps}" != "null" && "${replan_steps}" != "None" ]]; then
    extra_overrides+=("replan_steps=${replan_steps}")
    echo -e "\033[33m[SERVER] replan_steps=${replan_steps}\033[0m"
else
    echo -e "\033[33m[SERVER] replan_steps=null (full chunk)\033[0m"
fi

action_dim=$(bash "${UTILS_DIR}/get_action_dim.sh" "${BENCH_ROOT}" "${env_cfg_type}")
echo -e "\033[33m[SERVER] action_dim=${action_dim}\033[0m"

if [[ -z "${policy_uv_env_path}" || "${policy_uv_env_path}" == "null" || "${policy_uv_env_path}" == "uv" ]]; then
    policy_uv_env_path="${SCRIPT_DIR}/GalaxeaVLA"
fi
policy_uv_env_path="$(cd "${policy_uv_env_path}" && pwd)"
VENV_PYTHON="${policy_uv_env_path}/.venv/bin/python"
if [[ ! -x "${VENV_PYTHON}" ]]; then
    echo -e "\033[31m[SERVER] missing uv venv python: ${VENV_PYTHON}\033[0m" >&2
    echo -e "\033[31m[SERVER] Run: cd ${SCRIPT_DIR} && bash install.sh\033[0m" >&2
    exit 1
fi
echo -e "\033[32m[SERVER] using uv venv: ${VENV_PYTHON}\033[0m"

exec env \
    PYTHONWARNINGS=ignore::UserWarning \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="${BENCH_ROOT}:${policy_uv_env_path}/src:${PYTHONPATH:-}" \
    "${VENV_PYTHON}" -u "${XPL_ROOT}/setup_policy_server.py" \
        --config_path "${yaml_file}" \
        --overrides \
            port="${policy_server_port}" \
            host="${policy_server_host}" \
            policy_name="${policy_name}" \
            task_name="${task_name}" \
            bench_name="${bench_name}" \
            env_cfg_type="${env_cfg_type}" \
            seed="${seed}" \
            action_type="${action_type}" \
            action_dim="${action_dim}" \
            ckpt_path="${ckpt_path}" \
            task_config_name="${task_config_name}" \
            paligemma_path="${paligemma_path}" \
            "${extra_overrides[@]}"
