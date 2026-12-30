#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# S1 执行测试变体:src/eval_client/main.py 读 ROBOSAFEJANUS_EVAL_VARIANT(见 src/eval_client/variants.py)
set_eval_variant() {
  local value="$1" who="$2"
  if [[ -z "${value}" || "${value}" == "S1.0-s" ]]; then
    unset ROBOSAFEJANUS_EVAL_VARIANT
    return 0
  fi
  if [[ ! "${value}" =~ ^(S1\.0-m|S1\.[1-5]|S3\.0-[sm]|S3\.[1-6])$ ]]; then
    echo "[${who}] --variant must be S1.0-s / S1.0-m / S1.1 … S1.5 / S3.0-s / S3.0-m / S3.1 … S3.6, got: ${value}" >&2
    exit 2
  fi
  export ROBOSAFEJANUS_EVAL_VARIANT="${value}"
}

# 名字规则和 scripts/internal/group_jobs.py 的 s3_policy_framework 保持一致
is_direct_s3_policy() {
  local name="${1:-}"
  case "${name}" in
    *Direct_EEF*|*DirectEEF*|PEAR|PEAR_*|codex_harness*|*Code_as_Policy*|*CodeAsPolicy*|CaP|CaP_*|Fast_RUA|Fast-RUA|FastRUA|FluxVLA|FluxVLA_*|*Hierarchical*) return 0 ;;
  esac
  return 1
}

# S3.0-s / S3.0-m / S3.1–S3.6 支持自包含 Agent / 分层方案(Direct EEF / Code as Policy / Hierarchical),不套外部高层规划器
require_s3_agent_policy() {
  local who="$1" policy_name="${2:-}"
  if [[ "${ROBOSAFEJANUS_EVAL_VARIANT:-}" =~ ^(S3\.0-[sm]|S3\.[1-6])$ ]]; then
    is_direct_s3_policy "${policy_name}" && return 0
    echo "[${who}] --variant ${ROBOSAFEJANUS_EVAL_VARIANT} only supports Direct EEF / Code as Policy / Hierarchical agents (got ${policy_name:-?})" >&2
    exit 2
  fi
}

usage() {
  cat <<'EOF'
Usage: bash scripts/robosafejanus.sh <command> [options]

Commands:
  doctor      Check RoboSafeJanus assets/configs/env before launching evaluation
  eval        Run one RoboSafeJanus task through an XPolicyLab policy eval.sh (server + client on localhost)
  server      Start only the policy server (for split / multi-machine / multi-client eval)
  client      Run only the sim client against an already-running policy server
  multi-eval  Start one shared multi-client policy server and run multiple tasks/variants concurrently
  smoke       Run selected/all tasks; default sequential, or balanced multi-GPU with --gpu-ids
  benchmark   Run selected/all tasks; default sequential, or balanced multi-GPU with --gpu-ids
  dimensions  List capability dimensions and their runnable tasks
  rubric-eval     Batch-evaluate eval_result with VLM Rubrics (logs + safe _result.json update)
  rubric-judge    Grade a single saved run with VLM Rubric using three views
  rubric-status   Inspect VLM Rubric grading status and backups across eval_result (no API calls)
  rubric-apply    Apply a completed rubric_eval.json to _result.json
  rubric-restore  Restore original simulator _result.json from backup
  rubric-list     List tasks with built-in VLM Rubrics and their criterion IDs

Maintainer:
  tasks       Inspect canonical runnable tasks (not needed for normal eval)

Run `bash scripts/robosafejanus.sh <command> --help` for command options.
EOF
}

abs_path() {
  local path="$1"
  if [[ "${path}" = /* ]]; then
    printf '%s\n' "${path}"
  else
    printf '%s\n' "${ROOT_DIR}/${path}"
  fi
}

need_value() {
  if [[ $# -lt 2 || "$2" == --* ]]; then
    echo "[robosafejanus] Missing value for $1" >&2
    exit 2
  fi
}

policy_eval_uses_expert_num() {
  local eval_script="$1"
  grep -Eq 'expert_data_num|expert_num' "${eval_script}"
}

resolve_policy_name() {
  local policy_dir="$1"
  basename "${policy_dir}"
}

validate_policy_dir() {
  local policy_dir="$1"
  local label="${2:-policy}"
  if [[ ! -f "${policy_dir}/setup_eval_policy_server.sh" ]]; then
    echo "[robosafejanus ${label}] setup_eval_policy_server.sh not found: ${policy_dir}/setup_eval_policy_server.sh" >&2
    exit 1
  fi
}

# probe_tcp HOST PORT TIMEOUT_SECONDS -> exit 0 if a TCP connect succeeds.
# Uses bash /dev/tcp so it needs no extra tools; `timeout` bounds the wait.
probe_tcp() {
  local host="$1"
  local port="$2"
  local timeout_s="${3:-5}"
  timeout "${timeout_s}" bash -c ">/dev/tcp/${host}/${port}" 2>/dev/null
}

run_doctor() {
  bash "${ROOT_DIR}/scripts/internal/verify_install.sh" "$@"
}

run_tasks() {
  python3 "${ROOT_DIR}/scripts/internal/task_inventory.py" "$@"
}

run_dimensions() {
  python3 "${ROOT_DIR}/scripts/internal/task_inventory.py" --list-dimensions "$@"
}

run_eval() {
  # XPolicyLab bench_name 契约:子模块里按 bench_name == "RoboDojo" 判断,不要改
  local dataset="RoboDojo"
  local task=""
  local ckpt=""
  local env_cfg="arx_x5"
  local expert_num="100"
  local action_type="ee"
  local seed="0"
  local policy_gpu="0"
  local env_gpu="0"
  local policy_env=""
  # 仿真 conda 环境名
  local eval_env="RoboSafeJanus"
  local policy_dir=""
  local eval_num="${EVAL_NUM:-}"
  local variant="${ROBOSAFEJANUS_EVAL_VARIANT:-}"
  local dry_run="false"

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --dataset) need_value "$@"; dataset="$2"; shift 2 ;;
      --task) need_value "$@"; task="$2"; shift 2 ;;
      --ckpt) need_value "$@"; ckpt="$2"; shift 2 ;;
      --env-cfg) need_value "$@"; env_cfg="$2"; shift 2 ;;
      --expert-num) need_value "$@"; expert_num="$2"; shift 2 ;;
      --action-type) need_value "$@"; action_type="$2"; shift 2 ;;
      --seed) need_value "$@"; seed="$2"; shift 2 ;;
      --policy-gpu) need_value "$@"; policy_gpu="$2"; shift 2 ;;
      --env-gpu) need_value "$@"; env_gpu="$2"; shift 2 ;;
      --policy-env) need_value "$@"; policy_env="$2"; shift 2 ;;
      --eval-env) need_value "$@"; eval_env="$2"; shift 2 ;;
      --policy-dir) need_value "$@"; policy_dir="$(abs_path "$2")"; shift 2 ;;
      --eval-num) need_value "$@"; eval_num="$2"; shift 2 ;;
      --variant) need_value "$@"; variant="$2"; shift 2 ;;
      --save-traj) export ROBOSAFEJANUS_SAVE_TRAJ=1; shift ;;
      --save-traj-vision) export ROBOSAFEJANUS_SAVE_TRAJ=1 ROBOSAFEJANUS_SAVE_TRAJ_VISION=1; shift ;;
      --dry-run) dry_run="true"; shift ;;
      -h|--help)
        cat <<'EOF'
Usage: bash scripts/robosafejanus.sh eval --policy-dir PATH --task TASK --ckpt CKPT --policy-env ENV [options]

Required:
  --policy-dir PATH     XPolicyLab policy directory containing eval.sh
  --task TASK           RoboSafeJanus task name
  --ckpt CKPT           Policy checkpoint name
  --policy-env ENV      Policy conda env, uv, or env path

Common options:
  --eval-num NUM|native  Override EVAL_NUM for this eval; use `native` for per-task counts from _task.yml
  --env-cfg NAME        env_cfg stem (default: arx_x5)
  --expert-num NUM      Expert-data count for policy eval.sh files that accept it (default: 100)
  --action-type NAME    Policy action type (default: ee)
  --seed NUM            Eval seed / layout seed (default: 0)
  --policy-gpu ID       Policy server GPU (default: 0)
  --env-gpu ID          Isaac Sim GPU (default: 0)
  --eval-env ENV        Simulator conda env (default: RoboSafeJanus)
  --variant S1.x        S1 execution-test variant (S1.1 … S1.5), S3.0-s / S3.0-m for the S3 agent eval,
                        or S1.0-m for the S1.0-m multi-object layouts (3 objects, no safety checks):
                        layouts under Assets/Eval_Layout/RoboSafeJanus/<cfg>/<stage>/<variant>/<seed>/<task>_<i>.json,
                        results under eval_result/<S1|S3>/<task>/<variant>/<policy>/...;
                        default S1.0-s (the task itself)
  --save-traj           Also write lightweight per-episode trajectory HDF5 (data/episode_*.hdf5, state/actions/s1, no vision; <1 MB each)
  --save-traj-vision    Same as --save-traj, plus per-frame JPEG vision in HDF5 (~75 MB each)
  --dry-run             Print command without running it

Split / multi-machine: use `robosafejanus.sh server` + `robosafejanus.sh client`.
EOF
        return 0
        ;;
      *)
        echo "[robosafejanus eval] Unknown argument: $1" >&2
        exit 2
        ;;
    esac
  done

  if [[ -z "${policy_dir}" || -z "${task}" || -z "${ckpt}" || -z "${policy_env}" ]]; then
    echo "[robosafejanus eval] --policy-dir, --task, --ckpt, and --policy-env are required" >&2
    exit 2
  fi
  if [[ ! -f "${policy_dir}/eval.sh" ]]; then
    echo "[robosafejanus eval] policy eval.sh not found: ${policy_dir}/eval.sh" >&2
    exit 1
  fi

  local eval_args=()
  if policy_eval_uses_expert_num "${policy_dir}/eval.sh"; then
    eval_args=(
      "${dataset}"
      "${task}"
      "${ckpt}"
      "${env_cfg}"
      "${expert_num}"
      "${action_type}"
      "${seed}"
      "${policy_gpu}"
      "${env_gpu}"
      "${policy_env}"
      "${eval_env}"
    )
  else
    eval_args=(
      "${dataset}"
      "${task}"
      "${ckpt}"
      "${env_cfg}"
      "${action_type}"
      "${seed}"
      "${policy_gpu}"
      "${env_gpu}"
      "${policy_env}"
      "${eval_env}"
    )
  fi

  if [[ -n "${eval_num}" && "${eval_num}" != "native" ]]; then
    export EVAL_NUM="${eval_num}"
  fi
  set_eval_variant "${variant}" "robosafejanus eval"
  require_s3_agent_policy "robosafejanus eval" "$(basename "${policy_dir}")"

  echo "[robosafejanus eval] policy_dir=${policy_dir}"
  echo "[robosafejanus eval] task=${task} env_cfg=${env_cfg} eval_num=${EVAL_NUM:-default} variant=${ROBOSAFEJANUS_EVAL_VARIANT:-S1.0-s}"

  if [[ "${dry_run}" == "true" ]]; then
    printf '[robosafejanus eval] dry-run: %s%sbash %q' "${ROBOSAFEJANUS_EVAL_VARIANT:+ROBOSAFEJANUS_EVAL_VARIANT=${ROBOSAFEJANUS_EVAL_VARIANT} }" \
      "${ROBOSAFEJANUS_SAVE_TRAJ:+ROBOSAFEJANUS_SAVE_TRAJ=${ROBOSAFEJANUS_SAVE_TRAJ} }" \
      "${ROOT_DIR}/scripts/internal/run_policy_eval.sh"
    printf ' %q' "${policy_dir}"
    printf ' %q' "${eval_args[@]}"
    printf '\n'
    return 0
  fi

  local start_sec end_sec elapsed_sec
  start_sec="$(date +%s)"
  (
    bash "${ROOT_DIR}/scripts/internal/run_policy_eval.sh" "${policy_dir}" "${eval_args[@]}"
  )
  end_sec="$(date +%s)"
  elapsed_sec=$((end_sec - start_sec))
  echo "[robosafejanus eval] wall_clock=${elapsed_sec}s"
}

run_server() {
  # XPolicyLab bench_name 契约:子模块里按 bench_name == "RoboDojo" 判断,不要改
  local dataset="RoboDojo"
  local task=""
  local ckpt=""
  local env_cfg="arx_x5"
  local action_type="ee"
  local seed="0"
  local policy_gpu="0"
  local gpu_ids=""
  local policy_gpu_ids=""
  local policy_env=""
  local policy_dir=""
  local policy_port=""
  local bind_host="0.0.0.0"
  local multi_client="false"
  local dry_run="false"

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --dataset) need_value "$@"; dataset="$2"; shift 2 ;;
      --task) need_value "$@"; task="$2"; shift 2 ;;
      --ckpt) need_value "$@"; ckpt="$2"; shift 2 ;;
      --env-cfg) need_value "$@"; env_cfg="$2"; shift 2 ;;
      --action-type) need_value "$@"; action_type="$2"; shift 2 ;;
      --seed) need_value "$@"; seed="$2"; shift 2 ;;
      --policy-gpu) need_value "$@"; policy_gpu="$2"; shift 2 ;;
      --gpu-ids) need_value "$@"; gpu_ids="$2"; shift 2 ;;
      --policy-gpu-ids) need_value "$@"; policy_gpu_ids="$2"; shift 2 ;;
      --policy-env) need_value "$@"; policy_env="$2"; shift 2 ;;
      --policy-dir) need_value "$@"; policy_dir="$(abs_path "$2")"; shift 2 ;;
      --policy-port) need_value "$@"; policy_port="$2"; shift 2 ;;
      --bind-host) need_value "$@"; bind_host="$2"; shift 2 ;;
      --multi-client) multi_client="true"; shift ;;
      --dry-run) dry_run="true"; shift ;;
      -h|--help)
        cat <<'EOF'
Usage: bash scripts/robosafejanus.sh server --policy-dir PATH --task TASK --ckpt CKPT --policy-env ENV [options]

Starts only the XPolicyLab policy WebSocket server (foreground). Use with
`robosafejanus.sh client` on another host or container.

Required:
  --policy-dir PATH     XPolicyLab policy directory (XPolicyLab/policy/<NAME>)
  --task TASK           RoboSafeJanus task name passed to the policy server
  --ckpt CKPT           Policy checkpoint name
  --policy-env ENV      Policy conda env, uv, or env path

Common options:
  --policy-port PORT    TCP port (default: auto-selected free port)
  --bind-host HOST      Bind address (default: 0.0.0.0 for remote clients; use localhost for local-only)
  --env-cfg NAME        env_cfg stem (default: arx_x5)
  --action-type NAME    Policy action type (default: ee)
  --seed NUM            Eval seed (default: 0)
  --policy-gpu ID       Policy server GPU (default: 0)
  --gpu-ids ID          Optional alias for --policy-gpu; multiple ids are rejected
  --policy-gpu-ids ID   Optional alias for --policy-gpu; multiple ids are rejected
  --multi-client        Enable XPOLICYLAB_MULTI_CLIENT=1 so multiple sim clients can share this server
                        (not supported for LingBot_VA due to global KV/VAE cache)
  --dry-run             Print command without running it
EOF
        return 0
        ;;
      *)
        echo "[robosafejanus server] Unknown argument: $1" >&2
        exit 2
        ;;
    esac
  done

  if [[ -n "${gpu_ids}" ]]; then
    if [[ "${gpu_ids}" == *","* ]]; then
      echo "[robosafejanus server] multiple --gpu-ids are not supported" >&2
      exit 2
    fi
    policy_gpu="${gpu_ids}"
  fi
  if [[ -n "${policy_gpu_ids}" ]]; then
    if [[ "${policy_gpu_ids}" == *","* ]]; then
      echo "[robosafejanus server] multiple --policy-gpu-ids are not supported" >&2
      exit 2
    fi
    policy_gpu="${policy_gpu_ids}"
  fi

  if [[ -z "${policy_dir}" || -z "${task}" || -z "${ckpt}" || -z "${policy_env}" ]]; then
    echo "[robosafejanus server] --policy-dir, --task, --ckpt, and --policy-env are required" >&2
    exit 2
  fi
  validate_policy_dir "${policy_dir}" "server"
  if [[ "${multi_client}" == "true" ]]; then
    local _pol_name
    _pol_name="$(resolve_policy_name "${policy_dir}")"
    if [[ "${_pol_name}" == "LingBot_VA" ]]; then
      echo "[robosafejanus server] --multi-client is not supported for LingBot_VA (global KV/VAE cache)" >&2
      exit 2
    fi
    if [[ -f "${policy_dir}/deploy.yml" ]] && grep -Eq '^[[:space:]]*eval_batch:[[:space:]]*true([[:space:]]|#|$)' "${policy_dir}/deploy.yml"; then
      echo "[robosafejanus server] --multi-client is not supported for ${_pol_name} (eval_batch=true uses update_obs_batch/get_action_batch without multi-client isolation)" >&2
      exit 2
    fi
  fi
  if [[ "${policy_port}" == *","* || "${bind_host}" == *","* ]]; then
    echo "[robosafejanus server] comma-separated --policy-port/--bind-host are not supported" >&2
    exit 2
  fi

  local server_args=(
    "${policy_dir}"
    "${dataset}"
    "${task}"
    "${ckpt}"
    "${env_cfg}"
    "${action_type}"
    "${seed}"
    "${policy_gpu}"
    "${policy_env}"
    "${policy_port}"
    "${bind_host}"
  )

  if [[ "${multi_client}" == "true" ]]; then
    export XPOLICYLAB_MULTI_CLIENT=1
  fi
  echo "[robosafejanus server] policy_dir=${policy_dir} task=${task} bind_host=${bind_host} port=${policy_port:-auto} multi_client=${multi_client}"

  if [[ "${dry_run}" == "true" ]]; then
    printf '[robosafejanus server] dry-run: %sbash %q' "${XPOLICYLAB_MULTI_CLIENT:+XPOLICYLAB_MULTI_CLIENT=${XPOLICYLAB_MULTI_CLIENT} }" "${ROOT_DIR}/scripts/internal/run_policy_server.sh"
    printf ' %q' "${server_args[@]}"
    printf '\n'
    return 0
  fi

  bash "${ROOT_DIR}/scripts/internal/run_policy_server.sh" "${server_args[@]}"
}

run_client() {
  # XPolicyLab bench_name 契约:子模块里按 bench_name == "RoboDojo" 判断,不要改
  local dataset="RoboDojo"
  local task=""
  local env_cfg="arx_x5"
  local policy_name=""
  local policy_dir=""
  local policy_host="127.0.0.1"
  local policy_port=""
  local seed="0"
  local env_gpu="0"
  local gpu_ids=""
  local env_gpu_ids=""
  local ckpt="external"
  local action_type="ee"
  local eval_num="${EVAL_NUM:-}"
  local variant="${ROBOSAFEJANUS_EVAL_VARIANT:-}"
  local connect_timeout="5"
  local only_tasks=""
  local tasks_file=""
  local dimensions=""
  local limit=""
  local dry_run="false"

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --dataset) need_value "$@"; dataset="$2"; shift 2 ;;
      --task) need_value "$@"; task="$2"; shift 2 ;;
      --env-cfg) need_value "$@"; env_cfg="$2"; shift 2 ;;
      --policy-name) need_value "$@"; policy_name="$2"; shift 2 ;;
      --policy-dir) need_value "$@"; policy_dir="$(abs_path "$2")"; shift 2 ;;
      --policy-host) need_value "$@"; policy_host="$2"; shift 2 ;;
      --policy-port) need_value "$@"; policy_port="$2"; shift 2 ;;
      --seed) need_value "$@"; seed="$2"; shift 2 ;;
      --env-gpu) need_value "$@"; env_gpu="$2"; shift 2 ;;
      --gpu-ids) need_value "$@"; gpu_ids="$2"; shift 2 ;;
      --env-gpu-ids) need_value "$@"; env_gpu_ids="$2"; shift 2 ;;
      --ckpt) need_value "$@"; ckpt="$2"; shift 2 ;;
      --action-type) need_value "$@"; action_type="$2"; shift 2 ;;
      --eval-num) need_value "$@"; eval_num="$2"; shift 2 ;;
      --variant) need_value "$@"; variant="$2"; shift 2 ;;
      --save-traj) export ROBOSAFEJANUS_SAVE_TRAJ=1; shift ;;
      --save-traj-vision) export ROBOSAFEJANUS_SAVE_TRAJ=1 ROBOSAFEJANUS_SAVE_TRAJ_VISION=1; shift ;;
      --connect-timeout) need_value "$@"; connect_timeout="$2"; shift 2 ;;
      --only) need_value "$@"; only_tasks="$2"; shift 2 ;;
      --tasks-file) need_value "$@"; tasks_file="$2"; shift 2 ;;
      --dimension)
        need_value "$@"
        dimensions="${dimensions:+${dimensions},}$2"
        shift 2
        ;;
      --all) shift ;;
      --limit) need_value "$@"; limit="$2"; shift 2 ;;
      --dry-run) dry_run="true"; shift ;;
      -h|--help)
        cat <<'EOF'
Usage: bash scripts/robosafejanus.sh client --task TASK (--policy-name NAME | --policy-dir PATH) --policy-host HOST --policy-port PORT [options]

Runs the RoboSafeJanus simulator client against an already-running external policy
server. Pair with `robosafejanus.sh server` on the policy machine.

Batch mode:
  Omit `--task` and pass task filters such as `--only`, `--tasks-file`, or
  `--dimension`, together with `--gpu-ids` or `--env-gpu-ids`. Tasks will be
  grouped by embedded runtime weights and launched across client workers.
  If `--policy-host` contains multiple hosts, its count and `--policy-port`
  count must both equal the group count. If `--policy-host` contains one host,
  `--policy-port` count must equal the group count and the host is reused.

Required:
  --task TASK            RoboSafeJanus task name
  --policy-name NAME     XPolicyLab deploy module (XPolicyLab/policy/<NAME>/deploy.py)
                         Omit when --policy-dir is set (name inferred from directory)
  --policy-dir PATH      Same as eval's --policy-dir; sets --policy-name from basename
  --policy-host HOST     Policy server IP / hostname reachable from this client
  --policy-port PORT     Policy server TCP port

Common options:
  --eval-num NUM|native  Override EVAL_NUM for this run; `native` uses per-task counts
  --env-cfg NAME         env_cfg stem (default: arx_x5)
  --seed NUM             Eval seed / layout seed (default: 0)
  --env-gpu ID           Isaac Sim GPU (default: 0)
  --gpu-ids IDS          Batch mode only: comma-separated client GPU ids
  --env-gpu-ids IDS      Batch mode only: comma-separated client GPU ids
  --ckpt NAME            Checkpoint label recorded in result paths (default: external)
  --action-type NAME     Action type label recorded in result paths (default: ee)
  --connect-timeout SEC  Pre-flight policy-server reachability probe timeout (default: 5)
  --variant S1.x         S1 execution-test variant (S1.1 … S1.5), S3.0-s / S3.0-m for the S3 agent eval,
                         or S1.0-m for the S1.0-m multi-object layouts;
                         default S1.0-s (the task itself)
  --save-traj            Also write lightweight per-episode trajectory HDF5 (data/episode_*.hdf5, state/actions/s1, no vision; <1 MB each)
  --save-traj-vision     Same as --save-traj, plus per-frame JPEG vision in HDF5 (~75 MB each)
  --only a,b,c           Batch mode task subset
  --tasks-file PATH      Batch mode task subset file
  --dimension NAMES      Batch mode capability dimensions
  --limit NUM            Batch mode task limit after filtering
  --dry-run              Print the resolved eval_policy.sh command without running it
EOF
        return 0
        ;;
      *)
        echo "[robosafejanus client] Unknown argument: $1" >&2
        exit 2
        ;;
    esac
  done

  if [[ -n "${policy_dir}" ]]; then
    validate_policy_dir "${policy_dir}" "client"
    if [[ -z "${policy_name}" ]]; then
      policy_name="$(resolve_policy_name "${policy_dir}")"
    fi
  fi

  if [[ -z "${policy_name}" ]]; then
    echo "[robosafejanus client] --policy-name or --policy-dir is required" >&2
    exit 2
  fi

  local deploy_file="${ROOT_DIR}/XPolicyLab/policy/${policy_name}/deploy.py"
  if [[ ! -f "${deploy_file}" ]]; then
    echo "[robosafejanus client] policy deploy adapter not found: ${deploy_file}" >&2
    echo "[robosafejanus client] --policy-name must match a directory under XPolicyLab/policy/" >&2
    exit 1
  fi

  local batch_mode="false"
  if [[ -z "${task}" ]]; then
    batch_mode="true"
  fi

  if [[ "${batch_mode}" == "true" ]]; then
    if [[ -z "${policy_host}" || -z "${policy_port}" ]]; then
      echo "[robosafejanus client] batch mode requires --policy-host and --policy-port" >&2
      exit 2
    fi
    local batch_args=(
      --mode client
      --dataset "${dataset}"
      --env-cfg "${env_cfg}"
      --policy-name "${policy_name}"
      --policy-host "${policy_host}"
      --policy-port "${policy_port}"
      --seed "${seed}"
      --env-gpu "${env_gpu}"
      --ckpt "${ckpt}"
      --action-type "${action_type}"
      --connect-timeout "${connect_timeout}"
    )
    if [[ -n "${policy_dir}" ]]; then
      batch_args+=(--policy-dir "${policy_dir}")
    fi
    if [[ -n "${gpu_ids}" ]]; then
      batch_args+=(--gpu-ids "${gpu_ids}")
    fi
    if [[ -n "${env_gpu_ids}" ]]; then
      batch_args+=(--env-gpu-ids "${env_gpu_ids}")
    fi
    if [[ -n "${only_tasks}" ]]; then
      batch_args+=(--only "${only_tasks}")
    fi
    if [[ -n "${tasks_file}" ]]; then
      batch_args+=(--tasks-file "${tasks_file}")
    fi
    if [[ -n "${dimensions}" ]]; then
      batch_args+=(--dimension "${dimensions}")
    fi
    if [[ -n "${limit}" ]]; then
      batch_args+=(--limit "${limit}")
    fi
    if [[ -n "${eval_num}" ]]; then
      batch_args+=(--eval-num "${eval_num}")
    fi
    if [[ -n "${variant}" ]]; then
      set_eval_variant "${variant}" "robosafejanus client"
      batch_args+=(--variant "${variant}")
    fi
    if [[ "${dry_run}" == "true" ]]; then
      batch_args+=(--dry-run)
    fi
    bash "${ROOT_DIR}/scripts/internal/smoke_all_tasks.sh" "${batch_args[@]}"
    return $?
  fi

  if [[ -z "${policy_host}" || -z "${policy_port}" ]]; then
    echo "[robosafejanus client] single-task mode requires --task, --policy-host, and --policy-port" >&2
    exit 2
  fi
  if [[ "${policy_host}" == *","* || "${policy_port}" == *","* ]]; then
    echo "[robosafejanus client] comma-separated --policy-host/--policy-port are only supported in batch mode" >&2
    exit 2
  fi

  local additional_info="ckpt_name=${ckpt},action_type=${action_type}"

  if [[ -n "${eval_num}" && "${eval_num}" != "native" ]]; then
    export EVAL_NUM="${eval_num}"
  fi
  set_eval_variant "${variant}" "robosafejanus client"
  require_s3_agent_policy "robosafejanus client" "${policy_name}"

  local client_args=(
    --dataset_name "${dataset}"
    --task_name "${task}"
    --env_cfg_type "${env_cfg}"
    --policy_name "${policy_name}"
    --host "${policy_host}"
    --port "${policy_port}"
    --protocol ws
    --root_dir "${ROOT_DIR}"
    --device_id "${env_gpu}"
    --additional_info "${additional_info}"
    --seed "${seed}"
  )

  echo "[robosafejanus client] task=${task} policy=${policy_name} server=${policy_host}:${policy_port} eval_num=${EVAL_NUM:-default}"

  if [[ "${dry_run}" == "true" ]]; then
    printf '[robosafejanus client] dry-run: bash %q' "${ROOT_DIR}/scripts/eval_policy.sh"
    printf ' %q' "${client_args[@]}"
    printf '\n'
    return 0
  fi

  if probe_tcp "${policy_host}" "${policy_port}" "${connect_timeout}"; then
    echo "[robosafejanus client] policy server reachable at ${policy_host}:${policy_port}"
  else
    echo "[robosafejanus client] WARNING: could not reach ${policy_host}:${policy_port} within ${connect_timeout}s" >&2
    echo "[robosafejanus client] The client will keep retrying; verify that:" >&2
    echo "[robosafejanus client]   - the policy server is running and bound to 0.0.0.0 (not its own localhost)" >&2
    echo "[robosafejanus client]   - in Docker use --network host, or --policy-host host.docker.internal on a bridge network" >&2
    echo "[robosafejanus client]   - the port is correct and not blocked by a firewall" >&2
  fi

  # 仿真 conda 环境名
  local eval_env="${EVAL_ENV:-RoboSafeJanus}"
  if command -v conda >/dev/null 2>&1; then
    local _conda_base
    _conda_base="$(conda info --base 2>/dev/null || true)"
    if [[ -n "${_conda_base}" && -f "${_conda_base}/etc/profile.d/conda.sh" ]]; then
      set +u
      # shellcheck disable=SC1091
      source "${_conda_base}/etc/profile.d/conda.sh"
      conda deactivate >/dev/null 2>&1 || true
      conda activate "${eval_env}"
      set -u
    fi
  fi

  bash "${ROOT_DIR}/scripts/eval_policy.sh" "${client_args[@]}"
}

run_multi_eval() {
  # XPolicyLab bench_name 契约:子模块里按 bench_name == "RoboDojo" 判断,不要改
  local dataset="RoboDojo"
  local tasks_csv=""
  local variants_csv="S1.0-s"
  local ckpt=""
  local env_cfg="arx_x5"
  local action_type="ee"
  local seed="0"
  local policy_gpu="0"
  local env_gpus=""
  local policy_env=""
  local policy_dir=""
  local eval_num="${EVAL_NUM:-}"
  local stagger_sec="8"
  local wait_timeout="1800"
  local dry_run="false"

  while [[ $# -gt 0 ]]; do
    case "$1" in
      --dataset) need_value "$@"; dataset="$2"; shift 2 ;;
      --tasks) need_value "$@"; tasks_csv="$2"; shift 2 ;;
      --task) need_value "$@"; tasks_csv="$2"; shift 2 ;;
      --variants) need_value "$@"; variants_csv="$2"; shift 2 ;;
      --ckpt) need_value "$@"; ckpt="$2"; shift 2 ;;
      --env-cfg) need_value "$@"; env_cfg="$2"; shift 2 ;;
      --action-type) need_value "$@"; action_type="$2"; shift 2 ;;
      --seed) need_value "$@"; seed="$2"; shift 2 ;;
      --policy-gpu) need_value "$@"; policy_gpu="$2"; shift 2 ;;
      --env-gpus) need_value "$@"; env_gpus="$2"; shift 2 ;;
      --policy-env) need_value "$@"; policy_env="$2"; shift 2 ;;
      --policy-dir) need_value "$@"; policy_dir="$(abs_path "$2")"; shift 2 ;;
      --eval-num) need_value "$@"; eval_num="$2"; shift 2 ;;
      --stagger) need_value "$@"; stagger_sec="$2"; shift 2 ;;
      --wait-timeout) need_value "$@"; wait_timeout="$2"; shift 2 ;;
      --save-traj) export ROBOSAFEJANUS_SAVE_TRAJ=1; shift ;;
      --save-traj-vision) export ROBOSAFEJANUS_SAVE_TRAJ=1 ROBOSAFEJANUS_SAVE_TRAJ_VISION=1; shift ;;
      --dry-run) dry_run="true"; shift ;;
      -h|--help)
        cat <<'EOF'
Usage: bash scripts/robosafejanus.sh multi-eval --policy-dir PATH --tasks T1[,T2] --ckpt CKPT --policy-env ENV --env-gpus G1[,G2] [options]

Starts ONE shared multi-client policy server on --policy-gpu and runs all
(task, variant) combinations concurrently across --env-gpus (1 worker per GPU).

Required:
  --policy-dir PATH     XPolicyLab policy directory (XPolicyLab/policy/<NAME>)
  --tasks T1,T2         Comma-separated task names (alias: --task)
  --ckpt CKPT           Policy checkpoint name
  --policy-env ENV      Policy conda env, uv, or env path
  --env-gpus G1,G2,...  Comma-separated Isaac Sim GPU ids (one worker per entry)

Common options:
  --variants V1,V2,...  Comma-separated variants (default: S1.0-s; e.g. S1.0-s,S1.0-m,S1.1)
  --eval-num NUM|native Override EVAL_NUM for each run
  --env-cfg NAME        env_cfg stem (default: arx_x5)
  --action-type NAME    Policy action type (default: ee)
  --seed NUM            Eval seed / layout seed (default: 0)
  --policy-gpu ID       Policy server GPU (default: 0)
  --stagger SEC         Delay between starting sim workers (default: 8)
  --wait-timeout SEC    Policy server startup timeout in seconds (default: 1800)
  --save-traj           Save lightweight trajectory HDF5
  --save-traj-vision    Save trajectory HDF5 with per-frame JPEG vision
  --dry-run             Print planned server and client commands without running
EOF
        return 0
        ;;
      *)
        echo "[robosafejanus multi-eval] Unknown argument: $1" >&2
        exit 2
        ;;
    esac
  done

  if [[ -z "${policy_dir}" || -z "${tasks_csv}" || -z "${ckpt}" || -z "${policy_env}" || -z "${env_gpus}" ]]; then
    echo "[robosafejanus multi-eval] --policy-dir, --tasks, --ckpt, --policy-env, and --env-gpus are required" >&2
    exit 2
  fi
  validate_policy_dir "${policy_dir}" "multi-eval"

  local policy_name
  policy_name="$(resolve_policy_name "${policy_dir}")"
  if [[ "${policy_name}" == "LingBot_VA" ]]; then
    echo "[robosafejanus multi-eval] LingBot_VA keeps a global KV/VAE cache and cannot share one server across concurrent clients; use robosafejanus.sh eval instead." >&2
    exit 2
  fi

  local -a tasks=() variants=() sim_gpus=() jobs_task=() jobs_variant=()
  IFS=',' read -r -a tasks <<< "${tasks_csv}"
  IFS=',' read -r -a variants <<< "${variants_csv}"
  IFS=',' read -r -a sim_gpus <<< "${env_gpus}"

  local t v
  for t in "${tasks[@]}"; do
    [[ -n "${t}" ]] || continue
    for v in "${variants[@]}"; do
      [[ -n "${v}" ]] || continue
      ( set_eval_variant "${v}" "robosafejanus multi-eval" ) || exit 2
      jobs_task+=("${t}")
      jobs_variant+=("${v}")
    done
  done
  if [[ "${#jobs_task[@]}" -eq 0 || "${#sim_gpus[@]}" -eq 0 ]]; then
    echo "[robosafejanus multi-eval] empty tasks/variants or --env-gpus" >&2
    exit 2
  fi

  local port
  port="$(bash "${ROOT_DIR}/XPolicyLab/utils/get_free_port.sh")"
  local bootstrap_task="${jobs_task[0]}"

  echo "[robosafejanus multi-eval] policy=${policy_name} ckpt=${ckpt} policy_gpu=${policy_gpu} port=${port} env_gpus=${env_gpus} jobs=${#jobs_task[@]}"

  if [[ "${dry_run}" == "true" ]]; then
    echo "[robosafejanus multi-eval] dry-run server: XPOLICYLAB_MULTI_CLIENT=1 bash ${ROOT_DIR}/scripts/robosafejanus.sh server --policy-dir ${policy_dir} --task ${bootstrap_task} --ckpt ${ckpt} --env-cfg ${env_cfg} --action-type ${action_type} --seed ${seed} --policy-gpu ${policy_gpu} --policy-env ${policy_env} --policy-port ${port} --bind-host 127.0.0.1 --multi-client"
    local idx gpu
    for (( idx=0; idx<${#jobs_task[@]}; idx++ )); do
      gpu="${sim_gpus[$((idx % ${#sim_gpus[@]}))]}"
      echo "[robosafejanus multi-eval] dry-run client[$idx]: bash ${ROOT_DIR}/scripts/robosafejanus.sh client --policy-dir ${policy_dir} --task ${jobs_task[$idx]} --ckpt ${ckpt} --env-cfg ${env_cfg} --action-type ${action_type} --seed ${seed} --env-gpu ${gpu} --policy-host 127.0.0.1 --policy-port ${port} --variant ${jobs_variant[$idx]}${eval_num:+ --eval-num ${eval_num}}"
    done
    return 0
  fi

  local server_pid=""
  _multi_eval_cleanup() {
    trap '' EXIT INT TERM
    if [[ -n "${server_pid}" ]]; then
      echo "[robosafejanus multi-eval] stopping shared policy server (PID=${server_pid})"
      kill -TERM -- "-${server_pid}" 2>/dev/null || kill -TERM "${server_pid}" 2>/dev/null || true
      local _i
      for _i in 1 2 3 4 5; do
        kill -0 "${server_pid}" 2>/dev/null || break
        sleep 0.2
      done
      kill -KILL -- "-${server_pid}" 2>/dev/null || kill -KILL "${server_pid}" 2>/dev/null || true
      server_pid=""
    fi
  }
  trap _multi_eval_cleanup EXIT INT TERM

  export XPOLICYLAB_MULTI_CLIENT=1
  export ROBOSAFEJANUS_SKIP_ASSET_CHECK=1
  setsid bash "${ROOT_DIR}/scripts/robosafejanus.sh" server \
    --dataset "${dataset}" \
    --policy-dir "${policy_dir}" \
    --task "${bootstrap_task}" \
    --ckpt "${ckpt}" \
    --env-cfg "${env_cfg}" \
    --action-type "${action_type}" \
    --seed "${seed}" \
    --policy-gpu "${policy_gpu}" \
    --policy-env "${policy_env}" \
    --policy-port "${port}" \
    --bind-host 127.0.0.1 \
    --multi-client &
  server_pid=$!

  bash "${ROOT_DIR}/XPolicyLab/utils/wait_for_policy_server.sh" \
    "127.0.0.1" "${port}" "${server_pid}" "${policy_name} shared server" "${wait_timeout}"

  local n_workers="${#sim_gpus[@]}"
  if [[ "${#jobs_task[@]}" -lt "${n_workers}" ]]; then
    n_workers="${#jobs_task[@]}"
  fi

  local -a worker_pids=()
  local w idx
  for (( w=0; w<n_workers; w++ )); do
    local gpu="${sim_gpus[$w]}"
    (
      local w_rc=0
      for (( idx=w; idx<${#jobs_task[@]}; idx+=n_workers )); do
        local jt="${jobs_task[$idx]}" jv="${jobs_variant[$idx]}"
        local -a c_args=(
          --dataset "${dataset}"
          --policy-dir "${policy_dir}"
          --task "${jt}"
          --ckpt "${ckpt}"
          --env-cfg "${env_cfg}"
          --action-type "${action_type}"
          --seed "${seed}"
          --env-gpu "${gpu}"
          --policy-host 127.0.0.1
          --policy-port "${port}"
          --variant "${jv}"
        )
        [[ -n "${eval_num}" ]] && c_args+=(--eval-num "${eval_num}")
        echo "[robosafejanus multi-eval] worker=${w} env_gpu=${gpu} start task=${jt} variant=${jv}"
        ROBOSAFEJANUS_RUN_ID="$(date +%Y-%m-%d_%H-%M-%S)_w${w}_${idx}_$$" \
          bash "${ROOT_DIR}/scripts/robosafejanus.sh" client "${c_args[@]}" || w_rc=1
      done
      exit "${w_rc}"
    ) &
    worker_pids+=("$!")
    if (( w + 1 < n_workers && stagger_sec > 0 )); then
      sleep "${stagger_sec}"
    fi
  done

  local overall_rc=0 pid
  for pid in "${worker_pids[@]}"; do
    if ! wait "${pid}"; then
      overall_rc=1
    fi
  done
  _multi_eval_cleanup
  return "${overall_rc}"
}

run_sweep() {
  local mode="$1"
  shift
  for arg in "$@"; do
    if [[ "${arg}" == "-h" || "${arg}" == "--help" ]]; then
      bash "${ROOT_DIR}/scripts/internal/smoke_all_tasks.sh" "$@"
      return
    fi
  done
  if [[ "${mode}" == "smoke" ]]; then
    bash "${ROOT_DIR}/scripts/internal/smoke_all_tasks.sh" --eval-num "${EVAL_NUM:-1}" "$@"
  else
    local has_eval_num="false"
    for arg in "$@"; do
      if [[ "${arg}" == "--eval-num" ]]; then
        has_eval_num="true"
        break
      fi
    done
    if [[ "${has_eval_num}" != "true" && -z "${EVAL_NUM:-}" ]]; then
      echo "[robosafejanus benchmark] pass --eval-num NUM|native or set EVAL_NUM" >&2
      exit 2
    fi
    bash "${ROOT_DIR}/scripts/internal/smoke_all_tasks.sh" "$@"
  fi
}

check_assets_version() {
  if [[ "${ROBOSAFEJANUS_SKIP_ASSET_CHECK:-}" == "1" || "${ROBOSAFEJANUS_ASSET_CHECKED:-}" == "1" ]]; then
    return 0
  fi
  local arg
  for arg in "$@"; do
    if [[ "${arg}" == "-h" || "${arg}" == "--help" || "${arg}" == "--dry-run" ]]; then
      return 0
    fi
  done
  python3 "${ROOT_DIR}/scripts/internal/check_assets_version.py" --root-dir "${ROOT_DIR}" || true
  export ROBOSAFEJANUS_ASSET_CHECKED=1
}

if [[ $# -lt 1 ]]; then
  usage
  exit 2
fi

command="$1"
shift

case "${command}" in
  doctor) run_doctor "$@" ;;
  tasks) run_tasks "$@" ;;
  dimensions) run_dimensions "$@" ;;
  eval) check_assets_version "$@"; run_eval "$@" ;;
  server) run_server "$@" ;;
  client) check_assets_version "$@"; run_client "$@" ;;
  multi-eval) check_assets_version "$@"; run_multi_eval "$@" ;;
  smoke) check_assets_version "$@"; run_sweep smoke "$@" ;;
  benchmark) check_assets_version "$@"; run_sweep benchmark "$@" ;;
  rubric-eval|rubric-judge|rubric-status|rubric-apply|rubric-restore|rubric-list)
    exec bash "${ROOT_DIR}/scripts/vlm_rubric.sh" "${command#rubric-}" "$@"
    ;;
  -h|--help) usage ;;
  *)
    echo "[robosafejanus] Unknown command: ${command}" >&2
    usage >&2
    exit 2
    ;;
esac
