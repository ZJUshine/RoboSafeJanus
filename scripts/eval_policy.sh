#!/usr/bin/env bash
set -euo pipefail

# Ensure project root is on PYTHONPATH so first-party imports like `env`, `task`, and `utils` work.
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/XPolicyLab:${PYTHONPATH:-}"
echo "[INFO] PYTHONPATH=${PYTHONPATH}"

# Usage:
#   bash scripts/eval_policy.sh --root_dir PATH --task_name TASK --env_cfg_type CFG \
#     --device_id GPU --policy_name POLICY --port PORT [extra-args...]

if [[ $# -lt 12 ]]; then
  echo "usage: bash scripts/eval_policy.sh --root_dir PATH --task_name TASK --env_cfg_type CFG --device_id GPU --policy_name POLICY --port PORT [extra-args...]" >&2
  exit 1
fi

# NGX(DLSS)预检:库缺失 / 0 字节占位 / 版本对不上时,Isaac 会报 "Failed to create NGX context",
# DLAA 和 DL denoiser 全部失效 → 渲染图像发糊、偏色,这条评测产出的视频和轨迹都不能用。
# 这里在起 Isaac 之前就拦掉;确认要无视时设 ROBOSAFEJANUS_ALLOW_NGX_FAIL=1。
if [[ "${ROBOSAFEJANUS_ALLOW_NGX_FAIL:-0}" != "1" ]]; then
  ngx_rc=0
  python "${PROJECT_ROOT}/scripts/internal/check_ngx.py" --quiet || ngx_rc=$?
  if [[ "$ngx_rc" == "1" ]]; then
    echo "[eval_policy] NGX 不可用,已阻止本次评测(数据会糊)。修好后重跑;确认要无视设 ROBOSAFEJANUS_ALLOW_NGX_FAIL=1" >&2
    exit 125
  fi
fi

root_dir=""
task_name=""
env_cfg_type=""
device_id=""
policy_name=""
port=""
eval_batch=""
additional_info=""
seed=""
host="localhost"
protocol=""
policy_server_url=""
extra_args=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --root_dir|--task_name|--env_cfg_type|--device_id|--policy_name|--port|--eval_batch|--additional_info|--seed|--host|--protocol|--policy_server_url)
      if [[ $# -lt 2 || "$2" == --* ]]; then
        echo "[ERROR] Missing value for argument: $1"
        exit 1
      fi

      case "$1" in
        --root_dir)    root_dir="$2" ;;
        --task_name)   task_name="$2" ;;
        --env_cfg_type)     env_cfg_type="$2" ;;
        --device_id)   device_id="$2" ;;
        --policy_name) policy_name="$2" ;;
        --port)        port="$2" ;;
        --eval_batch)  eval_batch="$2" ;;
        --additional_info)  additional_info="$2" ;;
        --seed)  seed="$2" ;;
        --host) host="$2" ;;
        --protocol) protocol="$2" ;;
        --policy_server_url) policy_server_url="$2" ;;
      esac
      shift 2
      ;;
    *)
      extra_args+=("$1")
      shift
      ;;
  esac
done

for var_name in root_dir task_name env_cfg_type device_id policy_name port; do
  if [[ -z "${!var_name}" ]]; then
    echo "[ERROR] Missing required argument: --${var_name}"
    exit 1
  fi
done

cd "$root_dir" || exit 1
# Config file path
cfg_file="./env_cfg/${env_cfg_type}.yml"
if [[ ! -f "$cfg_file" ]]; then
  echo "[ERROR] Config file not found: $cfg_file" >&2
  exit 1
fi

# Resolve sim config file from cfg_file: env_cfg/<name>.yml -> config.sim
sim_cfg_name="$(python3 -c "import sys,yaml;print(yaml.safe_load(open(sys.argv[1]))['config']['sim'])" "$cfg_file")"
sim_cfg_file="./env_cfg/sim/${sim_cfg_name}.yml"
if [[ ! -f "$sim_cfg_file" ]]; then
  echo "[ERROR] Sim config file not found: $sim_cfg_file" >&2
  exit 1
fi

if [[ -z "${protocol}" ]]; then
  policy_deploy_file="./XPolicyLab/policy/${policy_name}/deploy.yml"
  if [[ -f "$policy_deploy_file" ]]; then
    protocol="$(python3 -c "import sys,yaml;print((yaml.safe_load(open(sys.argv[1])) or {}).get('protocol','ws'))" "$policy_deploy_file")"
  else
    protocol="ws"
  fi
fi
if [[ "${protocol}" == "ws" && -z "${policy_server_url}" ]]; then
  policy_server_url="ws://${host}:${port}"
fi
if [[ "${protocol}" == "ws" ]]; then
  echo "[INFO] policy transport = WebSocket (protocol: ws)"
else
  echo "[INFO] policy transport = ${protocol}"
fi
if [[ -n "${policy_server_url}" ]]; then
  echo "[INFO] policy_server_url = ${policy_server_url}"
fi

if [[ -n "${device_id}" ]]; then
  export CUDA_VISIBLE_DEVICES="${device_id}"
  echo "[INFO] device_id = ${device_id} → CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
fi

if [[ -n "${eval_batch}" ]]; then
  echo "[INFO] eval_batch     = ${eval_batch}"
fi

# Read render_interval / env.num_envs from yaml (fallback if missing)
render_interval="$(python3 -c "import sys,yaml;print(yaml.safe_load(open(sys.argv[1])).get('render_interval',1))" "$sim_cfg_file")"
num_envs="$(python3 -c "import sys,yaml;print(yaml.safe_load(open(sys.argv[1])).get('scene',{}).get('num_envs',1))" "$sim_cfg_file")"

echo "[INFO] render_interval = ${render_interval}"
echo "[INFO] num_envs        = ${num_envs}"

extra_args=()

KIT_ENABLE_EXTS=(
  "isaacsim.replicator.behavior"
  "isaacsim.sensors.camera"
)

KIT_ARGS=""
for ext in "${KIT_ENABLE_EXTS[@]}"; do
  KIT_ARGS+=" --enable ${ext}"
done

# Generated once per eval invocation. Carries the same identity through
# os.execv inside main.py and bash-level retries below. Append $$ to
# defuse same-second collisions when the same task/config is launched
# in parallel.
if [[ -z "${ROBOSAFEJANUS_RUN_ID:-}" ]]; then
  export ROBOSAFEJANUS_RUN_ID="$(date +%Y-%m-%d_%H-%M-%S)_$$"
fi
echo "[eval_policy] ROBOSAFEJANUS_RUN_ID=${ROBOSAFEJANUS_RUN_ID}"
# XPolicyLab 子模块里的策略仍读上游 ROBODOJO_* 变量名(子模块不改),在这里补别名
export ROBODOJO_RUN_ID="${ROBODOJO_RUN_ID:-${ROBOSAFEJANUS_RUN_ID}}"
export ROBODOJO_FATAL_RESTART_COUNT="${ROBODOJO_FATAL_RESTART_COUNT:-${ROBOSAFEJANUS_FATAL_RESTART_COUNT:-0}}"
export ROBODOJO_MAX_BASH_RETRIES="${ROBODOJO_MAX_BASH_RETRIES:-${ROBOSAFEJANUS_MAX_BASH_RETRIES:-10}}"
if [[ -n "${ROBOSAFEJANUS_ROOT:-}" ]]; then export ROBODOJO_ROOT="${ROBODOJO_ROOT:-${ROBOSAFEJANUS_ROOT}}"; fi

MAX_BASH_RETRIES="${ROBOSAFEJANUS_MAX_BASH_RETRIES:-10}"
# 服务 / 通信 / 资源异常(main.py exit 98,见 src/eval_client/eval_errors.py):那一批没写进结果,
# 隔 SERVICE_RETRY_WAIT 秒续评重试,最多 SERVICE_RETRIES 次;还不行就停下(exit 98)等服务修好再续评。
SERVICE_RETRIES="${ROBOSAFEJANUS_SERVICE_RETRIES:-2}"
SERVICE_RETRY_WAIT="${ROBOSAFEJANUS_SERVICE_RETRY_WAIT:-60}"
service_attempt=0
# Isaac can hang without exiting (RTX descriptor-set exhaustion, render OOM, device lost).
# scripts/internal/proc_watchdog.py kills the client's process group when no `step: ` progress
# appears for ROBOSAFEJANUS_EVAL_IDLE_TIMEOUT s (ROBOSAFEJANUS_EVAL_FIRST_IDLE s before the first step), or
# ROBOSAFEJANUS_EVAL_FATAL_GRACE s after such an error; it exits 124 and the loop below resumes the run
# from the per-batch resume manifest.
EVAL_IDLE_TIMEOUT="${ROBOSAFEJANUS_EVAL_IDLE_TIMEOUT:-600}"
EVAL_FIRST_IDLE="${ROBOSAFEJANUS_EVAL_FIRST_IDLE:-1200}"
EVAL_FATAL_GRACE="${ROBOSAFEJANUS_EVAL_FATAL_GRACE:-180}"
# 运行期再兜一层:预检过了但 Isaac 仍然建不起 NGX(同机并发跑多个 Isaac 时会这样),出现这行就立刻杀,
# 不要让它继续产出坏数据(proc_watchdog 退出码 125)。设为空字符串可以关掉。
EVAL_FATAL_NOW="${ROBOSAFEJANUS_EVAL_FATAL_NOW-Failed to create NGX context}"
attempt=0
while : ; do
  set +e
  python -u scripts/internal/proc_watchdog.py --label eval_watchdog \
    --progress 'step: ' --idle "$EVAL_IDLE_TIMEOUT" --first-idle "$EVAL_FIRST_IDLE" \
    --fatal-grace "$EVAL_FATAL_GRACE" --fatal-now "$EVAL_FATAL_NOW" -- \
    python -u src/eval_client/main.py \
    --task_name "$task_name" \
    --env_cfg_type "$env_cfg_type" \
    --num_envs "$num_envs" \
    --enable_cameras \
    --kit_args "$KIT_ARGS" \
    --device_id "$device_id" \
    --policy_name "$policy_name" \
    --port "$port" \
    --protocol "$protocol" \
    --policy_server_url "$policy_server_url" \
    --additional_info "$additional_info" \
    --seed "$seed" \
    --host "$host" \
    --headless \
    "${extra_args[@]}" \
    "$@"
  rc=$?
  set -e
  case "$rc" in
    0)
      exit 0
      ;;
    125)
      # 125 - proc_watchdog 的 --fatal-now 命中:Isaac 建不起 NGX,继续跑只会产出糊的图,直接停,不重试
      echo "[eval_policy] NGX(DLSS)失效:Isaac 报 'Failed to create NGX context',渲染会糊,已停止本次评测" >&2
      echo "[eval_policy] 数据不可用,修好 NGX 库后重评(见 scripts/internal/check_ngx.py)" >&2
      exit 125
      ;;
    97)
      # 97 - 归不了类的程序异常:那一批没写进结果、续评清单还在;不重试,等人工检查
      echo "[eval_policy] 程序异常,评测已暂停(那一批不算策略失败);看日志里的 [Eval] 行和 _eval_errors.json,修好后续评 (run_id=${ROBOSAFEJANUS_RUN_ID})" >&2
      exit 97
      ;;
    98)
      service_attempt=$((service_attempt + 1))
      if [[ "$service_attempt" -gt "$SERVICE_RETRIES" ]]; then
        echo "[eval_policy] 服务异常,重试 $SERVICE_RETRIES 次仍失败,评测已暂停(那一批不算策略失败);修好策略服务后续评 (run_id=${ROBOSAFEJANUS_RUN_ID})" >&2
        exit 98
      fi
      echo "[eval_policy] 服务异常(rc=98),${SERVICE_RETRY_WAIT}s 后续评重试 ($service_attempt/$SERVICE_RETRIES, run_id=${ROBOSAFEJANUS_RUN_ID})..." >&2
      sleep "$SERVICE_RETRY_WAIT"
      ;;
    99|124|134|139)
      # 99  - clean fatal-restart from main.py (in-process cap reached)
      # 124 - proc_watchdog killed a hung client
      # 134 - SIGABRT (PhysX C++ aborted before main.py could re-exec)
      # 139 - SIGSEGV (CUDA driver segfault)
      attempt=$((attempt + 1))
      if [[ "$attempt" -ge "$MAX_BASH_RETRIES" ]]; then
        echo "[eval_policy] giving up after $attempt restart(s) (rc=$rc, run_id=${ROBOSAFEJANUS_RUN_ID})" >&2
        exit "$rc"
      fi
      echo "[eval_policy] python exited rc=$rc, restarting ($attempt/$MAX_BASH_RETRIES, run_id=${ROBOSAFEJANUS_RUN_ID})..." >&2
      sleep 5
      ;;
    *)
      exit "$rc"
      ;;
  esac
done
