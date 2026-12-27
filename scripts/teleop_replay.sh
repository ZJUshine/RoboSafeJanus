#!/usr/bin/env bash
# 带相机重放已录制的遥操作 episode,写成 XPolicyLab HDF5。
#   bash scripts/teleop_replay.sh <task_name> [gpu_id] [传给 src/data_collect/teleop_replay.py 的额外参数]
# 例: bash scripts/teleop_replay.sh heat_bread_microwave 0
#
# 与 collect_data.sh 一样,反复加载场景时渲染会泄漏显存(每个 episode 约 0.5 GB),因此每
# `ROBOSAFEJANUS_REPLAY_CHUNK` 条(默认 10)换一个新进程,新进程跳过 replay_info.json 中已有的 episode;
# 卡住的块在 `ROBOSAFEJANUS_REPLAY_CHUNK_TIMEOUT` 秒后被强杀。
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/XPolicyLab:${PYTHONPATH:-}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"

task_name=${1:?usage: teleop_replay.sh <task_name> [gpu_id] [extra args]}
gpu_id=${2:-0}
shift $(( $# < 2 ? $# : 2 ))

if ! command -v python >/dev/null 2>&1; then
  echo "[teleop_replay] 'python' not found; activate the sim env first: conda activate RoboSafeJanus" >&2
  exit 1
fi

if [[ "${ROBOSAFEJANUS_ALLOW_NGX_FAIL:-0}" != "1" ]]; then
  ngx_rc=0
  python "${PROJECT_ROOT}/scripts/internal/check_ngx.py" --quiet || ngx_rc=$?
  if [[ "$ngx_rc" == "1" ]]; then
    echo "[teleop_replay] NGX 不可用,已阻止本次重放(图像会糊)。修好后重跑;确认要无视设 ROBOSAFEJANUS_ALLOW_NGX_FAIL=1" >&2
    exit 125
  fi
fi

chunk=${ROBOSAFEJANUS_REPLAY_CHUNK:-10}
chunk_timeout=${ROBOSAFEJANUS_REPLAY_CHUNK_TIMEOUT:-$(( chunk * 180 + 300 ))}
idle_timeout=${ROBOSAFEJANUS_COLLECT_IDLE_TIMEOUT:-600}
first_idle=${ROBOSAFEJANUS_COLLECT_FIRST_IDLE:-1200}
fatal_grace=${ROBOSAFEJANUS_COLLECT_FATAL_GRACE:-120}

# 从额外参数中解析输出目录和配置名,用于定位 <config>_teleop 目录
save_dir=$(python src/data_collect/benchmark_layout.py --root hdf5)
env_cfg_type="arx_x5"
redo=0
extra_args=()
args=("$@")
for (( i = 0; i < ${#args[@]}; i++ )); do
  case "${args[i]}" in
    --save_dir)
      save_dir="${args[i + 1]}"
      extra_args+=("${args[i]}" "${args[i + 1]}")
      (( i++ ))
      ;;
    --env_cfg_type)
      env_cfg_type="${args[i + 1]}"
      extra_args+=("${args[i]}" "${args[i + 1]}")
      (( i++ ))
      ;;
    --redo)
      redo=1
      ;;
    *)
      extra_args+=("${args[i]}")
      ;;
  esac
done
config_name=$(awk '/^config_name:/ {print $2}' "env_cfg/${env_cfg_type}.yml")
out_dir="$(python src/data_collect/benchmark_layout.py "${save_dir}" "${task_name}")/${config_name:-${env_cfg_type}}_teleop"

if (( redo == 1 )); then
  echo "[teleop_replay] --redo: clearing previous replay outputs in ${out_dir} and re-rendering in chunks"
  rm -rf "${out_dir}/data" "${out_dir}/layout" "${out_dir}/preview_video" \
    "${out_dir}/replay_info.json" "${out_dir}/seed.txt" "${out_dir}/collect_info.json"
fi

# raw/ 中尚未记录在 replay_info.json 里的 episode 数(即待重放条数)。
pending() {
  python - "${out_dir}" <<'PY'
import json, os, sys
d = sys.argv[1]
raw = os.path.join(d, "raw")
names = [f[:-4] for f in os.listdir(raw) if f.endswith(".npz")] if os.path.isdir(raw) else []
info_path = os.path.join(d, "replay_info.json")
info = json.load(open(info_path)) if os.path.exists(info_path) else {}
print(sum(1 for n in names if n not in info))
PY
}

export CUDA_VISIBLE_DEVICES=${gpu_id}
# 循环直到没有待处理的 episode;若一个进程结束后待处理数没有减少,说明卡在同一条上,停止以免死循环
prev=-1
while :; do
  left=$(pending)
  (( left > 0 )) || break
  if (( left == prev )); then
    echo "[teleop_replay] no progress in the last process (${left} left); stopping" >&2
    exit 1
  fi
  prev=${left}
  echo "[teleop_replay] ${left} episodes left; new process for up to ${chunk}"
  PYTHONWARNINGS=ignore::UserWarning python -u scripts/internal/proc_watchdog.py --label replay_watchdog \
    --progress '\[replay\] ' --idle "${idle_timeout}" --first-idle "${first_idle}" \
    --fatal-grace "${fatal_grace}" --timeout "${chunk_timeout}" \
    --fatal-now "${ROBOSAFEJANUS_COLLECT_FATAL_NOW-Failed to create NGX context}" -- \
    python -u src/data_collect/teleop_replay.py \
    --task_name "${task_name}" \
    --enable_cameras \
    --headless \
    "${extra_args[@]}" \
    --max_episodes "${chunk}" \
    || {
      status=$?
      # 126/127:命令本身无法执行,重试也没用,直接退出。
      if (( status == 126 || status == 127 )); then
        echo "[teleop_replay] could not start python (status ${status}); stopping" >&2
        exit "${status}"
      fi
      if (( status == 125 )); then
        echo "[teleop_replay] NGX(DLSS)失效:渲染会糊,已停止重放;修好后重跑" >&2
        exit 125
      fi
      echo "[teleop_replay] process exited with status ${status} (timeout/crash); resuming in a fresh process"
    }
done
echo "[teleop_replay] done: all episodes in ${out_dir}/raw replayed (see replay_info.json)"
