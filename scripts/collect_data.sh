#!/usr/bin/env bash
# 用 cuRobo 脚本专家采集轨迹。
#   bash scripts/collect_data.sh <task_name> [episode_num] [gpu_id] [传给 src/data_collect/expert_collection.py 的额外参数]
# 例: bash scripts/collect_data.sh heat_bread_microwave 50 0 --env_cfg_type arx_x5
#
# Isaac Sim 在反复加载场景时会泄漏渲染资源;单个进程跑几十个 episode 后会耗尽 RTX descriptor set
# ("Unable to allocate descriptor sets")并卡死。因此采集按每 `ROBOSAFEJANUS_COLLECT_CHUNK` 次尝试(默认 15)分块,
# 每块在一个新进程中从 `seed.txt` / `next_seed.txt` 续采。每块由 scripts/internal/proc_watchdog.py 看着:
# 出现 descriptor set / 显存耗尽报错后 `ROBOSAFEJANUS_COLLECT_FATAL_GRACE` 秒(默认 120)内没有新的 `[collect]` 行、
# 两条 `[collect]` 行之间超过 `ROBOSAFEJANUS_COLLECT_IDLE_TIMEOUT` 秒(默认 600;启动到第一行最多
# `ROBOSAFEJANUS_COLLECT_FIRST_IDLE` 秒,默认 1200)、或整块超过 `ROBOSAFEJANUS_COLLECT_CHUNK_TIMEOUT` 秒,就立刻强杀并续采。
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/XPolicyLab:${PYTHONPATH:-}"
export OMNI_KIT_ACCEPT_EULA="${OMNI_KIT_ACCEPT_EULA:-YES}"

task_name=${1:?usage: collect_data.sh <task_name> [episode_num] [gpu_id] [extra args]}
episode_num=${2:-50}
gpu_id=${3:-0}
shift $(( $# < 3 ? $# : 3 ))

if ! command -v python >/dev/null 2>&1; then
  echo "[collect_data] 'python' not found; activate the sim env first: conda activate RoboSafeJanus" >&2
  exit 1
fi

# NGX(DLSS)预检:库缺失 / 0 字节占位 / 版本对不上时,Isaac 会报 "Failed to create NGX context",
# DLAA 和 DL denoiser 全部失效 → 采到的图像发糊、偏色,整批数据不能用(2026-11-24 的教训)。
# 确认要无视时设 ROBOSAFEJANUS_ALLOW_NGX_FAIL=1。
if [[ "${ROBOSAFEJANUS_ALLOW_NGX_FAIL:-0}" != "1" ]]; then
  ngx_rc=0
  python "${PROJECT_ROOT}/scripts/internal/check_ngx.py" --quiet || ngx_rc=$?
  if [[ "$ngx_rc" == "1" ]]; then
    echo "[collect_data] NGX 不可用,已阻止本次采集(数据会糊)。修好后重采;确认要无视设 ROBOSAFEJANUS_ALLOW_NGX_FAIL=1" >&2
    exit 125
  fi
fi

# 分块大小与单块超时(秒)
chunk=${ROBOSAFEJANUS_COLLECT_CHUNK:-15}
chunk_timeout=${ROBOSAFEJANUS_COLLECT_CHUNK_TIMEOUT:-$(( chunk * 120 + 300 ))}
idle_timeout=${ROBOSAFEJANUS_COLLECT_IDLE_TIMEOUT:-600}
first_idle=${ROBOSAFEJANUS_COLLECT_FIRST_IDLE:-1200}
fatal_grace=${ROBOSAFEJANUS_COLLECT_FATAL_GRACE:-120}

# 从额外参数中解析出输出目录、配置名、起始 seed 和总尝试上限,用于定位 seed.txt / next_seed.txt 和控制循环
save_dir=$(python src/data_collect/benchmark_layout.py --root hdf5)
env_cfg_type="arx_x5"
start_seed=100000
max_tries=$(( episode_num * 10 ))
args=("$@")
for (( i = 0; i < ${#args[@]}; i++ )); do
  case "${args[i]}" in
    --save_dir) save_dir="${args[i + 1]}" ;;
    --env_cfg_type) env_cfg_type="${args[i + 1]}" ;;
    --start_seed) start_seed="${args[i + 1]}" ;;
    --max_tries) max_tries="${args[i + 1]}" ;;
  esac
done
config_name=$(awk '/^config_name:/ {print $2}' "env_cfg/${env_cfg_type}.yml")
out_dir="$(python src/data_collect/benchmark_layout.py "${save_dir}" "${task_name}")/${config_name:-${env_cfg_type}}"
seed_file="${out_dir}/seed.txt"
next_seed_file="${out_dir}/next_seed.txt"
inflight_file="${out_dir}/inflight_seed.txt"

# 已保存的成功 episode 数 = seed.txt 中的 seed 个数
saved() { [[ -f "${seed_file}" ]] && wc -w < "${seed_file}" || echo 0; }

# 当前进度的下一个 seed(含崩溃残留的 inflight_seed.txt),用于按真实消耗而非整块 chunk 扣减尝试次数
cur_next_seed() {
  python - "${seed_file}" "${next_seed_file}" "${inflight_file}" "${start_seed}" <<'PY'
import os, sys
seed_f, next_f, inflight_f, start = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
seeds = [int(x) for x in open(seed_f).read().split()] if os.path.exists(seed_f) else []
cur = max(seeds) + 1 if seeds else start
if os.path.exists(next_f):
    try:
        cur = max(cur, int(open(next_f).read().strip()))
    except ValueError:
        pass
if os.path.exists(inflight_f):
    try:
        inf = int(open(inflight_f).read().strip())
        if inf >= cur:
            cur = inf + 1
    except ValueError:
        pass
print(cur)
PY
}

export CUDA_VISIBLE_DEVICES=${gpu_id}
tries=0
# 每轮起一个新进程,最多尝试 n 次;脚本自己追加的 --max_tries 放在最后,覆盖用户传入的值(用户值只决定总上限)
while (( $(saved) < episode_num && tries < max_tries )); do
  n=$(( max_tries - tries < chunk ? max_tries - tries : chunk ))
  before_seed=$(cur_next_seed)
  echo "[collect_data] $(saved)/${episode_num} saved (tries ${tries}/${max_tries}); new process for up to ${n} attempts"
  PYTHONWARNINGS=ignore::UserWarning python -u scripts/internal/proc_watchdog.py --label collect_watchdog \
    --progress '\[collect\] ' --idle "${idle_timeout}" --first-idle "${first_idle}" \
    --fatal-grace "${fatal_grace}" --timeout "${chunk_timeout}" \
    --fatal-now "${ROBOSAFEJANUS_COLLECT_FATAL_NOW-Failed to create NGX context}" -- \
    python -u src/data_collect/expert_collection.py \
    --task_name "${task_name}" \
    --episode_num "${episode_num}" \
    --enable_cameras \
    --headless \
    "$@" \
    --max_tries "${n}" \
    || {
      status=$?
      # 126/127:命令本身无法执行,重试也没用,直接退出。
      if (( status == 126 || status == 127 )); then
        echo "[collect_data] could not start python (status ${status}); stopping" >&2
        exit "${status}"
      fi
      # 125:watchdog 的 --fatal-now 命中(NGX 失效)——接着采只会得到一批糊的图,直接停,不重试。
      if (( status == 125 )); then
        echo "[collect_data] NGX(DLSS)失效:渲染会糊,已停止采集;这批数据不能用,修好后重采" >&2
        exit 125
      fi
      # 3:expert_collection.py 发现物理状态坏了(articulation 炸了)主动退出
      echo "[collect_data] process exited with status ${status} (3 = broken physics, 124 = hung/timeout killed by watchdog, else crash); resuming in a fresh process"
    }
  after_seed=$(cur_next_seed)
  delta=$(( after_seed - before_seed ))
  (( delta < 1 )) && delta=1
  tries=$(( tries + delta ))
done
saved_num=$(saved)
if (( saved_num < episode_num )); then
  echo "[collect_data] incomplete: ${saved_num}/${episode_num} episodes in ${seed_file%/seed.txt}; attempt limit exhausted" >&2
  exit 1
fi
echo "[collect_data] done: ${saved_num}/${episode_num} episodes in ${seed_file%/seed.txt}"
