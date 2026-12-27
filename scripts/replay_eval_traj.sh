#!/usr/bin/env bash
# 重放评测轨迹 HDF5(支持轻量无图像 HDF5 与旧版全量 HDF5),校验 state / s1_trace 漂移并按需重渲染视频。
#
# 用法:
#   bash scripts/replay_eval_traj.sh <run_dir | episode_*.hdf5> [gpu_id] [传给 replay_traj.py 的额外参数]
# 例:
#   bash scripts/replay_eval_traj.sh eval_result/RoboSafeJanus/<task>/<policy>/arx_x5/<ckpt>/<run_id> 0 --render-video
#   bash scripts/replay_eval_traj.sh eval_result/.../data/episode_0000000.hdf5 0 --mode control --render-video --save-hdf5 --save-vision
set -euo pipefail

target=${1:?usage: replay_eval_traj.sh <run_dir|episode_*.hdf5> [gpu_id] [extra args]}
gpu_id=${2:-0}
shift $(( $# >= 2 ? 2 : 1 ))

if ! command -v python >/dev/null 2>&1; then
  echo "[replay_eval_traj] 'python' not found; activate the sim env first: conda activate RoboSafeJanus" >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/XPolicyLab:${PYTHONPATH:-}"
export OMNI_KIT_ACCEPT_EULA=YES
export CUDA_VISIBLE_DEVICES="${gpu_id}"
export PYTHONWARNINGS=ignore::UserWarning

exec python -u src/eval_client/replay_traj.py "${target}" --headless --enable_cameras "$@"
