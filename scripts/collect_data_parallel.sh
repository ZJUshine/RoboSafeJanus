#!/usr/bin/env bash
# 每张 GPU 跑多个 worker 并行采集脚本专家轨迹,结束后合并成一个数据集。
#   bash scripts/collect_data_parallel.sh <task_name> <episode_num> <gpu_ids> [传给 expert_collection.py 的额外参数]
# 例: bash scripts/collect_data_parallel.sh heat_egg_microwave 100 5,6,7 --keep_failed
#
# 单个采集进程约占 14–15 GB 显存(瓶颈在自身的 Python/物理循环),所以每张 GPU 由
# `ROBOSAFEJANUS_PER_GPU` 个 worker(未设时按显存 / 16 GB 自动取 1..5:24G→1,48G→3,84/96G→5)共享。
# 24G 卡开 2 个会挤爆显存,Vulkan 渲染失败后采出整条全黑的 episode(2026-12-18)。worker k 运行 scripts/collect_data.sh,seed 从
# 注意:本机 hierophant 的磁盘 IO 撑不住 8 卡 × 4,看板 / group_jobs 按 docs/servers.json 里 hierophant 的 `per_gpu: 2`
# 传入 ROBOSAFEJANUS_PER_GPU;直接跑本脚本时也建议本机显式设 ROBOSAFEJANUS_PER_GPU=2。
# start_seed + k * `ROBOSAFEJANUS_SEED_STRIDE`(默认 1000)开始,写到 <save_dir>/_shards/<task>/w<k>/;
# 全部结束后由 src/data_collect/merge_shards.py 合并到 <save_dir>/<group>/<safe_tasks|risky_tasks>/<task>/<config>/,采集和合并成功后删掉整个分片目录
# (``<save_dir>/_shards/<task>``,含各 worker 的 episode / seed.txt / logs);加 --keep_shards 可保留分片。
# 多物体任务(设计里有 multi 块):这次的总配额 --multi_quota n0:c0,n1:c1,...(干扰物个数:条数,和 = episode_num;
# 默认按 multi.mix 分 episode_num)由 benchmark_layout.py --split_quota 轮流分给各 worker,每个 worker 拿到自己的 --multi_quota。
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

task_name=${1:?usage: collect_data_parallel.sh <task_name> <episode_num> <gpu_ids> [extra args]}
episode_num=${2:?episode_num required}
IFS=, read -r -a gpus <<< "${3:?gpu_ids required, e.g. 5,6,7}"
shift 3

if [[ -n "${ROBOSAFEJANUS_PER_GPU:-}" ]]; then
  per_gpu=${ROBOSAFEJANUS_PER_GPU}
else
  gpu0_mib=$(nvidia-smi -i "${gpus[0]}" --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -d ' ' || true)
  if [[ "${gpu0_mib}" =~ ^[0-9]+$ ]]; then
    per_gpu=$(( gpu0_mib / 16000 ))
    (( per_gpu < 1 )) && per_gpu=1
    (( per_gpu > 5 )) && per_gpu=5
  else
    per_gpu=3
  fi
fi
stride_explicit=${ROBOSAFEJANUS_SEED_STRIDE:-}
stride=${ROBOSAFEJANUS_SEED_STRIDE:-1000}
save_dir=$(python src/data_collect/benchmark_layout.py --root hdf5)
start_seed=100000
env_cfg_type="arx_x5"
keep_shards=0
multi_quota=""
user_max_tries=0
extra=()
# --save_dir / --start_seed 由本脚本按 worker 重新分配,不透传;--keep_shards 由本脚本处理,也不透传;
# --env_cfg_type 既要用于取 config_name,也要透传
while (( $# )); do
  case "$1" in
    --save_dir) save_dir="$2"; shift 2 ;;
    --start_seed) start_seed="$2"; shift 2 ;;
    --keep_shards) keep_shards=1; shift ;;
    --multi_quota) multi_quota="$2"; shift 2 ;;
    --max_tries) user_max_tries="$2"; extra+=("$1" "$2"); shift 2 ;;
    --env_cfg_type) env_cfg_type="$2"; extra+=("$1" "$2"); shift 2 ;;
    *) extra+=("$1"); shift ;;
  esac
done
config_name=$(awk '/^config_name:/ {print $2}' "env_cfg/${env_cfg_type}.yml")
shard_root="${save_dir}/_shards/${task_name}"
plan_file="${shard_root}/shard_plan.json"
log_dir="${shard_root}/logs"
mkdir -p "${log_dir}"

max_parallel=$(( ${#gpus[@]} * per_gpu ))
(( max_parallel < 1 )) && max_parallel=1

# 首次运行写入 shard_plan.json;续采时直接读取原分片计划,保证换 GPU 数 / per_gpu 时不重切分片、不破坏多物体配额。
if [[ -f "${plan_file}" ]]; then
  echo "[collect_parallel] resuming existing shard plan from ${plan_file} (max ${max_parallel} concurrent workers on GPUs ${gpus[*]})"
else
  workers=${max_parallel}
  (( workers > episode_num )) && workers=${episode_num}
  per_worker_ep=$(( (episode_num + workers - 1) / workers ))
  per_worker_tries=$(( user_max_tries > 0 ? user_max_tries : 10 * per_worker_ep ))
  if [[ -z "${stride_explicit}" ]] && (( per_worker_tries > stride )); then
    stride=${per_worker_tries}
  fi
  if (( per_worker_tries > stride )); then
    echo "[collect_parallel] per-worker tries (${per_worker_tries}) exceed seed ranges of ${stride}; raise ROBOSAFEJANUS_SEED_STRIDE" >&2
    exit 1
  fi
  python - "${plan_file}" "${task_name}" "${config_name}" "${env_cfg_type}" "${episode_num}" "${workers}" "${start_seed}" "${stride}" "${multi_quota}" <<'PY'
import json, os, sys
sys.path.insert(0, os.getcwd())
from src.data_collect.benchmark_layout import format_quota, multi_quota, multi_spec, parse_quota, split_multi_quota

plan_path, task, cfg_name, env_type = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
total, workers, start_seed, stride, raw_q = int(sys.argv[5]), int(sys.argv[6]), int(sys.argv[7]), int(sys.argv[8]), sys.argv[9]
spec = multi_spec(task)
quotas = [""] * workers
total_quota = ""
if spec is not None:
    q = parse_quota(raw_q) if raw_q else multi_quota(spec["mix"], total)
    if sum(q.values()) != total:
        raise SystemExit(f"[collect_parallel] --multi_quota {raw_q} sums to {sum(q.values())}, not {total}")
    total_quota = format_quota(q)
    quotas = [format_quota(p) for p in split_multi_quota(q, workers)]
items = []
for k in range(workers):
    n = total // workers + (1 if k < total % workers else 0)
    items.append({"id": k, "episode_num": n, "start_seed": start_seed + k * stride, "multi_quota": quotas[k]})
plan = {
    "task_name": task,
    "config_name": cfg_name,
    "env_cfg_type": env_type,
    "episode_num": total,
    "start_seed": start_seed,
    "stride": stride,
    "multi_quota": total_quota,
    "workers": items,
}
tmp = plan_path + ".tmp"
with open(tmp, "w", encoding="utf-8") as fp:
    json.dump(plan, fp, indent=2)
os.replace(tmp, plan_path)
PY
fi

# 读取分片计划(每行:id episode_num start_seed saved multi_quota)
mapfile -t plan_rows < <(python - "${plan_file}" "${shard_root}" "${task_name}" "${config_name}" <<'PY'
import json, os, sys
plan = json.load(open(sys.argv[1], encoding="utf-8"))
shard_root, task, cfg = sys.argv[2], sys.argv[3], sys.argv[4]
if plan.get("task_name") != task:
    raise SystemExit(f"[collect_parallel] {sys.argv[1]} belongs to {plan.get('task_name')}, not {task}")
for w in plan["workers"]:
    k = int(w["id"])
    seed_f = os.path.join(shard_root, f"w{k}", task, cfg, "seed.txt")
    saved = len(open(seed_f).read().split()) if os.path.exists(seed_f) else 0
    print(f"{k}\t{w['episode_num']}\t{w['start_seed']}\t{saved}\t{w.get('multi_quota', '')}")
PY
)

echo "[collect_parallel] ${task_name}: ${#plan_rows[@]} shard(s), up to ${max_parallel} concurrent workers on GPUs ${gpus[*]}"

status=0
running_cnt=0
slot_idx=0
for row in "${plan_rows[@]}"; do
  IFS=$'\t' read -r k n w_seed w_saved w_quota <<< "${row}"
  if (( w_saved >= n )); then
    echo "[collect_parallel] worker ${k}: already complete (${w_saved}/${n}), skipping"
    continue
  fi
  if (( running_cnt >= max_parallel )); then
    wait -n || status=1
    running_cnt=$(( running_cnt - 1 ))
  fi
  gpu=${gpus[$(( slot_idx % ${#gpus[@]} ))]}
  slot_idx=$(( slot_idx + 1 ))
  quota_arg=()
  [[ -n "${w_quota}" ]] && quota_arg=(--multi_quota "${w_quota}")
  {
    echo "[collect_parallel] $(date -Iseconds) start worker ${k} (${w_saved}/${n}) on GPU ${gpu}"
    bash scripts/collect_data.sh "${task_name}" "${n}" "${gpu}" "${extra[@]}" "${quota_arg[@]}" \
      --save_dir "${shard_root}/w${k}" --start_seed "${w_seed}"
  } >> "${log_dir}/w${k}.log" 2>&1 &
  running_cnt=$(( running_cnt + 1 ))
  echo "[collect_parallel] worker ${k}: ${w_saved}/${n} episodes${w_quota:+ (multi ${w_quota})}, GPU ${gpu}, seeds from ${w_seed}, log ${log_dir}/w${k}.log"
  sleep 5  # 错开 Isaac 启动
done

# 等所有在途 worker 结束(任一失败则最终返回 1),然后合并分片;worker 失败时保留数据和日志供续采。
while (( running_cnt > 0 )); do
  wait -n || status=1
  running_cnt=$(( running_cnt - 1 ))
done
merge_args=(--task_name "${task_name}" --shard_root "${shard_root}" --save_dir "${save_dir}" --config_name "${config_name}")
if (( keep_shards || status )); then
  merge_args+=(--keep_shards)
  if (( status )); then
    echo "[collect_parallel] some workers failed; retaining shards and logs at ${shard_root}" >&2
  fi
else
  merge_args+=(--remove_shards)
fi
python src/data_collect/merge_shards.py "${merge_args[@]}"
echo "[collect_parallel] merged into $(python src/data_collect/benchmark_layout.py "${save_dir}" "${task_name}")/${config_name}"
exit "${status}"
