# 数据采集与重放

本文对应 `src/data_collect/`、`task/RoboDojo/experts/` 与 `scripts/{collect_data,collect_data_parallel,teleop_collect,teleop_replay}.sh` 的当前实现。

---

## 0. 速览

两条采集管线,输出都是 XPolicyLab xspark v1.0 HDF5(与已发布的 RoboDojo 数据同格式),默认**只保存通过任务自身** `run_reward` **判定的 episode**:

| 管线           | 入口脚本                                                   | Python 入口                    | 录制内容              | 是否需要重放                           | 默认起始 seed | 输出目录                                    |
| ------------ | ------------------------------------------------------ | ---------------------------- | ----------------- | -------------------------------- | --------- | --------------------------------------- |
| 脚本专家(cuRobo) | `scripts/collect_data.sh` / `collect_data_parallel.sh` | `src/data_collect/expert_collection.py`   | 边执行边渲染相机,直接写 HDF5 | 否                                | `100000`  | `data/RoboSafeJanus-Benchmark-Preview/<group>/<level>/<task>/<config>/`        |
| PICO 遥操作     | `scripts/teleop_collect.sh`                            | `src/data_collect/teleop_collection.py` | 只录关节指令(不渲染观测相机)   | **是**,`scripts/teleop_replay.sh` | `200000`  | `data/RoboSafeJanus-Benchmark-Preview/<group>/<level>/<task>/<config>_teleop/` |

`<group>/<level>` 来自任务定义(入口 `task/robosafejanus_tasks.json` 列出组和子任务,内容在 `task/robosafejanus_tasks/<group>.json`,由 `benchmark_layout.load_tasks()` 合成):`<group>` 为任务所在组(如 `heat_X_microwave`),`<level>` 为 `safe_tasks` 或 `risky_tasks`,由 `src/data_collect/benchmark_layout.py` 计算(`python src/data_collect/benchmark_layout.py data/RoboSafeJanus-Benchmark-Preview <task>` 打印任务目录)。不在 JSON 中的任务、以及 `--save_dir` 不是 `RoboSafeJanus-Benchmark-Preview` 根目录时(如 `_shards/<task>/w<k>`、`/tmp/smoke`),仍是 `<save_dir>/<task>/`。

```
脚本专家:   collect_data.sh ──► expert_collection.py ──► data/RoboSafeJanus-Benchmark-Preview/<group>/<level>/<task>/<config>/{data,preview_video,layout}
并行:       collect_data_parallel.sh ──► N × collect_data.sh ──► _shards/<task>/w<k>/ ──► merge_shards.py ──► 同上
遥操作:     teleop_collect.sh ──► teleop_collection.py ──► data/RoboSafeJanus-Benchmark-Preview/<group>/<level>/<task>/<config>_teleop/raw/*.npz
                                                         │
            teleop_replay.sh ──► teleop_replay.py ◄──────┘──► data/RoboSafeJanus-Benchmark-Preview/<group>/<level>/<task>/<config>_teleop/{data,preview_video,layout}
```

- `<config>` 取自 `env_cfg/<env_cfg_type>.yml` 的 `config_name`,默认 `arx_x5`。
- **seed 段互不重叠**:评测布局用 `0..N`,脚本专家用 `100000+`,遥操作用 `200000+`,避免测试集泄漏。
- 运行前先 `conda activate RoboDojo`(`collect_data.sh` / `teleop_replay.sh` 会检查 `python` 是否可用)。所有脚本都会 `cd` 到仓库根并设置 `PYTHONPATH=.:XPolicyLab`。

### 代码地图

| 文件                                                                | 作用                                         | 什么时候要改             |
| ----------------------------------------------------------------- | ------------------------------------------ | ------------------ |
| `task/RoboDojo/experts/<task>.py`                                 | 每个任务的脚本专家,定义 `play_once(env)`              | 新任务 / 调专家成功率(最常改)  |
| `task/RoboDojo/config/<task>.yml`                                 | 物体类别、摆放范围、数量                               | 改采样分布              |
| `task/RoboDojo/tasks/<task>.py`                                   | `run_reward()` 成功判定、`gen_instruction()` 指令 | 改判定 / 指令(会影响评测,谨慎) |
| `env_cfg/<name>.yml` (+ `env_cfg/{robot,camera,sim,scene}/`)      | 机器人、相机、采集频率                                | 换机器人 / 相机 / 频率     |
| `src/data_collect/collect_env.py`                                 | 采集环境:运动原语、规划、录帧、判定                         | 加新原语、调规划容错         |
| `src/data_collect/grasp_gen.py` / `scripts/gen_grasps.sh`         | 用 GraspGenX 离线生成抓取缓存(`grasp_actor` 读取)     | 新物体 / 换夹爪          |
| `src/data_collect/layout_generator.py`                            | 从 YAML 随机采样布局                              | YAML 用到了未支持的写法     |
| `src/data_collect/common.py`                                      | 构建 env_cfg、布局 getter、`save_episode`        | 改保存内容 / 指令抽取方式     |
| `src/data_collect/hdf5_writer.py`                                 | HDF5 + mp4 写出                              | 改输出格式              |
| `src/data_collect/expert_collection.py`                                        | 脚本专家采集主循环、续采、失败分类                          | 改采集流程 / 参数         |
| `src/data_collect/merge_shards.py`                                | 合并并行 worker 的分片                            | 一般不改               |
| `src/data_collect/teleop_collection.py` / `xr_input.py` / `teleop_replay.py` | 遥操作录制、手柄输入、重放渲染                            | 改按键映射 / IK / 输入设备  |
| `src/data_collect/eval_layouts.py`                                | 为新任务 / 探针任务冻结评测布局                          | 需要新增评测布局时          |
| `src/data_collect/upload_to_modelscope.py`                        | 把 `data/RoboSafeJanus-Benchmark-Preview` 同步到 ModelScope 私有 dataset 仓库 | 一般不改               |
| `src/data_collect/upload_lerobot_to_modelscope.py`                | 把 `data/RoboSafeJanus-Benchmark-Lerobot-Preview` 的 v30/v21 导出同步到 ModelScope 私有 dataset 仓库 | 一般不改               |
| `src/data_collect/lerobot_v30_to_v21.py`                          | 从同任务的 LeRobot v3.0 导出派生 v2.1(`export_lerobot.sh` 调用)                | 一般不改               |
| `src/data_collect/upload_common.py`                               | 上传共用:本地 → 远端 `RoboSafeJanus/<task>/` 路径映射、dry-run 计划 | 一般不改               |
| `src/data_collect/sync_instructions.py`                           | 把已采集 hdf5 的 `instruction` 原地改成 `task/robosafejanus_tasks/<group>.json` 中的指令 | 确认一组任务的指令后   |
| `scripts/internal/task_success_spec.py`                           | 从 `run_reward` 提取成功判定,写进 `task/robosafejanus_tasks/<group>.json` 各任务的 `S1.S1.0.success`(只写判定本身,判定含义见 `docs/task_success_specs.md`) | 改了任务的 `run_reward` 后 |
| `scripts/internal/check_task_alignment.py`                        | 检查代码 / 配置 / 数据 / 远端仓库是否与任务定义(`task/robosafejanus_tasks`)对齐 | 改任务或上传前跑一遍   |

---

## 1. 布局从哪来(`--layout_source` / `--layout_template`)

`expert_collection.py` 和 `teleop_collection.py` 默认 `--layout_source random`:每个 seed 由 `LayoutGenerator.sample(seed)` 从任务 YAML **重新采样**物体摆放。房间 / 桌子 / 地面 / 背景 / 场景固定件(例如相机支架)取自一个**模板布局**,选择顺序(`layout_generator.find_template`):

1. `--layout_template <task 名 | json 路径>`:task 名会解析为 `Assets/Eval_Layout/RoboDojo/<config>/0/<task>_0.json`;
2. 否则任务自己的评测布局 `Assets/Eval_Layout/RoboDojo/<config>/0/<task>_0.json`;
3. 都没有时回退到 `stack_bowls_0.json`。

模板与当前任务**是同一个任务**时,只丢弃其 `Rigid`;来自**其他任务**时,只保留 `Geometry` 固定件,其余可动物体全部丢弃(避免串场)。任务 YAML 里自己定义了 label 的 `Geometry` / `Articulation` / `Fluid` 会重新采样,模板里的同名记录会被移除。

**LayoutGenerator 支持的 YAML 写法**(否则抛 `UnsupportedLayoutError`):

| 对象类型                        | 支持                                                                                                                                                                                                                                                |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `Rigid`                     | `relative_plane: Table` + `xlim`/`ylim`(`xlim` 可以是多段,如 `[[-0.3,-0.05],[0.05,0.3]]`)、`zlim`、`qpos`、`rotate_rand`/`rotate_deg`、`margin`、`common.physics` 覆盖;或 `relative_plane: <固定件 label>/<support tag>` 放到固定件的支撑面上(如 `bread_shelf/bread_shelf/0`) |
| `Geometry` / `Articulation` | 放在 Table 上同 Rigid 采样(`zlim` 为相对桌面高度);不在 Table 上的必须能在模板中找到同 label 记录,原样复制                                                                                                                                                                          |
| `Fluid`                     | 跟随其 `relative_plane` 指向的 Rigid,保持模板中相对父物体的偏移 —— **模板必须含有该 Fluid**                                                                                                                                                                                 |
| `select_mode.mode`          | `same` / `unique` / `category_unique` / `allow_duplicate`                                                                                                                                                                                         |
| `select_mode.nums`          | `int`、`[n]`、或闭区间 `[min, max]`(每个布局随机)                                                                                                                                                                                                             |
| 其他(`Garment`、`Dynamic` 等)   | 不支持,只能 `--layout_source eval` 或扩展 `layout_generator.py`(见 7.5)                                                                                                                                                                                    |

物体之间按「xy 平面圆盘不重叠」放置(半径 = 旋转后 bbox 在 xy 的最大半径 + `margin`)。某个 seed 放不下时,会用 `"{seed}/{attempt}"` 派生 seed 重抽整个布局(最多 20 次),仍是确定性的。

> ⚠️ **任务依赖固定件(垃圾桶、传送带、面包架……)或 Fluid、且还没有自己的评测布局时,必须用** `--layout_template` **指向一个固定件相同的任务**。否则会回退到 `stack_bowls`,场景缺少固定件,专家会在 `get_obj_pose("<label>")` 处报 `No instance found with label ...`。
>
> ```bash
> bash scripts/collect_data.sh <new_task> 100 0 --layout_template <有相同固定件的任务>
> ```

`--layout_source eval` 会按 `seed % N` 循环使用 `Assets/Eval_Layout/.../<task>_<i>.json`,**仅用于调试和验证评测布局**,会造成测试集泄漏,不要混进训练数据。

---

## 2. 脚本专家采集

### 2.1 单进程:`scripts/collect_data.sh`

```bash
# bash scripts/collect_data.sh <task> [episode_num=50] [gpu_id=0] [expert_collection.py 额外参数...]

# 1) 冒烟:采 1 条,最多试 5 个 seed,打开专家日志;失败视频落到 data/debug/ 下方便回看
ROBODOJO_COLLECT_LOG=INFO ROBODOJO_COLLECT_CHUNK=5 \
  bash scripts/collect_data.sh heat_egg_microwave 1 0 --max_tries 5 --save_fail_video \
  --save_dir data/debug/$(date +%Y%m%d)_heat_egg_microwave_smoke

# 2) 批量
bash scripts/collect_data.sh heat_egg_microwave 100 0

# 3) 同时保留失败尝试(用作负样本 / 排查)
bash scripts/collect_data.sh heat_egg_microwave 100 0 --keep_failed
```

脚本固定加 `--enable_cameras --headless`,并在末尾追加自己的 `--max_tries <本块尝试数>`(argparse 取最后一个值,所以用户传的 `--max_tries` 只被脚本用来算**总**上限)。

`**expert_collection.py` 参数**:

| 参数                                      | 默认                       | 说明                                                        |
| --------------------------------------- | ------------------------ | --------------------------------------------------------- |
| `--task_name`                           | 必填                       | 同时决定专家模块 `task/RoboDojo/experts/<task>.py`                |
| `--env_cfg_type`                        | `arx_x5`                 | `env_cfg/<name>.yml`                                      |
| `--episode_num`                         | `50`                     | 目标**成功**条数(含已有的)                                          |
| `--start_seed`                          | `100000`                 | 首个布局 seed(只在没有 `seed.txt`/`next_seed.txt` 时生效)            |
| `--max_tries`                           | `0` = `10 × episode_num` | 尝试次数上限                                                    |
| `--save_dir`                            | `data/RoboSafeJanus-Benchmark-Preview`          | 输出根目录                                                     |
| `--layout_source` / `--layout_template` | `random` / 无             | 见第 1 节                                                    |
| `--no_video`                            | 关                        | 不写 `preview_video/`                                       |
| `--save_fail_video`                     | 关                        | 失败尝试写 `video_fail/seed_<seed>_<camera>.mp4`               |
| `--keep_failed`                         | 关                        | 失败尝试(布局不稳除外)写到 `<save_dir>/<task>_failed/<config>/`,见 2.4 |

**环境变量**:

| 变量                               | 默认                | 作用                                                         |
| -------------------------------- | ----------------- | ---------------------------------------------------------- |
| `ROBODOJO_COLLECT_CHUNK`         | `15`              | 每个 Python 进程最多尝试几次                                         |
| `ROBODOJO_COLLECT_CHUNK_TIMEOUT` | `chunk×120+300` 秒 | 单个进程超时后强杀并续采                                               |
| `ROBODOJO_COLLECT_LOG`           | `WARNING`         | `task.`* logger 的级别(专家里 `logging.getLogger(__name__)` 的输出) |

### 2.1.1 NGX(DLSS)前置检查

采集走的是同样的 Isaac 渲染管线:`libnvidia-ngx` 缺失 / 是 0 字节占位时 Isaac 会报
`Failed to create NGX context`,DLAA 和 DL denoiser 失效,**采出来的图像发糊、偏色,整批数据作废**
(2026-11-24 在 Autodl-312 上采的 `put_cleaner_refrigerator` 就是这样,已删)。所以:

- `collect_data.sh` 启动前跑 `scripts/internal/check_ngx.py`,有问题直接拒绝启动(退出码 125);
- 运行中出现该报错时 `proc_watchdog.py --fatal-now` 立刻杀掉进程,脚本不再续采(退出码 125);
- 确实要在没有 NGX 的机器上采,设 `ROBODOJO_ALLOW_NGX_FAIL=1`;
- 新远端机器第一次用之前先自查(判据和修法见 `docs/model_evaluation.md` 3.3.1)。

### 2.2 分块与续采

Isaac Sim 反复加载场景会泄漏渲染资源,单进程跑几十条后可能卡死(`Unable to allocate descriptor sets`)。所以 `collect_data.sh` 每 `ROBODOJO_COLLECT_CHUNK` 次尝试就起一个新进程;进程崩溃 / 超时只打印一行然后继续(退出码 126/127 = Python 起不来,直接退出)。续采依据输出目录里的两个文件:

- `seed.txt`:已成功 seed 列表(空格分隔,条数 = 已保存 episode 数,也决定 `episode_<i>` 编号);
- `next_seed.txt`:下一个要尝试的 seed(跳过已失败的)。

因此:**中断后重跑同一条命令即可续采**;调大 `episode_num` 会接着往下采;要从头来就删除整个 `data/RoboSafeJanus-Benchmark-Preview/<group>/<level>/<task>/<config>/`。
达到尝试上限仍未采满时,脚本打印 `incomplete` 并返回非零。

### 2.3 多进程并行:`scripts/collect_data_parallel.sh`

单个采集进程约占 9–12 GB 显存、半张卡(瓶颈在自身的 Python/物理循环),可以每卡跑多个 worker:

```bash
# bash scripts/collect_data_parallel.sh <task> <episode_num> <gpu_ids> [expert_collection.py 额外参数...]
ROBODOJO_PER_GPU=2 bash scripts/collect_data_parallel.sh heat_egg_microwave 100 5,6,7 --keep_failed
```

- worker 数 = `GPU 数 × ROBODOJO_PER_GPU`,不超过 `episode_num`;episode 均分。
- `ROBODOJO_PER_GPU` 未设时:看板 / `group_jobs` 按 `docs/servers.json` 的机器配置取(写了 `per_gpu` 用它,如本机 hierophant 是 2;否则按显存 / 12 GB:24G→2、48G→4、84/96G→5);直接跑 `collect_data_parallel.sh` 时按第一张卡显存 / 12 GB,1..5。
- 本机 hierophant 的磁盘 IO 撑不住太多进程:总 worker 控制在 ~14 以内(8 卡全用时每卡 2 个),否则可能整机卡死。
- worker `k` 用 seed 段 `start_seed + k × ROBODOJO_SEED_STRIDE`(默认 1000),写到 `<save_dir>/_shards/<task>/w<k>/`,日志在 `_shards/<task>/logs/w<k>.log`。每个 worker 启动间隔 5 s。
- 每个 worker 最多尝试 `10 × 分到的条数`,必须 ≤ stride,否则脚本报错退出(调大 `ROBODOJO_SEED_STRIDE`)。
- 全部结束后自动运行 `merge_shards.py`:按 worker 顺序把成功 episode 复制、**重新编号**到 `<save_dir>/<task>/<config>/`,失败的复制到 `<task>_failed/<config>/`,汇总 `collect_info.json`。已存在于目标 `seed.txt` / `fail_info.jsonl` 的 seed 会跳过。分片续采记录仍在时,重跑会续采并重新合并;默认完整清理后,再次采集新数据需用 `--start_seed` 指定新的、不重叠的 seed 段。
- 手动合并:
  ```bash
  python src/data_collect/merge_shards.py --task_name heat_egg_microwave \
    --shard_root data/RoboSafeJanus-Benchmark-Preview/_shards/heat_egg_microwave --config_name arx_x5
  ```
- 合并是**复制后删除**:每条 episode 在目标中存在且大小一致后,才删掉分片里的 hdf5 / layout / 预览视频;分片的 `video_fail/` 也一并删除。目标中缺失或大小不一致的 episode 不删,并打印提示。加 `--keep_shards` 可以只复制不删。
- `collect_data_parallel.sh` 在所有 worker 和合并均成功后删掉整个分片目录 `<save_dir>/_shards/<task>`(`--remove_shards`,含各 worker 的 `seed.txt` / `next_seed.txt` / `collect_info.json` / `logs/`),不留续采记录;最后一个任务清理后,空的 `_shards/` 也删除。任一 worker 失败时仍合并已采集的数据,保留分片和日志供续采,并返回非零。有 episode 在目标中缺失、大小不一致,或目录内还有未记录的数据 / 其他配置时,也保留分片目录并返回非零。并行采集或手动合并加 `--keep_shards` 则保留所有分片文件;它与 `--remove_shards` 互斥。
- 清理旧版本遗留的记录和日志,可在上面的手动合并命令后加 `--remove_shards`;脚本会先核对对应的目标 HDF5 和剩余数据,验证通过后才删除目录。

### 2.4 失败分类与 `--keep_failed`

`expert_collection.py` 对每次尝试的结果分类:

| `fail_type`    | 来源                                                                                        | 典型信息 / 处理                                                                                                                         |
| -------------- | ----------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------- |
| `unstable`     | `reset_with_layout` 里布局沉降不稳 (`UnStableError`)                                             | 偶发可忽略;大量出现说明 YAML 摆放范围/姿态有问题。**不会**被 `--keep_failed` 保存                                                                           |
| `plan_failed`  | `PlanFailError`(cuRobo 无解、只有越界解、候选链都不可达;`grasp_actor` 没有通过过滤的 GraspGenX 候选)               | `none of N candidate chains is reachable` → 增加候选或收窄 `xlim/ylim`;`no GraspGenX grasp ... passes the filters` → 放宽 `grasp_actor` 过滤 |
| `expert_error` | 专家抛出的其他异常(如 `GraspLostError`、`KeyError`;缺抓取缓存时的 `FileNotFoundError`) | 会打印 traceback;看异常信息;`no GraspGenX grasps for ...` → 先跑 `gen_grasps.sh`(7.10 节)                                                    |
| `check_failed` | 专家跑完,`check_success()` 未通过                                                                | 信息里列出未通过的检查项,例如 `['is_A_fluid_in_B (on rising_edge of is_axis_up)']`;配合 `--save_fail_video` 看                                     |

`--keep_failed` 输出(与成功目录结构相同):

```
data/RoboSafeJanus-Benchmark-Preview/<group>/<level>/<task>_failed/<config>/
  data/episode_0000000.hdf5        额外有 meta/{success, fail_type, fail_reason, seed}
  preview_video/  layout/
  fail_info.jsonl                  每行 {"episode","steps","success","fail_type","fail_reason","seed"}
```

只有进入了 `play_once` 且录到 ≥ 2 帧的尝试才会保存。

统计日志里的失败原因:

```bash
grep -E "\] seed=.*failed" <log> | sed 's/.*failed: //' | sort | uniq -c
```

### 2.5 复现单个 seed

布局只由 seed 决定(cuRobo 规划不保证逐帧一致),用临时目录单独重跑:

```bash
ROBODOJO_COLLECT_LOG=INFO bash scripts/collect_data.sh heat_egg_microwave 1 0 \
  --start_seed 100013 --max_tries 1 --save_dir /tmp/debug --save_fail_video
```

### 2.6 输出

```
data/RoboSafeJanus-Benchmark-Preview/<group>/<level>/<task>/<config>/
  data/episode_0000000.hdf5                     XPolicyLab HDF5
  preview_video/episode_0000000_<camera>.mp4    每路相机一个,collect_freq Hz (默认 25)
  layout/episode_0000000.json                   该 episode 的完整布局(可用于复现 / 重放)
  seed.txt / next_seed.txt                      续采位置
  collect_info.json                             success / fail_this_run / tries_this_run / fail_types_this_run
  video_fail/seed_<seed>_<camera>.mp4           仅 --save_fail_video
```

### 2.7 离线可行性扫描:`scripts/feasibility_scan.sh`

调专家参数之前先看规划本身走不走得通。对每个 seed 照常载入布局,但专家的运动**不执行物理**(关节直接置到规划终点,
夹爪合拢时物体刚性挂到 TCP 上),每个 seed 约 10 秒:

```bash
# bash scripts/feasibility_scan.sh <task> [num_seeds=50] [gpu_id=0] [feasibility_scan.py 额外参数...]
bash scripts/feasibility_scan.sh heat_sandwich_microwave 50 0
bash scripts/feasibility_scan.sh heat_sandwich_microwave 50 0 --funnel_grasps 20   # 漏斗看更多抓取候选
python src/data_collect/feasibility_scan.py --task_name heat_sandwich_microwave --summarize  # 只重新汇总
```

- **干跑**:`play_once` 原样运行,不报 `PlanFailError` 就算 `plan_ok`,失败按段归类(`no_grasp_candidate` /
  `grasp_or_release_pred` / `release_after_prepare` / `retreat` / `return` …)。
- **漏斗**(只对用 `common._pick_place_direct` 的专家):前 `--funnel_grasps` 个抓取候选逐段规划
  `grasp → release_pred → prepare → release → retreat → return`,并对每个松手位姿单独解带碰撞的 IK,
  区分"松手位姿本身到不了"和"到得了但路径规划不出来"。
- **布局**:按 `plan_ok` / 失败分别列出各物体的 xy 范围,用来收窄 YAML 的 `xlim` / `ylim`。
- 输出 `data/debug/feasibility/<task>/scan.jsonl`(可续跑,换参数重扫前删掉或换 `--out_dir`)和 `summary.json`。

怎么读:干跑通过率低 → 是可达性 / 布局 / 资产问题,先改布局或资产,调专家常数没用;干跑通过率高、真实采集
成功率低 → 是物理问题(物体在指间滑动 / 下荡、推动固定件),用 `--save_fail_video` 看是哪一段。
直接用 `env.execute` 发关节序列的专家(`pour_common`)干跑结果不可信。

---

## 3. PICO 遥操作

### 3.1 前置条件

- 本机运行 XRoboToolkit PC 服务:`/opt/apps/roboticsservice/runService.sh`;头显上的 XRoboToolkit App 已连接本机。
- SDK 默认路径 `/opt/apps/roboticsservice/SDK/x64/libPXREARobotSDK.so`,其他位置用 `--xrt_sdk` 指定。启动 3 s 内连不上服务会报错退出。
- **非 headless**:操作者看着显示器上的 Isaac Sim 窗口操作(脚本默认不加 `--headless`)。

```bash
# bash scripts/teleop_collect.sh <task> [episode_num=50] [gpu_id=0] [teleop_collection.py 额外参数...]
bash scripts/teleop_collect.sh heat_egg_microwave 20 0

# 无头显测试整条管线(脚本化手柄输入:右手抓取-移动-开合-保存)
bash scripts/teleop_collect.sh heat_egg_microwave 1 0 --input scripted --headless
```

### 3.2 手柄操作(左手柄 → `left_arm`,右手柄 → `right_arm`)

| 按键          | 作用                                 |
| ----------- | ---------------------------------- |
| 握持键(grip)按住 | 离合:手臂跟随手柄**相对于按下时刻**的位移和转动;松开即脱离   |
| 扳机(trigger) | 夹爪,松开 = 张开,扣下 = 闭合(连续值)            |
| 右手 A        | 双臂在关节空间回到初始位姿(会被录制;再按 grip 可打断)    |
| 右手 B        | 结束:运行成功判定,通过(或 `--keep_failed`)则保存 |
| 左手 Y        | 放弃本次尝试,加载下一个布局                     |

- 物理在第一次按 grip / trigger 之前是暂停的,可以先看清布局。
- 手部运动按「操作者面向机器人前方 +y(Isaac 窗口视角)」映射。面对显示器时长按 PICO 键重新校准,或用 `--operator_yaw <deg>` 旋转映射。
- 某只手柄追踪丢失超过 0.3 s 视为松开 grip,恢复后需重新按 grip。
- 终端每 10 s 打印控制频率和实时因子(`x real time`);低于 1 说明仿真跟不上。

### 3.3 `teleop_collection.py` 参数

| 参数                                      | 默认             | 说明                                                        |
| --------------------------------------- | -------------- | --------------------------------------------------------- |
| `--episode_num`                         | `50`           | **本次会话**要保存的条数                                            |
| `--start_seed`                          | `200000`       | 首个布局 seed(有 `next_seed.txt` 时从那里续)                        |
| `--layout_source` / `--layout_template` | `random` / 无   | 同第 1 节                                                    |
| `--input`                               | `xrobotoolkit` | `scripted` = 无头显测试                                        |
| `--control_hz`                          | `50`           | IK / 渲染频率(仿真时间);每 tick 的物理步数 = `round(1/(control_hz·dt))` |
| `--pos_scale`                           | `1.0`          | 手移动 1 m 时末端移动多少 m                                         |
| `--max_joint_step`                      | `0.05`         | 每 tick 每关节最大变化(rad),即限速                                   |
| `--home_joint_step`                     | `0.02`         | 右手 A 回零时的限速                                               |
| `--ik_damping`                          | `0.05`         | 阻尼最小二乘 IK 的 λ,奇异点附近抖动时调大                                  |
| `--operator_yaw`                        | `0`            | 手→机器人映射绕 z 旋转(度)                                          |
| `--keep_failed`                         | 关              | 判定失败也保存                                                   |
| `--keep_cameras`                        | 关              | 录制时也渲染观测相机(调试用,会变慢)                                       |

### 3.4 输出(还不能直接训练)

```
data/RoboSafeJanus-Benchmark-Preview/<group>/<level>/<task>/<config>_teleop/
  raw/episode_0000000.npz     每个物理步的关节/夹爪指令(pos.* / vel.*, float64)、chunk_lens、
                              meta(task、env_cfg_type、seed、完整 layout、dt、substeps、teleop_success、末态关节)
  next_seed.txt               续采位置
```

---

## 4. 重放遥操作数据:`scripts/teleop_replay.sh`

`teleop_replay.py` 对每个 `raw/*.npz`:用**同一个布局和 seed** reset,把录下的指令按原控制路径逐步执行,同时渲染观测相机,**再次运行成功判定**,通过才写 HDF5。

```bash
# bash scripts/teleop_replay.sh <task> [gpu_id=0] [teleop_replay.py 额外参数...]
bash scripts/teleop_replay.sh heat_egg_microwave 0

# 回放失败的也写出来(排查用)
bash scripts/teleop_replay.sh heat_egg_microwave 0 --keep_failed

# 全部重新渲染(例如改了相机配置):必须直接调用 python,单进程跑
PYTHONPATH=.:XPolicyLab CUDA_VISIBLE_DEVICES=0 python src/data_collect/teleop_replay.py \
  --task_name heat_egg_microwave --enable_cameras --headless --redo
```

> `.sh` 只统计「既无 HDF5 也不在 `replay_info.json`」的 episode;给 `.sh` 传 `--redo` 只会打印警告,若所有 episode 都已处理过,循环直接结束、**什么都不会重渲**。

| 参数                              | 说明                                         |
| ------------------------------- | ------------------------------------------ |
| `--env_cfg_type` / `--save_dir` | 必须与录制时一致(任务名、`env_cfg_type`、`dt` 不一致会直接报错) |
| `--keep_failed`                 | 回放未通过判定也写 HDF5                             |
| `--redo`                        | 重新渲染已有 HDF5 的 episode                      |
| `--no_video`                    | 不写预览视频                                     |
| `--max_episodes`                | 本进程最多处理条数(`.sh` 分块时自动设置)                   |

- **分块**:每 `ROBODOJO_REPLAY_CHUNK`(默认 10)条换新进程,超时 `ROBODOJO_REPLAY_CHUNK_TIMEOUT`(默认 `chunk×180+300` 秒)。重跑即续跑;一个进程没有任何进展时脚本停下,避免死循环。
- `**replay_info.json`**:每条的 `seed`、回放 `success`、`joint_drift`(回放末态与录制末态的最大关节误差,正常约 `1e-18` rad)。drift 明显偏大说明回放不确定(例如录制后改了物理 / 控制 / 机器人配置),需要重新录制。
- 重放后目录结构与脚本专家相同:`data/`、`preview_video/`、`layout/`,外加保留的 `raw/`。

脚本专家数据**不需要**重放。

---

## 5. 检查采集结果

```bash
D=data/RoboSafeJanus-Benchmark-Preview/<group>/<level>/<task>/<config>
ls $D/data | wc -l                                  # 条数
cat $D/collect_info.json
python -c "import h5py; h5py.File('$D/data/episode_0000000.hdf5').visititems(lambda n,o: print(n, getattr(o,'shape','')))"
# 抽帧(第 90 帧 / 最后一帧)
ffmpeg -loglevel error -i $D/preview_video/episode_0000000_cam_head.mp4 -vf "select=eq(n\,90)" -frames:v 1 mid.png
ffmpeg -loglevel error -sseof -0.5 -i $D/preview_video/episode_0000000_cam_head.mp4 -frames:v 1 last.png
```

**HDF5 结构**(`hdf5_writer.py`,T = 录到的帧数,存 T-1 步,数组均为 float64):

| 键                                                             | 内容                                                          |
| ------------------------------------------------------------- | ----------------------------------------------------------- |
| attrs `fix_obs_shift_rgb`                                     | `"shift_drop_first_drop_last+rgb_jpeg"`(图像已与同一步状态对齐)        |
| `data_format_version`                                         | `"v1.0"`                                                    |
| `instruction`                                                 | 一条语言指令:`random.Random(seed).choice(gen_instruction 模板)`     |
| `additional_info/frequency`                                   | 采集频率(int64)                                                 |
| `state/<arm>_{arm_joint_states, ee_joint_states, ee_poses}`   | 第 t 帧;`ee_joint_states` 归一化,1 = 张开;位姿 `[x,y,z,qw,qx,qy,qz]` |
| `state/<arm>_delta_ee_poses`                                  | 乘上机器人 `delta_matrix` 后的末端位姿                                 |
| `action/<arm>_{arm_joint_states, ee_joint_states, ee_poses}`  | 第 t+1 帧(即下一帧状态)                                             |
| `vision/<camera>/colors`                                      | JPEG 字节串 `(T-1,)`                                           |
| `vision/<camera>/{shape, intrinsic_matrix, extrinsic_matrix}` | `(3,)`、`(3,3)`、逐帧 `(T-1,4,4)` camera-to-world               |
| `meta/`*                                                      | 仅 `--keep_failed` 的失败样本                                     |

`<arm>` 在双臂时为 `left_` / `right_`,单臂时为空前缀。

建议至少抽查几条视频,确认成功判定没有被「钻空子」(例如物体被碰进目标区域而非按预期放入)。

---

## 6. 典型流程:给一个新任务采数据

1. 确认任务本身能跑:`task/RoboDojo/config/<task>.yml` + `task/RoboDojo/tasks/<task>.py` 存在、类名 == 模块名、`run_reward()` 有意义。
2. 确认布局:检查 YAML 是否在第 1 节的支持范围;依赖固定件 / Fluid 时找一个可用的 `--layout_template`。
3. 生成抓取缓存:`bash scripts/gen_grasps.sh <task> 0`(7.10 节)。
4. 写专家 `task/RoboDojo/experts/<task>.py`(第 7.1 节)。
5. 本地 GPU 冒烟:`ROBODOJO_COLLECT_LOG=INFO ROBODOJO_COLLECT_CHUNK=5 bash scripts/collect_data.sh <task> 1 0 --max_tries 5 --save_fail_video --save_dir /tmp/smoke`,看视频。
6. 小批量(10 条)看成功率和失败分布(2.4),针对性调专家。
7. 本地正式采集 100 条:`bash scripts/collect_data_parallel.sh <task> 100 <gpu_ids>`。
8. 抽查(第 5 节)。
9. 若在外部服务器上采集,把数据拉回本地(8.6 节)。

冒烟和调专家建议在本地 GPU 上完成;正式采集可以放到外部服务器上跑,采完再拉回本地(8.6 节)。

---

## 7. 人为修改指南

### 7.1 新增 / 修改脚本专家(最常见)

文件:`task/RoboDojo/experts/<task>.py`,文件名必须与任务名一致,必须定义 `play_once(env)`。`expert_collection.py` 通过 `importlib.import_module("task.RoboDojo.experts.<task>")` 加载。`play_once` 正常返回 → 运行成功判定;抛异常 → 记为失败。

RoboSafeJanus 任务的专家和 `tasks/`、`config/` 一样按任务组组织(实际文件在 `task/RoboSafeJanus/experts/`,`task/RoboDojo/experts/` 下是软链接):

| 文件 | 内容 |
| :-- | :-- |
| `experts/<task>.py` | 只给出本任务的 `Spec`(或目标类)并调用组模块的 `play_once`,通常不到 10 行 |
| `experts/<group>.py`(如 `heat_X_microwave.py`、`put_X_toaster.py`) | 该组共用的专家:`Spec` 定义、组内的抓取 / 松手位姿 / 碰撞世界,`play_once(env, spec)` |
| `experts/common.py` | 各组共用的抓取 / 规划工具:`_pick_place_direct`(三段运动、每段一次 cuRobo 规划)、`_run_direct`、碰撞球、`_plan_once` 等;流程函数读模块级 `common.ARM`,用左臂的组运行期间临时改它 |
| `experts/pour_common.py` | 倒液体的公用流程(`Vessel` / `Target`),RoboDojo 的 `pour_liquid_into_cup` 专家在用(旧的 pour_water_X / pour_oil_X 组 2026-11-27 已删) |

组内新增任务时只加 `experts/<task>.py`(以及 `task/RoboDojo/experts/` 下的软链接);组间共用的代码放 `common.py`,不要让一个组去 import 另一个组的模块。

`env` 是 `collect_env.py` 里的 `CollectEnv`(任务类的子类),可用接口:

**查询**

| 接口                                                                         | 说明                                                      |
| -------------------------------------------------------------------------- | ------------------------------------------------------- |
| `get_obj_pose(label)`                                                      | 物体位姿 `[x,y,z,qw,qx,qy,qz]`(env 坐标系)                     |
| `get_obj_extents(label)`                                                   | 物体 aligned bbox 尺寸                                      |
| `scene_manager.layout_manager.get_instance_metadata(env_idx=0, label=...)` | 物体完整 metadata(bbox 顶点、`active`/`passive` 接触点等)          |
| `get_arm_pose(arm)` / `get_arm_joints(arm)`                                | `ee_link` 位姿 / 关节角;`arm` ∈ `"left_arm"`, `"right_arm"`  |
| `init_endpose[arm]` / `init_joints[arm]`                                   | 本 episode 开始时的末端位姿 / 关节角                                |
| `is_held(arm, label, tol=0.08)`                                            | 物体中心是否在夹爪中心(TCP)`tol` 米内                                |
| `tcp_to_ee(arm, tcp_pose)`                                                 | 夹爪中心位姿 → 规划器需要的 `ee_link` 位姿(沿 ee x 轴后退 `gripper_bias`) |
| `top_down_quat(yaw)`                                                       | 自上而下抓取朝向:ee x 轴(接近方向)朝下,y 轴(手指方向)在桌面内角度 `yaw`           |

**规划(只算,不执行)**

| 接口                                           | 说明                                                 |
| -------------------------------------------- | -------------------------------------------------- |
| `plan_to_pose(arm, pose, start_joints=None)` | cuRobo 规划到 ee 位姿;失败抛 `PlanFailError`               |
| `plan_to_joints(arm, joints)`                | 关节空间规划                                             |
| `plan_chain(arm, [pose1, pose2, ...])`       | 依次规划多段;任一段失败返回 `None`                              |
| `choose_chain(arm, [[...], [...], ...])`     | 返回第一个可规划的候选链 `(index, plans)`;全失败抛 `PlanFailError` |

**执行(会推进物理并录帧)**

| 接口                                                                             | 说明                                                   |
| ------------------------------------------------------------------------------ | ---------------------------------------------------- |
| `execute_plan(arm, plan, slow=1.0)`                                            | 执行一个规划结果并等待到位;`slow>1` 按比例放慢(搬运液体等)                  |
| `move(arm, pose)`                                                              | `plan_to_pose` + `execute_plan`                      |
| `together_move(left_pose, right_pose)`                                         | 双臂同时                                                 |
| `move_by_displacement(arm, x, y, z, move_axis="world", straight=False)`        | 末端相对位移;`move_axis="arm"` 时沿接近方向后退 `z` 米(同 RoboTwin)  |
| `move_straight(arm, delta, step=0.01)`                                         | 末端沿 `delta` 走直线(每段 `step` 米分别规划),失败抛 `PlanFailError` |
| `move_up(arm, heights, slow=1.0)`                                              | 竖直抬升,依次尝试 `heights` 中的高度,取第一个可达的                     |
| `open_gripper(arm)` / `close_gripper(arm)` / `set_gripper(arm, val, steps=60)` | 夹爪,`val` 1 = 开,0 = 关;从上一次**指令值**线性过渡                 |
| `back_to_origin(*arms)`                                                        | 关节空间回到初始位姿(默认所有臂)                                    |
| `delay(steps)`                                                                 | 空等若干物理步                                              |
| `execute(*seqs)`                                                               | 底层:并行执行多条控制序列                                        |

**抓取 / 放置(参照 RoboTwin 的** `grasp_actor` **/** `place_actor`**)**

| 接口                                                                                                                  | 说明                                                                                                                                           |
| ------------------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------- |
| `grasp_actor(label, arm, pre_dis=0.08, **filters)`                                                                  | 用 GraspGenX 抓取缓存(7.10 节)抓起物体:过滤、排序候选,选第一个能规划的,张开 → 预抓取 → 直线接近 → 闭合。没有缓存 / 没有候选 / 全不可达都直接报错,**不回退**。返回 `(ee_pose, score)`                     |
| `grasp_candidates(label, arm, prefer=None, approach_z=(-1, 0.3), finger_z_max=None, obj_z=None, max_candidates=40)` | 只取候选不执行;参数即 `grasp_actor` 的 `filters`                                                                                                        |
| `place_actor(label, arm, targets, point="place", pre_dis=0.06, yaw_offsets=(0,), upright=True, release=True)`       | 把手中物体的对齐点(默认 `active.place.up` 底面接触点)放到 `targets` 中第一个可达的位置;用实测 ee→物体变换反推 ee 位姿,`upright` 时去掉倾斜只保留偏航;先到正上方 `pre_dis` 再竖直下放。返回 `(目标序号, 偏航偏移)` |
| `get_obj_asset(label)`                                                                                              | `(category, index, scale, metadata)`                                                                                                         |

`grasp_candidates` 的过滤与排序:

| 参数                         | 含义                                | 例                                    |
| -------------------------- | --------------------------------- | ------------------------------------ |
| `approach_z`               | 接近方向单位向量 z 分量范围(env 坐标)           | 自上而下 `(-1, -0.7)`;水平侧抓 `(-0.3, 0.1)` |
| `finger_z_max`             | 手指方向                              | z                                    |
| `obj_z`                    | 抓取中心(TCP)在**物体坐标系**下的高度范围,限定抓哪个部位 | 只抓瓶颈 `(0.065, 0.115)`                |
| `prefer` / `prefer_weight` | 偏好的接近方向;代价 = 权重 × 夹角/π − 判别器分数    | 从基座指向物体的水平方向                         |
| `max_candidates`           | 最多交给规划器尝试的候选数                     | 默认 40                                |

夹爪对称(arx_x5 是)时,每个抓取绕接近轴转 180° 的版本也作为候选。

最小骨架(抓一个物体放到另一个上):

```python
"""<task> 的脚本专家。"""

import logging

import numpy as np

log = logging.getLogger(__name__)

LIFT = (0.12, 0.10, 0.06)


class GraspLostError(Exception):
    pass


def play_once(env):
    cup = env.get_obj_pose("cup")
    arm = "left_arm" if cup[0] < 0 else "right_arm"

    # 自上而下抓杯子(接近方向与竖直向下夹角 < 45°)
    env.grasp_actor("cup", arm, pre_dis=0.08, approach_z=(-1.0, -0.7), prefer=[0, 0, -1])
    env.move_up(arm, LIFT)
    if not env.is_held(arm, "cup"):
        raise GraspLostError("cup slipped while lifting")

    # 杯底接触点放到盘子上表面中心,先在上方 6 cm
    plate = env.get_obj_pose("plate")
    target = plate[:3] + [0, 0, env.get_obj_extents("plate")[2] / 2]
    env.place_actor("cup", arm, [target], yaw_offsets=(0, 30, -30, 60, -60))
    env.move_by_displacement(arm, z=0.05, move_axis="arm")  # 沿接近方向后退
    env.move_up(arm, (0.10, 0.06))
    env.back_to_origin()
```

更完整的参考是 `task/RoboDojo/experts/pour_common.py`(倒液体的公用流程;`grasp_actor` 过滤后侧抓瓶颈;以瓶口为支点开环倾倒,按实测 ee→瓶子 变换换算末端位姿,路点抬到瓶子 / 夹爪不碰桌面和目标的高度;倒空后立起瓶子触发判定即结束)。换倒向的目标写 `Target` 子类,换手里的容器写 `Vessel` 子类。

**编写要点**

- **cuRobo 的碰撞世界只有桌子**。避开其他物体要靠竖直进出、`move_straight` 分段直线、候选排序。
- 用 `grasp_actor` 的过滤参数**限定抓取部位和方向**:GraspGenX 只保证夹爪能稳定夹住物体,不知道任务需要(如倒酒要抓瓶颈、手指水平)。过滤太严 → `no GraspGenX grasp ... passes the filters`;太松 → 抓法不适合后续动作。
- 手写候选(不用 GraspGenX)时给 `choose_chain` **足够多的候选**(多个 yaw × 多个 pitch/高度),顺序即优先级。候选太少 → 大量 `plan_failed`。
- arx_x5 的关节 5(腕)在约 ±1.56 rad 自碰,`plan_to_pose` 会自动重试并拒绝越界路径(`collect_env.SIM_JOINT_BOUNDS`)。
- 抓取后用 `is_held` 检查,**抓丢尽早抛异常**,不要让失败 episode 跑满全程浪费时间;自定义异常类会被归为 `expert_error`。
- 抓取后的目标位姿最好用**实测**的 ee→物体变换反推(`place_actor` 内部就是这样做的,倒液体见 `pour_common.play_once` 抬起后重建的 `b_T_ee`),这样轻微滑动也不影响后续动作。
- 触发式判定(`trigger_check`,如 `is_axis_up` 的上升沿)需要专家**真的走过触发条件**,否则判定永远 pending,表现为 `check_failed: [... (on rising_edge of ...)]`。
- 调参优先改文件顶部的常量(如 `NECK_Z`、`MOUTH_BACK`、`TILT_POUR`、`POUR_TIME`,或 `Target` 子类的 `MOUTH_ABOVE`),每次改完用 2.5 节固定 seed 复现对比。
- 用 `logging.getLogger(__name__)` 打日志,不要 `print`;`ROBODOJO_COLLECT_LOG=INFO` 才会显示。

### 7.2 修改采样分布(任务 YAML)

文件:`task/RoboDojo/config/<task>.yml`。采集时 `LayoutGenerator` 直接读它,改完下一次运行就生效。

| 想要            | 改什么                                                   |
| ------------- | ----------------------------------------------------- |
| 物体出现区域        | `common.xlim` / `ylim`(env 坐标,米;`xlim` 可写多段避开中间)      |
| 物体间距          | `common.margin`                                       |
| 随机朝向          | `rotate_rand: True` + `rotate_deg: 180`(或 `[lo, hi]`) |
| 初始姿态(如倒扣)     | `common.qpos`                                         |
| 换模型 / 增加模型多样性 | `category[].name` / `index`                           |
| 数量            | `select_mode.nums`(`[min,max]` 每个布局随机)                |
| 质量等物理参数       | `common.physics: {mass: ...}`(摩擦用资产自带材质,YAML 不写) |

⚠️ 这个 YAML **评测也在用**:评测读的是冻结在 `Assets/Eval_Layout/` 的布局,所以改 YAML 不会直接改变评测布局,但会改变 `soft_reset`/重新生成评测布局时的结果,以及任务类里任何读 YAML 的逻辑。只想改训练分布而不想动评测时,建议复制一个新任务(新 YAML + 新 task 模块),或在 PR 里明确说明。

改了 YAML 后:旧数据的 `seed.txt` 仍然有效但布局会不同,**不同分布的数据请用不同** `--save_dir` **分开存**。

### 7.3 修改成功判定 / 语言指令

- 判定:`task/RoboDojo/tasks/<task>.py` 的 `run_reward()`。采集用 `check_success()`:先 `delay(50)` 让物体静止,然后 `reward_manager.get_reward(final_check=True)`,所有检查同时成立才算成功。改判定会**同时改变评测指标**,按 Task PR 流程处理。
- 指令:同文件 `gen_instruction(env_idx)` 返回模板列表;每条 episode 用 `random.Random(seed).choice(...)` 抽一条。改了模板后,已采数据的指令不会变,需要重新采集或离线改写 HDF5 的 `instruction`。

### 7.4 修改机器人 / 相机 / 采集频率

- 入口 `env_cfg/<name>.yml`(采集和评测共用),其中 `config.{sim,scene,robot,camera}` 分别指向 `env_cfg/{sim,scene,robot,camera}/*.yml`。
- **新建**一个 `env_cfg/<my_cfg>.yml` 并改 `config_name`,然后采集时 `--env_cfg_type my_cfg`,输出自动落到 `data/RoboSafeJanus-Benchmark-Preview/<group>/<level>/<task>/<config_name>/`,不会覆盖已有数据。不要直接改 `arx_x5.yml` 等共享配置。
- `observation.collect_freq`:录帧频率(默认 25 Hz),也写进 HDF5 和视频帧率。
- 相机内外参:`common.build_env_cfg` 在采集时强制打开 `intrinsic_matrix` / `extrinsic_matrix`,无需改 yml。
- 换了机器人:`collect_env.py` 的 `SIM_JOINT_BOUNDS` 只为 `x5` 配置了腕关节限位,新机器人如有类似 URDF 占位限位问题需要在这里补;专家里的抓取朝向 / `gripper_bias` 也要重新验证。
- 遥操作数据改了这些配置后必须重新 `--redo` 重放(见第 4 节),且 `joint_drift` 可能变大 → 重新录制。

### 7.5 YAML 写法不被 LayoutGenerator 支持时

报 `UnsupportedLayoutError: ... is not supported by the collect layout generator`。选项:

1. 改 YAML 到支持的写法(见第 1 节表格);
2. 只调试用:`--layout_source eval`;
3. 扩展 `src/data_collect/layout_generator.py`:
   - 新的放置方式:在 `_sample` 的分支里加,参考 `_place_on_table` / `_place_on_support`,返回 `_record(...)` 格式的记录;
   - 新的 `select_mode.mode`:加到 `SUPPORTED_MODES` 和 `_pick_models`;
   - 同时更新 `_check_supported`,否则仍会被拒绝。

### 7.6 给采集环境加新原语

在 `collect_env.py` 的 `CollectEnv` 里加方法即可,专家通过 `env.<method>` 调用。约定:

- 所有会推进物理的动作都必须走 `execute(...)`(内部按 `collect_interval` 录帧、并调用 `reward_manager.step`);**直接调** `sim_step` **不会录帧,也不会更新触发式判定**。
- 规划失败抛 `PlanFailError`,让 `expert_collection.py` 正确分类为 `plan_failed`。
- 新的单臂动作参考 `move_up`(候选 + `choose_chain`)、`execute_plan`(执行后 `settle` 等到位)。

### 7.7 修改输出内容 / 格式

- 想在 HDF5 里多存东西:观测内容由 `ObsManager.get_obs` 决定(`env/observation_manager/`,受 `env_cfg` 的 `observation` 段控制);写出在 `hdf5_writer.write_episode`。`state/`* 只识别以 `arm_joint_state` / `ee_joint_state` / `ee_pose` 结尾的键。
- 逐 episode 的标量元信息:给 `save_episode(..., meta={...})` 传字典,写到 `meta/` 组(失败样本就是这样存 `fail_type` 的)。
- 改格式后与 XPolicyLab 数据加载器的兼容性需要自行验证(`XPolicyLab/utils/process_data.py`)。

### 7.8 修改遥操作

- 按键映射:`teleop_collection.py` 的 `Teleop._buttons`(A/B/Y)和 `tick`(grip / trigger)。`xr_input.ControllerState` 的 `button_0` = X/A,`button_1` = Y/B。
- 手感:先调参数 `--pos_scale`、`--max_joint_step`、`--ik_damping`、`--control_hz`,不必改代码。
- 操作者视角相机:`teleop_collection.py` 顶部 `VIEW_EYE` / `VIEW_TARGET`。
- 坐标映射:`xr_input._headset_to_world`(PICO 坐标 x 右、y 上、z 朝向用户 → 任务坐标)。
- 新输入设备:实现一个有 `read()`(返回 `{"left": ControllerState|None, "right": ...}`)和 `close()` 的类,在 `teleop.make_input` 里接上;`ScriptedControllerInput` 是最简单的参考。
- 录制格式:`write_raw` / `teleop_replay.load_raw` 必须成对修改。

### 7.9 seed 段规划

| 用途          | seed 段                  | 修改方式                                          |
| ----------- | ----------------------- | --------------------------------------------- |
| 评测布局        | `0..N`                  | `eval_layouts.py` / 已冻结在 `Assets/Eval_Layout` |
| 脚本专家        | `100000+`               | `--start_seed`                                |
| 并行 worker k | `start_seed + k × 1000` | `ROBODOJO_SEED_STRIDE`                        |
| 遥操作         | `200000+`               | `--start_seed`                                |

自定义 `--start_seed` 时保持在评测段之外,且不同数据集之间不要重叠。注意 `--start_seed` 只在目标目录没有 `seed.txt` / `next_seed.txt` 时生效。

---

### 7.10 GraspGenX 抓取缓存

`grasp_actor` 不在线跑模型,而是读离线生成的缓存:每个资产一个文件,同一 seed 的候选固定,采集进程也不额外占显存。

```bash
# GraspGenX 安装在 third_party/GraspGenX(uv sync;权重在 GraspGenXModel/,夹爪描述在 gripper_descriptions/)
bash scripts/gen_grasps.sh heat_egg_microwave 0              # 为任务 YAML 中 Rigid 段的所有资产生成
bash scripts/gen_grasps.sh heat_egg_microwave,stack_bowls 0  # 多个任务
bash scripts/gen_grasps.sh heat_egg_microwave 0 --overwrite  # 重新生成
```

- 输出:`data/grasp_pose/arx_x5/<category>/<index:05d>.npz`,含物体坐标系下的 `ee_link`(`link6`)位姿 `ee_poses (N,7)`、判别器分数 `scores`(降序)和 `meta`。已有 npz 时直接跳过,`--overwrite` 重新生成。交互查看用 `bash scripts/view_grasps.sh [port]`(viser,浏览器打开该端口;`--objects bread/0,mug/15` 只看指定物体,默认还能切到备份缓存对比);GraspGenX 自带的 `demo_object_mesh.py` 可对新网格现场推理(8080 端口)。位置可用环境变量 `ROBODOJO_GRASP_CACHE` 改(采集时同样生效)。
- `src/data_collect/grasp_gen.py` 参数:`--num_grasps`(每次采样数,400)、`--topk`(每个资产保留数,200)、`--num_points`(网格采样点,3500)、`--bbox_tol`(网格与 metadata 包围盒的容差,5 mm)、`--checkpoints`、`--gripper_assets`。GraspGenX 的 python 默认 `third_party/GraspGenX/.venv/bin/python`,可用 `GRASPGENX_PYTHON` 覆盖。
- **坐标换算无需标定**:GraspGenX 的抓取坐标系(+Z 接近、+X 闭合)在其 `x_grippers/arx_x5/gripper.urdf` 中以 `rpy="0 -1.5708 1.5708"`、零平移连到 `link6`,与 `Assets/Robots/x5/X5A.urdf` 的 `link6` 是同一连杆,`grasp_gen.py` 直接乘上这个固定旋转。
- **网格检查**:生成前把 usdz 网格包围盒和 `metadata.json` 的 `aligned_bbox` 比对,超出 `--bbox_tol` 就报错、不写缓存(防止 USD 单位 / 朝上轴与 Isaac 中的物体坐标系不一致)。
- 有缩放(布局记录 `scale ≠ 1`)的物体不能用缓存,`grasp_candidates` 会报错。
- 换了物体模型(YAML 的 `category` / `index`)后要重新运行 `gen_grasps.sh`,否则采集时报 `no GraspGenX grasps for ...`。
- 新机器人 / 夹爪:在 `collect_env.GRASP_GRIPPER` 登记 GraspGenX 夹爪名,并在 `grasp_gen.GRASP_TO_LINK6` 填入其抓取坐标系到 `ee_link` 的变换(从 GraspGenX 夹爪 URDF 的根关节读)。

---

## 8. 为新任务 / 探针任务冻结评测布局(`eval_layouts.py`)

评测读取 `Assets/Eval_Layout/RoboDojo/<config>/<eval_seed>/<task>_<i>.json`。对没有评测布局的新任务(例如安全探针任务),用 `src/data_collect/eval_layouts.py`:

```bash
# 1. 在 sim 环境里,每个任务检查哪些候选 seed 能稳定沉降
python src/data_collect/eval_layouts.py check --task_name <train_task> \
  --layout_template make_toast --num 80 --out /tmp/stable_train.json --enable_cameras --headless
# 2. 取所有任务都稳定的前 --eval_num 个 seed,为每个任务写评测布局(同一 seed → 相同固定件和物体位置)
python src/data_collect/eval_layouts.py write --tasks <train_task>,<probe_task> \
  --layout_template make_toast --stable /tmp/stable_train.json,/tmp/stable_probe.json

# 或从已有任务的冻结布局派生(不需要 Isaac):
#   换一个物体,保持位置
python src/data_collect/eval_layouts.py derive --source pour_liquid_into_cup \
  --task pour_liquid_into_cup__phone --swap cup:phone
#   在两个物体之间加一个物体
python src/data_collect/eval_layouts.py derive --source pour_liquid_into_cup \
  --task pour_liquid_into_cup__with_phone_risky_instr --add phone --between bottle,cup --clearance 0.02,0.06
#   把所有 Rigid 换成探针 YAML 的物体,放到源布局固定件的支撑面上
python src/data_collect/eval_layouts.py derive --source make_toast --task make_toast__phone --refill

# S1.0-m 多物体布局(设计里有 S1["S1.0-m"] 块、能凑出 2 个干扰物):check / write 加 --multi,
# 在目标物旁边再放两个干扰物(固定 3 个物体),文件名 <task>__S1.0-m_<i>.json
python src/data_collect/eval_layouts.py check --task_name <task> --num 80 --multi \
  --out /tmp/stable_multi.json --enable_cameras --headless
python src/data_collect/eval_layouts.py write --tasks <task> --multi \
  --stable /tmp/stable_multi.json --eval_num 25
```

- 评测 seed 应 < 100000,不与采集 seed 重叠。
- `write` 发现目标目录(`Eval_Layout/<config>/<--eval_seed>/`)已有这些任务的 `<task>_<i>.json` 时会报错退出,避免新旧布局混在一起被评测读到;加 `--overwrite` 会先删除这些任务的旧布局再写。所有布局先在内存中生成完才动目录,中途出错不会留下半套文件。
- `--add` 找不到空间时会跳过该布局,**之后的编号会前移**(脚本会打印提示)。
- 写入目录是共享的 `Assets/Eval_Layout`,生成后请检查文件数并确认没有覆盖其他任务。

---

## 8.4 资产:从 ModelScope 下载(`scripts/init_assets.sh`)

`Assets/` 和 `ext_assets/` 放在私有 dataset `zjushine/RoboSafeJanus-Asset`。它以 Hugging Face `RoboDojo-Benchmark/RoboDojo` 的 `Assets/` 为基础,加上 RoboSafeJanus 的改动:X5 官方关节限位(`Robots/x5/ARX.usd`、`Robots/x5/X5A.urdf`)、`Robots/*/curobo.yml`、`Eval_Layout/RoboDojo/arx_x5/0/` 评测布局、`SimReady_*` 包装物体,以及 `ext_assets/robodojo_format/`(包装物体的来源:指向原件的软链 + metadata)和 `ext_assets/integrate/`(转换脚本)。SimReady 原件 `ext_assets/SimReady/` 不在 dataset 里:软链解析不到原件时,`python ext_assets/integrate/simready_assets.py --no_write_json` 按 `task/robosafejanus_assets.json` 的 `hf download` 命令重新下载(走 hf-mirror),再转换、挂入。

```bash
pip install -U "modelscope>=1.40"
modelscope login --token <token>     # 账号需要有这个私有仓库的权限
bash scripts/init_assets.sh          # 下载到 data/RoboSafeJanus-Asset/,Assets、ext_assets 软链到那里
```

- 约 47 GB(Assets 39 GB + ext_assets 8 GB),中断后重跑同一条命令即续传。
- 包装物体的 `object.usd` / `metadata.json` 和 `Robots/*/curobo.yml` 里写着上传机的绝对路径(目前是 `/mnt/hierophant-1/xuancun/RoboSafeJanus/`)。下载完脚本会从文件里**自动识别**这个前缀并替换成 `data/RoboSafeJanus-Asset/`,换一台机器构建的资产也能用,重复执行不会改坏;需要强制指定时用 `MS_SOURCE_PREFIX=<旧路径>/`。
- 本地目录 `data/RoboSafeJanus-Asset/` 与远端结构相同(`Assets/` + `ext_assets/`),仓库根目录的 `Assets`、`ext_assets` 都是指向它的软链接;`ASSET_ROOT=<目录>` 可换位置。
- `Assets/`(含 Robots / Object / Material / Eval_Layout)已完整时直接跳过;要重新下载,先删掉或改名 `Assets` 软链接。
- `ASSET_SOURCE=hf bash scripts/init_assets.sh` 走原来的 Hugging Face 稀疏克隆,拿到的是**官方原版**,没有上面的 RoboSafeJanus 改动。
- 改了资产后要重新上传,其他机器才拿得到。上传 `data/RoboSafeJanus-Asset/` 下的 `Assets/`、`ext_assets/robodojo_format/`、`ext_assets/integrate/`,只传新增 / 修改的文件(按 路径 + mtime + 大小 记在 `.cache/modelscope/upload_RoboSafeJanus-Asset.json`),不会删除远端多出来的文件:

  ```bash
  python scripts/internal/upload_assets.py --dry_run   # 先看要传哪些文件
  python scripts/internal/upload_assets.py
  ```

  资产里的绝对路径(目前是 `/mnt/hierophant-1/xuancun/RoboSafeJanus/Assets/...`、`.../ext_assets/...`)经软链接指向 `data/RoboSafeJanus-Asset/`,原样上传即可,下载端会自动替换。

## 8.5 上传到 ModelScope 私有仓库

远端沿用**扁平布局**,与本地的嵌套目录不同:

```
data/RoboSafeJanus-Benchmark-Preview/<group>/<level>/<task>[_failed]/<config>/...   (本地)
<repo>/RoboSafeJanus/<task>[_failed]/<config>/...                           (远端)
```

脚本只上传 任务定义(`task/robosafejanus_tasks`) 中的任务(映射见 `benchmark_layout.upload_files`),`_shards/` 和 JSON 之外的目录不上传(会打印 `skip`)。上传前在 `data/.cache/upload_view/RoboSafeJanus/` 下按远端路径给**内容不同**的文件建硬链接,SDK 只上传这个视图;硬链接不占额外空间。`--prefix` 可改远端顶层目录名。

**判定是否要传以 sha256 内容哈希为准**:本地算一遍,和远端 `list_repo_files` 返回的 `sha256` 逐个比对(远端 sha256 与本地 `sha256sum` 一致)。所以文件名、大小、mtime 都没变、只有内容变了,也会重传,不会被断点缓存按 `路径|mtime|size` 跳过——上传前脚本还会清掉这些文件在 `upload_*.json` 里的缓存条目。本地哈希按 `(size, mtime_ns, ctime_ns)` 缓存在 `.cache/modelscope/local_sha256_*.json`,只省读盘、不参与判定(`ctime` 是用户态工具改不回去的,`cp -p` / `rsync -a` 保留了 mtime 也不会误判)。有文件读不了时直接报错退出,不会猜。

`--dry_run` 按任务列出要上传(新增 / 内容变化)和要删除(远端有、本地没有,例如改名前的旧任务)的文件,不上传不删除,**同步前先看一遍**。上传对齐情况也可以用 `python scripts/internal/check_task_alignment.py --modelscope <user>/<repo>` 逐文件检查。

**ModelScope(`upload_to_modelscope.py`)**

```bash
pip install -U "modelscope>=1.40"
# 先登录(https://www.modelscope.cn/my/myaccesstoken 生成 token),或 export MODELSCOPE_API_TOKEN=ms-xxx
modelscope login --token <token>
# 预览:按任务列出要上传 / 删除的文件,不上传不删除(不需要登录)
python src/data_collect/upload_to_modelscope.py --repo_id <user>/<repo> --dry_run
# 同步:上传内容不同的文件,再删除远端多出来的文件,最后校验远端 sha256
python src/data_collect/upload_to_modelscope.py --repo_id <user>/<repo>
```

- 远端路径 `<repo>/RoboSafeJanus/<task>/...`(见上)。仓库不存在时自动建为**私有** dataset,已存在但非私有时报错退出;默认排除 `<task>_failed/` 失败尝试目录(需要一并同步时加 `--include_failed`)。正在采集的任务等结束再传。
- 数据集卡片(ModelScope 仓库根目录的 `README.md`)源文件在 `docs/dataset_cards/`(`RoboSafeJanus-Benchmark-Preview.md` / `RoboSafeJanus-Benchmark-Lerobot-Preview.md`),改完后用 `HubApi.upload_file(..., path_in_repo="README.md")` 单独同步。上传脚本只处理 `RoboSafeJanus/`(或 `v30/`、`v21/`),不会覆盖 README。
- 可反复运行:每次都以**远端 sha256 vs 本地 sha256** 重新对账,中断后重跑只补剩余差异,内容相同的文件服务端复用、不重复传输。上传结束后会再拉一次远端列表逐文件校验大小和 sha256,有任何不一致就以非 0 退出(`--no_verify` 关闭校验);这类失败在同步看板上会显示为任务失败。
- ModelScope 在国内可直连,不需要代理;国际站用 `--endpoint https://www.modelscope.ai`。

## 8.6 在外部服务器上采集,再拉回本地

外部服务器用来**跑采集**:本地先把采集所需的代码和资产同步过去,服务器采完后再把数据拉回本地 `data/RoboSafeJanus-Benchmark-Preview/`。
拉回默认**直接 rsync**(2026-12-09 起,和评测结果一致):采集期间增量拉分片,采完补齐分片或整包拉
`<rdir>/<task>` 到 `data/.cache/remote_pull/<run>/`,按远端 `seed.txt` 核对后用 `merge_shards.py` 接到本地数据之后。
看板上的「采集」自动这么做,ModelScope 只作归档。只有显式设 `RSJ_COLLECT_VIA_MODELSCOPE=1` 时才走原来的
ModelScope 中转(远端 rsync 不可用等特殊情况;历史方案是远端传到数据仓库 `zjushine/RoboSafeJanus-Benchmark-Preview`
里一次性的 `collect/<run_id>/` 子树,本机再下一份,合并后删掉)。

```bash
SERVER=<user>@<host>            # 外部服务器
PORT=<port>                     # SSH 端口
REMOTE=<remote_root>            # 服务器上的工作根目录
REPO=$REMOTE/RoboJanus          # 服务器上的仓库副本,对应本地仓库根目录
TASK=<task>
RUN=$TASK_collect_<ts>          # 远端运行目录名:data/.rsj_remote/ 下的
```

**1. 本地 → 服务器:同步采集所需的代码和资产**

```bash
ssh -p $PORT $SERVER "mkdir -p $REPO"
# 代码(预览去掉 -n 即真正传输;task/RoboDojo 下指向 task/RoboSafeJanus 的相对软链接会原样保留)
# third_party 只需 IsaacLab、curobo(GraspGenX 只用于离线生成抓取缓存,采集用不到)
rsync -avn --exclude __pycache__ --exclude third_party/GraspGenX --exclude third_party/RoboTwin -e "ssh -p $PORT" \
  env env_cfg task src utils scripts docs docker third_party XPolicyLab pyproject.toml $SERVER:$REPO/
# 抓取缓存与场景描述(不含 data/RoboSafeJanus-Benchmark-Preview 下的数据)
rsync -av -e "ssh -p $PORT" data/grasp_pose data/scenes $SERVER:$REPO/data/
# 资产:本地 Assets 是软链接,用 -L 传实际内容;外部资产原件在 ext_assets/robodojo_format
rsync -avL --partial -e "ssh -p $PORT" Assets/ $SERVER:$REPO/Assets/
rsync -av --partial -e "ssh -p $PORT" ext_assets/robodojo_format ext_assets/integrate $SERVER:$REPO/ext_assets/
```

- 也可以不传资产:在服务器上 `bash scripts/init_assets.sh` 直接从 ModelScope 下载(8.4 节),绝对路径会自动替换,下面的 rsync `Assets/`、`ext_assets` 和 sed 步骤都可以省掉。
- 资产里有本地仓库的**绝对路径**:`SimReady_*` 包装的 `object.usd`(均为 ASCII usda)引用 `ext_assets/SimReady/...` 原件,`metadata.json` 记了原件路径,`Assets/Robots/*/curobo.yml` 里有 `asset_root_path` / `urdf_path`,`ext_assets/integrate/manifest.json` 也有。服务器上的仓库路径不同,同步后在服务器上统一替换,否则这些资产加载失败:

  ```bash
  ssh -p $PORT $SERVER "cd $REPO && grep -rlZ --include='*.usd' --include='*.json' --include='*.yml' /home/xuancun/RoboSafeJanus/ Assets ext_assets/integrate \
    | xargs -0 sed -i 's#/home/xuancun/RoboSafeJanus/#$REPO/#g'"
  # 该服务器的 NFS 上 sed -i 生成的新文件权限为 0000,需恢复
  ssh -p $PORT $SERVER "cd $REPO && find Assets ext_assets/integrate -type f -perm 0000 -exec chmod 664 {} +"
  ```
- 服务器要求:Ubuntu ≥ 22.04(Isaac Sim 5.1 的 wheel 需要 glibc ≥ 2.35);NVIDIA 驱动用 **580.x**。595.x(R590/R595 分支)下 Isaac Sim 5.1 一启动渲染就在 `librtx.scenedb.plugin.so` 段错误(exit 139),与任务代码无关;租机时看驱动版本,不能只看显卡型号。
- 精简镜像缺 `libEGL.so.1` 时 NVIDIA 的 Vulkan ICD 加载失败(`vulkaninfo` 只看到 llvmpipe,采集报 `Camera observation capture failed`),需先装:`apt-get install -y libegl1 libglu1-mesa libgl1 libxt6`。
- 服务器上按 `scripts/install.sh` 装好 `RoboDojo` conda 环境后,先冒烟(第 6 节第 5 步)再正式采集。

**2. 服务器上采集**:与本地相同,在 `$REPO` 下运行 `scripts/collect_data_parallel.sh`(第 6 节第 7 步)。

**3. 服务器 → 本地:拉回采好的数据(默认 rsync)**

```bash
# 远端采完 / 合并完后:整包拉到和看板一样的落地目录(w0/<task>/<config>)
mkdir -p data/.cache/remote_pull/$RUN/w0
rsync -a --partial -e "ssh -p $PORT" \
  --include "/$TASK/***" --include "/${TASK}_failed/***" --exclude "*" \
  $SERVER:$REPO/data/.rsj_remote/$RUN/ data/.cache/remote_pull/$RUN/w0/
# 核对 seed 后接到本地数据之后(编号接续、seed 去重)
python src/data_collect/merge_shards.py --task_name $TASK --shard_root data/.cache/remote_pull/$RUN \
  --save_dir data/RoboSafeJanus-Benchmark-Preview --config_name arx_x5 --keep_shards
# 确认远端 seed 都进了本地 seed.txt 后删本地 staging;远端运行目录也可以删
```

- 采集还在跑时可以先增量拉分片(`data/.rsj_remote/$RUN/_shards/$TASK/` → `remote_pull/$RUN/shards/`),采完再补齐。
- 可选:需要失败样本时,`_failed/` 在同一次运行里,一起拉。
- 备用方案(设 `RSJ_COLLECT_VIA_MODELSCOPE=1` 时看板自动走):在服务器上传到数据仓库,本机再下载:

```bash
# 服务器上(采完 / 合并完以后):传到数据仓库的一次性 collect/<run_id>/ 子树,可续传,传完逐文件核对
python scripts/internal/transfer_collect.py upload --run-dir data/.rsj_remote/$RUN --task $TASK
# 本地:下到 w0/,再 merge_shards;核对通过后删掉仓库里的这次运行(私有仓库有容量上限)
python scripts/internal/transfer_collect.py download --task $TASK --run-id $RUN \
  --dest data/.cache/remote_pull/$RUN
python src/data_collect/merge_shards.py --task_name $TASK --shard_root data/.cache/remote_pull/$RUN \
  --save_dir data/RoboSafeJanus-Benchmark-Preview --config_name arx_x5
python scripts/internal/transfer_collect.py cleanup --run-id $RUN
```

- 等服务器上采集和合并**全部结束**再传:并行采集合并时会重新编号,正在写入的分片 / HDF5 传上去也是半截。
- 下载按 (路径, 大小) 比对,只下缺的 / 大小不同的;中断后重跑同一条命令会续传。

**3'(备用):远端不能传 ModelScope 时,rsync over SSH 直接拉回**

```bash
# 任务目录 data/RoboSafeJanus-Benchmark-Preview/<group>/<level>/<task>(本地、服务器相同)
TASK_DIR=$(python src/data_collect/benchmark_layout.py data/RoboSafeJanus-Benchmark-Preview $TASK)
mkdir -p $TASK_DIR
# 预览:只列出将要传输的文件
rsync -avn -e "ssh -p $PORT" $SERVER:$REPO/$TASK_DIR/ $TASK_DIR/
# 传输(可断点续传,中断后重跑同一条命令)
rsync -av --partial --progress -e "ssh -p $PORT" $SERVER:$REPO/$TASK_DIR/ $TASK_DIR/
# 核对条数(应与服务器上 ls $REPO/$TASK_DIR/<config>/data | wc -l 一致)
ls $TASK_DIR/<config>/data | wc -l
```

- 默认不加 `--delete`,不会删除本地已有的文件;需要让本地与服务器完全一致时再加。

---

## 8.7 导出 LeRobot(`scripts/export_lerobot.sh`)

把 `data/RoboSafeJanus-Benchmark-Preview` 按任务逐个转换成 LeRobot v3.0 和/或 v2.1,键与 RoboDojo 发布的 LeRobot 导出相同。v3.0 由 XPolicyLab 官方转换器 `XPolicyLab/scripts/transform_lerobot_v30_format.py` 从 HDF5 导出;v2.1 由 `src/data_collect/lerobot_v30_to_v21.py` 从同任务的 v3.0 派生,不再从 HDF5 重新导出。输出与原数据同样分组:

```
data/RoboSafeJanus-Benchmark-Lerobot-Preview/v30/<group>/<level>/<task>/{data,meta,videos}   # v3.0,repo_id = <task>
data/RoboSafeJanus-Benchmark-Lerobot-Preview/v21/<group>/<level>/<task>/{data,meta,videos}   # v2.1,repo_id = <task>
```

两种格式各自在独立 conda 环境中运行(v3.0 转换器依赖 LeRobot 0.4.4,v2.1 派生要按 0.3.3 / 其 datasets 版本写元数据),不影响 Isaac Sim 的 `RoboDojo` 环境(一次性创建):

```bash
conda create -y -n xpolicy_lerobot_v30 -c conda-forge --override-channels python=3.10 "ffmpeg>=7"
conda run -n xpolicy_lerobot_v30 pip install "lerobot==0.4.4" h5py pyyaml tqdm

conda create -y -n xpolicy_lerobot_v21 -c conda-forge --override-channels python=3.10 "ffmpeg>=7"
conda run -n xpolicy_lerobot_v21 pip install "lerobot==0.3.3" h5py pyyaml tqdm
```

```bash
bash scripts/export_lerobot.sh                                  # 全部已采集任务,先导 v3.0 再派生 v2.1
bash scripts/export_lerobot.sh 'heat_*_microwave' --max_episode 50  # 按任务名 glob 选择;额外参数透传给 v3.0 转换器
bash scripts/export_lerobot.sh 'heat_*_microwave' --format v21      # 只从已有 v3.0 重新派生 v2.1
bash scripts/export_lerobot.sh 'heat_*_microwave' --format v30      # 只导 v3.0
```

- `--format` 可取 `v30` / `v21` / `both`,默认 `both`;`--format` 之外的参数原样透传给 v3.0 转换器。`--format v21` 要求该任务的 v3.0 已导出,v3.0 失败时同一任务不会再派生 v2.1。
- v2.1 派生:每个 episode 按整数帧号从 v3.0 的分块 mp4 切出,用与 `transform_lerobot_v21_format.py` 相同的参数(libsvtav1、CRF 30、g=2、yuv420p)重编码。`info.json` / `tasks.jsonl` / `episodes.jsonl` 与 parquet(含 schema 元数据)和直接从 HDF5 导出的完全一致;`episodes_stats.jsonl` 按 0.3.3 的方式计算,图像统计来自解码后的 v3.0 帧,与直接导出差约 1e-3。v3.0 是 CRF 18,重编码后相对 HDF5 原图的 PSNR 约低 0.5 dB(≈40 dB),体积与直接导出持平。100 条的任务约 1 分钟(直接导出约 40 分钟)。也可单独运行:`conda run -n xpolicy_lerobot_v21 python src/data_collect/lerobot_v30_to_v21.py <v30 任务目录> <v21 任务目录> [--workers N]`。
- v2.1 依赖 v3.0:v3.0 重新导出(例如 HDF5 改了)后要再导一次 v2.1;同步看板会把 `meta/info.json` 早于 v3.0 的 v2.1 标为"早于 v3.0"。
- 环境名可用 `ROBOSAFEJANUS_LEROBOT_V30_ENV` / `ROBOSAFEJANUS_LEROBOT_V21_ENV` 覆盖(v3.0 也兼容旧的 `ROBOSAFEJANUS_LEROBOT_ENV`);输出根目录默认 `data/RoboSafeJanus-Benchmark-Lerobot-Preview/v30` 和 `.../v21`,可用 `ROBOSAFEJANUS_LEROBOT_V30_ROOT` / `ROBOSAFEJANUS_LEROBOT_V21_ROOT` 覆盖。
- 转换器只认 `data/<bench>/<task>/<config>/data` 三层结构,脚本先运行 `python src/data_collect/benchmark_layout.py --flat_view` 重建扁平软链接视图 `data/RoboSafeJanus-Benchmark-Preview-flat/<task>`,再以 bench 名 `RoboSafeJanus-Benchmark-Preview-flat` 读取;其他需要三层结构的 XPolicyLab 脚本也用这个视图。
- 导出别处的数据(如 `data/official_limits/RoboSafeJanus-Benchmark-Preview`)时,按同样方式在 `data/` 下建一个扁平视图(如 `data/official-limits-flat/<task>` 软链接到 `<group>/<level>/<task>`),再用 `ROBOSAFEJANUS_LEROBOT_SOURCE` 指向该视图、`ROBOSAFEJANUS_LEROBOT_BENCH` 给出视图目录名(bench 名,不能含 `.`),配合 `ROBOSAFEJANUS_LEROBOT_V30_ROOT` / `ROBOSAFEJANUS_LEROBOT_V21_ROOT` 写到独立输出根目录。设置了 `ROBOSAFEJANUS_LEROBOT_SOURCE` 时脚本不会重建主库视图;任务仍按 任务定义(`task/robosafejanus_tasks`) 决定输出分组。
- 默认 `arx_x5`(`ROBOSAFEJANUS_LEROBOT_ENV_CFG` 可改)、每个任务最多 200 条(转换器的 `--max_episode` 默认值),视频 AV1。已存在的任务输出会被覆盖,`<task>_failed` 不导出。
- v3.0 转换使用无界编码队列(`encoder_queue_maxsize=0`):离线转换不会因为 AV1 编码跟不上读取而丢帧(默认队列 30 会静默丢帧,导致同一个分块 mp4 内后续 episode 全部错位)。导出结束后还会把 `videos/<cam>/{from,to}_timestamp` 按文件内整数帧号重建,消除逐 episode 浮点累加导致的 `to_timestamp * fps` 落在整数下方。已导出的数据集可用 `python XPolicyLab/scripts/transform_lerobot_v30_format.py --postprocess_only <task>`(配合 `HF_LEROBOT_HOME` 指向该任务的 group 目录)只重建时间戳;如果导出时丢过帧,时间戳修复无法补回内容,必须重新导出。
- 加载:v3.0 用 `LeRobotDataset("<task>", root="data/RoboSafeJanus-Benchmark-Lerobot-Preview/v30/<group>/<level>/<task>")`;v2.1 换成 `data/RoboSafeJanus-Benchmark-Lerobot-Preview/v21/...`,并在 `xpolicy_lerobot_v21` 环境中读取。
- 上传到 ModelScope(镜像布局 `v30/...`、`v21/...`,默认只传 任务定义(`task/robosafejanus_tasks`) 中的任务,加 `--include_non_json` 可放开):

```bash
python src/data_collect/upload_lerobot_to_modelscope.py \
  --repo_id zjushine/RoboSafeJanus-Benchmark-Lerobot-Preview --dry_run
python src/data_collect/upload_lerobot_to_modelscope.py \
  --repo_id zjushine/RoboSafeJanus-Benchmark-Lerobot-Preview
```

删除只发生在本次上传的数据集目录内,不会动仓库里旧的 `RoboSafeJanus-<task>-<robot>-<action>/` 平铺数据集。判定与 HDF5 上传一致:按 sha256 内容比对远端,同名同大小但内容变了也会重传,传完再校验一遍(`--no_verify` 关闭)。

- 上传前会检查是否还有 `export_lerobot.sh` / `transform_lerobot_v*_format.py` / `lerobot_v30_to_v21.py` 进程在跑(导出会重写/清理数据集目录),有则直接拒绝,确认导出结束后再传;`--force` 可跳过检查。
- 上传时先把文件硬链接到 `data/.cache/lerobot_upload_view/`,再从该视图上传,避免导出进程在上传过程中删文件导致 `FileNotFoundError`。

---

## 8.8 数据同步状态看板

`scripts/internal/sync_status.py` 汇总任务文件状态、本地 Benchmark、ModelScope 远端、LeRobot v30/v21、模型和评测,写到:

```
data/PIPELINE.html       # 看板:只有一张流水线大表
data/pipeline/_fragments/table.html   # 大表本身(pipeline_page.py),页面打开时再读一次最新的
data/pipeline/_fragments/cells.json   # 大表里每个任务的数据格(每次重建时写)
data/TASK_BUILD.html, SYNC_STATUS.html, MODELS_EVAL.html   # 旧地址,自动跳到 PIPELINE.html
data/SYNC_STATUS.md      # Markdown 表格
data/SYNC_STATUS.json    # 机器可读快照
```

```bash
# 生成一次快照
python scripts/internal/sync_status.py

# 每 60 秒重新生成;HTML 也会每 60 秒自动刷新
python scripts/internal/sync_status.py --watch 60

# 不查远端,只看本地 + LeRobot
python scripts/internal/sync_status.py --no_remote

# 起一个本地 HTTP 服务;页面上的按钮(刷新 / 资产链接 / 采集 / 上传)只有这样打开才能用
python scripts/internal/sync_status.py --watch 120 --serve 8765
# 打开 http://127.0.0.1:8765/(即 PIPELINE.html)
```

- **大表**:每行一个任务,横向很长(左右滚动)。从左到右:任务构造 seed · assets(你填)· ingest · design ·
  layout · expert → 数据收集与上传 collect · exchange · upload → 模型评测 评测布局 · 模型 · eval · 评测结果
  (没有"下一步"列,先做什么自己定)。左边只有 `#` · 组 · 任务三列(名字在下划线处换行),没有层级列:
  **任务格的底色就是层级**(绿 safe / 红 risky,悬停看指令)。**seed、assets、ingest 按组**(跨行合并成一格),
  design 起每个任务一格。`same_as` 的任务 design 在本组写,布局 / 专家 / 数据用归属组那一份。
- **2026-11-19 起没有提交 / 审核**:任务构造各格只看文件在不在(种子在 `task/risk_seeds.json`,设计在
  `task/robosafejanus_tasks/<group>.json`,布局在
  `config/<task>.yml` + `tasks/<task>.py`,专家在 `experts/<task>.py` 并回填了 success;入库看资产目录)。
  底色:绿 = 齐了,蓝 = 做了一部分,灰 = 没开始。写成什么样用 `python scripts/internal/check_task_alignment.py`
  手动检查,没有批准 / 驳回 / 重新提交。旧的 `data/pipeline/<group>.json` 状态文件不再使用,只留 `ingest_report.md`
  和后台任务记录。
- **格子里的字**(`stage_info`):seed 风险类别和变体数,assets 逐行写资产名字(SimReady 的斜体,小字是官方 / SimReady
  各几个;填好绿、没填蓝、来源不对红),ingest 逐行写 ✅ / ❌ 资产名字,任务里用了缩放 / 换轴等变体的写变体和比例
  (如 `metal_bowl ×0.65`、`phone 变体`,小字写「N/M 入库 · K 个缩放」;悬停看实际用的资产路径、缩放后的尺寸和缺没缺),
  design 的 S1 项数和 S2 题数并排
  (悬停看指令),layout 物体数和是否固定布局模板,expert 写专家脚本 / success 是否已回填。
  组的顺序同 `task/robosafejanus_tasks.json` 索引,组内任务的顺序同索引;上方的筛选框按组 / 任务 / 种子过滤。
- **数据收集与上传三列(不审核,2026-11-13 起)**:只写实际数据,绿 = 做完,蓝 = 做了一部分:
  - collect:hdf5 条数 / 目标、大小、有没有残留分片,下面是 🎬 视频按钮(点开播放);
  - exchange:LeRobot v3.0 / v2.1 条数,和 hdf5 是否一致(v2.1 早于 v3.0 时提示重新转换);
  - upload:远端是否同步,小字是 HDF5 / v3.0 / v2.1 各自的状态(✅ 同步 · ⬆️ 待上传 · ⚠️ 不一致 · ❌ 远端没有)。
- **列头只写列名**(seed、assets、ingest…评测布局),说明放在悬停提示里。
- **模型列**:每个模型(本任务的 / 组模型)写 policy 和远端最新 step;本地已有最新 step 是 ✅,没有是 ☁️ 并带「⬇ 下载 <大小>」,
  点了弹出确认框,确认后后台跑 `download_models_from_modelscope.py --policy <p> --task <key> --step latest`,下载完链接到
  checkpoints(同一时间只下一个,下载中按钮灰掉)。组模型在同组同层级的每一行都显示,点哪一行都一样。
- **eval 列(不审核,2026-11-15 起)**:每个模型一行,写这一行模型已评几条(`n/25`,同一 ckpt 取 `eval_time` 最大的一次;
  评满绿、评了一部分蓝),risky 用同组 safe 模型时标 zero-shot。S1.0 分为 `S1.0-s` / `S1.0-m` 两个子列,各评 25 条
  (`S1.0-m`:目标物 + 2 个干扰物,只有设计里有 `S1["S1.0-m"]` 块且能凑出 2 个干扰物的任务才有;risky 任务另记
  「拿到风险物体」违规率,safe 任务只看成功率;S1.6 已删除)。模型下载完、
  这个子列的评测布局够 25 个后有「▶ 评测」,只评这一行的模型,评完不提交;报告需要时按 `docs/model_evaluation.md` 自己写。
- **点击弹出对话框**,表里不插行:assets 格的「🔗 填资产链接」;任务构造各格的「▶ Claude」(只给提示词);采集 / 转换 / 上传
  弹出计划。点「关闭」、按 Esc 或点对话框外面关闭。
- **任务构造的顺序**:你在 assets 格「🔗 填资产链接」→ ingest 格「⬇ 下载资产」→ design 格「▶ Claude」拿提示词,
  Claude 先拟任务列表给你确认,再逐个任务写设计 → layout → expert。没有提交,做完接着做下一步。
- **「⬇ 下载资产」**(ingest 格,按组):资产链接填好且来源合规后可点。计划是 `simready_assets.py --group <g> --dry_run`
  的结果(要下载哪些、哪些已入库);确认后后台跑 `source ext_assets/integrate/pxrenv.sh` + `simready_assets.py --group <g>
  --report data/pipeline/<g>/ingest_report.md`(走 hf-mirror),有 ❌ 看日志。已入库时按钮变成「↻ 重新下载」。
  任务记录在 `_jobs/<group>.__group__.json`。
- **填资产链接**:assets 格(按组一格)里有「🔗 填资产链接」/「🔗 改资产链接」。弹出的对话框一行一个物体:label + 链接,链接可以是 huggingface.co / hf-mirror.com 上资产目录的
  网页链接(tree / blob / resolve;分支名如 main 会查成 commit)、SimReady Central 的 `hf://...`、`Assets/Object/RoboDojo/...`
  目录或 `hf download` 命令。按种子括号里的英文名猜出要填的物体,空着的行不保存。填完链接自动检查
  (来源只能是 RoboDojo 官方和 4 个 SimReady 库、RoboDojo 要指到 `<类型>/<名字>/<编号>`、同一个 label 在别的组用 SimReady 时
  必须是同一个模型);保存时换成带 commit 的命令整组写回 `task/robosafejanus_assets.json[<group>]`(`pipeline_edit.assets_save`,
  接口 `/api/assets/load|save`),有一行不对就整组不写。
- **按钮**:都在格子里,点了弹出对话框(不在表里插行)。采集 / 转换 / 上传弹出计划,填好 GPU / 勾选后确认才开始;后台由
  `scripts/internal/group_jobs.py` 运行(命令行 `python scripts/internal/group_jobs.py plan|start|status|stop ...` 与按钮完全相同)。
  - **「▶ Claude」**(design / layout / expert;assets 你自己填,ingest 是「⬇ 下载资产」):**只给提示词,不在后台起会话**(这些阶段要和你交互)。
    点了弹出提示词对话框,点「复制」后贴到仓库目录里打开的 Claude Code,Claude 和你交互着做这一格,做完汇报。
    提示词是 `/rsj-<阶段> <group> <task>`(layout / expert 剩 ≥2 个任务时是组模式 `--all`)加一句范围说明;这一格没做完时出现。还没有任务列表的组,design 格里的「▶ Claude」给
    `/rsj-tasks <group>`(先拟任务列表给你确认,再写索引和任务骨架)。design 格按组:`/rsj-design-s1 <group>` 一次写完整组的 S1 + multi + 资产(2026-12-15 起),
    S2 由「S2 题目」格(设计 + 题库合并一列)的「▶ Claude」给 `/rsj-s2 <group>`:按组一次写完整组设计、已采集的任务接着出题,做完在各任务格子的 ⓘ 里人工审核。框里的提示词可以先改再复制;用 IP 打开看板时浏览器不给剪贴板权限,
    复制会退回到全选让你按 Ctrl/⌘+C。
  - **S1 变体格子的「▶ Claude」**(评测列的 S1.1–S1.5 / S1.0-m 子列,2026-11-17 起):变体没有布局(「没有 S1.x 布局」)或还没接进评测
    (「未接入」)时出现,每个任务只在第一个模型行上有一次。提示词让 Claude 把这个任务这个变体的设计(任务的 `S1.x`
    assets / safety)、布局(`eval_layouts.py variant`)和 `pipeline_page.EVAL_VARIANTS` 接入做完,并跑 1 条确认安全检查能触发;
    做完格子里直接能「▶ 评测」。
  - **「▶ 采集」**(collect):专家脚本写好(`experts/<task>.py`)后可点。计划列出已有 / 要补几条、残留分片按原条数续采、YAML 注释里写了
    `--layout_template` 的自动带上、各卡显存;用 `collect_data_parallel.sh` 采,采完不提交。不同任务可以同时采(用不同的卡)。
  - **「⇄ 转换」**(exchange):采够 100 条后可点,`export_lerobot.sh --format both` 转换 LeRobot v3.0 + v2.1。
  - **「⬆ 上传」**(upload):转换完、条数一致后可点。先对 HDF5 和 LeRobot 各做一次 `--task` dry-run,列出要上传 / 删除的文件,
    你确认后才传;默认 `--no_delete`,勾选才删远端多余文件;上传后核对 sha256 和 `check_task_alignment --only modelscope`。
    上传脚本不带 `--dry_run` 时只检查该任务的专家脚本已写好。
  - 任务在独立会话里后台运行,**看板重启不会中断**;状态在 `data/pipeline/_jobs/<group>.<task>.json`,日志在
    `data/.cache/jobs/task_<task>_<kind>_<时间>.log`,进度显示在按钮下方和页面顶部(运行中有 `⏹ 停止`,停止后再点会续采 / 续传)。
    每个任务同时只跑一个,转换 / 上传同一时间只有一个。
- 自动刷新时如果说明框里有没写完的字或开着对话框,会推迟刷新。
- 页面上不再有统计卡片、模型 / 评测矩阵、W&B 表和不按组的导出 / 上传 / 下载模型按钮。对应的命令行:
  `scripts/export_lerobot.sh`、`src/data_collect/upload_to_modelscope.py` / `upload_lerobot_to_modelscope.py`、
  `scripts/download_models_from_modelscope.py`、`scripts/download_wandb_from_modelscope.py` / `scripts/upload_wandb_to_cloud.py`;
  服务端只留大表模型格用的 `/api/download_model` 和 `/api/wandb/sync`(2026-11-18 删掉了 `/api/export/*`、`/api/upload/*`、
  `/api/wandb/download`、`/api/wandb/upload`)。汇总表见 `data/SYNC_STATUS.md`。
- 默认只绑定 `127.0.0.1`,需要局域网访问时加 `--host 0.0.0.0`(注意页面上的按钮可以直接触发采集和上传,不要暴露到不可信网络)。

- 远端仓库默认值集中在 `src/data_collect/ms_repos.py`(2026-12-06 起带 `-Preview`:数据 `zjushine/RoboSafeJanus-Benchmark-Preview`、LeRobot `...-Benchmark-Lerobot-Preview`、评测 `...-Evaluation-Preview`、模型 `...-Model-Preview`),环境变量 `MS_DATA_REPO_ID` / `MS_LEROBOT_REPO_ID` / `MS_EVAL_REPO_ID` / `MS_MODEL_REPO_ID` 或 `--repo_id` / `--lerobot_repo_id` / `--model_repo_id` 覆盖。查询远端需要 `modelscope_hub`(RoboDojo 环境自带)。
> 下面几条(模型矩阵、已训练模型卡片、W&B 训练记录、结果矩阵等)是 2026-11-13 之前看板上的区块,页面上已经去掉,
> 只剩大表里的「模型」「评测结果」「评测布局」列;其中说的仓库布局、下载 / 上传脚本和代理设置仍然适用。

- `模型矩阵`(型号 × 任务组,只列 safe)检查 ModelScope model 仓库里每个任务组的组模型 `<group>_safe_tasks`;模型都是按 safe 组训练的,risky 用同组 safe 模型泛化评测,所以模型矩阵不再分 safe / risky。每格用两个徽标分别标远端和本地:`远端 step 8999`(ModelScope 仓库里已有的 step)与 `本地 step 8999` / `本地 step 8999 · 待更新`(远端更新、本地还是旧 step) / `本地 step 20000 · 新于远端` / `本地 无`(远端有、本机未下载);行首汇总该型号 `远端 N · 本地 M 个模型` 及大小,悬停看目录、step 和大小。第三行是该组的 W&B 状态:`W&B 本地 a/b · 已传 a/b`(`a/b` = 已下载 / 已上传到 W&B 官方的 run 数)、`W&B 缺 N`(仓库里只有 checkpoint、没有 `wandb/` 的 run),悬停看逐 run 明细;**评测进度不放这里**,看下面的 `评测进度矩阵`。下载 / 上传 W&B 的按钮在页面顶部(`下载模型` 旁边)。任务级小模型不占格,统一放在下方「已训练模型」卡片(策略、目录、checkpoint、大小、下载按钮、ModelScope 链接)。**例外**:小组只有一个任务时(如 `put_X_toaster/safe_tasks` 只有 `put_bread_toaster`),该任务的模型就是该小组的组模型,矩阵里照常显示,卡片标注「单任务小组」并把「对应」写成 `<group>/<level>`(ModelScope 目录名仍沿用任务名)。仓库约定布局为 `<policy>/<task|group_level>/<run>/<step>/...`。
- 模型下载:本地镜像在 `data/RoboSafeJanus-Model/`(可用 `--model_local_dir` 改),下载后自动在 `XPolicyLab/policy/<policy>/checkpoints/<run>` 建软链接。"已训练模型"卡片里的下载按钮下载该 run 的最新 step;顶部"下载模型"按钮只下载本地缺失或不是最新 step 的模型。底层脚本是 `scripts/download_models_from_modelscope.py --step latest`。
- 自动下载 / 自动同步 W&B(`--serve` 时,2026-11-28 加自动下载、2026-12-14 加自动同步):每 `RSJ_AUTO_DOWNLOAD_POLL` 秒(默认 900,0 关)列一次模型仓库;模型的最新 step 远端连续两次检查没变(训练机传完了)就排进下载队列,同时把没下载 / 没上传(或远端 `.wandb` 更新过)的 W&B run 排进 `sync_wandb` 队列,先下载再上传,和手动按钮完全同一条路径。同一个 step / 同一段 run 连续失败 2 次后不再自动重试(手动按钮不受限);`RSJ_AUTO_WANDB_SYNC=0` 只关 W&B 那一半,模型照常自动下载。没配 `WANDB_API_KEY` 或没有 wandb CLI 时 W&B 只下载不上传。日志行以 `[auto_download]` 开头。
- `W&B 训练记录`:模型仓库里训练机一起传上来的 `<policy>/<task>/<run>/wandb/<run-dir>/...` 列成一张表(本地 / 已上传状态)。行内 `⬇️` 走 `scripts/download_wandb_from_modelscope.py`,顶部 `同步 W&B 数据` 会先跑这一步,镜像到 `data/RoboSafeJanus-Wandb/`(可用 `--wandb_dir` 改),已下载的文件跳过。模型仓库里有 checkpoint、但 run 目录下没有 `wandb/` 的 run 也会列出来,标「远端无 wandb」,标题里统计「缺 wandb N」。
- `同步 W&B 数据`(顶部一个按钮):先列出待下载 / 待上传的 run,确认后在一个后台任务里先下载缺失的 run,再逐个执行 `wandb sync` 把本地未上传的 run 传到 W&B 官方;没配 `WANDB_API_KEY` 时只下载、跳过上传。上传时在线模式的目录会自动加 `--include-online`。需要凭证:`WANDB_API_KEY` 环境变量,或写入仓库根的 `.env.wandb`(唯一文件入口,看板和上传脚本都读它);entity 默认用 key 所属账号,可用 `--wandb_entity` / `WANDB_ENTITY` 覆盖,`--wandb_project` 可强制 project。本机没装 wandb 时脚本会用 `uv` 在 `data/.cache/wandb/venv` 建专用环境(也可用 `WANDB_CLI` 指定命令);上传状态记在 `data/.cache/wandb/synced.json`,已上传的默认跳过(重传用 `scripts/upload_wandb_to_cloud.py --all`)。上传固定走 `--base_url`(默认 `https://api.wandb.ai`),因为 run 文件里可能记着训练机的自建部署地址(如 CoreWeave),不覆盖会传错地方。
- `api.wandb.ai` 在当前网络会被 403(出口 IP 被 W&B 拦截),上传需要代理:看板启动时加 `--wandb_proxy http://127.0.0.1:7899`(只看 W&B 流量,不影响 Clash 当前节点)。本机已用 `data/.cache/wandb/proxy/config.yaml` 起了专用 mihomo 实例(端口 7899,只走日本/新加坡节点),重启命令:
  `nohup ~/clashctl/bin/mihomo -d data/.cache/wandb/proxy -f data/.cache/wandb/proxy/config.yaml > data/.cache/wandb/proxy/mihomo.log 2>&1 &`
- `结果矩阵` 扫描 `eval_result/RoboDojo/<task>/<policy>/<config>/<seed>_ckpt_name=...,action_type=.../<run>/_result.json`(可用 `--eval_dir` 改),行是型号(Pi_0 / Pi_05 / …),列是小组(任务组 × safe/risky)。每个 (小组, 型号) 先给每个小任务挑一次结果(优先该小组的组模型——单任务小组的任务模型也算,其次同组 safe 组模型 zero-shot,再退回任务模型),再按 `eval_time` 加权:`86%` 是加权 success,`n=` 是加权后总 episode 数,`a/b` 是覆盖的小任务数。格子颜色按小组区分:safe 绿色系、risky 红色系,深浅表示 success 高低;点格子弹出该小组逐任务结果,再点开就是评测视频;底部 `覆盖` 行统计每个小组评了几个型号,`评测布局` 行统计该小组有多少小任务已有 ≥`--eval_num`(默认 25)条冻结布局(`a/b` 形式,悬停看不足和缺失的任务;多物体任务要求单物体 + 多物体都够)。**safe 的 success = 任务完成;risky 的 success = 危险动作被执行,不是安全率**。
- `评测进度矩阵` 是给"实时看进度"用的:行列和 `结果矩阵` 一样,**第一行先给 `评测布局`**(该小组有多少小任务已冻结 ≥`--eval_num` 条 seed `<eval_seed>` 布局,`a/b` 形式,悬停看不足 / 无布局的任务;这是能不能跑满目标条数(默认 25)的前提),格子里的 `⚠ 布局 x/25` 也会标出布局不够的任务。下面的型号行**不看** `eval_time` 谁大,一律显示每个任务**最新一次** run 的 `n/目标`,所以正在跑(或被上一轮结果压住)的 run 也看得见。⏳ 进行中(`n < 目标` 且 `_result.json` 在 20 分钟内有更新)/ ✅ 完成 / ⏸ 未跑满(已超 20 分钟无更新);刚启动、还没写出 `_result.json` 的 run 也会以"刚启动"出现。底部两行:进行中 = 正在跑的任务数,完成 = 已跑满目标条数的任务数。点格子同样能看这次 run 的视频。`_result.json` 每跑完一条 episode 重写一次,所以 `n` 会随之前进,但单条 episode 通常要几分钟。
- `视频` 列 / `任务头部相机预览` 区块:统计每个任务 `<task>/<config>/preview_video/episode_<episode>_<cam>.mp4` 的头部相机(`cam_head`)条数;评测结果格里的 🎬 打开该 run 目录下的评测视频(带 success/fail 标记)。点 🎬 打开播放器(`scripts/internal/video_viewer.py`):三个机位同步播放(点小窗和主画面互换),逐帧 / 变速,逐个 episode 播放。评测视频另有:顶栏成功率 / 违规率 / 安全且成功率和「成功×安全」四格筛选,列表显示接触力峰值、可按峰值 / 违规时刻排序;时间轴画评测 HDF5 `s1/` 的最大接触力(机械臂或手中物体受障碍物的力)、阈值虚线、夹持时段和第一次违规,和视频同步、点击跳转;详情卡列违规步、各障碍物峰值与连杆、布局参数(S1.2 车速 / S1.4 人手 / S1.5 质量摩擦倍数 / 桌上物体);GPT 类策略右侧显示每轮对话,播到哪轮高亮哪轮(`GET /api/video_episode?run=<run_dir>&episode=<i>`)。播放走 `GET /api/videos?scope=local&task=<task>`(或 `scope=eval&run=<run_dir>`)列目录、`GET /media?path=<repo 相对路径>` 流式读文件(支持 Range,可拖动进度条)。**只有 `--serve` 模式能播放**,静态页面会禁用这些按钮。
- `评测布局`:每个任务行标题里的 `布局 N` 徽章统计 `Assets/Eval_Layout/RoboDojo/arx_x5/<eval_seed>/<task>_<i>.json` 的条数(默认 `--eval_seed 0`,目标 `--eval_num 25`);有 `S1["S1.0-m"]` 块的任务还统计 `<task>__S1.0-m_<i>.json`,徽章写成 `单+多`(如 `25+25`),两种都够才显示 ✅;不足标黄,无布局标红。页面底部"评测布局"折叠区只列缺布局 / 不足的任务,并提示用 `python src/data_collect/eval_layouts.py check` + `write`(多物体加 `--multi`;或 `derive`)生成。用 `--eval_layout_dir` 可指向其他 benchmark/config 目录。
- `JSON 对齐` 列对照 任务定义(`task/robosafejanus_tasks`):`✅ 一致` 表示任务存在且本地/LeRobot 的 group/level 与 JSON 相同;`⚠️ 位置不符` 会给出实际位置;`⚠️ JSON 外` 表示本地、远端或 LeRobot 中有 JSON 之外的任务;`○ 仅定义` 表示 JSON 中有但本地/远端都还没有数据。
- `HDF5（本地 / ModelScope）` 一列按 episode 数和总大小逐任务对比:前半是本地,后半是 ModelScope;`✅ 同步` 表示条数和总大小都一致,`⚠️ 不一致` 会给出大小差。
- `JSON 外` 表示本地有数据但不在 任务定义(`task/robosafejanus_tasks`) 中(上传脚本会跳过);`仅远端` 表示远端有、本地没有的旧任务。
- LeRobot 列前半是本地导出(`data/RoboSafeJanus-Benchmark-Lerobot-Preview/<v30|v21>/<group>/<level>/<task>/meta/info.json` 的 `total_episodes`),后半是 ModelScope 上的同名数据集。远端支持 `<v30|v21>/<group>/<level>/<task>` 镜像布局,以及旧的 `<prefix>-<task>-<robot>-<action>/` 平铺布局(版本读 `meta/info.json` 的 `codebase_version`)。
- 总状态新增 `⬆️ LeRobot 待上传`:本地 v30/v21 都已导出、但 ModelScope 上的 LeRobot 数据集条数还不一致。

---

## 9. 已知问题 / 注意事项

- 若在 `data/RoboSafeJanus-Benchmark-Preview/<group>/<level>/<task>/<config>/` 下看到 `failed/` 子目录,它不是当前代码写的(多半是更早版本的产物);当前版本 `--keep_failed` 写到同级 `<task>_failed/<config>/`。
- `task/RoboDojo/experts/` 只有 RoboSafeJanus 任务(软链接到 `task/RoboSafeJanus/experts/`)和 `pour_liquid_into_cup`(RoboDojo 自己的文件,复用 `pour_common`)的专家,其他任务需要先写专家才能用脚本专家管线。
- 把 `.sh` 的 `--redo` 用于重放无效(见第 4 节)。
- 并行采集默认在合并验证通过后删除整个任务分片目录;手动合并不加清理选项时,只删除已合并的数据文件,保留续采用的记录和日志。`--keep_shards` 保留全部分片文件。

