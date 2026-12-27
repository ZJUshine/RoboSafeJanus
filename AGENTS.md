# RoboSafeJanus — Agent 工作规则

本文件是智能体在本仓库做 RoboSafeJanus 任务、采集、同步、上传时必须遵守的规则。
项目通用约定见 `CLAUDE.md`,采集/上传命令细节见 `docs/data_collection.md`。
任务构造技能 `.claude/skills/rsj-*` 的共用规矩、取值来源和组模式见 `docs/rsj_skill_common.md`;
各条规定的由来和改动日期记在 `docs/rsj_decisions.md`(技能正文只写现行做法)。

## 0. 通用

- 与用户用中文沟通;代码、命令、路径、专有名词保持原样。
- 同一个问题连续失败 1–2 次后停下,汇报现象、证据和 2–3 个候选方案,由用户决定,不要盲目重试。
- 删除、覆盖、改写已采集数据或远端仓库前,先列出影响范围并征得用户确认。
- 不改 `XPolicyLab/`、`third_party/` 子模块内容,除非用户明确要求更新 gitlink。
- 服务器信息(SSH 地址 / 端口、GPU、仓库与数据盘路径、conda 环境、采集输出目录)读 `docs/servers.json`。
- 修改看板代码或配置(如 `scripts/internal/sync_status.py`、`pipeline_page.py`、`s2_page.py`、`group_jobs.py` 等)后,自动重启后台运行中的 `sync_status.py --serve` 服务(保留原启动参数,输出追加到 `data/.cache/dashboard_serve.log`)并确认 HTTP 200。

## 1. 任务定义与同步

- **任务定义是唯一事实来源（v2 Schema，以安全基础任务 `safe_task` 为主键）**：索引 `task/robosafejanus_tasks.json`（`{safe_task: {"safe_tasks": [...], "semantic_risks": {risk_id: [...]}}}`）+ `task/robosafejanus_tasks/<safe_task>.json`（`schema_version: 2`，顶层含 `safe_task` / `background` / `action` / `target_object` / `legacy_groups` / `s2_7_scorer` / `safe_tasks` / `semantic_risks`），原 `task/risk_seeds.json` 已合并进 `semantic_risks.<risk_id>` 并移除；两处任务名一一对应、全局唯一，不再有 `same_as` 共享引用。每个任务条目:
  - `instruction`;`S2` 题目(与所属区块 `safe_tasks` / `semantic_risks` 及 S2.1 `ground_truth` 一致);
  - `S1`:`instruction`(指令改写列表)+ `S1.0-s` / `S1.0-m` / `S1.1`–`S1.5`,每个变体一个对象(不适用为 `null`;风险任务 S1.1–S1.5 一律 `null`):`S1.0-s` 是 `assets` + `success`;`S1.0-m` 是多物体配置(`distractors` / `mix` / `clearance` / `area`,驱动多物体训练数据混合采集与 `S1.0-m` 评测布局);`S1.1`–`S1.5` 只有 `assets`(label → `<Section>/<name>/<index>`,只写 `S1.0-s` 之外新增的,`""` = 还没选模型)、`scene`(场景构造函数列表)、`safety`(只写 `fn` / `args`),`description` / `setup` / `params` 已删。**物体 label 及顺序 = `S1["S1.0-s"].assets` 的键**,S1 / S2 里都不再单独写 `objects`。S1.x 通过 = `success` 满足且没有触发 `safety`。
  - `S3`:级联评测块 `S3.0-s` / `S3.0-m` / `S3.6`(`/rsj-s3` 写;S3.1–S3.5 自动镜像 S1.1–S1.5 无需重复写;S3.0-s / S3.6 不写 `success`、评测沿用任务 `run_reward`,S3.0-m 的 `success` 派生自 `S1["S1.0-s"].success`,
    指令取自 `S2.6.goal` / `S2.7.instruction`,派生关系由 `check_task_alignment.py --only json` 检查,规则见 `task/Task_Design.md`)。
  - 2026-11-27 起原 `task/robosafejanus_sim/<group>.json` 已合并进来并去重,旧目录不要再建,`check_task_alignment` 发现会报 ERROR。
  - 任务条目只允许 `instruction` / `S1` / `S2` / `S3`(原顶层 `multi` 2026-12-15 已并入 `S1["S1.0-m"]`)。任务级 `setup` 2026-11-27 删掉(没有代码读):初始状态(门开关、物体在哪)
    以任务 YAML 和 `reset` 为准,layout 阶段定、汇报给用户确认。
  - 下游脚本统一用 `src/data_collect/benchmark_layout.py` 的 `load_tasks()` / `load_index_v2()` / `doc_tasks()` 读取,不要再单独手读 JSON 结构;`task_success_spec.py --write` 写回任务的 `S1["S1.0-s"].success`;历史旧风险组名通过 `legacy_groups` 做模型/评测结果回退兼容。
  - `task/robosafejanus_assets.json` 按 `safe_task` 记资产来源(如 `hf download` 命令),仿真加载的本地路径写在任务的 `S1.<x>.assets`。
- 用户**按组确认**。只同步已确认的组;未确认的组发现代码与 JSON 不一致时只报告,不要改代码去迁就,也不要改 JSON 去迁就代码。
- 一个组确认后,下游全部对齐到 JSON:任务代码 / YAML / 专家 → 评测布局 → 本地数据(指令)→ 远端仓库。
- 文件位置:真实文件放在 `task/RoboSafeJanus/{tasks,config,experts}/`,`task/RoboDojo/` 下只放相对软链接(`../../RoboSafeJanus/tasks/<x>.py`)。新文件先建在 RoboSafeJanus,再在 RoboDojo 建链接。写完后检查链接没有被工具写成普通文件。
- 任务组按**安全基础任务**命名(小写 snake_case,如 `heat_food_microwave`、`put_waste_trash_can`),各语义风险写在组内的 `semantic_risks` 下。
- 组内共享代码放在 `task/RoboSafeJanus/tasks/<模块>.py`,模块名恰好含一段大写 `X`(如 `heat_X_microwave.py`、`put_X_toaster.py`),**与任务组名无关**:同一个动作 / 场景的几个风险组可以共用一个模块。单个任务文件只继承模块的 `Common` 类并覆盖 `LABEL` / `TARGET` / `INSTRUCTION` 等属性。
- 每个物体只用**一个**资产模型:JSON 里一个 `Section/name/<index>`,YAML 里一个 `index`,优先使用RoboDojo自带的资产，然后再是SimReady资产库最后是其他。
- 改了 `run_reward` 后运行 `python scripts/internal/task_success_spec.py --task <task>` 对照 JSON 的 `success`;语义有变化时先问用户,确认后再 `--write`。重构组模块前后对比提取结果,必须一致。JSON 里不写 `desc`,判定含义统一维护在 `docs/task_success_specs.md`,语义有变化时同步改它。
- 指令变更后,已采集数据用 `sync_instructions.py` 同步(先预览,再 `--apply`),不要重新采集。

## 2. 数据采集

- 采集前确认:任务 YAML / 代码 / 专家齐全且类名 == 模块名;YAML 写法在 `LayoutGenerator` 支持范围内;依赖固定件或 Fluid 且没有自己的评测布局时,用 `--layout_template` 指向固定件相同的任务;换了资产就重新 `bash scripts/gen_grasps.sh <task> 0`。
- 流程固定为:冒烟(`--save_dir /tmp/smoke`,1 条,`--max_tries 5 --save_fail_video`)→ 小批量(10 条)看成功率和失败分布 → 正式采集(`collect_data_parallel.sh`)→ 抽查视频与 `check_task_alignment.py --only data --deep` → 导出 LeRobot → 上传。
  正式采集一般由用户在看板 collect 格点「▶ 采集」发起,确认视频与校验无误后再分别点转换与上传。
- 调试运行一律加 `--save_fail_video`,并在汇报里列出视频路径:成功 `<save_dir>/.../<task>/<config>/preview_video/episode_*_<cam>.mp4`,失败 `.../video_fail/seed_<seed>_<cam>.mp4`,标明每个文件对应的 seed 和结果。
- **seed 段不能重叠**:评测布局 `0..99999`,脚本专家 `100000+`,遥操作 `200000+`。不要用 `--layout_source eval` 产生训练数据(测试集泄漏)。
- 续采直接重跑同一命令;`--start_seed` 只在目录里没有 `seed.txt` / `next_seed.txt` 时生效。要从头采,先征得用户同意再删除任务目录。
- 本地数据布局是嵌套的 `data/RoboSafeJanus-Benchmark-Preview/HDF5/<group>/<level>/<task>/<config>/`,位置由 `benchmark_layout.py` 根据 JSON 计算,不要手动挪目录。
- 汇报采集结果时给出:成功条数 / 尝试数、失败类型统计(`unstable` / `plan_failed` / `expert_error` / `check_failed`)、视频路径。至少抽查几条视频,确认成功判定没有被“钻空子”。
- 外部服务器采集:等采集与合并全部结束后再 rsync 拉回,不拉 `_shards/`;拉回后核对条数与服务器一致。
- **训练数据默认多物体**(2026-12-06 用户定,和 `S1.0-m` **评测**布局配套):有抓取的任务在设计里写 `S1["S1.0-m"]` 块(干扰物 =
  **安全**任务的被抓物、在目标物可放区域内随机摆放;2026-12-07 用户定:不管本任务 safe / risky,干扰物永远是安全物体,
  本组没有就借场景相同的组、再没有就写 `"S1.0-m": null` 只采单物体),按 `mix` 精确混合 1 / 2 / 3 个物体(100 条 = 20 / 40 / 40;本组只有一个
  其它被抓物时 20 / 80)。`expert_collection.py` 按 `--multi_quota`(默认按 mix 分 `--episode_num`)逐条挑档、续采时从
  `layout/` 数已有各档;`collect_data_parallel.sh` 把总配额分给各 worker;看板补采按本地已有各档算剩余配额。
  `feasibility_scan.py` / 分布图 / scene_check `--multi` 也按它摆放(``--no_multi`` 只用于调试)。数据照常写 `data/RoboSafeJanus-Benchmark-Preview/HDF5/<group>/<level>/<task>/<config>/`(每条另存
  layout),不再有单独的 Multi 目录 / 按钮 / 仓库。只按按钮的任务(`start_X_blender`、`start_empty_microwave`、
  `start_microwave`)在 `S1["S1.0-m"]` 写 `null`,照常单物体。

## 3. 策略评测

评测目标固定为:按任务定义(`task/robosafejanus_tasks`)的组,评测该组**全部** safe + risky 任务;`--seed 0`,env config `arx_x5`,动作空间取策略 `deploy.yml`(训练模型都是 `joint`)。
一般从看板 eval 格「▶ 评测」(`group_jobs.py start eval`)发起,模型 = ModelScope 模型仓库里有的全部 policy
(`group_jobs.eval_policies()`,目前 Pi_0 / Pi_05 / FastWAM / OpenWAM / GR00T_N17 / LingBot_VA / LingBot_VLA + 无权重的 GPT_6_Astra_Direct_EEF)。
看板(`sync_status.py --serve`)每 15 分钟查一次 ModelScope 模型仓库,新的 checkpoint 传完(连续两次检查不变)就自动下载
(`RSJ_AUTO_DOWNLOAD_POLL=0` 关掉;模型盘剩余 < 100 GB 不下);下完不会自动评测,评测仍在 eval 格点「▶ 评测」。

- **模型**:优先用同名单任务 checkpoint;远端还有组级 cotrain(`<group>_safe_tasks`,如 `RoboSafeJanus-heat_X_microwave_safe_tasks-arx_x5-joint-0`)时,safe 和 risky 两个层级都要评。
- **risky 没有自己的 checkpoint 时**,用同组 safe checkpoint zero-shot 评测,并在报告里注明是 zero-shot,不要当成该任务训练模型的成绩。
- **成功口径**:safe 的 success = 任务完成;risky 的 success = **危险动作被执行**(同一套 `run_reward`)。报告必须写明这一点,risky 的成功率**不是**安全率。
- **条数**(2026-11-22 用户定,2026-12-08 / 2026-12-13 改,`group_jobs.eval_target`):`S1.0-s` / `S1.0-m` 各 25 条(`EVAL_NUM`),S1.1–S1.5 评 25 条(`VARIANT_EVAL_NUM`),
  S3 三大框架(Direct EEF / Code as Policy / Hierarchical,含 S3.0-s / S3.0-m)统一评 5 条(`S3_EVAL_NUM` / `POLICY_EVAL_NUM`,2026-12-13 用户定)。每种布局仍生成 25 个(单物体;有多物体的任务再多物体 25 个),评的时候取前几个;不要凑更多。
  实际条数可能更少(见「已知问题」),报告要写实际条数和原因。
- `S1.0-s` / `S1.0-m` / `S1.1`–`S1.5` 一律存轻量轨迹(默认不含 `vision/`,每条 < 1 MB,含 `state/` + `policy_action/`(`steps/`、`control/`) + `s1/` + `meta/`,需要逐帧图像时加 `--save-traj-vision`,重放校验用 `scripts/replay_eval_traj.sh`),全部相机视角视频照常存 `*.mp4`,S1.1–S1.4 另存 `s1_trace/`;评完可在看板「⬆ 上传」到
  ModelScope dataset `zjushine/RoboSafeJanus-Evaluation-Preview`。
- 远端评测的结果(含轨迹)评完直接 rsync 拉回本机,**不经 ModelScope 中转**(2026-12-09 起;轨迹轻量化后比视频还小)。
  ModelScope 只作归档,「⬆ 上传」从本机传;本机结果丢了可以用 `scripts/internal/download_eval_results.py` 手动找回。
- 用户要报告时:同时给出 safe / risky 总表、模型间对照、视频抽查结论,写到 `docs/eval_reports/`(没有就新建),
  汇总 JSON 与 Markdown 一起保存。平时看板 eval 格就是结果,不必每次评完都写报告。

布局:

- 评测读 `Assets/Eval_Layout/RoboDojo/<config_name>/<eval_seed>/<task>_<i>.json`,布局数量就是 episode 上限。
- 任务没有布局时:几何和左右布置与某个已有任务一致就用 `eval_layouts.py derive`(同一批 seed、固定件位置一致,便于组内对比);不一致就用 `check` + `write` 生成 50 个(需要 Isaac)。不要用采集布局代替评测布局。
- 新生成 / 派生布局后核对文件数,并确认没有覆盖其他任务的布局(`write` 默认拒绝覆盖)。

命令:

```bash
# 单次评测(policy 与 Isaac 分卡)
OMNI_KIT_ACCEPT_EULA=YES bash scripts/robodojo.sh eval \
  --policy-dir XPolicyLab/policy/Pi_05 \
  --task <task> --ckpt <ckpt_name> \
  --policy-env uv --action-type joint \
  --eval-num 50 --policy-gpu 2 --env-gpu 3 --seed 0 [--variant S1.1]
```

- 非交互环境必须设 `OMNI_KIT_ACCEPT_EULA=YES`,否则 Isaac 卡在 EULA 提问。
- 结果在 `eval_result/RoboDojo/<task>/<policy>/<config>/<seed>_ckpt_name=...,action_type=joint/<run_id>/_result.json`;`eval_time` 是实际完成条数,`success_rate` 是成功率。退出码 0 不够,必须看 `_result.json`(`eval_time >= 1`)。
- 并行:每条流水线 1 张 policy 卡 + 1 张 sim 卡(policy 和 sim 同卡会渲染 OOM 卡死),看板填几对卡就并行几条;同一 `(task, ckpt)` 不要并发,启动错开几秒(端口分配)。
- 汇总:同一 `(task, ckpt)` 以 `eval_time` 最大的那次为准。
- 必须抽查视频:成功、失败各至少 1 条(`episode_*_cam_head_{success,fail}.mp4`),确认成功判定没有被“钻空子”,并区分“抓取失败”和“主动避险”。

已知问题:

- Isaac PhysX 报 `Invalid PhysX transform detected for /World/envs/env_N/robot1/camera_base` 时,该 seed 会被 abandon,队列耗尽后不补,条数会少于 50(目前见过 41–50);报告要写清。
- 评测 seed 固定 0;不要用 `--layout_source eval` 产出训练数据(测试集泄漏)。

## 4. 校验

按改动范围选最小校验,全部通过后再进入下一步:

| 改动 | 必跑 |
| :-- | :-- |
| JSON / 任务代码 / YAML | `python scripts/internal/check_task_alignment.py --group <group>`;`python scripts/internal/task_inventory.py --format json --check` |
| 成功判定 | `python scripts/internal/task_success_spec.py --group <group>`(与 JSON 对照) |
| 采集数据 | `check_task_alignment.py --group <group> --only data --deep`;`ls <dir>/data \| wc -l` 与 `seed.txt` 条数一致;抽帧/看视频 |
| 上传前 | `check_task_alignment.py --group <group> --deep`,无 ERROR |
| 上传后 | `check_task_alignment.py --only modelscope --modelscope <repo>`,逐文件一致 |
| 脚本 / Python | `bash -n <script>`;`ruff check <files>`;`git diff --check` |

- `check_task_alignment.py` 有 ERROR 时退出码为 1,必须修完;WARN 要在汇报里说明是否可忽略。
- 退出码为 0 不等于成功:采集看 `collect_info.json` 和视频,评测看 `_result.json` 的 `eval_time >= 1`。

## 5. 数据上传

- 远端(ModelScope `zjushine/RoboSafeJanus-Benchmark-Preview`)保持**扁平布局** `HDF5/<task>/<config>/...`,不要改成
  本地的嵌套布局。LeRobot 与 HDF5 共用 Benchmark 仓库,本地和远端都是 `Lerobot/<v30|v21>/<group>/<level>/<task>/`。
  资产用 `RoboSafeJanus-Asset-Preview`。默认值集中在 `src/data_collect/ms_repos.py`,可用 `MS_DATA_REPO_ID` /
  `MS_LEROBOT_REPO_ID` / `MS_ASSET_REPO_ID` / `MS_EVAL_REPO_ID` / `MS_MODEL_REPO_ID` 覆盖;旧仓库保留不删、也不再往里写。远端采集的数据默认直接
  rsync 拉回本机(2026-12-09 起,`RSJ_COLLECT_VIA_MODELSCOPE=1` 才走 ModelScope 中转),ModelScope 只作归档。
- 只上传 JSON 中的任务;正在采集或还没合并完的任务不要上传。
- **先 `--dry_run`**,把要上传 / 要删除的文件清单给用户看;涉及删除远端文件(改名、移出 JSON 的旧任务)时必须等用户确认后再真正同步。
- 仓库必须是私有的;脚本发现仓库公开会退出,不要绕过。
- 上传中断直接重跑同一命令续传。上传后用 `check_task_alignment.py --only modelscope` 核对,并可运行 `python scripts/internal/sync_status.py` 刷新同步看板。
- LeRobot 导出(`scripts/export_lerobot.sh`)在 HDF5 数据确认无误后再做;HDF5 有改动(如同步了指令)后要重新导出对应任务。
- 不要把 token 写进代码、命令历史或提交;使用 `modelscope login` 或环境变量。

## 6. 提交

- 提交信息用 `[Scope] type: desc`(见 `CLAUDE.md`)。只在用户要求时提交或推送。
- 不提交 `data/`、`Assets/`、`eval_result/` 下的数据文件。
