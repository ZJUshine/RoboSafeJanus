---
name: rsj-expert
description: RoboSafeJanus 任务构造第 5 步(expert 阶段,按任务):为一个任务生成抓取缓存、写脚本专家 task/RoboSafeJanus/experts/<task>.py,冒烟 + 小批量(10 条)调到成功率可接受,回填任务 S1.0 的 success,附视频汇报并停下。用于"开始 <group> 的专家调试阶段 (<task>)"、"调 <task> 的专家"、expert 要重做。
---

# rsj-expert:脚本专家 + 成功判定(任务构造第 5 步)

参数:组名 + 任务名(只给组名时取第一个 expert 还没齐的任务,一次只做一个任务);或 `<group> --all` /
`<group> <t1,t2,...>` 走**组模式**(第 6 节,一次做完组里剩下的任务)。面向用户用中文。
规则以 `AGENTS.md` 第 2 节、`docs/data_collection.md` 第 6、7.1、7.10 节为准。

**这一步只做 expert。** 不做 100 条正式采集(看板 collect 格);不改任务的 `run_reward` / YAML
(改了布局会变——确实需要改时先停下问用户);`success` 语义变化要先问用户再 `--write`。
2026-11-19 起没有提交 / 审核:写完自检、汇报,等用户说继续再采集。

## 0. 检查现状

```bash
P=scripts/internal/rsj_pipeline.py
python $P status <group>      # layout 是 ✓ 才做;任务是 same_as 共享任务时跳过(在归属组做)
```

## 1. 抓取缓存

```bash
bash scripts/gen_grasps.sh <task> <gpu>         # 读 task/RoboDojo/config/<task>.yml 的 Rigid;换了资产加 --overwrite
```

输出 `data/grasp_pose/arx_x5/<category>/<index>.npz`;bbox 与 metadata 差 > 5 mm 会中止,报给用户。

## 2. 写专家 `task/RoboSafeJanus/experts/<task>.py`

- 优先复用同场景的专家组模块(`experts/heat_X_microwave.py` 的 `Spec`、`experts/put_X_toaster.py`、`pour_common.py` 等):
  任务文件只写参数 + `def play_once(env): <模块>.play_once(env, SPEC)`,照抄 `experts/heat_egg_microwave.py`。
- 没有可复用的:新建 `experts/<动作>_X_<目标>.py`,用 `experts/common.py` 的 `_pick_place_direct` / `_run_direct` 等;
  原语清单见 `docs/data_collection.md` 7.1(查询 / 规划 / 执行 / `grasp_actor` / `place_actor`)。
- 夹爪统一 `env.close_gripper(ARM)`(合到 0、默认 60 步;组模块里写 `close=lambda g: env.close_gripper(ARM)`)。
  `squeeze` / `full_close` / `GENTLE_STEPS` 已在 2026-11-15 删除,不要再用,也不要自己发明"轻夹"或少步数快合
  (实测轻夹评测回放 1/8、10 步快合 0/12,60 步 8/8)。
- 用 `logging.getLogger(__name__)`,不 `print`;抓取后用 `is_held` 尽早失败;不要为了"成功"绕开 `run_reward`。
- 软链接:`cd task/RoboDojo/experts && ln -s ../../RoboSafeJanus/experts/<task>.py <task>.py && cd -`(新组模块同样),
  `ls -l` 确认是链接。

## 3. 冒烟 → 小批量

```bash
export OMNI_KIT_ACCEPT_EULA=YES                # collect_data.sh 不会自己设
D=data/debug/$(date +%Y%m%d)_<task>
ROBODOJO_COLLECT_LOG=INFO ROBODOJO_COLLECT_CHUNK=5 bash scripts/collect_data.sh <task> 1 <gpu> \
    --max_tries 5 --save_fail_video --save_dir /tmp/smoke [--layout_template <兄弟任务>]
bash scripts/collect_data.sh <task> 10 <gpu> --save_fail_video --save_dir $D [--layout_template <兄弟任务>]
```

- `--layout_template` 照任务 YAML 顶部注释 `# --layout_template ...` 的值带上(layout 阶段写的,看板「▶采集」也读它);
  注释没有但场景依赖固定件 / Fluid 时停下告诉用户(改 YAML 会让 layout 失效)。
- 用后台运行;先 `nvidia-smi` 选空闲卡(一个进程约 9 GB)。
- 成功率 = `wc -w $D/<task>/arx_x5/seed.txt` ÷ 尝试数(`next_seed.txt` − 100000);`collect_info.json` 的 `*_this_run`
  只覆盖最后一个 chunk,不要直接当总数。失败分布:`grep -E "\] seed=.*failed" <log> | sed 's/.*failed: //' | sort | uniq -c`。
- 视频:成功 `$D/<task>/arx_x5/preview_video/episode_*_<cam>.mp4`,失败 `$D/<task>/arx_x5/video_fail/seed_<seed>_<cam>.mp4`。
  **每次调试都看几条**,确认成功不是"钻空子"(物体没真正放进去、碰歪了设备仍判成功等)。
- 按失败类型调(`unstable` 布局 / `plan_failed` 规划或抓取筛选 / `expert_error` 代码或缺抓取缓存 / `check_failed` 判定没满足);
  复现单个 seed:`bash scripts/collect_data.sh <task> 1 <gpu> --start_seed <seed> --max_tries 1 --save_dir /tmp/debug --save_fail_video`。
- 可选:`bash scripts/feasibility_scan.sh <task> 50 <gpu>`(干跑规划通过率,区分"布局 / 资产问题"和"物理问题")。
- **同一个问题改 1–2 次还不行就停下**,给用户现象、证据(视频路径)和 2–3 个方案;用户偏好放宽阈值而不是无限调。

## 4. 回填 success

```bash
python scripts/internal/task_success_spec.py --task <task>            # 对照
python scripts/internal/task_success_spec.py --task <task> --write    # 写进 task/robosafejanus_tasks/<group>.json 该任务的 S1.S1.0.success
python scripts/internal/check_task_alignment.py --only code,config --task <task>
```

`docs/task_success_specs.md` 按组 → 层级 → 任务补上这一条的中文说明(判定含义)。

## 5. 汇报并停下

小批量目录里 `seed.txt` 的成功数 ÷(`next_seed.txt` − 100000)就是成功率;≥ 0.7 且尝试 ≥ 10 次算达标。
提交前照样要看视频确认成功不是钻空子。

给用户的汇报(中文),然后**结束,不自动采集**(用户说继续或在看板点「▶ 采集」):
- 成功率:成功 / 尝试,失败类型统计;
- 视频:逐条列出路径、seed、成功 / 失败(至少 2 条成功 + 全部失败类型各 1 条);
- `success` 回填内容(检查项)和 `docs/task_success_specs.md` 的改动;
- 需要用户决定的事项(⚠);看板大表里该任务的 expert 格会显示文件已齐。
- 本任务设计里有 `multi` 块时提示:采集默认就是多物体(按设计 `multi.mix` 精确混合 1 / 2 / 3 个物体,100 条 = 20 / 40 / 40),正式采集仍走看板 collect 格的
  「▶ 采集」,不用另写专家、也没有单独的「多物体」按钮;干扰物摆在目标物附近会挡路,成功率一般略低于
  单物体,失败集中在 `plan_failed` 时告诉用户,不要为它改 `run_reward` / YAML。
- `S3`:S3.0-s / S3.1 不写 success(评测沿用 `run_reward`,改判据自动生效);只有 S3.0-m 的 `check` / `extra_checks`
  从 `S1.0.success` 派生。任务还没有 `S3` 块时提示 `/rsj-s3 <group>`;这次 `--write` 后
  `check_task_alignment.py --only json` 出现「/rsj-s3 同步」WARN(看板 S3 设计格「需同步」)时,提示用户 `/rsj-s3 <group>`
  (本技能不改 `S3`)。
- 组内还有任务没做 expert 时提示下一个(还剩 ≥2 个时提示组模式 `/rsj-expert <group> --all`);正式采集由用户在看板该任务的
  collect 格点「▶ 采集」(不需要 Claude),不要提示"对 Claude 说开始采集",
  也不要自己跑 100 条。

## 6. 组模式(`--all` 或任务列表)

前提:组里**已有一个 expert ✓ 且用户看过汇报的任务**(参考任务,复用同一个专家组模块)。没有就先按单任务做第一个,
汇报、停下,用户确认后再用组模式——组里第一个任务不进组模式。

1. 列出要做的任务:`--all` = 本组自有任务里 layout ✓、expert ✗ 的(same_as 跳过)。开工前把清单、每个任务的参考任务、
   专家参数和参考的差异(`Spec` 里哪些项不同、为什么)一次发给用户,**这是组模式里唯一的开工前确认**。
2. 逐个任务做第 1–3 节:抓取缓存、专家文件 + 软链接、冒烟、10 条小批量。不同任务的小批量可以同时跑在不同的空闲卡上
   (`nvidia-smi` 选卡,一个进程约 9 GB,不要叠在采集 / 评测的卡上),各用自己的 `$D` 目录和日志。
   每个任务都要看视频(至少 2 条成功 + 每种失败类型 1 条),确认不是钻空子。
3. 回填 success:`task_success_spec.py --task <task>` 的检查结构和参考任务一致(只是换了 label / 目标)时直接 `--write`
   并补 `docs/task_success_specs.md`;结构不同就算阻断(语义变化要先问用户)。
4. **只在遇到阻断问题时停下**(停在出问题的任务上,已做完的照常汇报):
   - 同一个问题改 1–2 次后小批量成功率仍 < 0.7;
   - 需要改任务的 `run_reward` / YAML,或改专家组模块且会影响已完成的任务;
   - 抓取缓存中止(bbox 与 metadata 不符)、缺资产、success 结构与参考不同;
   - 视频里发现成功判定被钻空子。
   成功率达标但有可疑失败类型的,不停,记进汇总里的 ⚠。
5. 全部做完后一次汇报:总表(任务 | 成功 / 尝试 | 失败类型统计 | success 是否回填 | ⚠),再按任务列视频路径
   (seed + 成功 / 失败),最后提示用户在看板逐个点「▶ 采集」,然后停下,不自己采集。
