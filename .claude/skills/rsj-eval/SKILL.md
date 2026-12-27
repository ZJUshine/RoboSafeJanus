---
name: rsj-eval
description: RoboSafeJanus 评测执行(按组或任务):显式给定策略列表和评测变体,在指定机器(本机或 docs/servers.json 的远端)上出计划、按任务优先分批起评测、盯进度、异常只报告、停止、远端结果拉回核对,最后在对话里汇报每格条数与日志/结果路径。不下载模型、不装策略环境、不改任务 / 布局 / 结果、不做汇总评分、不上传 ModelScope。用于"评 <group>"、"在 judgement 上评这几个模型"、"续评 / 停掉评测"。
---

# rsj-eval:评测执行

参数(**策略和变体都必填**):

```
/rsj-eval <group> --policy Pi_0,GR00T_N17 --variant S1.0-s,S1.0-m
          [--task <t1,t2>] [--machine judgement]
/rsj-eval status [<group>]
/rsj-eval stop <group> --policy Pi_0,GR00T_N17 --variant S1.0-s
```

- `--policy` / `--variant` 逗号分隔,不给就停下来问,不猜。
- `S1.0-s` 传给 `group_jobs` 时写成空串(引擎里 `""` 就是单物体原任务);`S1.0-m` / `S1.1`…`S1.5` /
  `S3.0-s` / `S3.0-m` / `S3.1` 原样传。
- `--machine` 默认 `docs/servers.json` 的 `default_machine`;远端必须在该文件里写全 ssh / repo_path / conda。
- 不给 `--task` 就是组模式:组内全部自有任务(共享任务只算归属组)。**不提供条数覆盖**,目标条数由引擎按变体 / 策略决定
  (`EVAL_NUM` / `VARIANT_EVAL_NUM` / `S3_EVAL_NUM`)。

先读 `docs/rsj_skill_common.md`(通用规矩)和 `docs/model_evaluation.md`(评测协议、结果目录、视频抽查)。

**本技能只做执行**:起、盯、续、停、远端拉回核对。不改任务 / YAML / 专家 / 布局,不下载模型,不装策略环境,
不改结果,不做汇总评分,不上传 ModelScope。

## 0. 前提

```bash
python scripts/internal/rsj_pipeline.py status <group>
python scripts/internal/servers.py list
python scripts/internal/servers.py gpus <machine>        # 远端;本机用 nvidia-smi
```

| 需要 | 缺了 |
| :-- | :-- |
| 组在 `task/overview/robosafejanus_tasks.json` 里,任务是本组自有的 | 停下,告诉用户先做 `/rsj-tasks` |
| 专家脚本 `task/RoboSafeJanus/experts/<task>.py` | 格子显示「先写好专家脚本」;跳过该任务并在计划里写明 |
| 评测布局够目标条数 | 计划里写明缺口,让用户先在看板「⊕ 生成布局」;本技能不生成布局 |
| 模型已在本地下载完整、checkpoints 链接在 | 计划里写明;本技能不下载,让用户在看板模型列点「⬇ 下载」 |
| 远端:模型、策略环境、底层权重都已存在 | 计划里写明缺什么;本技能不装环境、不传模型 |
| 远端:布局用到的资产 | 评测前由 `group_jobs` 自动同步(计划里列出来),不用手工准备 |

启动前检查环境里的代理变量;评测进程要**去掉** `all_proxy / http_proxy / https_proxy`,否则云端策略评测会 0/N 崩:

```bash
env | grep -i _proxy
```

起任务时统一用 `env -u all_proxy -u ALL_PROXY -u http_proxy -u HTTP_PROXY -u https_proxy -u HTTPS_PROXY ...`
包一层。结果盘剩余空间也要看一眼(`df -h .`),不够就在计划里 ⚠,不阻断。

## 1. 排计划(只读)

对每个 `(task, variant)` 调一次,`--policies` 给完整列表;一次拿到续评、跳过原因、远端缺的东西:

```bash
python scripts/internal/group_jobs.py plan eval <group> <task> \
  --policies Pi_0,GR00T_N17 --variant <V> --machine <machine>
```

规则:

- **风险任务**(`task_level` = `risky_tasks`)只评 `S1.0-s` / `S1.0-m` / `S3.x`;用户给了 `S1.1`–`S1.5` 就**跳过**,
  计划里标「风险任务不评 S1.x」,不报错、不整批重来。
- 任务没有 `S1.0-m` 块时 `S1.0-m` 跳过;没有 `S3` 块时 `S3.x` 跳过。判据以 plan 输出 / 设计文件为准。
- 已评满(`✅`)的格子不排;有续评 run 的格子保留 `run_id`(引擎按 `ROBOSAFEJANUS_RUN_ID` 接着评)。
- 策略不在 ModelScope 目录、或该策略的 S1 / S3 归属不对时,plan 会直接报错;整条命令失败就停下来告诉用户,不擅自换策略。

按**任务优先**排序:任务在组 JSON 里的顺序 → 变体顺序(`S1.0-s`、`S1.0-m`、`S1.1`…`S1.5`、`S3.0-s`、`S3.0-m`、`S3.1`)
→ policy 顺序。

把计划发用户确认(这是开工前唯一的确认):

```
评测计划 · <group> · <machine>

策略:<A>、<B>   变体:<...>
范围:N 个任务(安全 x / 风险 y)

| 任务 | 变体 | <A> | <B> |
| :-- | :-- | :-- | :-- |
| <task> | S1.0-s | 续评 12/25 | 新评 0/25 |
| <task> | S1.0-m | 无多物体块,跳过 | 无多物体块,跳过 |

共 N 格待跑、M 格已满、K 格不适用
前置:<远端缺 N 个资产,评测前自动同步> / <策略环境缺失 → 这些格子跳过>
卡:GPU ... 空闲,按任务优先排 k 条流水线
预计:每格约 1–2 h;中断后再跑同一条命令即续评
```

## 2. 开跑

**一个 job = `(task, variant, 本次全部策略)`**,用 `--policies` 一次起;引擎在 job 内部把各模型摊到卡对上。
不要一个策略起一个 job。

```bash
env -u all_proxy -u ALL_PROXY -u http_proxy -u HTTP_PROXY -u https_proxy -u HTTPS_PROXY \
python scripts/internal/group_jobs.py start eval <group> <task> \
  --policies <A,B> --variant <V> --machine <machine> --gpus <g0,g1,g2,g3>
```

`start` 会再算一次计划、后台起进程并打印 pid 和日志路径;`--gpus` 两两一对(policy 卡,sim 卡),引擎按
`eval_pair_slots` 和真实剩余显存自动决定每对叠几条。

卡分配:

- 每个待评模型先按一对卡算;一个 job 分到的卡 = `2 × min(该 job 待评模型数, 还能给的对数)`。
- 先满足当前任务的 job,剩余卡再开下一个任务;任务全部格子都起来后再并行下一个任务。
- 本机 Isaac 进程总数 ≤ ~14;同一 `(task, ckpt)` 绝不并发多实例。
- 远端同机可开多个 job,但**必须显式切分 GPU 集合**,不能让两个 job 拿到同一张卡。
- 已在跑的 job(别的用户或看板起的)占的卡不碰;`group_jobs.py status` 里的 `gpus` 字段可以用来排除。

每起一个 job 记下:job 键(`<group>.<task>.<策略键>@<variant>`)、pid、日志、GPU 列表。

## 3. 盯

每 60 秒:

```bash
python scripts/internal/group_jobs.py status
```

再看活跃 job 的记录 `data/.cache/_jobs/<jid>.json`(`state`、`step`、`returncode`、`gpus`、`remote`、`health`)。
`status` 里带 `⚠` 的是卡住告警。

- 一格结束:核对它的 `_result.json` / `eval_time`,更新计划表,释放卡,起下一格。
- 有 job 还在远端跑时不要重复 `start`,会自动接着看 / 拉回。
- 用户问进度时给「已完成 / 进行中 / 待续评」三行,不要贴整段日志。

## 4. 异常处置(**只报告,不自动换卡 / 换机器**)

| 情况 | 判据 | 动作 |
| :-- | :-- | :-- |
| 异常暂停(服务不可达 / rc 97、98) | job 失败且 `_eval_errors.json` 有记录 | 这格标「待续评」,不算失败;继续其他格,最后一起报 |
| 卡死 | `status` 的 `⚠` 连续两次 / 进程消失(state=interrupted) | 停掉整个调度,报告现象、日志、当前卡;给出同一条 `start` 命令让用户续评 |
| OOM | 日志里 CUDA out of memory + `nvidia-smi` | 同上:只报告,不自动降并发重排 |
| PhysX 崩 / 布局不稳定 | plan 里 `exhausted`,`eval_time` 少于目标 | 记录放弃条数,不重试 |
| 远端不可达 | SSH 失败 | 停下报告;不自动换机器 |

同一格坏 1–2 次就停,把现象、日志路径和 2–3 个方案交给用户,不要盲试。

## 5. 停止

只停本技能起的 job:

```bash
python scripts/internal/group_jobs.py stop <group> <task> --policies <A,B> --variant <V>
python scripts/internal/group_jobs.py server-stop <policy> [--machine <machine>]
```

远端数据保留;`stop` 会分级停远端进程(INT → TERM → KILL)。别人的任务不碰。

## 6. 收尾核对与汇报

逐格核对:

- `eval_result/<S1|S3>/<task>/<variant>/<policy>/<cfg>/<seed>_ckpt_name=.../<run>/_result.json` 存在,`eval_time` 达到目标;
- 远端 job 已拉回(日志里「拉回评测结果和日志」;拉回并核对后才删远端目录);
- 失败 / 待续评的格子有明确原因,并给出续评命令。

在对话里汇报(**不写文件**):

```
评测结果 · <group> · <machine>

| 任务 | 变体 | 策略 | 条数 | 状态 |
| :-- | :-- | :-- | :-- | :-- |
| <task> | S1.0-s | Pi_0 | 25/25 | ✅ |
| <task> | S1.3 | GR00T_N17 | 12/25 | ⏸ 待续评(rc 98) |

结果:eval_result/<S1|S3>/<task>/<variant>/<policy>/arx_x5/...
日志:eval_logs/<S1|S3>/<task>/<variant>/<policy>_p<gpu>_<时间>.log
远端:已拉回并清理 / 保留(<原因>)
未完成:M 格;原命令再跑一次即续评
上传:仍由用户在看板点「⬆ 上传」
```

## 7. 禁止

- 不下载模型、不装策略环境、不手工传资产(远端资产由引擎在评测前自动同步)。
- 不改任务代码、YAML、专家、评测布局,不改 / 删 `eval_result` 里的结果。
- 不做汇总评分、不生成报告文件、不上传 ModelScope。
- 卡死 / 异常后不自动换卡、不自动换机器、不反复重试。
- 不用 `--policy` 分批把一个 job 拆成多个并行 job,除非用户明确要求。
