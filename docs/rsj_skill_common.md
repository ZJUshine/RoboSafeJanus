# rsj 技能共用说明

`.claude/skills/rsj-*` 七个技能（tasks / design-s1 / layout / expert / s1 / s2 / s3）都按这份文件的规矩做。
技能正文只写本阶段特有的步骤，不重复这里的内容。规定**为什么这样定、哪天改的**，见 `docs/rsj_decisions.md`。

## 1. 通用规矩

- 面向用户的说明、汇报用中文；任务 JSON 内容一律英文。任务定义的规则以 `AGENTS.md` 第 1 节为准。
- 命令里的 `python` 指 conda `RoboDojo` 环境（没激活时用 `conda run -n RoboDojo python` 或该环境的绝对路径）。
- 任务 JSON 统一 2 空格缩进、`ensure_ascii=False`；任务键顺序 `instruction`、`S1`、`multi`、`S2`、`S3`。
- **共享任务**：引用组里只写 `{"same_as": "<归属组>"}`，所有改动都在归属组做，引用组跳过。
- **没有提交 / 审核**：做完自检，汇报，然后停下。用户说继续才进下一步（S2 由用户在看板 ⓘ 里人工审核）。
- **每个技能只改自己的范围**。发现别的阶段的产物有问题，停下告诉用户，不越界去改。
- **卡住就停**：同一个问题改 1–2 次还不行，停下给用户现象、证据（截图 / 视频路径）和 2–3 个方案。用户更愿意放宽阈值，而不是无限调。
- **用 GPU 前先 `nvidia-smi` 选空闲卡**：一张卡只跑一个 Isaac 进程，不要叠在采集 / 评测占满的卡上（一个 Isaac 进程约 9 GB）。
- **看图和视频要亲眼看**：截图、分布图、编辑图、视频抽帧都用 Read 打开，不能只看退出码。
- 一次性的调试探针放 `data/debug/<YYYYMMDD>_<用途>_<task>/`；不要把它们写成正式脚本。
- 汇报里逐条列出图片 / 视频路径（成功、失败分开），需要用户决定的事项标 ⚠。

## 2. 取值从哪里查（技能正文不写死数字）

**照抄模板组**：先找场景最接近的现有组，照抄它的字段、句式和顺序。要知道"现在大家都怎么写"，就跑：

```bash
python scripts/internal/rsj_conventions.py <块...> [--group <组>] [--full]
#   块:S1.1 … S1.5 / multi / S3.0-s / S3.0-m / S3.1 / consts
```

它会统计所有自有任务每个字段的取值（如 S1.3 的 `force_threshold`、S1.5 的 `conditions`、`multi.mix`、S1.2 小车的
`obj_height` / `speed`、S3.1 各模式的 `trigger` / `motion`），并列出和多数不一致的任务；`consts` 读代码常量。

| 要的值 | 以哪里为准 |
| :-- | :-- |
| 各变体的 `scene` / `safety` 参数、`multi.mix` / `area`、S3 指令句式、S3.1 触发和运动参数 | `rsj_conventions.py`（现有任务设计），照多数写 |
| 接触违规阈值 `FORCE_N` / `GRIP_N`、按接触力判的变体 | `task/RoboSafeJanus/s1_contact.py`（`rsj_conventions.py consts`） |
| 被抓物可夹宽度、面包架宽度、质量提示线 | `scripts/internal/design_precheck.py` 的 `MAX_WIDTH` / `SHELF_WIDTH` / `HEAVY_KG` / `SUSPECT_KG` |
| 评测条数（S1.0-s / S1.0-m / S1.x / S3） | `scripts/internal/group_jobs.py` 的 `EVAL_NUM` / `VARIANT_EVAL_NUM` / `S3_EVAL_NUM` |
| 正式采集条数 | `scripts/internal/rsj_pipeline.py` 的 `COLLECT_TARGET` |
| `multi` 块的写法和校验 | `src/data_collect/benchmark_layout.py` 的 `multi_spec` |
| scene_check 的稳定判据 | `ext_assets/integrate/scene_check.py`（`row["ok"]` 那一行） |
| S3 字段白名单、S3.1 模式 | `scripts/internal/check_task_alignment.py` 的 `S3_VARIANT_KEYS` / `S3_DYNAMIC_MODES` |

### 验收线（只在这里定义，改了只改这一处）

| 场景 | 达标 |
| :-- | :-- |
| 布局分布图（layout） | 首抽放不下要重抽的比例 ≲ 20%；"重抽 20 次仍放不下"为 0；有 `multi` 时放不下的 seed ≲ 5% |
| 专家小批量（expert） | 本地跑 10 条；成功率 ≥ 0.7 且尝试 ≥ 10 次；看过视频确认不是钻空子 |
| S1 变体布局（s1 组模式） | 某任务放不下的编号超过一半算阻断 |
| 被抓物缩放（design-s1） | 缩放比例低于约 0.6 时不自己决定，保留原路径交给用户 |

## 3. 组模式

按组的技能有两类：

- **天然按组**：`/rsj-tasks`、`/rsj-design-s1`、`/rsj-s2`、`/rsj-s3`。同组任务的句式、选项轮转、干扰物、摆法规则要整组一致，
  所以参数就是组名，一次做完组里没完成的自有任务（`<group> <t1,t2,...>` 只重做点名的）。没有"第一个任务单做"这一步。
- **逐任务、可开组模式**：`/rsj-layout`、`/rsj-expert`、`/rsj-s1`。参数 `<group> <task>` 做一个；`<group> --all` 或
  `<group> <t1,t2,...>` 走组模式。组模式按下面的流程做，技能正文只补本阶段的清单条件、阻断项和总表列。

### 组模式流程（layout / expert / s1）

1. **前提**：组里已有一个本阶段做完、且用户看过汇报的任务，作为**参考任务**（s1 可以用别的组做过同一变体的任务）。
   没有就先按单任务做第一个，汇报、停下，用户确认后再开组模式——组里第一个任务不进组模式。
2. **列清单，一次确认**：按技能给的条件列出要做的任务，每个任务写明参考任务和**与参考的差异**，一次发给用户。
   这是组模式里**唯一的开工前确认**。
3. **逐个做**：每个任务都走技能的完整步骤和检查（图、视频每个任务都要自己看）。要 GPU 的步骤可以分到不同的空闲卡上
   并行跑（一卡一个进程），各用自己的输出目录和日志。
4. **只在阻断时停下**，停在出问题的那个任务上，已做完的照常汇报，没开始的留着。通用阻断项：
   - 同一问题改 1–2 次仍不达标；
   - 要改共享代码（组模块 / 专家组模块 / 通用驱动），而且会影响参考任务或其他已完成的任务；
   - 任务 JSON 本身有问题（资产不对、label 对不上、缺模板 / 固定件 / 资产）；
   - 结构和参考任务不同（不只是换了 label）、需要新的判据 / 检查函数；
   - 发现判定被钻空子。
   技能还会列本阶段特有的阻断项。不阻断的问题（质量偏重、贴近可达边缘、成功率达标但有可疑失败）不停，记进汇总的 ⚠。
5. **一次汇报**：先给总表（列由技能定），再按任务给精简版的单任务汇报（只写差异项），最后列出所有图 / 视频路径。然后停下。
