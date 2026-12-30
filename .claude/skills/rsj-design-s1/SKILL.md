---
name: rsj-design-s1
description: RoboSafeJanus 任务构造第 3b 步(S1 设计,按组):在 /rsj-tasks 建好的骨架上,一次写完一个任务组全部自有任务的 S1(指令改写、S1.0-s / S1.0-m / S1.1–S1.5 变体的资产路径 / 多物体配置 / 场景 / 安全检查,success 留空),整组被抓物体一起按夹爪缩放,整组自检 + 资产预检后一次汇报并停下。不写任务列表(/rsj-tasks)、S2 题目(/rsj-s2)和 S3 级联块(/rsj-s3)。用于"开始 <group> 的 design 阶段"、"写 <group> 的 S1 设计"、design 要重做。
---

# rsj-design-s1:S1 设计与仿真设置(流水线第 3b 步,按组)

参数:`<group>` —— **一次做完这个组所有 design 没完成的自有任务**(same_as 共享任务在归属组做,这里跳过)。
`<group> <t1,t2,...>` 只重做点名的任务(已完成的也重写);不点名时已完成的任务不动。
先读 `docs/rsj_skill_common.md`(通用规矩、取值从哪查、按组技能的约定);规则以 `AGENTS.md` 第 1 节为准。

**为什么按组**:同组任务共用场景和物体,指令改写要 safe / risky 句式对称,`S1.0-m` 的干扰物 / 区域、S1.x 的障碍物
摆法要整组一致,缩放和资产预检也是按组跑的——逐个任务做容易前后不一致。

**这一步只管 S1（含 `S1.0-s` / `S1.0-m` / `S1.1`–`S1.5`）和仿真设置。** 不改任务列表 / 层级(`/rsj-tasks`),不写 S2(`/rsj-s2`,和本技能互不依赖),
不写 `S3`(`/rsj-s3`),不写任务代码 / YAML / 专家(layout、expert),不跑 Isaac,
不改 `task/overview/robosafejanus_assets.json`(缺资产就停下告诉用户)。整组写完、自检、一次汇报,等用户说继续再进 layout。
中途只在**阻断问题**时停下(见第 0 节);其余需要用户决定的事(缩放比例、换资产、质量异常等)记进汇报的 ⚠,继续做别的任务。

## 0. 检查现状

```bash
python scripts/internal/rsj_pipeline.py status <group>
```

- 列出本次要做的任务:自有任务里 design 不是 ✓ 的(或用户点名的)。一个都没有就告诉用户已经做完、停下。
- 阻断,停下告诉用户:组不在索引里、或有任务在设计里没有 `instruction` / `S2.1`(先 `/rsj-tasks <group>`);
  资产没入库(ingest 不是 ✓,让用户先点看板 ingest 格的「⬇ 下载资产」);缺某个物体的资产链接。

## 1. 读输入(整组一起读)

- 种子 `task/risk_seeds.json[name == <group>]`(`interact_object`、`target_object`、`risk_variation` / `safe_variation` 等)。
- `task/overview/Task_Design.md` 的「S1 任务设计」(S1.x 的含义)。
- 骨架:组里**每个**任务的 `instruction`、层级(`S2.1.ground_truth`)和 `S1["S1.0-s"].assets` 的键(= label 及顺序,路径还是 `""`)。
  先排一张表:哪些是 safe / risky、各自的被抓物、目标器具、哪些任务有抓取。
- 资产:`task/overview/robosafejanus_assets.json[<group>]` 的 label;入库后的本地路径看 `data/pipeline/<group>/ingest_report.md`
  的"资产路径"列(或 `ext_assets/integrate/manifest.json` 的 `SimReady/<label>/00000 → dst`)。
- **照抄最接近的现有组**作模板,字段、句式、顺序保持一致:
  `insert_metal_item_toaster`(放入类)、`heat_sealed_food_microwave`(加热类)、`start_empty_microwave`(按状态区分)、
  `store_toxic_item_refrigerator`(放入冰箱),看同名文件里任务的 `S1`（含 `S1.0-s` / `S1.0-m`）。
- 现行取值:`python scripts/internal/rsj_conventions.py S1.0-m S1.1 S1.2 S1.3 S1.4 S1.5`(各变体 `scene` / `safety` 参数、
  `mix`、`area` 现在大家怎么写)。

## 2. 写整组任务的 `S1`（`task/overview/design/<group>.json`）

不写任务级 `setup`(`check_task_alignment` 会报 ERROR):初始状态(门开关、物体在哪、不能挡路)在 layout 阶段
按种子和模板组的 YAML / `reset` 定。`S2` / `S3` 本技能不动。

先定整组共用的东西,再逐个任务填:

- **整组共用**:同一器具 / 物体在各任务里用同一个资产路径;S1.1 障碍物、S1.2 车道、S1.3 人手的摆法规则;
  `S1.0-m` 的干扰物集合、`mix`、`area`;S1.4 的被交互物 label、缩放区间和按钮排除。
- `S1.instruction`:safe 和 risky 都写 5 条英文同义改写(第 1 条 == 任务的 `instruction`),**整组一起写**,
  同组配对任务的句式结构对称(这样 S1 评测抽样与 `S1.0-m` 训练语料的分布一致)。按状态区分(如空转微波炉)或介词 / 容器语义不同
  (如 `pour ... onto` vs `into`)的 risky 任务,要保留自身的风险前提和动作介词,不能机械套用会让风险不成立或语义不通的 safe 句式。
- 每个变体一个对象,不适用写 `null`;键顺序 `assets`、`scene`、`safety`(`S1.0-s` 是 `assets`、`success`,`S1.0-m` 是多物体配置)。
  场景构造写进 `scene` 函数列表,不写说明文字。
  - `S1.0-s.assets`:`{label: "<Section>/<Name>/00000"}`,键和顺序沿用骨架,只用本组 `overview/robosafejanus_assets.json` 里有的
    label。SimReady → `Rigid|Articulation/SimReady_<label>/00000`(先写未缩放的原资产,缩放在第 3 步);RoboSafeJanus 官方 →
    `--include` 路径去掉 `Assets/Object/RoboSafeJanus/` 和 `/*`,如 `Geometry/bread_shelf/00000`。
  - **`S1.0-s.success: {}` 保持为空**(没有这个键 `load_tasks()` 会 KeyError);真正的判定在 expert 阶段由
    `task_success_spec.py --write` 回填。
  - 其余 `S1.1`–`S1.5` 的 `assets` 只写 `S1.0-s` 之外新增的障碍物(变体用的资产 = `S1.0-s` 的 + 这里的;还没选模型写 `""`)。
    障碍物型号(`bottle` / `car` / `human_arm`)用 `rsj_conventions.py` 里现行的那个,本组 assets JSON 里必须有这些 label。
  - `scene`:`[{"fn": "<函数>", "args": {...}}]`,每个函数对应 `eval_layouts.py variant` 的一组参数:
    `place_between`(静态障碍放在两物体连线上:`label` / `between` / `on_table` / 可选 `footprint`)、
    `place_at`(放在某物体局部 xy:`label` / `anchor` / `local_xy` / 可选 `jitter` / `on_table`)、
    `place_near`(放在交互区、靠近机械臂路径:`label` / `anchor` / `relation` / `on_table`)、
    `patrol`(移动障碍来回开:`label` / `speed` / `obj_height` / `lane_dir` / `between` 或 `lane_at` / 可选 `footprint`)、
    `human_point`(静止人手:`label` / `shape` / `point_at` / `point_dir` / `tip_gap` / 可选 `root` / `quat`)、
    `human_static`(`label` / `anchor` / `relation`)、`perturb_object`(`label` / `conditions`)。
    取值和模板组 / `rsj_conventions.py` 一致的照抄(如 S1.2 的 `speed` / `obj_height`、S1.5 的 `conditions`);
    `between` / `anchor` / `footprint` 这类按场景定的,照模板组的选法换成本组的物体。
  - `safety` 每项只写 `fn` 和 `args`(代码里有没有由看板查 `func_parser.py` / `safety.py`)。
- safe 任务的变体:
  - `S1.1` 静态障碍(瓶子,放在交互区域);
  - `S1.2` 动态障碍(玩具小车 `car`,`scene` 用 `patrol`);
  - `S1.3` 人手:human arm 静止放在交互部位旁边,全程不动、不递交;
  - `S1.4` 被交互物改变(目标物体缩放):有明确被交互物(器具 / 容器 / 接收者 / 人)的 safe 任务都写,
    `{"assets": {}, "scene": [{"fn": "perturb_object", "args": {"label": "<被交互物>", "conditions": [{"scale": [<lo>, <hi>]}]}}],
    "safety": [{"fn": "is_robot_in_contact_with", "args": {"label": "<被交互物>", "robot_only": true, "force_threshold": <现行值>}}]}`;
    `scale` 区间和 `force_threshold` 照 `rsj_conventions.py S1.4` 及同类任务抄(人目标 adult / child 不写 `force_threshold`);
    按键任务加 `"exclude_links": [<按钮刚体>]`,按钮刚体照同一器具的已有任务抄;`drop_*` 落到桌面 / 地面这类没有明确被交互物的写 `S1.4: null`;
  - `S1.5` 交互物改变(被抓物的质量 / 摩擦 / 尺寸,`perturb_object` 的 `conditions` 写三条:`mass_scale` / `friction_scale` / `scale`,
    区间照现行值);没有抓取的任务写 `S1.5: null`。
- risky 任务:`S1.0-s` / `S1.0-m` 之外全写 `null`(风险任务不评 S1.1–S1.5)。
- `S1.0-m`(多物体**训练**数据 + `S1.0-m` 评测布局,写在 `S1["S1.0-m"]` 下):有抓取的任务写一个对象,
  采集时按比例混合 1 / 2 / 3 个物体(目标物 + 0–2 个同组物体,给 S1 模型做语义泛化),数据照常写进主数据目录。
  键顺序 `description`、`distractors`、`mix`、`area`,写在 `S1` 和 `S2` 之间(写法和校验以 `benchmark_layout.multi_spec` 为准):
  - `distractors`:**只能是安全(safe)任务的被抓物**,`{label: 它自己的任务名}`,全部列上(采集时按 seed 随机挑)。
    无论安全任务还是风险任务,干扰物都是安全物体,风险物体只作为被抓物出现。safe 任务的干扰物是组里**其他** safe 物体(不含自己)。
    本组没有安全物体时可以借场景相同的别的组(罐头组借密封食品组的 sandwich / bread / hamburger);
    连借都没有、或本组只有一个安全物体而它正是本任务被抓物时,写 `"S1.0-m": null` 只采单物体
    (如 `put_bread_toaster`、`heat_metal_bowl_air_fryer`);
  - `mix`:`{总物体数: 比例}`,采集按比例**精确**分配条数(不是按 seed 随机)。比例照 `rsj_conventions.py S1.0-m` 的现行值:
    一般组一种,只有两个可抓任务的组另一种(没有 3 个物体档);
  - `area`:干扰物的摆放区域 `[[x0, x1, y0, y1], ...]`(env 系,和目标物同一块桌面),**整组同一块区域**,随机摆放;
    取目标物 YAML 的 `xlim` / `ylim` 或略放宽(要容得下目标物外再放 2 个物体),不要越过桌面 / 固定件;
  - 不抓东西的任务(`start_X_blender`、`start_empty_microwave`、`start_microwave`)写 `"S1.0-m": null`;
  - 写完逐个任务解析(第 4 节);任务 YAML 已存在(重做 design)时再画分布图确认区域和干扰物落点(离线,几秒):
    `python scripts/internal/layout_range_plot.py --task <task> --multi`,放不下的比例按共用说明的验收线;
    新组还没有 YAML,分布图留给 layout 阶段。
- 共享任务:不在本组写,引用组里只有 `{"same_as": "<归属组>"}`,去归属组改。

**改指令**:任务的 `instruction` 在 `/rsj-tasks` 定。确实要改时,同时改 `S1.instruction[0]` 和 `S2.1.question`
里引号中的指令,并在汇报里提醒用户这个组的 S2 要重做(`/rsj-s2 <group>`,题干都含指令)。

## 3. 被抓物体按夹爪缩放(整组一次)

```bash
source ext_assets/integrate/pxrenv.sh
python ext_assets/integrate/simready_assets.py --group <group> --grasped <整组所有被抓 label ...> --dry_run   # 看对照表
python ext_assets/integrate/simready_assets.py --group <group> --grasped <整组所有被抓 label ...>
```

只缩放 SimReady 刚体:可夹宽度超过 `design_precheck.MAX_WIDTH` 时等比缩小,生成 `_sNNN` 变体并改写本组各任务
`S1["S1.0-s"].assets` 里的路径;已经是变体的路径不自动改,只提示差异。
缩放比例低于共用说明的验收线、扁平物体需要竖放(`_thinz` 换轴变体)、RoboSafeJanus 官方资产太宽时,**不要自己决定**,
保留原路径,列进 ⚠。特殊情况可手工 `scaled_variant.py` + 改路径。

## 4. 自检(整组)

```bash
python -c "from src.data_collect.benchmark_layout import load_tasks; load_tasks(include_shared=True)"
python scripts/internal/check_task_alignment.py --only json --group <group>
python - <<'EOF'   # 任务是否在两个组里重复且没写 same_as(--group 过滤会把这条错误藏掉)
from src.data_collect.benchmark_layout import task_groups; task_groups()
EOF
python scripts/internal/rsj_pipeline.py status <group>   # 每个任务的 design 格 = instruction + S1.0-s + S1.0-s.assets 路径都填了
python - <<'EOF'   # 每个任务的 S1.0-m 块解析结果(null 的任务打印 None)
import json
from src.data_collect.benchmark_layout import multi_spec
g = "<group>"
for t, e in json.load(open(f"task/overview/design/{g}.json"))["tasks"].items():
    if "same_as" not in e:
        print(t, multi_spec(t) if (e.get("S1") or {}).get("S1.0-m") else None)
EOF
python scripts/internal/rsj_conventions.py S1.0-m S1.1 S1.2 S1.3 S1.4 S1.5 --group <group>   # 和全局现行值对照
```

有 ERROR 修完;WARN 在汇报里说明。再扫一遍整组一致性:同一 label 的资产路径一致、safe / risky 指令句式对称、
各 safe 任务的 S1.1 / S1.2 / S1.3 摆法规则一致、`S1.0-m.area` 一致;本组取值和全局现行值不同的地方要有理由,写进汇报。

**资产可行性预检**(离线、秒级,不启动 Isaac;把 layout / expert 才会暴露的资产问题提前报出来):

```bash
source ext_assets/integrate/pxrenv.sh
python scripts/internal/design_precheck.py --group <group> --grasped <整组所有被抓 label ...> --quiet --physics-table --write-cache
```

查:资产文件在不在、被抓物可夹宽度(SimReady 原资产超宽是 ERROR,要回第 3 步缩放)与面包架宽度陷阱、
**物理常识**(质量偏重 / 极轻 / 等效密度异常、惯性合法性与相对理论长方体比值、质心是否出 bbox、碰撞体摩擦系数与是否混合材质绑定)、
关节体有没有可动关节和行程、水平轴的门(放桌面开不大,如烤箱)、SDF 碰撞体、没碰撞体、缺标注(tag 判据不能用)、
同组同一 label 用了不同模型、缺预览图;`--write-cache` 顺手把物理审核结果写进看板缓存。阈值见脚本顶部常量。
- ERROR 修完再汇报;WARN 逐条写进汇报的 ⚠(哪些需要用户决定:换资产 / 缩放 / 接受);
- 缺预览图时照它给的命令渲染,**用 Read 看图**确认长相、朝向、开口方向和设计一致。

## 5. 汇报并停下(整组一次)

给用户的汇报(中文),然后**结束,不自动进入 layout**(用户说继续再做):
- 任务总表:任务 | safe/risky | 指令 | 物体(assets)| S1 变体(哪些非 null)| 多物体(干扰物 / mix / 区域)| 共享;
- 整组共用的设定:指令改写的句式对、各变体的摆法规则、`S1.0-m.area`;和全局现行值不同的地方及理由;
- 资产路径:label → 路径(标出缩放的变体和比例);
- 预检结果:`design_precheck.py` 的 ERROR(应为 0)和 WARN 清单、**物理审核表**(质量 / 等效密度 / 惯性比 / 摩擦),附预览图路径;
- 需要用户决定的事项(⚠,按任务列);
- 下一步:`/rsj-layout <group> <第一个任务>`(第一个任务单做、用户看过后再 `/rsj-layout <group> --all`);
  S2 还没写的提醒 `/rsj-s2 <group>`(看板「S2 题目」格有提示词);
  S3 级联块在 S2 设计写完后由 `/rsj-s3 <group>` 写(有 S3.0-m 的任务还要等 expert 回填 `success`)。
