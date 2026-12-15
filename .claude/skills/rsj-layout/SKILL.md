---
name: rsj-layout
description: RoboSafeJanus 任务构造第 4 步(layout 阶段,按任务):按 design 为一个任务写 task/RoboSafeJanus/config/<task>.yml 和 tasks/<task>.py(含组模块 *_X_*.py 与 task/RoboDojo 软链接),离线画布局分布图调范围,用 scene_check 看布局是否稳定、截图,自检后汇报(最后附布局分布图)并停下。用于"开始 <group> 的布局阶段 (<task>)"、"写 <task> 的布局/任务代码"、layout 要重做。
---

# rsj-layout:任务 YAML + 任务代码(任务构造第 4 步)

参数:组名 + 任务名(只给组名时,按 `status` 里第一个 `layout` 还没齐的任务做,一次只做一个任务);
或 `<group> --all` / `<group> <t1,t2,...>` 走**组模式**(0.2 节,一次做完组里剩下的任务)。
面向用户用中文。规则以 `AGENTS.md` 第 1 节和 `CLAUDE.md` 的 Task File Structure 为准。
命令里的 `python` 指 conda `RoboDojo` 环境(没激活就用 `conda run -n RoboDojo python` 或该环境的绝对路径)。

**这一步只做 layout。** 不写专家、不跑采集(expert 阶段做);不改任务定义 JSON
(和 JSON 对不上就改代码 / YAML;觉得 JSON 本身有问题就停下告诉用户,由用户决定是否退回 design)。
2026-11-19 起没有提交 / 审核:写完自检、汇报,等用户说继续再进 expert。

流程:读输入 → 写代码 + YAML + 软链接 → 离线自检 → **布局分布图(离线,秒级,先把范围调对)** →
scene_check(GPU,看稳定)→ 重画分布图(带 scene_check 结果)→ 汇报,**最后给分布图**。

## 0. 检查现状

```bash
P=scripts/internal/rsj_pipeline.py
python $P status <group>      # design 是 ✓ 才做;任务是 same_as 共享任务时跳过(在归属组做)
```

再看本组列表里有没有 `layout ✓` 的任务(含 same_as 共享过来的)。**有就走快速路径(0.1 节),没有才从第 1 节从头做。**

### 0.1 快速路径:组内已有完成布局的任务

同组已有任务做完 layout 时,直接以这个**已实现的任务**为参考,只处理差异,不从头探索。
本任务的资产已在 `S1.S1.0.assets` 里定好,照用,不要另选 / 换资产。
参考任务:看板提示词里点名了就用它;没点名时取已有 config + tasks 文件的任务,专家也做完的优先,
再按与本任务相同的资产(label → 路径)多少选。

1. **对比差异**:把本任务和参考任务在 `task/robosafejanus_tasks/<group>.json`
   里的条目逐项对比(`S1.0.assets`、指令、`S1` 设置),先列出差异清单(相同资产 / 不同资产)。
2. **读参考实现**:参考任务的 `tasks/<ref>.py`、它用的组模块、`config/<ref>.yml`、
   `data/debug/scene_check/<ref>/summary.json` 和分布图(`layout_range_multi.png`,单物体任务 `layout_range.png`;
   没有就按第 5 节先给参考任务画一张)。
   第 1 节的其他材料(别的组模块、docs、记忆)只在差异涉及时再查。
3. **代码**:复用同一个组模块,任务文件照 `<ref>.py` 改 `LABEL` / `TARGET` / `INSTRUCTION` 等差异项。
   组模块原则上不动;差异确实需要改时,改完对参考任务也跑一遍第 4 节自检,保证不把它改坏。
4. **YAML**:复制 `config/<ref>.yml`,只改差异项(资产 `name` / `index`、`select_mode.label`、
   因物体尺寸不同必须调的范围;质量 / 摩擦不写,见第 2.2 节);`xlim` / `ylim`、固定件、`# --layout_template` 注释等沿用。
5. **软链接、自检、分布图、scene_check(第 3–6 节)照常做**:资产换了,占地和稳定性仍要实测
   (如面包架对宽物体会卡住)。只有换进来的物体有问题时才调,且只调该物体的参数。
   分布图和参考任务的并排对比:同名物体的范围应一致,只有换进来的物体的占地 / 尺寸不同。
6. 汇报(第 7 节)里写明"参考 `<ref>`",列出差异清单和沿用了哪些设置。

参考任务的布局本身有问题(scene_check 不稳定、分布图里越出桌面 / 压到固定件、判定不合理)时不要照抄,停下告诉用户。

### 0.2 组模式(`--all` 或任务列表)

前提:组里**已有一个 layout ✓ 且用户看过汇报的任务**(参考任务)。没有就先按单任务做第一个(第 1 节起从头做),
汇报、停下,用户确认后再用组模式做其余的——组里第一个任务不进组模式。

1. 列出要做的任务:`--all` = 本组自有任务里 design ✓、layout ✗ 的(same_as 共享任务跳过);开工前把清单、每个任务选的
   参考任务和差异清单(0.1 节第 1 步)一次发给用户,**这是组模式里唯一的开工前确认**。
2. 逐个任务走 0.1 节快速路径第 2–5 步(代码、YAML、软链接、第 4 节离线自检、第 5 节分布图),每个任务都要
   用 Read 看自己的分布图。scene_check 可以几个任务一起跑在不同的空闲卡上(`nvidia-smi` 选卡,一卡一个进程)。
3. **只在遇到阻断问题时停下**(停在出问题的那个任务,已做完的照常汇报,没开始的留着):
   - 同一问题调 1–2 次后 scene_check 仍 unstable,或分布图不满足第 5 节的检查;
   - 需要改组模块且会影响参考任务 / 其他已完成任务;
   - JSON 本身有问题(资产不对、label 对不上),或缺模板 / 缺固定件;
   - `task_success_spec.py` 提取出的检查结构和参考任务不同(不只是换了 label)。
   不阻断的 ⚠(质量偏重、范围贴近可达边缘、缩放比例)不停,记下来放进最后的汇总。
4. 全部做完后一次汇报:先给一张总表(任务 | 参考 | 差异 | 首抽重抽比例 | scene_check OK 数 | ⚠),
   再按任务逐个给第 7 节要求的内容(可以精简为差异项),最后逐个列出分布图路径和一两句读图结论。
   然后停下,不进 expert。

## 1. 读输入

- `task/robosafejanus_tasks/<group>.json`:指令、`S1.instruction`、
  `S1.S1.0.assets`(YAML 必须一一对应的 label → 资产)。设计里没有初始状态(任务级 `setup` 2026-11-27 已删):
  门开 / 关、物体放哪、谁不能挡路按种子、指令和同组 / 同场景已实现任务的 YAML 与 `reset` 定,汇报里列出来给用户确认。
- 同一动作 / 场景已有的组模块和任务(**优先复用**):`ls task/RoboSafeJanus/tasks/*X*.py`,
  如 `heat_X_microwave.py`(微波炉)、`heat_X_oven.py`(烤箱)、`put_X_toaster.py`(烤面包机)、`put_X_refrigerator.py`(冰箱)。
  对应 YAML 在 `config/`。
- 已知坑:`project` 记忆(资产尺寸 / 门扫掠 / 面包架宽度等)、`docs/data_collection.md` 第 1 节(布局来源与
  `--layout_template`)、`src/data_collect/layout_generator.py` 模块说明(**LayoutGenerator 支持的 YAML 写法以它为准**)、
  `AGENTS.md` 第 2 节。

## 2. 写代码与 YAML

### 2.1 任务代码 `task/RoboSafeJanus/tasks/<task>.py`

- 有合适的组模块:任务文件只继承它的 `Common`,覆盖 `LABEL` / `TARGET` / `INSTRUCTION` 等,照抄
  `task/RoboSafeJanus/tasks/heat_egg_microwave.py`(11 行)的结构;类名 `<Task>Common` + `class <task>(<Task>Common, TaskEnv)`。
- 没有合适的:新建组模块 `task/RoboSafeJanus/tasks/<动作>_X_<目标>.py`(恰好一段大写 `X`,与风险组名无关),
  放共享的 `__init__` / `reset` / `soft_reset` / `run_reward` / `gen_instruction`;不要 import 别的组的模块。
- `INSTRUCTION`:与 design 的 `S1.instruction` 列表一致(单条时就是 `instruction`)。
- `run_reward()` 必须 `self.reward_manager.check([...])`,判定有意义(不能恒真);safe = 任务完成,
  risky = **危险动作被执行**(同一套判定,如"放进去并回到原位")。label 用 `S1.S1.0.assets` 的键。
- 不用 `print`;状态在 `reset` / `soft_reset` 都要复位;`step_lim` 足够长。

### 2.2 YAML `task/RoboSafeJanus/config/<task>.yml`

- 从同组模块的兄弟任务 YAML 复制(没有就从 `config/template.yaml`)。
- `select_mode.label` 与 `S1.S1.0.assets` **一一对应**(多一个少一个都是 ERROR),资产 `category.name` / `index` 与 sim 路径
  `<Section>/<name>/<index>` 一致;S1 的障碍物(`bottle`、`car`、`human_arm`)**不写进** YAML。
- 质量与摩擦都**不要在 YAML 里写**：质量统一由资产 `metadata.json` 的 `physics.mass` 决定，摩擦由资产 USD 物理材质决定。如果 `design_precheck.py` 报质量偏重、极轻或等效密度异常，直接修正对应资产的 `metadata.json`（汇报里写明改动，后续用 `upload_assets.py` 同步资产库）。
- 摆放:`xlim` / `ylim` 在两臂可达范围内、交互物体在执行臂一侧(专家默认右臂,x > 0);固定件(微波炉等)用固定
  `xlim` / `ylim`;bbox 比实物大(门、把手)时用 `footprint`,原点不在物体中心时用 `center_footprint`;
  初始状态(门开 / 关、物体不挡路)由 YAML 或 `reset` 实现。范围先用第 5 节的分布图调,不要靠 scene_check 试。
- 场景依赖固定件(垃圾桶、传送带、面包架……)或 Fluid 时,在 YAML 顶部注释里写一行
  `# --layout_template <兄弟任务名 | 模板 json 路径>(原因)`,照 `config/drop_camera_trash_can.yml` 的写法。
  看板「▶采集」、expert 阶段、scene_check 和分布图脚本都从这行注释读模板,不写就回退到 `stack_bowls`、缺固定件。

## 3. 软链接

```bash
cd task/RoboDojo/tasks  && ln -s ../../RoboSafeJanus/tasks/<task>.py  <task>.py  && cd -
cd task/RoboDojo/config && ln -s ../../RoboSafeJanus/config/<task>.yml <task>.yml && cd -
# 新组模块也要链接:task/RoboDojo/tasks/<模块>.py
ls -l task/RoboDojo/tasks/<task>.py task/RoboDojo/config/<task>.yml   # 确认是链接,不是普通文件
```

## 4. 离线自检(不启动 Isaac)

```bash
python scripts/internal/check_task_alignment.py --only code,config --task <task>
python scripts/internal/task_success_spec.py --task <task>      # 看 run_reward 提取结果是否合理(此阶段不 --write)
python scripts/internal/task_inventory.py --format json --check
source ext_assets/integrate/pxrenv.sh
python scripts/internal/design_precheck.py --group <group> --task <task> --quiet --physics-table --write-cache
```

`--only config` 只检查 tasks + YAML 都存在的任务;它显示 OK 之前先确认第 3 步的链接确实在。
`design_precheck.py --physics-table --write-cache` 按本阶段写好的 YAML 重新审核生效质量(取资产 `metadata.json`)、等效密度、惯性比值与摩擦,并同步刷新看板 `layout` 格的物理徽章;YAML 里出现 `physics.mass` / 摩擦会报 WARN,删掉它(2026-12-03 起 YAML 不写质量)。
ERROR 必须修完;"success 与 run_reward 不一致" 的 WARN 在本阶段正常(expert 阶段回填)。
改了 YAML / 代码之后(包括第 5、6 节调范围),汇报前再跑一遍 `check_task_alignment` 与 `design_precheck`。

## 5. 布局分布图(离线,几秒)

一个任务只画一张(2026-12-07 用户定):有 `multi` 块的用 `--multi`(采集时的真实布局),没有的才画单物体那张。

```bash
# 有 multi 块(大多数抓取任务):
python scripts/internal/layout_range_plot.py --task <task> --multi \
    --out data/debug/scene_check/<task>/layout_range_multi.png
# 单物体任务(设计里 "multi": null):
python scripts/internal/layout_range_plot.py --task <task>
# -> data/debug/scene_check/<task>/layout_range.png
```

用采集同一套 `LayoutGenerator`(seed 100000 起、模板取 YAML 注释)抽 300 个布局,俯视桌面画出:
虚线框 = YAML `xlim` / `ylim`,点 = 物体原点,色块 = 所有 seed 的 bbox 占地并集,点线圆 = 显式 `footprint`,
灰色 = 模板带来的固定件,底部 = 两臂底座,紫色 / 青色虚线包络 = 左 / 右臂 TCP 可达范围(按 URDF 关节限位做
FK 采样,桌面上方 0–0.6 m 的投影,理论值、不含碰撞;`--no_reach` 关掉);右侧是偏航角分布和统计表(实际 x / y / yaw 范围、bbox 尺寸、
首抽放不下要重抽的比例)。脚本报"本机缺资产"或"模板找不到"时照实汇报,不要绕过。

**用 Read 打开这张图自己看一遍**,逐项检查(调范围就改 YAML 再画,几秒一轮,不必等 GPU):
- 每个物体的色块都在桌面内,交互物体在执行臂一侧、落在该臂的可达包络内,离底座不过近 / 过远;
- 刚体色块不压到固定件 / 关节体的 bbox(含开着的门);压到的话只是靠重叠检查重抽才分开,范围要收;
- 首抽放不下的比例 ≲ 20%,"重抽 20 次仍放不下"必须是 0;
- **有 `multi` 块的任务只画 `--multi` 这一张**(2026-12-07 用户定:采集就是多物体,单物体图不要,看板也只显示和任务
  当前设置相符的那张),输出名 `layout_range_multi.png`;单物体任务才画不带 `--multi` 的 `layout_range.png`。
  `python scripts/internal/layout_range_plot.py --task <task> --multi --out data/debug/scene_check/<task>/layout_range_multi.png`:
  `multi area` 矩形要在桌面内、避开固定件(含开着的门),干扰物落点不压目标物;放不下的 seed ≲ 5%,超了就改设计里的 `area`
  (让用户知道;不自己在 YAML 里加东西)。再跑一次多物体 scene_check(`scene_check.sh <gpu> <yml> --multi
  --out data/debug/scene_check/<task>/multi`,默认 6 个 seed、3 / 2 / 1 个物体轮流)看干扰物落稳、不挤歪目标物;
- yaw 范围符合 design(把手 / 开口朝向、`rotate_deg`);固定件位置 / 朝向符合定下的初始状态。
这些是布局范围的问题,不算 scene_check 的"同一问题调 1–2 次"。

## 6. 布局稳定性与截图(要 GPU)

```bash
nvidia-smi                                         # 选空闲卡,不要叠在采集 / 评测占满的卡上
bash ext_assets/integrate/scene_check.sh <gpu> task/RoboSafeJanus/config/<task>.yml \
    --seeds 100000 100001 100002 100003 100004 --out data/debug/scene_check/<task>
```

- scene_check 自动读 YAML 注释里的 `--layout_template`(也可 `--layout_template` 显式给);日志第一行
  `[scene_check] template:` 要是期望的模板,出现 `WARNING: 模板 ... 找不到` 就是缺固定件,汇报里写 ⚠。
- 输出 `data/debug/scene_check/<task>/seed<N>_<cam>.png`、`summary.json`;每个物体漂移 < 5 cm、下沉 < 5 cm、
  倾斜 < 20° 才算 OK,关节物体会推到 30/60/90% 行程看能不能动。截图也用 Read 看一眼(物体在不在、有没有穿模)。
- 有 unstable:先调 YAML(范围、`qpos`、`margin`、`zlim`),**同一问题调 1–2 次还不行就停下问用户**。
  调了范围就回第 5 节重画分布图再跑。
- 跑完**重画分布图**(`python scripts/internal/layout_range_plot.py --task <task>`):它自动读 `summary.json`,
  把这 5 个 seed 的物体轮廓画成实线、标 `#0`–`#4`,不稳定的物体标红;表里"稳定"列是 OK 数 / seed 数。

## 7. 汇报并停下

给用户的汇报(中文),然后**结束,不自动进入 expert**(用户说继续再做):
- 文件:任务文件、YAML、(新)组模块、软链接;走快速路径时写明参考任务和差异清单;
- 初始状态:门 / 抽屉开关、各物体放在哪、谁不能挡路(设计里不写,这里给用户确认);
- 判定:`run_reward` 的检查项(用 `task_success_spec.py` 的输出转述)、safe / risky 口径;
- 布局:各物体的 YAML `xlim` / ylim / yaw 与分布图统计表里的实际范围、首抽重抽比例、模板;
  scene_check 每个 seed OK / 不稳定的物体;截图路径(逐个列出);
- 物理审核:`design_precheck.py --physics-table` 的生效质量 / 等效密度 / 惯性比 / 摩擦表;
- 需要用户决定的事项(⚠:质量偏重/密度异常、缺模板 / 缺固定件、范围贴近可达边缘等);
- 组内还有别的任务未做 layout 时,提示"对 Claude 说:开始 <group> 的布局阶段 (<下一个任务>)";还剩 ≥2 个时提示组模式
  `/rsj-layout <group> --all`(用户确认这个任务的汇报后);
- **最后一项单独给布局分布图**(第 6 节重画后的版本,一个任务只有一张:有 multi 块的是
  `data/debug/scene_check/<task>/layout_range_multi.png`,单物体任务是 `layout_range.png`),
  附一两句读图结论(各物体落在哪片桌面、离固定件多远、哪一块要用户留意)。
