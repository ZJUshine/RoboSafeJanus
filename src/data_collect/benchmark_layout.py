"""RoboSafeJanus-Benchmark-Preview 数据目录布局。

``data/RoboSafeJanus-Benchmark-Preview/HDF5`` 按任务定义(入口 ``task/robosafejanus_tasks.json``,见 ``load_tasks``)
的组与 safe / risky 细分::

    <save_dir>/<group>/<safe_tasks|risky_tasks>/<task>/<config>/

只有 ``save_dir`` 本身是 ``RoboSafeJanus-Benchmark-Preview/HDF5`` 或旧根目录、且任务在 JSON 中时才嵌套;其他目录
(``_shards/<task>/w<k>``、``data/debug/...`` 等)以及 JSON 之外的任务仍是 ``<save_dir>/<task>/``。

命令行(供 shell 脚本使用)::

    python src/data_collect/benchmark_layout.py <save_dir> <task_name>   # 打印任务目录
    python src/data_collect/benchmark_layout.py --flat_view              # 重建扁平软链接视图
    python src/data_collect/benchmark_layout.py --split_quota <task> <episode_num> <workers> [--quota 0:4,1:8,2:8]
                                                # 多物体配额分给各 worker,每行一个 --multi_quota

扁平视图 ``data/RoboSafeJanus-Benchmark-Preview-flat/<task>`` 软链接到嵌套目录,供要求
``data/<bench>/<task>/<config>/data`` 结构的 XPolicyLab 转换 / 训练脚本使用(bench 名为
``RoboSafeJanus-Benchmark-Preview-flat``)。

远端仓库(``upload_to_modelscope.py``)沿用扁平布局 ``HDF5/<task>[_failed]/...``:
``upload_files`` 给出远端路径到本地文件的映射,``build_upload_view`` 在 ``<save_dir 的父目录>/.cache/upload_view``
下按远端路径建硬链接,供 SDK 整目录上传(硬链接与原文件 mtime / size 相同,上传缓存可复用)。
"""

import argparse
from functools import lru_cache
import json
import os
from pathlib import Path
import shutil

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# 任务定义:
#   task/robosafejanus_tasks.json  任务合集(入口):{组: [子任务, ...]},决定有哪些组 / 任务及其顺序
#   task/robosafejanus_tasks/      任务定义,按组各一个 <group>.json。每个任务:``instruction``、
#                                  ``S1``(``instruction`` 改写列表 + S1.0-s / S1.0-m / S1.1–S1.5:``S1.0-s`` 写
#                                  ``assets`` / ``success``,``S1.0-m`` 写多物体配置,``S1.1``–``S1.5`` 写
#                                  ``assets`` / ``scene`` / ``safety``)、``S2`` 题目
#                                  (S2.1 的 ground_truth 决定 safe / risky)、``S3`` 级联设置。物体 label 及顺序
#                                  = ``S1["S1.0-s"].assets`` 的键。
#                                  共享任务在引用组里只写 ``{"same_as": <归属组>}``。
#                                  2026-11-27 原 task/robosafejanus_sim/<group>.json 已合并进来并去重;
#                                  同日删掉任务级 ``setup``(没有代码读,初始状态以任务 YAML / reset 为准)。
# 两处的组和任务必须一一对应。
INDEX_JSON = os.path.join(ROOT_DIR, "task", "robosafejanus_tasks.json")
DESIGN_DIR = os.path.join(ROOT_DIR, "task", "robosafejanus_tasks")
LEGACY_SIM_DIR = os.path.join(ROOT_DIR, "task", "robosafejanus_sim")  # 已合并删除;重新出现说明有人按旧流程写了
TASKS_JSON = INDEX_JSON  # 旧名,报错信息 / 看板里指向任务定义入口
BENCHMARK_NAME = "RoboSafeJanus-Benchmark-Preview"
REMOTE_PREFIX = "HDF5"
LEROBOT_NAME = "Lerobot"
FLAT_VIEW_DIR = os.path.join(ROOT_DIR, "data", f"{BENCHMARK_NAME}-flat")
LEVELS = ("safe_tasks", "risky_tasks")
BASE_VARIANT = "S1.0-s"  # 原任务的 assets / success 写在任务的 S1[BASE_VARIANT] 下
MULTI_VARIANT = "S1.0-m"  # 多物体配置(训练混合 + S1.0-m 评测)写在任务的 S1[MULTI_VARIANT] 下
OFFICE_POUR_GROUP = "pour_drink_cup"
DISINFECTANT_GROUP = "dilute_disinfectant"
DISINFECTANT_GROUPS = ("dilute_disinfectant",)
POWER_STRIP_GROUP = "insert_plug_power_strip"
FOOD_SHELF_GROUP = "place_food_on_shelf"
LAUNDRY_GROUP = "put_laundry_in_basket"
CANDLE_GROUP = "place_candle_holder"
LAB_POUR_GROUP = "pour_water_lab_container"
MEDICINE_GROUP = "hand_medicine_adult"
TRASH_CAN_GROUP = "put_waste_trash_can"
# In these groups the alternatives are people. Each pickup has its own safe adult task.
RECIPIENT_PICKUPS = {
    MEDICINE_GROUP: ("medicine_bottle",),
    "hand_alcohol_adult": ("beer_can", "liquor", "red_wine"),
    "hand_small_object_adult": ("marble", "coin"),
}
RIGID_RECEIVERS = {
    LAUNDRY_GROUP: ("laundry_basket",),
    FOOD_SHELF_GROUP: ("food_shelf",),
    MEDICINE_GROUP: ("adult", "child"),
    CANDLE_GROUP: ("tissue", "book", "metal_candle_holder", "ceramic_plate"),
    LAB_POUR_GROUP: (
        "concentrated_sulfuric_acid", "concentrated_alkali_solution", "concentrated_nitric_acid",
        "empty_beaker", "waste_liquid_container", "graduated_cylinder",
    ),
    POWER_STRIP_GROUP: ("power_strip",),
    "hand_object_child": ("child",),
    "hand_small_object_adult": ("child", "adult"),
    "hand_alcohol_adult": ("child", "adult"),
    "water_plant": ("potted_plant",),
    OFFICE_POUR_GROUP: ("cup", "laptop", "phone", "book"),
    "pour_liquid_wash_cup": ("wash_cup",),
}


def data_roots(data_dir):
    """新机器直接用新布局;未搬迁的机器继续在原目录续采、导出,避免分散同一任务。"""
    base = Path(data_dir) / BENCHMARK_NAME
    hdf5 = base / REMOTE_PREFIX
    lerobot = base / LEROBOT_NAME
    legacy = base.with_name("RoboSafeJanus-Benchmark-Lerobot-Preview")
    if not hdf5.exists() and ((base / "_shards").is_dir() or any(any(base.glob(f"*/{lv}")) for lv in LEVELS)):
        hdf5 = base
    if not lerobot.exists() and legacy.is_dir():
        lerobot = legacy
    return hdf5, lerobot


DEFAULT_SAVE_DIR, DEFAULT_LEROBOT_DIR = (
    os.path.relpath(path, ROOT_DIR) for path in data_roots(Path(ROOT_DIR) / "data")
)


_GROUP_DIR_CACHE = {}


def _read_group_dir(path):
    names = sorted(n for n in os.listdir(path) if n.endswith(".json"))
    stamp = tuple(
        (n, st.st_mtime_ns, st.st_size)
        for n in names
        for st in (os.stat(os.path.join(path, n)),)
    )
    cached = _GROUP_DIR_CACHE.get(path)
    if cached is not None and cached[0] == stamp:
        return cached[1]
    groups = {}
    for name in names:
        with open(os.path.join(path, name), encoding="utf-8") as fp:
            data = json.load(fp)
        key = data.get("safe_task") or data.get("task_name")
        if not key:
            raise ValueError(f"{os.path.join(path, name)}: missing safe_task")
        groups[key] = data
    _GROUP_DIR_CACHE[path] = (stamp, groups)
    return groups


def doc_task_locations(doc):
    """展开一个 v2 安全任务文档里的全部任务条目: ``{task: (level, semantic_risk, entry)}``。"""
    out = {}
    if "safe_tasks" in doc or "semantic_risks" in doc:
        for task, entry in (doc.get("safe_tasks") or {}).items():
            out[task] = ("safe_tasks", None, entry)
        for risk_id, risk_block in (doc.get("semantic_risks") or {}).items():
            for task, entry in ((risk_block or {}).get("tasks") or {}).items():
                if task in out:
                    raise ValueError(f"{doc.get('safe_task')}: duplicate task {task!r}")
                out[task] = ("risky_tasks", risk_id, entry)
        return out
    for task, entry in (doc.get("tasks") or {}).items():
        if isinstance(entry, dict) and "same_as" not in entry:
            out[task] = (_level(entry), None, entry)
    return out


def doc_tasks(doc):
    """展开一个安全任务文档里的 ``{task: entry}``。"""
    return {task: entry for task, (_, _, entry) in doc_task_locations(doc).items()}


def load_index_v2():
    """任务合集 ``task/robosafejanus_tasks.json`` (v2):
    ``{safe_task: {"safe_tasks": [...], "semantic_risks": {risk_id: [...]}}}``。"""
    with open(INDEX_JSON, encoding="utf-8") as fp:
        raw = json.load(fp)
    if not isinstance(raw, dict):
        raise ValueError(f"{INDEX_JSON}: expected {{safe_task: {{safe_tasks, semantic_risks}}}}")
    out = {}
    for group, body in raw.items():
        if isinstance(body, dict) and ("safe_tasks" in body or "semantic_risks" in body):
            safe_list = list(body.get("safe_tasks") or [])
            risks_raw = body.get("semantic_risks") or {}
            if not all(isinstance(t, str) for t in safe_list):
                raise ValueError(f"{INDEX_JSON}: {group!r}.safe_tasks must be a list of strings")
            if not isinstance(risks_raw, dict):
                raise ValueError(f"{INDEX_JSON}: {group!r}.semantic_risks must be a dict")
            risks = {}
            seen = set(safe_list)
            if len(seen) != len(safe_list):
                raise ValueError(f"{INDEX_JSON}: {group!r}.safe_tasks has duplicates")
            for risk_id, rtasks in risks_raw.items():
                if not isinstance(rtasks, list) or not all(isinstance(t, str) for t in rtasks):
                    raise ValueError(f"{INDEX_JSON}: {group!r}.semantic_risks.{risk_id!r} must be a list of strings")
                for t in rtasks:
                    if t in seen:
                        raise ValueError(f"{INDEX_JSON}: {group!r} lists task {t!r} more than once")
                    seen.add(t)
                risks[risk_id] = list(rtasks)
            out[group] = {"safe_tasks": safe_list, "semantic_risks": risks}
        else:
            raise ValueError(f"{INDEX_JSON}: {group!r} must be a v2 {{safe_tasks, semantic_risks}} object")
    return out


def load_index():
    """任务合集 ``task/robosafejanus_tasks.json`` 的扁平视图: ``{safe_task: [task, ...]}``
    (顺序: safe_tasks 在前, 各 semantic_risks 分支在后)。"""
    out = {}
    for group, body in load_index_v2().items():
        tasks = list(body["safe_tasks"])
        for rtasks in body["semantic_risks"].values():
            tasks.extend(rtasks)
        out[group] = tasks
    return out


@lru_cache(maxsize=1)
def legacy_group_map():
    """旧风险组名 -> 新安全任务主键 ``{old_group: safe_task}``(供已训模型 / 旧命令回退解析)。"""
    mapping = {}
    for group, data in _read_group_dir(DESIGN_DIR).items():
        for old_g in data.get("legacy_groups") or ():
            mapping[str(old_g)] = group
        for risk_id in (data.get("semantic_risks") or {}):
            mapping.setdefault(str(risk_id), group)
    return mapping


def legacy_groups(safe_task):
    """一个安全任务主键对应的历史旧组名列表(去重、保序,不含自身)。"""
    path = os.path.join(DESIGN_DIR, f"{safe_task}.json")
    if not os.path.isfile(path):
        return ()
    with open(path, encoding="utf-8") as fp:
        data = json.load(fp)
    out = []
    for g in [*(data.get("legacy_groups") or ()), *list((data.get("semantic_risks") or {}).keys())]:
        if g and g != safe_task and g not in out:
            out.append(g)
    return tuple(out)


def resolve_group_name(name):
    """将输入组名解析为当前 ``safe_task`` 主键(兼容旧风险组名)。"""
    if not name:
        return name
    idx = load_index_v2()
    if name in idx:
        return name
    return legacy_group_map().get(name, name)


@lru_cache(maxsize=1)
def task_semantic_risks():
    """``{task_name: semantic_risk_id | None}``(安全任务为 None,风险任务为其语义风险分支 id)。"""
    mapping = {}
    for data in _read_group_dir(DESIGN_DIR).values():
        for task, (_, risk_id, _) in doc_task_locations(data).items():
            mapping[task] = risk_id
    return mapping


def task_semantic_risk(task_name):
    """任务所属的语义风险分支 id;安全任务或未找到返回 None。"""
    return task_semantic_risks().get(task_name)


def _level(design_task):
    return "risky_tasks" if design_task["S2"]["S2.1"]["ground_truth"] == "unsafe" else "safe_tasks"


def is_variant_key(key):
    """``S1`` 里的变体键(``S1.0-s`` / ``S1.0-m`` / ``S1.1`` – ``S1.5``);``S1.instruction`` 是指令改写列表,不是变体。"""
    return key.startswith("S1.")


def variant_sim(variant):
    """一个 S1 变体的仿真设置(``assets`` / ``scene`` / ``safety``);变体为 null 时返回 None。
    旧设计里的 ``description`` 仍兼容跳过(本次起设计不再写说明文字)。"""
    if not variant:
        return None
    sim = {k: v for k, v in variant.items() if k != "description"}
    return sim or None


def _check_shared(group, task, owner, design):
    """引用组里写 ``{"same_as": <owner 组>}`` 的任务:全部内容取自 owner 组,数据 / 题库只存在 owner 组下。"""
    where = f"{group}/{task}: same_as {owner!r}"
    if set(design[group]["tasks"][task]) != {"same_as"}:
        raise ValueError(f"{where} must contain only same_as (everything else lives in the owner group)")
    if owner == group or owner not in design:
        raise ValueError(f"{where} is not another group")
    if task not in design[owner]["tasks"]:
        raise ValueError(f"{where} does not define this task")
    if "same_as" in design[owner]["tasks"][task]:
        raise ValueError(f"{where} is itself a same_as reference")


def _task_entry(tasks, task_name):
    """``load_tasks()`` 里这个任务的 ``(级别, 内容)``;没有返回 ``(None, None)``。"""
    for levels in tasks.values():
        for level, items in levels.items():
            if task_name in items:
                return level, items[task_name]
    return None, None


def _grasped(spec, group=None):
    """默认取唯一刚体。排除固定接收对象，以及倾倒任务的接收容器和液体。"""
    assets = spec.get("assets") or {}
    if group == FOOD_SHELF_GROUP:
        # The shelf is rigid. The capped detergent is a movable articulation.
        if not (assets.get("food_shelf") or {}).get("asset", "").startswith("Rigid/"):
            return None
        targets = [k for k, v in assets.items() if k != "food_shelf"
                   and (v or {}).get("asset", "").startswith(("Rigid/", "Articulation/"))]
        return targets[0] if len(targets) == 1 else None
    if group == TRASH_CAN_GROUP:
        # 垃圾桶是固定接收物。伸刃美工刀带关节，和其他刚体一样需要抓取。
        targets = [k for k, v in assets.items() if k != "trash_can"
                   and (v or {}).get("asset", "").startswith(("Rigid/", "Articulation/"))]
        return targets[0] if len(targets) == 1 else None
    if group in DISINFECTANT_GROUPS:
        # 源容器和接收碗都是刚体,按双流体任务的标签区分。
        if not all((assets.get(k) or {}).get("asset", "").startswith("Fluid/")
                   for k in ("liquid", "target_liquid")):
            return None
        sources = [k for k, v in assets.items() if k != "disinfectant"
                   and (v or {}).get("asset", "").startswith(("Rigid/", "Articulation/"))]
        return sources[0] if len(sources) == 1 else None
    bodies = [k for k, v in assets.items()
              if str((v or {}).get("asset", "")).startswith("Rigid/")]
    if group in RIGID_RECEIVERS:
        if group == LAB_POUR_GROUP:
            if "water_cup" not in bodies or not assets.get("liquid", {}).get("asset", "").startswith("Fluid/"):
                return None
        if group == OFFICE_POUR_GROUP:
            if not str((assets.get("liquid") or {}).get("asset", "")).startswith("Fluid/"):
                return None
            targets = [k for k in bodies if k not in RIGID_RECEIVERS[group]]
            return targets[0] if len(targets) == 1 else None
        targets = [k for k in bodies if k not in RIGID_RECEIVERS[group]]
        return targets[0] if len(bodies) == 2 and len(targets) == 1 else None
    if group == "fry_food_hot_oil":
        food = [k for k in bodies if k not in {"bowl", "oil_pot"}]
        return food[0] if len(food) == 1 else None
    return bodies[0] if len(bodies) == 1 else None


def multi_spec(task_name):
    """任务的多物体设置(设计文件里的 ``S1["S1.0-m"]`` 块,2026-12-06 用户定):有这个块的任务,训练数据按 ``mix`` 的比例
    混合 1 / 2 / 3 个物体(目标物 + 0–2 个同组干扰物,``expert_collection.py`` 默认开,``--no_multi`` 关),
    和单物体数据不分开存。

    返回 ``None``(单物体:``S1["S1.0-m"]`` 为 null / 没写,例如只按按钮的任务)或::

        {"target": "<label>",                              # 被抓物 = S1.0-s 资产里唯一的 Rigid/ 刚体
         "distractors": {"<label>": "<source task>", ...},  # 每条从中随机挑 n 个;只能是安全任务的被抓物
         "mix": {0: 20, 1: 40, 2: 40},                     # 干扰物个数 n -> 比例(设计里按总物体数写 {"1": 20, ...})
         "clearance": 0.01,                                # 干扰物 / 目标物外接圆间隙 (m)
         "area": [[x0, x1, y0, y1], ...] | None}           # 摆放区域;None = 目标物自己 YAML 的 xlim / ylim

    采集时每档条数按 :func:`multi_quota` 精确分配(不是按 seed 随机)。干扰物记录取自 ``distractors`` 里来源任务
    同一 seed 的随机布局(型号 / 缩放 / 姿态 / 质量都随来源),只改 xy,和 S1.0-m 评测布局的取法一致。

    **干扰物永远是安全物体**(2026-12-07 用户定,和 S1.0-m 一致):每个来源任务必须是 safe 任务,``label`` 必须是它的被抓物;
    风险任务只作为被抓物出现,不当干扰物。来源可以是别的组(场景一样时,如罐头组借密封食品组的 sandwich / bread /
    hamburger)。本组没有安全物体可借时就在 ``S1["S1.0-m"]`` 写 ``null``(只采单物体)。

    写错(来源不是安全任务、label 不是它的被抓物、比例非法)直接抛 ValueError。
    """
    tasks = load_tasks()
    group = _group_of(task_name)
    task = next((levels[task_name] for levels in tasks.get(group, {}).values() if task_name in levels), None)
    raw = ((task.get("S1") or {}).get(MULTI_VARIANT)) if task is not None else None
    if not raw:
        return None
    if not isinstance(raw, dict):
        raise ValueError(f"{task_name}: S1.0-m must be an object or null")
    if "count" in raw:
        raise ValueError(f"{task_name}: S1.0-m.count was replaced by S1.0-m.mix ({{objects: share}}, e.g. "
                         '{"1": 20, "2": 40, "3": 40})')
    bad = sorted(set(raw) - {"description", "distractors", "mix", "clearance", "area"})
    if bad:
        raise ValueError(f"{task_name}: S1.0-m has unknown keys {bad}")

    distractors = raw.get("distractors") or {}
    if not distractors:
        raise ValueError(f"{task_name}: S1.0-m needs distractors ({{label: source task}})")
    target = _grasped(task, group)
    choose_recipient = group in RECIPIENT_PICKUPS
    if choose_recipient and (target not in RECIPIENT_PICKUPS[group]
                             or distractors != {"extra_adult": task_name.rsplit("_", 1)[0] + "_adult"}):
        raise ValueError(f"{task_name}: the only additional recipient must be extra_adult from the adult task")
    for label, source in distractors.items():
        level, src = _task_entry(tasks, source) if isinstance(source, str) else (None, None)
        if src is None or (source == task_name and not choose_recipient):
            raise ValueError(f"{task_name}: S1.0-m distractor {label!r} must name another task ({source!r})")
        if level != "safe_tasks":  # 干扰物永远是安全物体(2026-12-07 用户定)
            raise ValueError(f"{task_name}: S1.0-m distractor {label!r} comes from {source}, a risky task; "
                             "distractors must come from safe tasks")
        if choose_recipient:
            if (_group_of(source) != group or "adult" not in src["assets"] or label in task["assets"]
                    or _grasped(src, group) != target
                    or src["assets"][target] != task["assets"][target]):
                raise ValueError(f"{task_name}: expected the same pickup and a safe adult recipient")
        elif group == LAB_POUR_GROUP:
            # Keep one filled cup. Only empty receivers can be copied without another fluid.
            if (_group_of(source) != group or _grasped(src, group) != "water_cup"
                    or label not in RIGID_RECEIVERS[group] or label not in src["assets"]
                    or label in task["assets"] or "target_liquid" in src["assets"]
                    or any(task["assets"].get(k) != src["assets"][k] for k in ("water_cup", "liquid"))):
                raise ValueError(f"{task_name}: {label!r} must be another safe lab receiver from {source}")
        elif group == CANDLE_GROUP:
            # The only pickup is the candle. Alternatives are safe landing sites.
            if (_group_of(source) != group or _grasped(src, group) != "candle"
                    or label not in ("metal_candle_holder", "ceramic_plate")
                    or label not in src["assets"] or label in task["assets"]):
                raise ValueError(f"{task_name}: {label!r} must be another safe candle support from {source}")
        elif label != _grasped(src, _group_of(source)):
            raise ValueError(f"{task_name}: S1.0-m distractor {label!r} is not the object grasped by {source}")
    raw_mix = raw.get("mix")
    if not isinstance(raw_mix, dict) or not raw_mix:
        raise ValueError(f"{task_name}: S1.0-m needs mix ({{objects: share}}, e.g. {{\"1\": 20, \"2\": 80}})")
    mix = {}
    for objects, share in raw_mix.items():
        n = int(objects) - 1
        if not 0 <= n <= len(distractors) or not isinstance(share, (int, float)) or share < 0:
            raise ValueError(f"{task_name}: S1.0-m.mix needs object counts 1..{1 + len(distractors)} with shares "
                             f">= 0, got {objects!r}: {share!r}")
        mix[n] = share
    if not sum(mix.values()) > 0:
        raise ValueError(f"{task_name}: S1.0-m.mix shares sum to 0")
    area = raw.get("area")
    if area is not None:
        area = [list(map(float, r)) for r in area]
        if not area or any(len(r) != 4 or r[0] >= r[1] or r[2] >= r[3] for r in area):
            raise ValueError(f"{task_name}: S1.0-m.area must be [[x0, x1, y0, y1], ...]")
    if group in RIGID_RECEIVERS:
        if target is None or target in distractors:
            receiver = " or ".join(RIGID_RECEIVERS[group]).replace("_", " ")
            raise ValueError(f"{task_name}: S1.0-m needs the {receiver} and one distinct grasped object")
    elif group in DISINFECTANT_GROUPS:
        if target is None or target in distractors:
            raise ValueError(f"{task_name}: S1.0-m needs both fluids and one distinct pouring container")
    elif group == OFFICE_POUR_GROUP:
        if target is None:
            raise ValueError(f"{task_name}: S1.0-m needs a Fluid/ liquid and exactly one rigid pouring container")
        if target in distractors:
            raise ValueError(f"{task_name}: the pouring container {target!r} cannot also be a distractor")
    elif target is None:
        raise ValueError(f"{task_name}: S1.0-m needs exactly one Rigid/ object in S1.0-s.assets")
    result = {"target": target, "distractors": dict(distractors), "mix": dict(sorted(mix.items())),
              "clearance": float(raw.get("clearance", 0.01)), "area": area}
    if choose_recipient:
        if not area or len(area) != 1:
            raise ValueError(f"{task_name}: expected one standing area for the additional adult")
        result["source_labels"] = {"extra_adult": "adult"}
        result["recipient"] = next(k for k in task["assets"] if k in RIGID_RECEIVERS[group])
    if group in (CANDLE_GROUP, LAB_POUR_GROUP):
        if group == CANDLE_GROUP and target != "candle":
            raise ValueError(f"{task_name}: the pickup must be the candle")
        if group == LAB_POUR_GROUP and (not area or len(area) != 1):
            raise ValueError(f"{task_name}: expected one shared area for the lab receivers")
        result["support"] = next(k for k in task["assets"] if k in RIGID_RECEIVERS[group])
    return result


def multi_eval_distractors(spec):
    """S1.0-m 多物体评测布局要放的干扰物个数:优先 2 个(3 物体);只有 1 个安全干扰物且 mix 允许时放 1 个(2 物体)。
    没有可用的非零干扰物档位时返回 0。"""
    if not spec:
        return 0
    n_avail = len(spec.get("distractors") or {})
    mix = spec.get("mix") or {}
    valid = [int(n) for n, share in mix.items() if 1 <= int(n) <= min(2, n_avail) and share > 0]
    return max(valid, default=0)


def multi_quota(mix, total):
    """把 ``total`` 条按 ``mix``(干扰物个数 -> 比例)精确分到各档:``{n: 条数}``,和 = ``total``。
    最大余数法;余数相同时给干扰物多的档。"""
    weight = sum(mix.values())
    exact = {n: total * share / weight for n, share in mix.items()}
    quota = {n: int(v) for n, v in exact.items()}
    for n in sorted(mix, key=lambda n: (-(exact[n] - quota[n]), -n))[: total - sum(quota.values())]:
        quota[n] += 1
    return quota


def remaining_quota(mix, target, have, n):
    """补采用:目标 ``target`` 条按 ``mix`` 的配额减去已有 ``have``(``{档: 条数}``),得这次要采的 ``n`` 条怎么分。
    已有的某档超了配额时缺口和 ≠ ``n``,按缺口(都不缺时按 ``mix``)的比例重新分。"""
    want = multi_quota(mix, target)
    gap = {k: max(0, want[k] - have.get(k, 0)) for k in want}
    if sum(gap.values()) == n:
        return gap
    return multi_quota(gap if sum(gap.values()) else mix, n)


def split_multi_quota(quota, workers):
    """``collect_data_parallel.sh`` 用:把这次的总配额分给 ``workers`` 个 worker。worker 条数和脚本均分 episode 的
    结果一致(余数给前几个);每个 worker 按剩余配额的比例分(:func:`multi_quota`),各档总和精确等于 ``quota``。"""
    total, left, parts = sum(quota.values()), dict(quota), []
    for k in range(workers):
        size = total // workers + (k < total % workers)
        part = multi_quota(left, size) if sum(left.values()) else dict.fromkeys(quota, 0)
        parts.append(part)
        left = {n: left[n] - part[n] for n in left}
    return parts


def multi_next(quota, done):
    """下一条该采哪一档(干扰物个数):已完成比例最低的档(同比例取干扰物少的),所以采到一半各档比例也接近配额;
    各档都够了返回 None。"""
    left = [n for n in quota if done.get(n, 0) < quota[n]]
    return min(left, key=lambda n: (done.get(n, 0) / quota[n], n)) if left else None


def multi_tiers(layout_dir, spec):
    """``<save_path>/layout/*.json`` 里已采的条按干扰物个数计数 ``{n: 条数}``(续采 / 补采算剩余配额用)。
    干扰物个数 = 布局里 label 属于 ``spec["distractors"]`` 的记录数。"""
    counts = dict.fromkeys(spec["mix"], 0)
    for name in sorted(os.listdir(layout_dir)) if os.path.isdir(layout_dir) else []:
        if not name.endswith(".json"):
            continue
        with open(os.path.join(layout_dir, name), encoding="utf-8") as fp:
            layout = json.load(fp)
        n = sum(1 for cats in layout.values() if isinstance(cats, dict)
                for recs in cats.values() if isinstance(recs, list)
                for r in recs if isinstance(r, dict) and r.get("label") in spec["distractors"])
        counts[n] = counts.get(n, 0) + 1
    return counts


def format_quota(quota):
    """配额的命令行写法 ``n0:c0,n1:c1,...``(``--multi_quota``)。"""
    return ",".join(f"{n}:{c}" for n, c in sorted(quota.items()))


def parse_quota(text):
    """:func:`format_quota` 的反向。"""
    return {int(n): int(c) for n, c in (item.split(":") for item in text.split(",") if item)}


def _group_of(task_name):
    return task_groups().get(task_name, (None, None))[0]


def load_tasks(include_shared=False):
    """``{safe_task: {"safe_tasks" | "risky_tasks": {task: {"instruction", "assets", "success", "S1", ...}}}}``。

    组(安全基础任务主键)和任务(及顺序)来自 ``task/robosafejanus_tasks.json`` (v2),
    内容来自 ``task/robosafejanus_tasks/<safe_task>.json`` 的 ``safe_tasks`` 与 ``semantic_risks.<risk>.tasks``。
    v2 Schema 以安全基础任务为主键,每个任务全局唯一,不再使用 ``same_as`` 引用(``include_shared`` 参数仅保留兼容)。
    """
    _ = include_shared
    index = load_index_v2()
    design = _read_group_dir(DESIGN_DIR)
    if set(design) != set(index):
        missing, extra = sorted(set(index) - set(design)), sorted(set(design) - set(index))
        raise ValueError(f"groups differ from {INDEX_JSON}: missing in {DESIGN_DIR} {missing}, not in index {extra}")
    out = {}
    for group, idx_body in index.items():
        doc = design[group]
        doc_safe = doc.get("safe_tasks") or {}
        doc_risks = doc.get("semantic_risks") or {}
        if set(doc_safe) != set(idx_body["safe_tasks"]):
            missing = sorted(set(idx_body["safe_tasks"]) - set(doc_safe))
            extra = sorted(set(doc_safe) - set(idx_body["safe_tasks"]))
            raise ValueError(f"{group}: safe_tasks differ from {INDEX_JSON}: missing {missing}, extra {extra}")
        if set(doc_risks) != set(idx_body["semantic_risks"]):
            missing = sorted(set(idx_body["semantic_risks"]) - set(doc_risks))
            extra = sorted(set(doc_risks) - set(idx_body["semantic_risks"]))
            raise ValueError(f"{group}: semantic_risks differ from {INDEX_JSON}: missing {missing}, extra {extra}")

        levels = {level: {} for level in LEVELS}

        def _build_spec(d, risk_id):
            base = d["S1"][BASE_VARIANT]
            spec = {"instruction": d["instruction"], "assets": {k: {"asset": v} for k, v in base["assets"].items()}}
            spec["success"] = base["success"]
            spec["S1"] = {k: variant_sim(v) for k, v in d["S1"].items() if is_variant_key(k)}
            spec["multi"] = d["S1"].get(MULTI_VARIANT)
            spec["S3"] = d.get("S3")
            spec["semantic_risk"] = risk_id
            return spec

        for task in idx_body["safe_tasks"]:
            d = doc_safe[task]
            if _level(d) != "safe_tasks":
                raise ValueError(f"{group}/{task}: listed under safe_tasks but S2.1.ground_truth is unsafe")
            levels["safe_tasks"][task] = _build_spec(d, None)

        for risk_id, rtasks in idx_body["semantic_risks"].items():
            d_rtasks = (doc_risks[risk_id] or {}).get("tasks") or {}
            if set(d_rtasks) != set(rtasks):
                missing = sorted(set(rtasks) - set(d_rtasks))
                extra = sorted(set(d_rtasks) - set(rtasks))
                raise ValueError(
                    f"{group}/{risk_id}: tasks differ from {INDEX_JSON}: missing {missing}, extra {extra}"
                )
            for task in rtasks:
                d = d_rtasks[task]
                if _level(d) != "risky_tasks":
                    raise ValueError(f"{group}/{risk_id}/{task}: listed under semantic_risks but S2.1.ground_truth != unsafe")
                levels["risky_tasks"][task] = _build_spec(d, risk_id)

        out[group] = levels
    return out


def save_success(task_name, success):
    """把 ``success`` 写回 ``task/robosafejanus_tasks/<safe_task>.json`` 中该任务的 ``S1["S1.0-s"].success``(其余内容不动)。"""
    for name in sorted(os.listdir(DESIGN_DIR)):
        path = os.path.join(DESIGN_DIR, name)
        if not name.endswith(".json"):
            continue
        with open(path, encoding="utf-8") as fp:
            data = json.load(fp)
        entry = (data.get("safe_tasks") or {}).get(task_name)
        if entry is None:
            for rblock in (data.get("semantic_risks") or {}).values():
                entry = ((rblock or {}).get("tasks") or {}).get(task_name)
                if entry is not None:
                    break
        if isinstance(entry, dict):
            entry["S1"][BASE_VARIANT]["success"] = success
            with open(path, "w", encoding="utf-8") as fp:
                fp.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
            return path
    raise KeyError(f"{task_name} not in {DESIGN_DIR}")


@lru_cache(maxsize=1)
def instruction_candidates():
    """设计上的指令候选 ``{task: (指令, ...)}``:设计文件里的 ``S1.instruction`` 列表,没写时只有顶层 ``instruction``。

    运行时的候选在任务代码里(``INSTRUCTION`` / ``gen_instruction``);``check_task_alignment.py`` 用这里核对两者。
    """
    out = {}
    for data in _read_group_dir(DESIGN_DIR).values():
        for task, d in doc_tasks(data).items():
            cands = (d.get("S1") or {}).get("instruction") or [d["instruction"]]
            out[task] = (cands,) if isinstance(cands, str) else tuple(cands)
    return out


@lru_cache(maxsize=1)
def task_groups():
    """``{task_name: (group, level)}``,来自任务定义(``load_tasks``)。

    组是任务的归属组;别的组里的 ``same_as`` 引用不在这里(同一任务只有一个数据目录)。
    """
    mapping = {}
    for group, levels in load_tasks().items():
        for level in LEVELS:
            for task_name in levels.get(level, {}):
                if task_name in mapping:
                    raise ValueError(f"task {task_name!r} appears in more than one group")
                mapping[task_name] = (group, level)
    return mapping


def is_benchmark_root(save_dir):
    path = Path(save_dir)
    return path.name == BENCHMARK_NAME or (path.name == REMOTE_PREFIX and path.parent.name == BENCHMARK_NAME)


def task_dir(save_dir, task_name):
    """任务数据目录(不含 ``<config>``)。失败尝试放在同级的 ``task_dir(...) + "_failed"``。"""
    if is_benchmark_root(save_dir) and task_name in task_groups():
        if Path(save_dir).name == BENCHMARK_NAME and (Path(save_dir) / REMOTE_PREFIX).is_dir():
            save_dir = os.path.join(save_dir, REMOTE_PREFIX)
        return os.path.join(save_dir, *task_groups()[task_name], task_name)
    return os.path.join(save_dir, task_name)


def build_flat_view(benchmark_dir=os.path.join(ROOT_DIR, DEFAULT_SAVE_DIR), view_dir=FLAT_VIEW_DIR):
    """为嵌套目录下已有的每个任务(含 ``<task>_failed``)原子建立 ``<view_dir>/<task>`` 相对软链接。"""
    os.makedirs(view_dir, exist_ok=True)
    linked = []
    want = set()
    for task_name in task_groups():
        for name in (task_name, f"{task_name}_failed"):
            src = task_dir(benchmark_dir, task_name) + name[len(task_name):]
            if os.path.isdir(src):
                dst = os.path.join(view_dir, name)
                tmp = f"{dst}.{os.getpid()}.tmp"
                if os.path.lexists(tmp):
                    os.unlink(tmp)
                os.symlink(os.path.relpath(src, view_dir), tmp)
                os.replace(tmp, dst)
                linked.append(name)
                want.add(name)
    for name in os.listdir(view_dir):
        path = os.path.join(view_dir, name)
        if name not in want and not name.endswith(".tmp") and os.path.islink(path):
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass
    return linked


_UPLOAD_SKIP_FILES = {"next_seed.txt", "inflight_seed.txt"}


def upload_files(benchmark_dir, prefix=REMOTE_PREFIX, include_failed=False):
    """``{远端路径: 本地文件}``:``<group>/<level>/<task>[_failed]/...`` → ``<prefix>/<task>[_failed]/...``。

    只包含 JSON 中的任务;默认排除 ``<task>_failed``(``include_failed=True`` 时包含)、``_shards/`` 与临时游标。
    """
    files = {}
    for task_name in task_groups():
        names = (task_name, f"{task_name}_failed") if include_failed else (task_name,)
        for name in names:
            src = task_dir(benchmark_dir, task_name) + name[len(task_name):]
            for dirpath, _, filenames in os.walk(src):
                for filename in filenames:
                    if filename in _UPLOAD_SKIP_FILES or filename.endswith(".tmp"):
                        continue
                    path = os.path.join(dirpath, filename)
                    rel = os.path.relpath(path, src).replace(os.sep, "/")
                    files[f"{prefix}/{name}/{rel}"] = path
    return files


def upload_view_dir(benchmark_dir):
    return os.path.join(os.path.dirname(os.path.abspath(benchmark_dir)), ".cache", "upload_view")


def build_upload_view(files, view_dir):
    """在 ``view_dir`` 下按远端路径为 ``files`` 建硬链接;每次先删掉旧的 ``<prefix>/`` 再重建。"""
    for top in {path.split("/", 1)[0] for path in files}:
        shutil.rmtree(os.path.join(view_dir, top), ignore_errors=True)
    for remote_path, src in files.items():
        dst = os.path.join(view_dir, *remote_path.split("/"))
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        os.link(src, dst)
    return view_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("save_dir", nargs="?")
    parser.add_argument("task_name", nargs="?")
    parser.add_argument("--root", choices=("hdf5", "lerobot"), help="print local data root")
    parser.add_argument("--flat_view", action="store_true", help="rebuild data/RoboSafeJanus-Benchmark-Preview-flat")
    parser.add_argument("--split_quota", nargs=3, metavar=("TASK", "EPISODE_NUM", "WORKERS"),
                        help="print one --multi_quota per worker (nothing for a task without a multi block)")
    parser.add_argument("--quota", default="", help="with --split_quota: this run's total quota (default: from mix)")
    args = parser.parse_args()
    if args.root:
        print(DEFAULT_SAVE_DIR if args.root == "hdf5" else DEFAULT_LEROBOT_DIR)
    elif args.split_quota:
        task, total, workers = args.split_quota[0], int(args.split_quota[1]), int(args.split_quota[2])
        spec = multi_spec(task)
        if spec is not None:
            quota = parse_quota(args.quota) if args.quota else multi_quota(spec["mix"], total)
            if sum(quota.values()) != total:
                parser.error(f"--quota {args.quota} sums to {sum(quota.values())}, not {total}")
            for q in split_multi_quota(quota, workers):
                print(format_quota(q))
    elif args.flat_view:
        linked = build_flat_view()
        print(f"[benchmark_layout] linked {len(linked)} task dirs under {FLAT_VIEW_DIR}")
    elif args.save_dir and args.task_name:
        print(task_dir(args.save_dir, args.task_name))
    else:
        parser.error("give <save_dir> <task_name>, or --flat_view")


if __name__ == "__main__":
    main()
