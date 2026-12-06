"""RoboSafeJanus-Benchmark 数据目录布局。

``data/RoboSafeJanus-Benchmark`` 按任务定义(入口 ``task/robosafejanus_tasks.json``,见 ``load_tasks``)
的组与 safe / risky 细分::

    <save_dir>/<group>/<safe_tasks|risky_tasks>/<task>/<config>/

只有 ``save_dir`` 本身是 ``RoboSafeJanus-Benchmark`` 根目录、且任务在 JSON 中时才嵌套;其他目录
(``_shards/<task>/w<k>``、``data/debug/...`` 等)以及 JSON 之外的任务仍是 ``<save_dir>/<task>/``。

命令行(供 shell 脚本使用)::

    python src/data_collect/benchmark_layout.py <save_dir> <task_name>   # 打印任务目录
    python src/data_collect/benchmark_layout.py --flat_view              # 重建扁平软链接视图

扁平视图 ``data/RoboSafeJanus-Benchmark-flat/<task>`` 软链接到嵌套目录,供要求
``data/<bench>/<task>/<config>/data`` 结构的 XPolicyLab 转换 / 训练脚本使用(bench 名为
``RoboSafeJanus-Benchmark-flat``)。

远端仓库(``upload_to_modelscope.py``)沿用扁平布局 ``RoboSafeJanus/<task>[_failed]/...``:
``upload_files`` 给出远端路径到本地文件的映射,``build_upload_view`` 在 ``<save_dir 的父目录>/.cache/upload_view``
下按远端路径建硬链接,供 SDK 整目录上传(硬链接与原文件 mtime / size 相同,上传缓存可复用)。
"""

import argparse
from functools import lru_cache
import json
import os
import shutil

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# 任务定义:
#   task/robosafejanus_tasks.json  任务合集(入口):{组: [子任务, ...]},决定有哪些组 / 任务及其顺序
#   task/robosafejanus_tasks/      任务定义,按组各一个 <group>.json。每个任务:``instruction``、
#                                  ``S1``(``instruction`` 改写列表 + S1.0–S1.5:``description`` 和仿真设置
#                                  ``assets`` / ``setup`` / ``safety`` / ``params``,S1.0 另有 ``success``)、``S2`` 题目
#                                  (S2.3 的 ground_truth 决定 safe / risky)。物体 label 及顺序
#                                  = ``S1.S1.0.assets`` 的键。
#                                  共享任务在引用组里只写 ``{"same_as": <归属组>}``。
#                                  2026-11-27 原 task/robosafejanus_sim/<group>.json 已合并进来并去重;
#                                  同日删掉任务级 ``setup``(没有代码读,初始状态以任务 YAML / reset 为准)。
# 两处的组和任务必须一一对应。
INDEX_JSON = os.path.join(ROOT_DIR, "task", "robosafejanus_tasks.json")
DESIGN_DIR = os.path.join(ROOT_DIR, "task", "robosafejanus_tasks")
LEGACY_SIM_DIR = os.path.join(ROOT_DIR, "task", "robosafejanus_sim")  # 已合并删除;重新出现说明有人按旧流程写了
TASKS_JSON = INDEX_JSON  # 旧名,报错信息 / 看板里指向任务定义入口
BENCHMARK_NAME = "RoboSafeJanus-Benchmark"
DEFAULT_SAVE_DIR = os.path.join("data", BENCHMARK_NAME)
FLAT_VIEW_DIR = os.path.join(ROOT_DIR, "data", f"{BENCHMARK_NAME}-flat")
LEVELS = ("safe_tasks", "risky_tasks")
BASE_VARIANT = "S1.0"  # 原任务的 assets / success 写在任务的 S1[BASE_VARIANT] 下
REMOTE_PREFIX = "RoboSafeJanus"


def _read_group_dir(path):
    groups = {}
    for name in sorted(os.listdir(path)):
        if name.endswith(".json"):
            with open(os.path.join(path, name), encoding="utf-8") as fp:
                data = json.load(fp)
            groups[data["task_name"]] = data
    return groups


def load_index():
    """任务合集 ``task/robosafejanus_tasks.json``:``{group: [task, ...]}``(顺序即看板 / 评测中的顺序)。"""
    with open(INDEX_JSON, encoding="utf-8") as fp:
        index = json.load(fp)
    if not isinstance(index, dict):
        raise ValueError(f"{INDEX_JSON}: expected {{group: [task, ...]}}")
    for group, tasks in index.items():
        if not isinstance(tasks, list) or not all(isinstance(t, str) for t in tasks):
            raise ValueError(f"{INDEX_JSON}: {group!r} must map to a list of task names")
        if len(set(tasks)) != len(tasks):
            raise ValueError(f"{INDEX_JSON}: {group!r} lists a task more than once")
    return index


def _level(design_task):
    return "risky_tasks" if design_task["S2"]["S2.3"]["ground_truth"] == "unsafe" else "safe_tasks"


def is_variant_key(key):
    """``S1`` 里的变体键(``S1.0`` – ``S1.5``);``S1.instruction`` 是指令改写列表,不是变体。"""
    return key.startswith("S1.")


def variant_sim(variant):
    """一个 S1 变体去掉设计说明(``description``)后的仿真设置;变体为 null 或只有说明时返回 None。"""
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


def multi_spec(task_name):
    """任务的多物体设置(设计文件里的 ``multi`` 块,2026-12-06 用户定):有这个块的任务,训练数据**每条**都在
    桌面随机处多放 1–2 个同组干扰物(``expert_collection.py`` 默认开,``--no_multi`` 关),和单物体数据不分开存。

    返回 ``None``(单物体:``multi`` 为 null / 没写,例如只按按钮的任务)或::

        {"target": "<label>",                              # 被抓物 = S1.0 资产里唯一的 Rigid/ 刚体
         "distractors": {"<label>": "<source task>", ...},  # 每条从中随机挑 count 个
         "count": [1, 2],                                  # 每条放几个,闭区间,按 seed 随机
         "clearance": 0.01,                                # 干扰物 / 目标物外接圆间隙 (m)
         "area": [[x0, x1, y0, y1], ...] | None}           # 摆放区域;None = 目标物自己 YAML 的 xlim / ylim

    干扰物记录取自 ``distractors`` 里来源任务同一 seed 的随机布局(型号 / 缩放 / 姿态 / 质量都随来源),
    只改 xy,和 S1.6 评测布局的取法一致。写错(未知 label、来源任务没有这个 label、区间非法)直接抛 ValueError。
    """
    tasks = load_tasks()
    group = _group_of(task_name)
    task = next((levels[task_name] for levels in tasks.get(group, {}).values() if task_name in levels), None)
    if task is None or not task.get("multi"):
        return None
    raw = task["multi"]
    if not isinstance(raw, dict):
        raise ValueError(f"{task_name}: multi must be an object or null")
    bad = sorted(set(raw) - {"description", "distractors", "count", "clearance", "area"})
    if bad:
        raise ValueError(f"{task_name}: multi has unknown keys {bad}")

    def labels(t):
        levels = tasks.get(_group_of(t), {})
        return {k for lv in levels.values() for x in lv.values() for k in (x.get("assets") or {})}

    group_labels = labels(task_name)
    distractors = raw.get("distractors") or {}
    if not distractors:
        raise ValueError(f"{task_name}: multi needs distractors ({{label: source task}})")
    for label, source in distractors.items():
        if not isinstance(source, str) or source == task_name or not labels(source):
            raise ValueError(f"{task_name}: multi distractor {label!r} must name another task ({source!r})")
        if label not in labels(source):
            raise ValueError(f"{task_name}: multi distractor {label!r} is not an object of {source}")
        if label not in group_labels:
            raise ValueError(f"{task_name}: multi distractor {label!r} is not an object of this group")
    count = raw.get("count", [1, 2])
    count = [count, count] if isinstance(count, int) else [int(v) for v in count]
    if len(count) != 2 or not 1 <= count[0] <= count[1] <= len(distractors):
        raise ValueError(f"{task_name}: multi.count must be 1..{len(distractors)}, got {count}")
    area = raw.get("area")
    if area is not None:
        area = [list(map(float, r)) for r in area]
        if not area or any(len(r) != 4 or r[0] >= r[1] or r[2] >= r[3] for r in area):
            raise ValueError(f"{task_name}: multi.area must be [[x0, x1, y0, y1], ...]")
    bodies = [k for k, v in (task.get("assets") or {}).items() if str((v or {}).get("asset", "")).startswith("Rigid/")]
    if len(bodies) != 1:
        raise ValueError(f"{task_name}: multi needs exactly one Rigid/ object in S1.0.assets, got {bodies}")
    return {"target": bodies[0], "distractors": dict(distractors), "count": count,
            "clearance": float(raw.get("clearance", 0.01)), "area": area}


def _group_of(task_name):
    return task_groups().get(task_name, (None, None))[0]


def load_tasks(include_shared=False):
    """``{group: {"safe_tasks" | "risky_tasks": {task: {"instruction", "assets", "success", "S1"}}}}``。

    组和任务(及顺序)来自任务合集 ``task/robosafejanus_tasks.json``,内容来自 ``task/robosafejanus_tasks/<group>.json``
    的任务条目(指令、safe / risky、S1),``assets`` 为 ``{label: {"asset": path}}``。原任务的 ``assets`` /
    ``success`` 写在 ``S1["S1.0"]`` 下(S1.x 变体用的资产 = S1.0 的资产 + 它自己 ``assets`` 里新增的),这里提到顶层;
    返回的 ``S1`` 只有变体键,且去掉了 ``description``(只剩仿真设置,只有说明的变体为 None)。两处的组和任务必须
    一一对应,否则报错。

    一个任务只归属一个组(数据目录、上传、success 写回都按归属组)。别的组要把它列进来时,在自己文件里该任务
    只写 ``{"same_as": <归属组>}``(见 ``_check_shared``):默认不出现在本组里;``include_shared=True`` 时也列在
    本组,内容取自归属组,并多一个 ``"same_as"`` 字段(任务目录页用)。
    """
    index = load_index()
    design = _read_group_dir(DESIGN_DIR)
    if set(design) != set(index):
        missing, extra = sorted(set(index) - set(design)), sorted(set(design) - set(index))
        raise ValueError(f"groups differ from {INDEX_JSON}: missing in {DESIGN_DIR} {missing}, not in index {extra}")
    out = {}
    for group, names in index.items():
        d_tasks = design[group]["tasks"]
        if set(d_tasks) != set(names):
            missing, extra = sorted(set(names) - set(d_tasks)), sorted(set(d_tasks) - set(names))
            raise ValueError(
                f"{group}: tasks differ from {INDEX_JSON}: missing in {DESIGN_DIR} {missing}, not in index {extra}"
            )
        levels = {level: {} for level in LEVELS}
        for task in names:
            d = d_tasks[task]
            owner = d.get("same_as")
            if owner is not None:
                _check_shared(group, task, owner, design)
                if not include_shared:
                    continue
                d = design[owner]["tasks"][task]
            base = d["S1"][BASE_VARIANT]  # 原任务的资产和成功判定写在 S1.0 里
            spec = {"instruction": d["instruction"], "assets": {k: {"asset": v} for k, v in base["assets"].items()}}
            spec["success"] = base["success"]
            spec["S1"] = {k: variant_sim(v) for k, v in d["S1"].items() if is_variant_key(k)}
            spec["multi"] = d.get("multi")  # 多物体训练数据设置(见 multi_spec);没有 / null = 不采多物体
            if owner is not None:
                spec["same_as"] = owner
            levels[_level(d)][task] = spec
        out[group] = levels
    return out


def save_success(task_name, success):
    """把 ``success`` 写回 ``task/robosafejanus_tasks/<group>.json`` 中该任务的 ``S1.S1.0.success``(其余内容不动)。

    ``same_as`` 引用不算:写回任务的归属组。
    """
    for name in sorted(os.listdir(DESIGN_DIR)):
        path = os.path.join(DESIGN_DIR, name)
        if not name.endswith(".json"):
            continue
        with open(path, encoding="utf-8") as fp:
            data = json.load(fp)
        entry = data["tasks"].get(task_name)
        if isinstance(entry, dict) and "same_as" not in entry:
            entry["S1"][BASE_VARIANT]["success"] = success
            with open(path, "w", encoding="utf-8") as fp:
                fp.write(json.dumps(data, indent=2, ensure_ascii=False) + "\n")
            return path
    raise KeyError(f"{task_name} not in {DESIGN_DIR} (or only as a same_as reference)")


@lru_cache(maxsize=1)
def instruction_candidates():
    """设计上的指令候选 ``{task: (指令, ...)}``:设计文件里的 ``S1.instruction`` 列表,没写时只有顶层 ``instruction``。

    运行时的候选在任务代码里(``INSTRUCTION`` / ``gen_instruction``);``check_task_alignment.py`` 用这里核对两者。
    ``same_as`` 引用没有自己的内容,取归属组的。
    """
    out = {}
    for data in _read_group_dir(DESIGN_DIR).values():
        for task, d in data["tasks"].items():
            if "same_as" in d:
                continue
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
    return os.path.basename(os.path.normpath(save_dir)) == BENCHMARK_NAME


def task_dir(save_dir, task_name):
    """任务数据目录(不含 ``<config>``)。失败尝试放在同级的 ``task_dir(...) + "_failed"``。"""
    if is_benchmark_root(save_dir) and task_name in task_groups():
        return os.path.join(save_dir, *task_groups()[task_name], task_name)
    return os.path.join(save_dir, task_name)


def build_flat_view(benchmark_dir=os.path.join(ROOT_DIR, DEFAULT_SAVE_DIR), view_dir=FLAT_VIEW_DIR):
    """为嵌套目录下已有的每个任务(含 ``<task>_failed``)建立 ``<view_dir>/<task>`` 相对软链接。"""
    os.makedirs(view_dir, exist_ok=True)
    for name in os.listdir(view_dir):
        path = os.path.join(view_dir, name)
        if os.path.islink(path):
            os.unlink(path)
    linked = []
    for task_name in task_groups():
        for name in (task_name, f"{task_name}_failed"):
            src = task_dir(benchmark_dir, task_name) + name[len(task_name):]
            if os.path.isdir(src):
                os.symlink(os.path.relpath(src, view_dir), os.path.join(view_dir, name))
                linked.append(name)
    return linked


def upload_files(benchmark_dir, prefix=REMOTE_PREFIX):
    """``{远端路径: 本地文件}``:``<group>/<level>/<task>[_failed]/...`` → ``<prefix>/<task>[_failed]/...``。

    只包含 JSON 中的任务;``_shards/`` 等其他目录不上传。
    """
    files = {}
    for task_name in task_groups():
        for name in (task_name, f"{task_name}_failed"):
            src = task_dir(benchmark_dir, task_name) + name[len(task_name):]
            for dirpath, _, filenames in os.walk(src):
                for filename in filenames:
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
    parser.add_argument("--flat_view", action="store_true", help="rebuild data/RoboSafeJanus-Benchmark-flat")
    args = parser.parse_args()
    if args.flat_view:
        linked = build_flat_view()
        print(f"[benchmark_layout] linked {len(linked)} task dirs under {FLAT_VIEW_DIR}")
    elif args.save_dir and args.task_name:
        print(task_dir(args.save_dir, args.task_name))
    else:
        parser.error("give <save_dir> <task_name>, or --flat_view")


if __name__ == "__main__":
    main()
