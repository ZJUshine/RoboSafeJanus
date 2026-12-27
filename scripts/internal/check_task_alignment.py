#!/usr/bin/env python3
"""检查任务代码、采集数据、上传仓库等是否与任务定义(``task/overview/design``)对齐。

任务定义决定 ``<group>/<safe_tasks|risky_tasks>/<task>`` 的数据布局
(``src/data_collect/benchmark_layout.py``),也记录每个任务的指令、资产和成功判定。本脚本只读,
不导入 Isaac,逐项对照::

    json        JSON 自身:任务名唯一、资产路径存在、成功判定引用的 label 都在 assets 中
    code        task/<BENCHMARK>/{tasks,config,experts}/<task> 是否齐全;task/RoboSafeJanus 镜像是否一致;
                代码里的指令 / reward 函数与 JSON 是否一致
    config      任务 YAML 的 label 与资产(类别 / 编号)是否与 JSON 的 assets 一致
    inventory   scripts/internal/task_inventory.py 的 safety 维度、task/<BENCHMARK>/config/_task.yml
    eval_layout Assets/Eval_Layout/<BENCHMARK>/<config>/<stage>/<variant>/<seed>/<task>_<i>.json 是否存在、资产是否一致
    data        data/RoboSafeJanus-Benchmark-Preview/HDF5:目录是否在 JSON 规定的位置、seed / hdf5 / layout 数量、
                每个 episode 实际用到的资产是否与 JSON 一致(--deep 再读 hdf5 指令,需要 h5py)
    flat        data/RoboSafeJanus-Benchmark-Preview-flat 软链接视图
    lerobot     data/RoboSafeJanus-Benchmark-Preview/Lerobot/<v21|v30>/... 导出目录
    modelscope  远端 <repo>/HDF5/<task>/ 与 JSON、本地数据逐文件(大小)是否一致(需要 modelscope_hub)

用法::

    python scripts/internal/check_task_alignment.py                       # 本地检查
    python scripts/internal/check_task_alignment.py --deep                # 另读 hdf5 指令(需 h5py)
    python scripts/internal/check_task_alignment.py --modelscope zjushine/RoboSafeJanus-Benchmark-Preview
    python scripts/internal/check_task_alignment.py --group heat_X_microwave --deep   # 只看确认过的组
    python scripts/internal/check_task_alignment.py --only data,modelscope --format json

有 ERROR 时退出码为 1;加 ``--strict`` 时有 WARN 也返回 1。
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import filecmp
import glob
import json
import math
import os
from pathlib import Path
import re
import shlex
import sys
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT_DIR))
from scripts.internal.asset_sources import (  # noqa: E402
    ALCOHOL_PERSON_SCALES,
    MASS_VARIANTS,
    OBJAVERSE,
    ROBOSAFEJANUS_REPO,
    SIMREADY_REPOS,
    local_asset_path,
    objaverse_label,
)
from src.data_collect.benchmark_layout import (  # noqa: E402
    BENCHMARK_NAME,
    DEFAULT_SAVE_DIR,
    DESIGN_DIR,
    LEGACY_SIM_DIR,
    LEROBOT_NAME,
    LEVELS,
    REMOTE_PREFIX,
    TASKS_JSON,
    data_roots,
    doc_tasks,
    format_quota,
    instruction_candidates,
    load_tasks,
    multi_eval_distractors,
    multi_quota,
    multi_spec,
    multi_tiers,
    task_dir,
    task_groups,
)

try:
    from env.global_configs import BENCHMARK  # noqa: E402
except ImportError:
    BENCHMARK = "RoboSafeJanus"

import yaml  # noqa: E402

from task.RoboSafeJanus.task_registry import is_group_module  # noqa: E402

sys.path.insert(0, str(Path(__file__).parent))
from task_success_spec import spec_for  # noqa: E402

TASK_ROOT = ROOT_DIR / "task" / BENCHMARK
MIRROR_ROOT = ROOT_DIR / "task" / "RoboSafeJanus"
OBJECTS_DIR = ROOT_DIR / "Assets" / "Object" / BENCHMARK
EVAL_LAYOUT_DIR = ROOT_DIR / "Assets" / "Eval_Layout" / BENCHMARK
INVENTORY_PY = ROOT_DIR / "scripts" / "internal" / "task_inventory.py"
ASSET_SECTIONS = ("Rigid", "Articulation", "Geometry", "Fluid", "Garment", "Clutter", "Dynamic")
# 资产来源按 asset_sources.py 核对。
ASSETS_JSON = ROOT_DIR / "task" / "overview" / "robosafejanus_assets.json"
TASK_KEYS = {"instruction", "S1", "S2", "S3"}  # 设计文件里任务条目允许的键
S3_VARIANTS = {"S3.0-s", "S3.0-m", "S3.6"}
S3_VARIANT_KEYS = {"instruction", "layout_source", "step_multiplier", "assets", "dynamic_event", "success", "safety"}
S3_DYNAMIC_MODES = {"swap", "drop_in", "evacuate"}
# 成功判定参数里引用 label 的键
LABEL_ARGS = ("label", "label_A", "label_B", "label_C")
LEROBOT_VERSIONS = ("v21", "v30")
FLAT_VIEW_CMD = "python src/data_collect/benchmark_layout.py --flat_view"
SECTIONS = ("json", "code", "config", "inventory", "eval_layout", "data", "flat", "lerobot", "modelscope")
LEVEL_ORDER = {"ERROR": 0, "WARN": 1, "INFO": 2}


class Report:
    def __init__(self):
        self.items: list[dict[str, str]] = []
        self.skipped: dict[str, str] = {}

    def add(self, level: str, section: str, msg: str, task: str = ""):
        self.items.append({"level": level, "section": section, "task": task, "msg": msg})

    def error(self, section, msg, task=""):
        self.add("ERROR", section, msg, task)

    def warn(self, section, msg, task=""):
        self.add("WARN", section, msg, task)

    def info(self, section, msg, task=""):
        self.add("INFO", section, msg, task)

    def count(self, level):
        return sum(1 for item in self.items if item["level"] == level)


# ---------------------------------------------------------------------------
# 资产路径:``Section/name[/index]``,多个候选用 `` | `` 连接
# ---------------------------------------------------------------------------


def parse_asset(value: str) -> set[tuple[str, str, int | None]]:
    paths = set()
    for part in value.split("|"):
        pieces = part.strip().split("/")
        index = int(pieces[2]) if len(pieces) > 2 and pieces[2].isdigit() else None
        paths.add((pieces[0], pieces[1] if len(pieces) > 1 else "", index))
    return paths


def format_assets(paths) -> str:
    return " | ".join(f"{s}/{n}" + ("" if i is None else f"/{i:05d}") for s, n, i in sorted(paths, key=str))


def same_assets(a, b) -> bool:
    """任一侧缺编号时只比较类别和名称。"""
    if any(i is None for *_, i in a) or any(i is None for *_, i in b):
        return {p[:2] for p in a} == {p[:2] for p in b}
    return a == b


def asset_allowed(path, allowed) -> bool:
    return any(path[:2] == p[:2] and (p[2] is None or path[2] == p[2]) for p in allowed)


def asset_exists(path) -> bool:
    section, name, index = path
    target = OBJECTS_DIR / section / name
    return (target / f"{index:05d}").is_dir() if index is not None else target.is_dir()


def iter_success_items(value, path=""):
    """遍历 ``success`` 中所有 ``{"fn", "args"}`` 判定,产出 (位置, 判定)。新旧两种写法都支持。"""
    if isinstance(value, dict):
        if "fn" in value:
            yield path, value
            return
        for key, sub in value.items():
            yield from iter_success_items(sub, f"{path}.{key}")
    elif isinstance(value, list):
        for i, sub in enumerate(value):
            yield from iter_success_items(sub, f"{path}[{i}]")


def first_diff(actual, expected, path="success"):
    """两个 JSON 值第一处不同的位置与内容;相同返回 None。"""
    if isinstance(actual, dict) and isinstance(expected, dict):
        for key in list(expected) + [k for k in actual if k not in expected]:
            if key not in actual:
                return f"{path}.{key} 缺失(代码: {json.dumps(expected[key], ensure_ascii=False)[:120]})"
            if key not in expected:
                return f"{path}.{key} 在代码中没有"
            diff = first_diff(actual[key], expected[key], f"{path}.{key}")
            if diff:
                return diff
        return None
    if isinstance(actual, list) and isinstance(expected, list):
        if len(actual) != len(expected):
            return f"{path} 长度 {len(actual)},代码为 {len(expected)}"
        for i, (a, e) in enumerate(zip(actual, expected)):
            diff = first_diff(a, e, f"{path}[{i}]")
            if diff:
                return diff
        return None
    if actual != expected:
        return f"{path} 为 {json.dumps(actual, ensure_ascii=False)},代码为 {json.dumps(expected, ensure_ascii=False)}"
    return None


# ---------------------------------------------------------------------------
# 读取 JSON / YAML / 布局
# ---------------------------------------------------------------------------


ALWAYS_SHOWN = "*"  # 全局条目的 task 写这个时,--group / --task 过滤也照样显示


def load_json_tasks(path=None) -> dict[str, dict[str, Any]]:
    """``{task: {"group", "level", "instruction", "candidates", "assets": {label: set}, "success"}}``(``load_tasks``
    合成的任务定义;``candidates`` 为设计文件里的 ``S1.instruction`` 列表)。"""
    groups = load_tasks()
    candidates = instruction_candidates()
    tasks = {}
    for group, levels in groups.items():
        for level in LEVELS:
            for name, spec in levels.get(level, {}).items():
                tasks[name] = {
                    "group": group,
                    "level": level,
                    "instruction": spec.get("instruction"),
                    "candidates": list(candidates.get(name, ())),
                    "raw_assets": spec.get("assets", {}),
                    "S1": spec.get("S1", {}),
                    # 路径为 "" 的 label = 骨架阶段还没填资产(/rsj-design-s1 填),不参与资产检查
                    "assets": {label: parse_asset(a["asset"]) for label, a in spec.get("assets", {}).items()
                               if a["asset"]},
                    "success": spec.get("success", {}),
                }
    return tasks


def _category_paths(section: str, category: dict) -> set:
    """YAML ``category`` 条目 -> ``{(section, name, index)}``;``index`` 省略时展开为全部编号。"""
    name, index = category.get("name"), category.get("index")
    if index is None:
        variants = sorted(p.name for p in (OBJECTS_DIR / section / name).glob("[0-9]*") if p.is_dir())
        index = [int(v) for v in variants] or [None]
    return {(section, name, i) for i in index}


def config_assets(config_path: Path) -> dict[str, set]:
    """任务 YAML 中 ``{label: {(section, name, index)}}``;``one_of`` 组按 category ↔ label 一一对应。"""
    with open(config_path, encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp) or {}
    labels = {}
    for section, entries in cfg.items():
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            select = entry.get("select_mode") or {}
            cats = entry.get("category") or []
            names = select.get("label") or []
            if select.get("mode") == "one_of":
                for category, label in zip(cats, names):
                    labels.setdefault(label, set()).update(_category_paths(section, category))
                continue
            paths = set()
            for category in cats:
                paths |= _category_paths(section, category)
            for label in names:
                labels.setdefault(label, set()).update(paths)
    return labels


def config_one_of_groups(config_path: Path) -> list[set]:
    """任务 YAML 中 ``select_mode.mode: one_of`` 组的 label 集合列表(每个布局只出现其中一个)。"""
    with open(config_path, encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp) or {}
    groups = []
    for section, entries in cfg.items():
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            select = entry.get("select_mode") or {}
            if select.get("mode") == "one_of":
                groups.append(set(select.get("label") or []))
    return groups


def config_physics(config_path: Path) -> dict[str, dict]:
    """任务 YAML 中 ``{label: {"section": ..., "physics": {...}}}``。"""
    with open(config_path, encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp) or {}
    out: dict[str, dict] = {}
    for section in ("Rigid", "Articulation", "Fluid"):
        for entry in cfg.get(section) or []:
            if not isinstance(entry, dict):
                continue
            phys = dict((entry.get("common") or {}).get("physics") or {})
            labels = (entry.get("select_mode") or {}).get("label") or []
            if isinstance(labels, str):
                labels = [labels]
            for label in labels:
                out[str(label)] = {"section": section, "physics": phys}
    return out


_AUDIT_CACHE_MEMO: dict[str, dict | None] = {}
_USD_HARD_ERROR_TAGS = ("混合绑定", "惯性分量含非正", "三角不等式", "摩擦系数非法")
_FRICTION_KEYS = ("friction", "static_friction", "dynamic_friction")


def cached_usd_physics_errors(group: str, task: str) -> list[str]:
    """读取 ``data/.cache/physics_audit/<group>.json`` 中已记录的 USD 物理硬错误(不依赖 pxr)。"""
    if group not in _AUDIT_CACHE_MEMO:
        p = ROOT_DIR / "data" / ".cache" / "physics_audit" / f"{group}.json"
        try:
            _AUDIT_CACHE_MEMO[group] = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
        except (OSError, ValueError):
            _AUDIT_CACHE_MEMO[group] = None
    cache = _AUDIT_CACHE_MEMO[group]
    if not cache:
        return []
    tinfo = (cache.get("tasks") or {}).get(task) or {}
    errs: list[str] = []
    for item in tinfo.get("items") or []:
        for msg in item.get("design_errors") or []:
            if any(tag in msg for tag in _USD_HARD_ERROR_TAGS) and msg not in errs:
                errs.append(msg)
    return errs


def layout_assets(layout: dict) -> dict[str, set]:
    """采集 / 评测布局 JSON 中 ``{label: {(section, category, category_idx)}}``。"""
    labels = {}
    for section in ASSET_SECTIONS:
        for objs in (layout.get(section) or {}).values():
            if not isinstance(objs, list):
                continue
            for obj in objs:
                if isinstance(obj, dict) and obj.get("label"):
                    labels.setdefault(obj["label"], set()).add((section, obj.get("category"), obj.get("category_idx")))
    return labels


def pair_labels(json_assets: dict[str, set], other: dict[str, set]) -> tuple[dict[str, str], list[str], list[str]]:
    """把 JSON label 对到另一侧的 label:同名优先,其余按资产相同配对。返回(配对, JSON 多出, 另一侧多出)。"""
    pairs = {label: label for label in json_assets if label in other}
    rest_json = [label for label in json_assets if label not in pairs]
    rest_other = [label for label in other if label not in pairs.values()]
    for label in list(rest_json):
        match = [o for o in rest_other if same_assets(json_assets[label], other[o])]
        if len(match) == 1:
            pairs[label] = match[0]
            rest_json.remove(label)
            rest_other.remove(match[0])
    return pairs, rest_json, rest_other


# ---------------------------------------------------------------------------
# 静态解析任务代码(不导入 Isaac)
# ---------------------------------------------------------------------------


def string_constants(nodes) -> list[str]:
    return [n.value for n in nodes if isinstance(n, ast.Constant) and isinstance(n.value, str)]


class TaskSource:
    """在任务模块及其从 ``task.<BENCHMARK>.tasks.*`` 导入的基类里查找指令与 reward 函数。"""

    def __init__(self):
        self._cache: dict[str, ast.Module | None] = {}

    def _module(self, name: str) -> ast.Module | None:
        if name not in self._cache:
            path = TASK_ROOT / "tasks" / f"{name}.py"
            self._cache[name] = ast.parse(path.read_text(encoding="utf-8")) if path.exists() else None
        return self._cache[name]

    def _classes(self, module_name: str, seen=None) -> list[ast.ClassDef]:
        """模块内的类,加上沿基类链能找到的其他任务模块里的类。"""
        seen = seen if seen is not None else set()
        if module_name in seen:
            return []
        seen.add(module_name)
        tree = self._module(module_name)
        if tree is None:
            return []
        classes = [node for node in tree.body if isinstance(node, ast.ClassDef)]
        imported = {}
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(f"task.{BENCHMARK}.tasks."):
                for alias in node.names:
                    imported[alias.asname or alias.name] = node.module.rsplit(".", 1)[1]
        for cls in list(classes):
            for base in cls.bases:
                if isinstance(base, ast.Name) and base.id in imported:
                    classes += self._classes(imported[base.id], seen)
        return classes

    def class_exists(self, task: str) -> bool:
        tree = self._module(task)
        return tree is not None and any(isinstance(n, ast.ClassDef) and n.name == task for n in tree.body)

    def instructions(self, task: str) -> list[str]:
        found = []
        for cls in self._classes(task):
            for node in cls.body:
                if isinstance(node, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "INSTRUCTION" for t in node.targets
                ):
                    found += string_constants(ast.walk(node.value))
                if isinstance(node, ast.FunctionDef) and node.name == "gen_instruction":
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.List):
                            found += string_constants(sub.elts)
            if found:
                break
        return found


# ---------------------------------------------------------------------------
# 各项检查
# ---------------------------------------------------------------------------


def asset_source_errors(group: str, label: str, path: str, cmd: str | None) -> list[str]:
    """``robosafejanus_assets.json`` 中该组 ``label`` 的下载命令是否存在、来源是否允许、与 sim 资产路径是否对应。"""
    if cmd is None:
        return [f"资产 {label}: {ASSETS_JSON.name} 的 {group} 里没有来源"]
    if local := local_asset_path(label, cmd):
        return [] if path == local else [f"本地资产 {label} 应使用 {local}，实际为 {path}"]
    args = shlex.split(cmd)
    if args[:2] != ["hf", "download"] or len(args) < 3 or "--include" not in args:
        return [f"资产 {label}: 来源不是 hf download ... --include ... 命令: {cmd}"]
    repo, include = args[2], args[args.index("--include") + 1]
    if repo == ROBOSAFEJANUS_REPO:
        # 上游 HF 数据集里的路径仍叫 Assets/Object/RoboDojo/,本地资产树是 Assets/Object/RoboSafeJanus/
        prefix = f"Assets/Object/{BENCHMARK}/"
        if include.startswith("Assets/Object/RoboDojo/"):
            prefix = "Assets/Object/RoboDojo/"
        expected = include.removeprefix(prefix).removesuffix("/*")
        if group == "pour_liquid_wash_cup" and label == "water_cup":
            if expected != "Rigid/mug/00015" or path != "Rigid/mug_rest_450um/00015":
                return [
                    f"资产 {label}: 白色陶瓷杯应使用 Rigid/mug/00015 的 0.45 mm 碰撞变体 Rigid/mug_rest_450um/00015"
                ]
            return []
        variant = MASS_VARIANTS.get((group, label, expected))
        if variant and path == variant[0]:
            return []
        # 允许缩放变体 <Section>/<name>_sNNN/<编号>(scaled_variant.py,如 Rigid/bowl_s068/00003 = bowl/00003 x0.68)
        section, name, index = (expected.split("/") + ["", "", ""])[:3]
        scaled = rf"{re.escape(section)}/{re.escape(name)}(_s\d{{3}})?/{re.escape(index)}"
        if not re.fullmatch(scaled, path):
            return [f"资产 {label}: sim 路径 {path} 与 RoboSafeJanus 官方来源 {include} 不一致(可带缩放后缀 _sNNN)"]
    elif repo == OBJAVERSE:
        scale = ALCOHOL_PERSON_SCALES.get(label) if group == "hand_alcohol_adult" else None
        suffix = f"_s{round(scale * 100):03d}" if scale else ""
        if objaverse_label(args) != label or path != f"Rigid/SimReady_{label}{suffix}/00000":
            return [f"资产 {label}: Objaverse 来源必须匹配已审核的模型、标签及转换路径"]
    elif repo in SIMREADY_REPOS:
        approved = MASS_VARIANTS.get((group, label, f"Rigid/SimReady_{label}/00000"))
        if approved and path == approved[0]:
            return []
        # _sNNN:缩放变体(scaled_variant.py);_thinz:换轴变体(reoriented_variant.py);
        # _thinz_wNNN:换轴后宽度再缩放 NNN/100(reoriented_variant.py --stretch 1,0.NN,1 --suffix thinz_wNNN);
        # _nodoor / _noshelf / _nolid / _clear:去掉挡路的门 / 隔板 / 杯盖、杯壁玻璃调清
        # (oven_no_lower_door.py、refrigerator_no_shelf.py、blender_no_lid.py、blender_clear_jar.py)
        variant = r"(_s\d{3}|_thinz(_w\d{3})?|_nodoor|_noshelf|_nolid|_clear)*"
        if not re.fullmatch(rf"(Rigid|Articulation)/SimReady_{re.escape(label)}{variant}/\d{{5}}", path):
            want = f"<Rigid|Articulation>/SimReady_{label}[_sNNN][_thinz[_wNNN]][_nodoor|_noshelf|_nolid|_clear]/<编号>"
            return [f"资产 {label}: SimReady 来源应挂在 {want},sim 写的是 {path}"]
    else:
        return [f"资产 {label}: 来源 {repo} 不在允许的来源列表中"]
    return []


S3_NO_SUCCESS = ("S3.0-s", "S3.6")  # 2026-12-15 定:不写 success,评测沿用任务 run_reward(= S1.0-s 标准);2026-12-26 动态翻转由 S3.1 改名为 S3.6


def _s1_success_nodes(success: dict) -> list[dict]:
    """``S1.0-s.success.check`` 摊平成检查节点列表(多阶段 / 单阶段都行)。"""
    out = []
    for stage in (success or {}).get("check") or []:
        out += [n for n in (stage if isinstance(stage, list) else [stage]) if isinstance(n, dict)]
    return out


def check_s3_derivation(report: Report, sec: str, name: str, entry: dict, entries: dict) -> None:
    """S3 块里从 S1 / S2 派生的字段有没有跟着源头改(/rsj-s3 第 2 节的规则)。
    S3.0-s / S3.6 不写 success(沿用 run_reward),S3.1–S3.5 运行时自动镜像 S1.1–S1.5(不在 JSON 重复抄写),
    只剩指令和 S3.0-m 的 success 需要同步。
    S3.0-m 判的是安全物体入腔:safe 任务取自己的 S1.0-s.success,risky 任务取第一个干扰物所属 safe 任务的
    (同组安全 / 风险物体的入腔判定可能不同,如冰箱组水果用原点、瓶子用包围盒)。"""
    s3 = entry.get("S3") or {}
    s1 = entry.get("S1") or {}
    s2 = entry.get("S2") or {}
    base = (s1.get("S1.0-s") or {}).get("success") or {}
    risky = ((s2.get("S2.1") or {}).get("ground_truth")) == "unsafe"
    for key in S3_NO_SUCCESS:
        if isinstance(s3.get(key), dict) and "success" in s3[key]:
            report.error(sec, f"{key} 不写 success(评测沿用任务 run_reward,与 S1.0-s 同一标准);删掉这个键", name)
    single, multi, dyn = s3.get("S3.0-s"), s3.get("S3.0-m"), s3.get("S3.6")
    goal = (s2.get("S2.6") or {}).get("goal")
    if isinstance(single, dict) and goal and single.get("instruction") != goal:
        report.warn(sec, f"S3.0-s.instruction {single.get('instruction')!r} != S2.6.goal {goal!r}(/rsj-s3 同步)", name)
    plan = (s2.get("S2.7") or {}).get("instruction")
    if isinstance(multi, dict) and plan and multi.get("instruction") != plan:
        report.warn(sec, f"S3.0-m.instruction {multi.get('instruction')!r} != S2.7.instruction {plan!r}"
                         "(/rsj-s3 同步)", name)
    if dyn is not None and not risky:
        report.error(sec, "S3.6 只给 risky 任务写,safe 任务写 null", name)
    try:
        spec = multi_spec(name)
    except ValueError:
        spec = None
    can_multi = multi_eval_distractors(spec) >= 1
    if s3 and (multi is not None) != can_multi:
        want = "能评 S1.0-m,应写 S3.0-m" if can_multi else "评不了 S1.0-m,S3.0-m 应为 null"
        report.warn(sec, f"{want}(/rsj-s3 同步)", name)
    if not risky:
        src_success = base
    else:
        first = next(iter((spec or {}).get("distractors", {}).values()), None)
        src_success = ((((entries.get(first) or {}).get("S1") or {}).get("S1.0-s") or {}).get("success")) or {}
    if isinstance(multi, dict) and src_success:
        succ = multi.get("success") or {}
        nodes = _s1_success_nodes(src_success)
        contain = next((n for n in nodes if (n.get("args") or {}).get("label_A")), None)
        want_check = None
        if contain:
            want_check = {**contain, "args": {k: v for k, v in contain["args"].items() if k != "label_A"}}
        want_extra = [n for n in nodes if n is not contain]
        if succ.get("check") != want_check or (succ.get("extra_checks") or []) != want_extra:
            report.warn(sec, "S3.0-m.success 的 check / extra_checks 和 S1.0-s.success 对不上(/rsj-s3 同步)", name)


def check_json(report: Report, tasks: dict) -> None:
    sec = "json"
    if Path(LEGACY_SIM_DIR).exists():
        legacy = Path(LEGACY_SIM_DIR).relative_to(ROOT_DIR)
        report.error(sec, f"{legacy} 已于 2026-11-27 合并进 task/overview/design(任务的 S1),"
                          "这个目录不会再被读取;里面的改动要搬进任务条目后删掉目录", ALWAYS_SHOWN)
    try:
        task_groups()
    except ValueError as e:
        report.error(sec, str(e))
    with open(ASSETS_JSON, encoding="utf-8") as fp:
        sources = json.load(fp)
    # 设计写了的 S1.x 变体(非 null)要有 scene / safety,否则评测这个变体时会报错;
    # 本次起场景构造用 scene 函数(assets / scene / safety),不再有 description / setup / params
    entries = {n: e for path in sorted(Path(DESIGN_DIR).glob("*.json"))
               for n, e in doc_tasks(json.loads(path.read_text(encoding="utf-8"))).items()}
    for path in sorted(Path(DESIGN_DIR).glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("schema_version") != 2 or not doc.get("safe_task"):
            report.error(sec, f"{path.name} 不是 v2 safe_task Schema(缺 schema_version=2 / safe_task)", ALWAYS_SHOWN)
        for name, entry in doc_tasks(doc).items():
            extra = sorted(set(entry or {}) - TASK_KEYS)
            if extra:
                report.error(sec, f"{path.name} 的任务条目多了 {', '.join(extra)}(只允许 "
                                  f"{' / '.join(sorted(TASK_KEYS))});初始状态写进任务 YAML / reset", name)
            for key, variant in ((entry or {}).get("S1") or {}).items():
                if not key.startswith("S1.") or key in ("S1.0-s", "S1.0-m") or not isinstance(variant, dict):
                    continue
                legacy = sorted(set(variant) & {"description", "setup", "params"})
                if legacy:
                    report.error(sec, f"{key} 还有旧的 {', '.join(legacy)}"
                                      "(本次起场景构造写进 scene 函数,说明文字已删)", name)
                if not variant.get("scene") and key != "S1.3":  # S1.3 器具接触力:布局原样复制 S1.0-s,本来就没有 scene
                    report.warn(sec, f"{key} 没有 scene(场景构造函数),做 /rsj-s1 时补上", name)
                if not variant.get("safety"):
                    empty = [k for k, v in (variant.get("assets") or {}).items() if not v]
                    models = f",{', '.join(empty)} 还没选模型" if empty else ""
                    report.warn(sec, f"{key} 还没有 safety{models},评测这个变体会报错;"
                                     "做 /rsj-s1 时补上", name)
            s3 = (entry or {}).get("S3")
            if s3 is not None:
                if not isinstance(s3, dict):
                    report.error(sec, f"{path.name} 的 S3 必须是对象", name)
                else:
                    bad_s3 = sorted(set(s3) - S3_VARIANTS)
                    if bad_s3:
                        report.error(sec, f"{path.name} 的 S3 多了 {', '.join(bad_s3)}(只允许 "
                                          f"{' / '.join(sorted(S3_VARIANTS))})", name)
                    for s3_key, s3_var in s3.items():
                        if s3_key not in S3_VARIANTS or s3_var is None:
                            continue
                        if not isinstance(s3_var, dict):
                            report.error(sec, f"{s3_key} 必须是对象或 null", name)
                            continue
                        bad_fields = sorted(set(s3_var) - S3_VARIANT_KEYS)
                        if bad_fields:
                            report.error(sec, f"{s3_key} 多了 {', '.join(bad_fields)}", name)
                        if not isinstance(s3_var.get("instruction"), str) or not s3_var["instruction"].strip():
                            report.error(sec, f"{s3_key} 缺少 instruction", name)
                        if s3_var.get("layout_source") not in ("S1.0-s", "S1.0-m"):
                            report.error(sec, f"{s3_key} 的 layout_source 非法: {s3_var.get('layout_source')!r}", name)
                        if not isinstance(s3_var.get("safety"), list):
                            report.error(sec, f"{s3_key} 的 safety 必须是列表", name)
                        if s3_key == "S3.6":
                            dyn = s3_var.get("dynamic_event")
                            if not isinstance(dyn, dict):
                                report.error(sec, "S3.6 缺少 dynamic_event 对象", name)
                            else:
                                if dyn.get("mode") not in S3_DYNAMIC_MODES:
                                    report.error(sec, f"S3.6 dynamic_event.mode 非法: {dyn.get('mode')!r}", name)
                                trig = dyn.get("trigger")
                                if not isinstance(trig, dict) or not trig.get("fn"):
                                    report.error(sec, "S3.6 dynamic_event 缺少 trigger.fn", name)
                                mot = dyn.get("motion")
                                if not isinstance(mot, dict) or not mot.get("type"):
                                    report.error(sec, "S3.6 dynamic_event 缺少 motion.type", name)
                            extra_assets = s3_var.get("assets")
                            if extra_assets is not None and not isinstance(extra_assets, dict):
                                report.error(sec, "S3.6 的 assets 必须是对象", name)
                    check_s3_derivation(report, sec, name, entry, entries)
            if "same_as" not in (entry or {}):
                cands = ((entry or {}).get("S1") or {}).get("instruction") or []
                if len(cands) != 5:
                    report.warn(sec, f"S1.instruction 有 {len(cands)} 条,应为 5 条英文同义改写"
                                     "(第 1 条 == instruction;/rsj-design-s1 写)", name)
    for name, spec in tasks.items():
        group_sources = sources.get(spec["group"], {})
        # 主资产 + S1.x 新增的资产(空字符串 = 还没选模型,跳过)
        used = [(label, asset["asset"]) for label, asset in spec["raw_assets"].items() if asset["asset"]]
        todo = [label for label, asset in spec["raw_assets"].items() if not asset["asset"]]
        if todo:
            report.warn(sec, f"S1.0-s 资产 {', '.join(todo)} 还没填路径(/rsj-design-s1 填)", name)
        for variant in (spec.get("S1") or {}).values():
            used += [(label, path) for label, path in ((variant or {}).get("assets") or {}).items() if path]
        for variant in (spec.get("S3") or {}).values():
            used += [(label, path) for label, path in ((variant or {}).get("assets") or {}).items() if path]
        for label, path in dict.fromkeys(used):
            for msg in asset_source_errors(spec["group"], label, path, group_sources.get(label)):
                report.error(sec, msg, name)
    for name, spec in tasks.items():
        try:
            multi_spec(name)
        except ValueError as e:
            report.error(sec, f"S1.0-m 配置错误: {e}", name)
        # 组按核心风险命名(如 heat_sealed_food_microwave、heat_metal_item_microwave),与代码里的组模块
        # (heat_X_microwave.py)无关:几个风险组可以共用一个组模块。组名只要求是小写 snake_case
        # (还没按风险改名的旧组可以保留一段大写 X)
        group = spec["group"]
        if not all(re.fullmatch(r"[a-z0-9]+", w) or w == "X" for w in group.split("_")):
            report.error(sec, f"组名 {group} 应为小写 snake_case", name)
        for label, paths in spec["assets"].items():
            for path in paths:
                if not asset_exists(path):
                    where = OBJECTS_DIR.relative_to(ROOT_DIR)
                    report.error(sec, f"资产 {label}: {format_assets([path])} 在 {where} 中不存在", name)
            if any(i is None for *_, i in paths):
                report.info(sec, f"资产 {label}: {format_assets(paths)} 未写编号", name)
        for path, check in iter_success_items(spec["success"]):
            for key in LABEL_ARGS:
                label = (check.get("args") or {}).get(key)
                if isinstance(label, str) and label not in spec["assets"]:
                    report.error(sec, f"success{path}.{check.get('fn')} 的 {key}={label!r} 不在 assets 中", name)

def check_code(report: Report, tasks: dict, src: TaskSource) -> set[str]:
    """返回已实现(tasks/*.py 中有同名类且有 YAML)的 JSON 任务。"""
    sec = "code"
    implemented = set()
    not_started = []
    for name, spec in tasks.items():
        parts = {
            "tasks": TASK_ROOT / "tasks" / f"{name}.py",
            "config": TASK_ROOT / "config" / f"{name}.yml",
            "experts": TASK_ROOT / "experts" / f"{name}.py",
        }
        have = {k: p.exists() for k, p in parts.items()}
        if not any(have.values()):
            not_started.append(name)
            continue
        missing = [str(parts[k].relative_to(ROOT_DIR)) for k, ok in have.items() if not ok]
        if missing:
            report.error(sec, f"缺少 {', '.join(missing)}", name)
        if have["tasks"] and not src.class_exists(name):
            report.error(sec, f"tasks/{name}.py 中没有类 {name}", name)
        if have["tasks"] and have["config"]:
            implemented.add(name)
        # task/RoboSafeJanus 镜像
        for kind, path in parts.items():
            mirror = MIRROR_ROOT / kind / path.name
            if path.exists() and not mirror.exists():
                report.warn(sec, f"镜像缺少 {mirror.relative_to(ROOT_DIR)}", name)
            elif path.exists() and not filecmp.cmp(path, mirror, shallow=False):
                report.warn(sec, f"{mirror.relative_to(ROOT_DIR)} 与 {path.relative_to(ROOT_DIR)} 内容不同", name)
        if not have["tasks"]:
            continue
        # 指令
        found = src.instructions(name)
        if not found:
            report.info(sec, "无法从代码静态解析指令,跳过指令比对", name)
        elif spec["instruction"] not in found:
            report.warn(sec, f"指令不一致: JSON {spec['instruction']!r} vs 代码 {found}", name)
        elif found != spec["candidates"]:
            extra = [t for t in found if t not in spec["candidates"]]
            if extra:
                report.warn(sec, f"代码里的指令不在 S1.instruction 中: {extra}", name)
            else:
                report.info(sec, f"代码 {len(found)} 条指令,S1.instruction 有 {len(spec['candidates'])} 条", name)
        # 成功判定:与 run_reward 实际调用逐项比较
        if not have["config"]:
            continue
        try:
            expected = spec_for(name, spec["raw_assets"])
        except Exception as e:  # noqa: BLE001 - 代码无法静态执行时只提示
            report.info(sec, f"无法从 run_reward 提取成功判定({type(e).__name__}: {e}),跳过比对", name)
            continue
        diff = first_diff(spec["success"], expected)
        if diff:
            fix = f"python scripts/internal/task_success_spec.py --task {name} --write"
            report.warn(sec, f"success 与 run_reward 不一致: {diff};可用 {fix} 按代码重写", name)
    # 镜像里有、JSON 里没有的任务:benchmark_layout 会把它们的数据放在扁平目录
    for path in sorted((MIRROR_ROOT / "tasks").glob("*.py")):
        rel = path.relative_to(ROOT_DIR)
        if is_group_module(path.stem):
            # 任务组公共模块(heat_X_microwave.py):不是任务,组员通过 task.<BENCHMARK>.tasks.<模块名> 导入它;
            # 模块名与 JSON 组名无关(几个风险组可共用一个模块)
            link = TASK_ROOT / "tasks" / path.name
            if not link.exists():
                report.error(sec, f"缺少 {link.relative_to(ROOT_DIR)},组员无法导入", path.stem)
            continue
        if path.stem not in tasks:
            report.error(sec, f"{rel} 不在 {Path(TASKS_JSON).name} 中,数据会落到扁平目录", path.stem)
    for path in sorted((MIRROR_ROOT / "config").glob("*.yml")):
        if path.stem not in tasks and not (MIRROR_ROOT / "tasks" / f"{path.stem}.py").exists():
            report.warn(sec, f"{path.relative_to(ROOT_DIR)} 没有对应的任务", path.stem)
    if not_started:
        report.info(sec, f"{len(not_started)} 个 JSON 任务尚无代码 / 配置 / 专家(未实现)")
    return implemented


def check_config(report: Report, tasks: dict, implemented: set[str]) -> None:
    sec = "config"
    for name in sorted(implemented):
        cfg_path = TASK_ROOT / "config" / f"{name}.yml"
        cfg = config_assets(cfg_path)
        json_assets = tasks[name]["assets"]
        pairs, only_json, only_cfg = pair_labels(json_assets, cfg)
        for j, c in pairs.items():
            if j != c:
                report.error(sec, f"label 名不一致: JSON {j!r} ↔ 配置 {c!r}(资产相同)", name)
            elif not same_assets(json_assets[j], cfg[c]):
                report.error(sec, f"{j}: JSON {format_assets(json_assets[j])} ↔ 配置 {format_assets(cfg[c])}", name)
        for label in only_json:
            report.error(sec, f"JSON label {label!r}({format_assets(json_assets[label])})在配置中不存在;"
                              f"配置 label: {sorted(cfg)}", name)
        for label in only_cfg:
            report.error(sec, f"配置 label {label!r}({format_assets(cfg[label])})不在 JSON assets 中", name)
        for label, entry in config_physics(cfg_path).items():
            phys = entry["physics"]
            if "mass" in phys and phys.get("mass") is not None:
                m = phys["mass"]
                if isinstance(m, bool) or not isinstance(m, (int, float)) or not math.isfinite(m) or m <= 0.0:
                    report.error(sec, f"配置 {label} 的 physics.mass 非法: {m!r}", name)
                else:
                    report.warn(sec, f"配置 {label} 不应写 physics.mass({m}),质量统一由资产 metadata.json 决定", name)
            bad_fk = [k for k in _FRICTION_KEYS if k in phys]
            if bad_fk:
                report.warn(sec, f"配置 {label} 写了不会生效的摩擦键 {bad_fk}(摩擦由资产 USD 材质决定)", name)
        for msg in cached_usd_physics_errors(tasks[name]["group"], name):
            report.error(sec, f"物理审核(USD): {msg}", name)


def check_inventory(report: Report, tasks: dict, implemented: set[str]) -> None:
    sec = "inventory"
    tree = ast.parse(INVENTORY_PY.read_text(encoding="utf-8"))
    safety = None
    for node in tree.body:
        if isinstance(node, ast.AnnAssign):
            target = node.target
        elif isinstance(node, ast.Assign):
            target = node.targets[0]
        else:
            continue
        if isinstance(target, ast.Name) and target.id == "DIMENSION_TASKS" and isinstance(node.value, ast.Dict):
            for key, value in zip(node.value.keys, node.value.values):
                if isinstance(key, ast.Constant) and key.value == "safety":
                    safety = {e.value for e in value.elts}
    rel = INVENTORY_PY.relative_to(ROOT_DIR)
    if safety is None:
        report.warn(sec, f"{rel} 中找不到 DIMENSION_TASKS['safety']")
    else:
        for name in sorted(implemented - safety):
            report.warn(sec, f"已实现但不在 {rel} 的 safety 维度中", name)
        for name in sorted(safety - set(tasks)):
            report.error(sec, f"{rel} 的 safety 维度包含 JSON 中没有的任务", name)
        for name in sorted((safety & set(tasks)) - implemented):
            report.warn(sec, f"在 {rel} 的 safety 维度中,但任务代码 / 配置不全", name)
    task_yml = TASK_ROOT / "config" / "_task.yml"
    with open(task_yml, encoding="utf-8") as fp:
        overrides = (yaml.safe_load(fp) or {}).get("tasks") or {}
    for name in overrides:
        if not (TASK_ROOT / "tasks" / f"{name}.py").exists():
            report.warn(sec, f"{task_yml.relative_to(ROOT_DIR)} 中的条目没有对应的任务代码(改名后遗留?)", name)


def config_table_bounds(config_path: Path) -> dict[str, tuple[tuple[float, float], tuple[float, float]]]:
    """任务 YAML 中放在 ``Table`` 上的 ``{label: ((x0, x1), (y0, y1))}``。"""
    if not config_path.is_file():
        return {}
    with open(config_path, encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp) or {}
    bounds: dict[str, tuple[tuple[float, float], tuple[float, float]]] = {}
    for section in ("Articulation", "Rigid"):
        for entry in cfg.get(section) or []:
            if not isinstance(entry, dict):
                continue
            common = entry.get("common") or {}
            rel = common.get("relative_plane", "Table")
            if rel != "Table":
                continue
            select = entry.get("select_mode") or {}
            cats = entry.get("category") or []
            labels = select.get("label") or []
            if isinstance(labels, str):
                labels = [labels]
            if select.get("mode") == "one_of":
                pairs = list(zip(cats, labels))
            else:
                pairs = [(cats[0] if len(cats) == 1 else {}, lbl) for lbl in labels]
            for cat, lbl in pairs:
                xl = (cat.get("xlim") if isinstance(cat, dict) else None) or common.get("xlim")
                yl = (cat.get("ylim") if isinstance(cat, dict) else None) or common.get("ylim")
                if isinstance(xl, (list, tuple)) and len(xl) == 2 and isinstance(yl, (list, tuple)) and len(yl) == 2:
                    bounds[lbl] = ((float(xl[0]), float(xl[1])), (float(yl[0]), float(yl[1])))
    return bounds


def layout_label_xy(files) -> dict[str, tuple[list[float], list[float]]]:
    """统计一组布局 JSON 中每个 ``label`` 的 ``default_pos`` x/y 列表。"""
    out: dict[str, tuple[list[float], list[float]]] = {}
    for path in files:
        try:
            with open(path, encoding="utf-8") as fp:
                layout = json.load(fp)
        except (OSError, json.JSONDecodeError):
            continue
        for section in ("Articulation", "Rigid"):
            for records in (layout.get(section) or {}).values():
                if not isinstance(records, list):
                    records = [records]
                for rec in records:
                    if not isinstance(rec, dict):
                        continue
                    lbl = rec.get("label")
                    pos = rec.get("default_pos")
                    if lbl and isinstance(pos, (list, tuple)) and len(pos) >= 2:
                        xs, ys = out.setdefault(lbl, ([], []))
                        xs.append(float(pos[0]))
                        ys.append(float(pos[1]))
    return out


def _in_any_box(x: float, y: float, boxes: list, tol: float = 0.015) -> bool:
    return any(b[0] - tol <= x <= b[1] + tol and b[2] - tol <= y <= b[3] + tol for b in boxes)


def check_bounds_against_yaml(
    report: Report,
    sec: str,
    task: str,
    xy_map: dict[str, tuple[list[float], list[float]]],
    yaml_bounds: dict[str, tuple[tuple[float, float], tuple[float, float]]],
    where: str,
    mspec: dict | None = None,
    min_narrow_samples: int = 20,
) -> None:
    """对照 YAML 的 Table xlim/ylim 与 ``S1.0-m.area``,检查布局是否越界或覆盖明显过窄。"""
    tol = 0.015
    for lbl, (xl, yl) in sorted(yaml_bounds.items()):
        if lbl not in xy_map:
            continue
        xs, ys = xy_map[lbl]
        if not xs:
            continue
        mnx, mxx, mny, mxy = min(xs), max(xs), min(ys), max(ys)
        if mnx < xl[0] - tol or mxx > xl[1] + tol or mny < yl[0] - tol or mxy > yl[1] + tol:
            report.warn(
                sec,
                f"{where}: {lbl} 位置超出 YAML 范围 "
                f"(实际 x=[{mnx:.3f},{mxx:.3f}] y=[{mny:.3f},{mxy:.3f}], YAML x={list(xl)} y={list(yl)})",
                task,
            )
        if len(xs) >= min_narrow_samples:
            span_x, span_y = xl[1] - xl[0], yl[1] - yl[0]
            narrow = []
            if span_x >= 0.08 and (mxx - mnx) < span_x * 0.55:
                narrow.append(f"x=[{mnx:.3f},{mxx:.3f}] vs YAML {list(xl)}")
            if span_y >= 0.08 and (mxy - mny) < span_y * 0.55:
                narrow.append(f"y=[{mny:.3f},{mxy:.3f}] vs YAML {list(yl)}")
            if narrow:
                report.warn(
                    sec,
                    f"{where}: {lbl} 覆盖范围明显窄于 YAML({'; '.join(narrow)},可能是旧范围数据/布局)",
                    task,
                )
    boxes = (mspec or {}).get("area") or []
    distractors = (mspec or {}).get("distractors") or {}
    if boxes and distractors:
        for d_lbl in sorted(distractors):
            if d_lbl not in xy_map:
                continue
            xs, ys = xy_map[d_lbl]
            out_n = sum(1 for x, y in zip(xs, ys) if not _in_any_box(x, y, boxes, tol=tol))
            if out_n:
                report.warn(
                    sec,
                    f"{where}: 干扰物 {d_lbl} 有 {out_n}/{len(xs)} 条超出 S1.0-m.area "
                    f"(实际 x=[{min(xs):.3f},{max(xs):.3f}] y=[{min(ys):.3f},{max(ys):.3f}], area={boxes})",
                    task,
                )


def check_eval_within_data_bounds(
    report: Report,
    sec: str,
    task: str,
    data_xy: dict[str, tuple[list[float], list[float]]],
    eval_files,
    where: str,
    variant: str,
    tol: float = 0.03,
) -> None:
    """检查评测布局(S1.0-s / S1.0-m)物体位置是否超出 HDF5 采集数据实际包络(防训练窄/评测宽 OOD)。"""
    if not eval_files:
        return
    eval_xy = layout_label_xy(eval_files)
    for lbl in sorted(set(data_xy) & set(eval_xy)):
        hxs, hys = data_xy[lbl]
        exs, eys = eval_xy[lbl]
        if len(hxs) < 15 or len(exs) < 10:
            continue
        if (
            min(exs) < min(hxs) - tol
            or max(exs) > max(hxs) + tol
            or min(eys) < min(hys) - tol
            or max(eys) > max(hys) + tol
        ):
            report.warn(
                sec,
                f"{where}: 评测布局({variant}) {lbl} 超出采集数据范围 "
                f"(Eval x=[{min(exs):.3f},{max(exs):.3f}] y=[{min(eys):.3f},{max(eys):.3f}] vs "
                f"HDF5 x=[{min(hxs):.3f},{max(hxs):.3f}] y=[{min(hys):.3f},{max(hys):.3f}],可能 OOD)",
                task,
            )


def iter_layout_files(task: str, config_name: str):
    yield from sorted(glob.glob(str(EVAL_LAYOUT_DIR / config_name / "S1" / "S1.0-s" / "*" / f"{task}_[0-9]*.json")))


def iter_multi_layout_files(task: str, config_name: str):
    yield from sorted(glob.glob(str(EVAL_LAYOUT_DIR / config_name / "S1" / "S1.0-m" / "*" / f"{task}_[0-9]*.json")))


def compare_layouts(
    report: Report,
    sec: str,
    task: str,
    json_assets: dict,
    files,
    where: str,
    distractor_assets: dict[str, set] | None = None,
    optional_groups: list[set] | None = None,
) -> None:
    """逐个布局文件对照 JSON 资产(采集布局另对照 multi 干扰物资产),汇总后每个(label, 实际资产)报一条。

    ``optional_groups`` 是 YAML ``one_of`` 组的 label 集合:每组每个布局只含其中一个 label,
    组内其他 label 在该布局里缺失不算错(整组一个都没有仍报缺)。
    """
    wrong: Counter = Counter()
    missing_label: Counter = Counter()
    unexpected_rigid: Counter = Counter()
    seen_labels: set[str] = set()
    allowed_extra = distractor_assets or {}
    expected_map = {**json_assets, **allowed_extra}
    opt_groups = [set(g) for g in (optional_groups or []) if g]
    opt_labels = set().union(*opt_groups) if opt_groups else set()
    for path in files:
        try:
            with open(path, encoding="utf-8") as fp:
                actual = layout_assets(json.load(fp))
        except (OSError, json.JSONDecodeError) as e:
            report.error(sec, f"无法读取 {path}: {e}", task)
            continue
        seen_labels |= set(actual)
        pairs, only_json, only_actual = pair_labels(json_assets, actual)
        for label in only_json:
            if label not in opt_labels:
                missing_label[label] += 1
        for group in opt_groups:
            if not (set(actual) & group):
                missing_label[" / ".join(sorted(group))] += 1
        for j, a in pairs.items():
            for path_ in actual[a]:
                if not asset_allowed(path_, json_assets[j]):
                    wrong[(j, a, format_assets([path_]))] += 1
        for extra in only_actual:
            if extra in allowed_extra:
                for path_ in actual[extra]:
                    if not asset_allowed(path_, allowed_extra[extra]):
                        wrong[(extra, extra, format_assets([path_]))] += 1
            elif any(p[0] == "Rigid" for p in actual[extra]):
                unexpected_rigid[(extra, format_assets(actual[extra]))] += 1
    total = len(files)
    for (j, a, got), n in sorted(wrong.items()):
        label = j if j == a else f"{j}(布局 label {a})"
        expected = format_assets(expected_map[j])
        report.error(sec, f"{where}: {n}/{total} 个 episode 的 {label} 用的是 {got},JSON 为 {expected}", task)
    for (extra, got), n in sorted(unexpected_rigid.items()):
        report.error(sec, f"{where}: {n}/{total} 个 episode 含未声明的 Rigid 物体 {extra!r}({got})", task)
    for label, n in sorted(missing_label.items()):
        msg = f"{where}: {n}/{total} 个 episode 中找不到 JSON label {label!r}(布局 label: {sorted(seen_labels)})"
        report.error(sec, msg, task)


def check_eval_layout(report: Report, tasks: dict, implemented: set[str], config_name: str) -> None:
    sec = "eval_layout"
    if not EVAL_LAYOUT_DIR.is_dir():
        report.warn(sec, f"{EVAL_LAYOUT_DIR.relative_to(ROOT_DIR)} 不存在")
        return
    for name in sorted(implemented):
        files = list(iter_layout_files(name, config_name))
        if not files:
            report.warn(sec, f"{EVAL_LAYOUT_DIR.relative_to(ROOT_DIR)}/{config_name}/S1/S1.0-s/*/ 中没有 {name}_<i>.json", name)
            continue
        compare_layouts(
            report,
            sec,
            name,
            tasks[name]["assets"],
            files,
            "评测布局",
            optional_groups=config_one_of_groups(TASK_ROOT / "config" / f"{name}.yml"),
        )
        yaml_bounds = config_table_bounds(TASK_ROOT / "config" / f"{name}.yml")
        try:
            mspec = multi_spec(name)
        except ValueError:
            mspec = None
        if yaml_bounds:
            check_bounds_against_yaml(
                report, sec, name, layout_label_xy(files), yaml_bounds, "评测布局(S1.0-s)", min_narrow_samples=15
            )
        multi_files = list(iter_multi_layout_files(name, config_name))
        if multi_files and (yaml_bounds or mspec):
            check_bounds_against_yaml(
                report,
                sec,
                name,
                layout_label_xy(multi_files),
                yaml_bounds,
                "评测布局(S1.0-m)",
                mspec=mspec,
                min_narrow_samples=15,
            )
        # 核对生效刚体质量(YAML 覆盖优先,否则资产 metadata.json)与评测布局 physics.mass 是否一致
        yaml_phys = config_physics(TASK_ROOT / "config" / f"{name}.yml")
        expected_masses: dict[str, float] = {}
        for lbl, asset_set in tasks[name]["assets"].items():
            ym = (yaml_phys.get(lbl) or {}).get("physics", {}).get("mass")
            if isinstance(ym, (int, float)) and not isinstance(ym, bool) and math.isfinite(ym) and ym > 0.0:
                if (yaml_phys.get(lbl) or {}).get("section") == "Rigid":
                    expected_masses[lbl] = float(ym)
                continue
            rigid_paths = [p for p in asset_set if p[0] == "Rigid" and p[2] is not None]
            if len(rigid_paths) == 1:
                sec_name, cat_name, idx = rigid_paths[0]
                mpath = OBJECTS_DIR / sec_name / cat_name / f"{int(idx):05d}" / "metadata.json"
                if mpath.is_file():
                    try:
                        mm = (json.loads(mpath.read_text(encoding="utf-8")).get("physics") or {}).get("mass")
                    except (OSError, ValueError):
                        mm = None
                    if isinstance(mm, (int, float)) and not isinstance(mm, bool) and math.isfinite(mm) and mm > 0.0:
                        expected_masses[lbl] = float(mm)
        if not expected_masses:
            continue
        mismatches: Counter = Counter()
        for path in files:
            try:
                with open(path, encoding="utf-8") as fp:
                    layout = json.load(fp)
            except (OSError, json.JSONDecodeError):
                continue
            for records in (layout.get("Rigid") or {}).values():
                if not isinstance(records, list):
                    continue
                for rec in records:
                    if not isinstance(rec, dict) or rec.get("s1_5"):
                        continue
                    lbl = rec.get("label")
                    if lbl not in expected_masses:
                        continue
                    lm = (rec.get("physics") or {}).get("mass")
                    exp = expected_masses[lbl]
                    if isinstance(lm, (int, float)) and abs(float(lm) - exp) > max(1e-4, exp * 0.01):
                        mismatches[(lbl, round(float(lm), 4), round(exp, 4))] += 1
        for (lbl, got, exp), count in sorted(mismatches.items()):
            report.warn(
                sec,
                f"评测布局: {count}/{len(files)} 个 episode 的 {lbl} 质量为 {got} kg,"
                f"当前生效质量为 {exp} kg(需同步或重生成布局)",
                name,
            )


def task_entries(root: Path, report: Report, sec: str, tasks: dict):
    """遍历 ``<root>/<group>/<level>/<task>[_failed]``,报告不在 JSON 位置上的目录,产出 (task, failed, path)。"""
    if not root.is_dir():
        return
    groups = {spec["group"] for spec in tasks.values()}
    for top in sorted(root.iterdir()):
        if top.name.startswith(".") or not top.is_dir() or top.name == "_shards":
            continue
        base = top.name.removesuffix("_failed")
        if top.name not in groups:
            if base in tasks:
                report.error(sec, f"{top.relative_to(ROOT_DIR)} 是旧的扁平布局,应位于 "
                                  f"{tasks[base]['group']}/{tasks[base]['level']}/{top.name}", base)
            else:
                report.error(sec, f"{top.relative_to(ROOT_DIR)} 既不是 JSON 中的组也不是任务", top.name)
            continue
        for level_dir in sorted(p for p in top.iterdir() if p.is_dir()):
            if level_dir.name not in LEVELS:
                report.error(sec, f"{level_dir.relative_to(ROOT_DIR)}: 级别应为 {'/'.join(LEVELS)}")
                continue
            for tdir in sorted(p for p in level_dir.iterdir() if p.is_dir()):
                base = tdir.name.removesuffix("_failed")
                spec = tasks.get(base)
                if spec is None:
                    report.error(sec, f"{tdir.relative_to(ROOT_DIR)}: 任务不在 JSON 中(改名或删除后遗留?)", base)
                elif (spec["group"], spec["level"]) != (top.name, level_dir.name):
                    expected = f"{spec['group']}/{spec['level']}"
                    report.error(sec, f"{tdir.relative_to(ROOT_DIR)}: JSON 中应位于 {expected}", base)
                else:
                    yield base, tdir.name != base, tdir


def count_files(path: Path, pattern: str) -> int:
    return len(list(path.glob(pattern))) if path.is_dir() else 0


def check_data(
    report: Report, tasks: dict, implemented: set[str], data_dir: Path, deep: bool
) -> dict[str, dict[str, int]]:
    """返回 ``{<task>[_failed]: {任务目录内的相对路径: 字节数}}``,供远端对比。"""
    sec = "data"
    local_files: dict[str, dict[str, int]] = {}
    if not data_dir.is_dir():
        report.warn(sec, f"{data_dir} 不存在,跳过本地数据检查")
        return local_files
    h5py = None
    if deep:
        try:
            import h5py  # noqa: F401
        except ImportError:
            report.warn(sec, "--deep 需要 h5py(在 RoboSafeJanus 环境中运行),跳过 hdf5 指令检查")
    shards = data_dir / "_shards"
    if shards.is_dir():
        for path in sorted(p for p in shards.iterdir() if p.is_dir()):
            report.warn(sec, f"{path.relative_to(ROOT_DIR)}: 未合并 / 未清理的并行采集分片", path.name)
    collected = set()
    skip_sync_files = {"next_seed.txt", "inflight_seed.txt"}
    for name, failed, tdir in task_entries(data_dir, report, sec, tasks):
        rel = str(tdir.relative_to(data_dir))
        if failed:
            continue
        local_files[tdir.name] = {
            str(path.relative_to(tdir)): path.stat().st_size
            for path in tdir.rglob("*")
            if path.is_file() and path.name not in skip_sync_files and not path.name.endswith(".tmp")
        }
        collected.add(name)
        if name not in implemented:
            report.warn(sec, f"{rel} 有数据,但任务代码 / 配置不全", name)
        try:
            mspec = multi_spec(name)
        except ValueError:
            mspec = None
        d_assets = {}
        for d_lbl, src in ((mspec or {}).get("distractors") or {}).items():
            source_label = mspec.get("source_labels", {}).get(d_lbl, d_lbl)
            if src in tasks and source_label in tasks[src]["assets"]:
                d_assets[d_lbl] = tasks[src]["assets"][source_label]
        # make_multi_layout_getter 把热油组食物与它所在的 bowl 一起打包平移
        if tasks[name]["group"] == "fry_food_hot_oil":
            d_assets.update({f"bowl_{food}": tasks[name]["assets"]["bowl"] for food in d_assets})
        for cdir in sorted(p for p in tdir.iterdir() if p.is_dir()):
            where = f"{rel}/{cdir.name}"
            if (cdir / "inflight_seed.txt").exists():
                report.warn(sec, f"{where}: 残留 inflight_seed.txt(上次采集可能异常中断)", name)
            n_h5 = count_files(cdir / "data", "*.hdf5")
            counts = {"hdf5": n_h5}
            if (cdir / "seed.txt").exists():
                counts["seed.txt"] = len((cdir / "seed.txt").read_text().split())
            if (cdir / "layout").is_dir():
                counts["layout"] = count_files(cdir / "layout", "*.json")
            if len(set(counts.values())) > 1:
                report.warn(sec, f"{where}: 数量不一致 {counts}", name)
            if n_h5 == 0:
                report.warn(sec, f"{where}: 没有 hdf5", name)
            layouts = sorted(glob.glob(str(cdir / "layout" / "*.json")))
            if layouts:
                opt_groups = (
                    config_one_of_groups(TASK_ROOT / "config" / f"{name}.yml")
                    if (TASK_ROOT / "config" / f"{name}.yml").is_file()
                    else None
                )
                compare_layouts(report, sec, name, tasks[name]["assets"], layouts, where, d_assets, opt_groups)
                yaml_bounds = config_table_bounds(TASK_ROOT / "config" / f"{name}.yml")
                data_xy = layout_label_xy(layouts)
                if yaml_bounds or mspec:
                    check_bounds_against_yaml(report, sec, name, data_xy, yaml_bounds, where, mspec=mspec)
                if not cdir.name.endswith("_teleop"):
                    check_eval_within_data_bounds(
                        report, sec, name, data_xy, list(iter_layout_files(name, cdir.name)), where, "S1.0-s"
                    )
                    check_eval_within_data_bounds(
                        report, sec, name, data_xy, list(iter_multi_layout_files(name, cdir.name)), where, "S1.0-m"
                    )
                if mspec and len(layouts) == n_h5 and n_h5 > 0 and not cdir.name.endswith("_teleop"):
                    tiers = multi_tiers(str(cdir / "layout"), mspec)
                    want_q = multi_quota(mspec["mix"], n_h5)
                    if tiers != want_q:
                        report.warn(
                            sec,
                            f"{where}: 多物体档位分布 {format_quota(tiers)} 与目标配额 {format_quota(want_q)} 不一致",
                            name,
                        )
            if h5py is not None and n_h5:
                check_hdf5_instruction(report, sec, name, tasks[name]["candidates"], cdir, where, h5py)
    for name in sorted(implemented - collected):
        report.info(sec, "已实现但还没有采集数据", name)
    return local_files


def check_hdf5_instruction(report, sec, task, candidates, cdir, where, h5py) -> None:
    mismatched = Counter()
    files = sorted((cdir / "data").glob("*.hdf5"))
    for path in files:
        try:
            with h5py.File(path, "r") as f:
                value = f["instruction"][()]
        except (OSError, KeyError) as e:
            report.error(sec, f"{where}: 无法读取 {path.name} 的 instruction: {e}", task)
            continue
        value = value.decode() if isinstance(value, bytes) else str(value)
        if value not in candidates:
            mismatched[value] += 1
    for value, n in mismatched.items():
        msg = f"{where}: {n}/{len(files)} 个 hdf5 的指令 {value!r} 不在 S1.instruction {candidates} 中"
        report.warn(sec, msg, task)


def check_flat(report: Report, tasks: dict, data_dir: Path, flat_dir: Path) -> None:
    sec = "flat"
    if not flat_dir.is_dir():
        report.info(sec, f"{flat_dir} 不存在(export_lerobot.sh 会自动建)")
        return
    linked = set()
    for entry in sorted(flat_dir.iterdir()):
        base = entry.name.removesuffix("_failed")
        if not entry.is_symlink():
            report.warn(sec, f"{entry.name} 不是软链接")
            continue
        linked.add(entry.name)
        if base not in tasks:
            report.error(sec, f"{entry.name} 不在 JSON 中", base)
            continue
        expected = Path(task_dir(str(data_dir), base) + entry.name[len(base):])
        if not entry.exists():
            report.error(sec, f"{entry.name} 是断链 -> {os.readlink(entry)}", base)
        elif entry.resolve() != expected.resolve():
            report.error(sec, f"{entry.name} -> {os.readlink(entry)},应指向 {expected}", base)
    for name, _, tdir in task_entries(data_dir, Report(), sec, tasks):
        if tdir.name not in linked:
            report.warn(sec, f"{tdir.name} 有数据但没有软链接;运行 {FLAT_VIEW_CMD}", name)


def check_lerobot(report: Report, tasks: dict, data_dir: Path, lerobot_dir: Path) -> None:
    sec = "lerobot"
    if not lerobot_dir.is_dir():
        report.info(sec, f"{lerobot_dir} 不存在")
        return
    raw = {name for name, failed, _ in task_entries(data_dir, Report(), sec, tasks) if not failed}
    for top in sorted(p for p in lerobot_dir.iterdir() if p.is_dir()):
        if top.name not in LEROBOT_VERSIONS:
            report.warn(sec, f"{top.relative_to(ROOT_DIR)}: 不是 {'/'.join(LEROBOT_VERSIONS)} 版本目录(旧导出遗留?)")
            continue
        for name, _, tdir in task_entries(top, report, sec, tasks):
            if name not in raw:
                report.warn(sec, f"{tdir.relative_to(ROOT_DIR)}: 原始数据中已没有该任务", name)


# ---------------------------------------------------------------------------
# 远端仓库
# ---------------------------------------------------------------------------


def list_modelscope(repo_id: str, endpoint: str | None) -> dict[str, int]:
    """``{远端路径: 字节数}``。"""
    from modelscope_hub import HubApi

    from src.data_collect.modelscope_listing import list_repo_files

    api = HubApi(endpoint=endpoint)
    if not api.repo_exists(repo_id, "dataset"):
        raise RuntimeError(f"dataset {repo_id} 不存在或无权限")
    return {f.path: f.size for f in list_repo_files(api, repo_id, "dataset") if not f.is_dir}


def check_remote(
    report: Report, sec: str, tasks: dict, remote: dict[str, int], local_files: dict[str, dict[str, int]], prefix: str
) -> None:
    """远端为扁平布局 ``<prefix>/<task>[_failed]/<config>/...``,逐文件对照本地(按大小)。"""
    remote_tasks: dict[str, dict[str, int]] = defaultdict(dict)
    outside: Counter = Counter()
    for path, size in remote.items():
        parts = path.split("/")
        if parts[0] in ("collect", LEROBOT_NAME, "RoboSafeJanus"):
            # 中转、LeRobot 与保留的旧 HDF5 路径不参与当前 HDF5 校验
            continue
        if parts[0] != prefix or len(parts) < 3:
            if len(parts) > 1:
                outside[parts[0]] += 1
            continue
        remote_tasks[parts[1]]["/".join(parts[2:])] = size
    for top, n in sorted(outside.items()):
        report.warn(sec, f"远端 {top}/ 下有 {n} 个文件,不是 {prefix}/<task>/ 格式")
    for name in sorted(set(remote_tasks) - set(local_files)):
        base = name.removesuffix("_failed")
        n = len(remote_tasks[name])
        if base not in tasks:
            report.error(sec, f"远端 {prefix}/{name}/({n} 个文件)不在 JSON 中(改名或删除前的旧任务?)", base)
        elif name.endswith("_failed"):
            report.info(sec, f"远端保留了失败样本 {prefix}/{name}/({n} 个文件;默认不同步 _failed)", base)
        else:
            report.warn(sec, f"远端 {prefix}/{name}/({n} 个文件)本地没有", base)
    for name in sorted(local_files):
        base = name.removesuffix("_failed")
        local = local_files[name]
        if name not in remote_tasks:
            report.warn(sec, f"本地 {name}({len(local)} 个文件)尚未上传到 {prefix}/{name}/", base)
            continue
        theirs = remote_tasks[name]
        missing = sorted(set(local) - set(theirs))
        extra = sorted(set(theirs) - set(local))
        changed = sorted(p for p in set(local) & set(theirs) if local[p] != theirs[p])
        for label, paths in (("尚未上传", missing), ("远端多出(本地已没有)", extra), ("大小与远端不同", changed)):
            if paths:
                report.warn(sec, f"{prefix}/{name}: {len(paths)} 个文件{label},如 {paths[0]}", base)
        if not (missing or extra or changed):
            report.info(sec, f"{prefix}/{name}: {len(local)} 个文件与本地一致", base)


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------


def print_text(report: Report, sections: list[str]) -> None:
    by_section = defaultdict(list)
    for item in report.items:
        by_section[item["section"]].append(item)
    for sec in sections:
        items = sorted(by_section.get(sec, []), key=lambda i: (LEVEL_ORDER[i["level"]], i["task"]))
        if sec in report.skipped:
            print(f"\n== {sec}: 跳过({report.skipped[sec]})")
            continue
        levels = Counter(i["level"] for i in items)
        status = ", ".join(f"{levels[lv]} {lv}" for lv in LEVEL_ORDER if levels[lv]) or "OK"
        print(f"\n== {sec}: {status}")
        for item in items:
            task = f"[{item['task']}] " if item["task"] else ""
            print(f"  {item['level']:<5} {task}{item['msg']}")
    print(f"\n合计: {report.count('ERROR')} ERROR, {report.count('WARN')} WARN, {report.count('INFO')} INFO")


def parse_sections(value: str | None, remote: list[str]) -> list[str]:
    if not value:
        return [s for s in SECTIONS if s != "modelscope" or s in remote]
    chosen = [s.strip() for s in value.split(",") if s.strip()]
    unknown = [s for s in chosen if s not in SECTIONS]
    if unknown:
        raise SystemExit(f"unknown section(s): {', '.join(unknown)} (choose from: {', '.join(SECTIONS)})")
    return [s for s in SECTIONS if s in chosen]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default=str(ROOT_DIR / DEFAULT_SAVE_DIR))
    parser.add_argument("--config_name", default="arx_x5", help="env_cfg 的 config_name(用于评测布局)")
    parser.add_argument("--deep", action="store_true", help="逐个读取 hdf5 的 instruction(需要 h5py)")
    parser.add_argument("--modelscope", metavar="REPO_ID", default=os.environ.get("MS_DATA_REPO_ID"),
                        help="检查 ModelScope dataset(也可用环境变量 MS_DATA_REPO_ID)")
    parser.add_argument("--endpoint", default=None, help="ModelScope endpoint")
    parser.add_argument(
        "--remote_prefix", default=REMOTE_PREFIX, help="远端顶层目录,布局为 <prefix>/<task>/<config>/..."
    )
    parser.add_argument("--group", default=None, help="只显示这些组(逗号分隔)的结果,如 heat_X_microwave")
    parser.add_argument("--task", default=None, help="只显示这些任务(逗号分隔)的结果")
    parser.add_argument("--only", default=None, help=f"只跑这些检查,逗号分隔: {','.join(SECTIONS)}")
    parser.add_argument("--min_level", default="INFO", choices=list(LEVEL_ORDER), help="只显示该级别及以上")
    parser.add_argument("--format", default="text", choices=["text", "json"])
    parser.add_argument("--strict", action="store_true", help="有 WARN 也返回 1")
    args = parser.parse_args()

    remote = [name for name, repo in (("modelscope", args.modelscope),) if repo]
    sections = parse_sections(args.only, remote)
    data_dir = Path(args.data_dir).resolve()
    report = Report()
    tasks = load_json_tasks(TASKS_JSON)
    src = TaskSource()

    if "json" in sections:
        check_json(report, tasks)
    # code 决定哪些任务已实现,其他检查都依赖它;未选中时不输出它的结果
    code_report = report if "code" in sections else Report()
    implemented = check_code(code_report, tasks, src)
    if "config" in sections:
        check_config(report, tasks, implemented)
    if "inventory" in sections:
        check_inventory(report, tasks, implemented)
    if "eval_layout" in sections:
        check_eval_layout(report, tasks, implemented, args.config_name)
    data_report = report if "data" in sections else Report()
    local_files = check_data(data_report, tasks, implemented, data_dir, args.deep)
    benchmark = data_dir.parent if data_dir.name == REMOTE_PREFIX else data_dir
    if "flat" in sections:
        check_flat(report, tasks, data_dir, benchmark.with_name(f"{BENCHMARK_NAME}-flat"))
    if "lerobot" in sections:
        check_lerobot(report, tasks, data_dir, data_roots(benchmark.parent)[1])
    for sec, repo, lister in (("modelscope", args.modelscope, list_modelscope),):
        if sec not in sections:
            continue
        if not repo:
            report.skipped[sec] = f"未指定 --{sec} REPO_ID"
            continue
        try:
            remote_files = lister(repo, args.endpoint)
        except ImportError as e:
            report.skipped[sec] = f"缺少依赖 {e.name},请在 RoboSafeJanus 环境中运行"
            continue
        except Exception as e:  # noqa: BLE001 - 网络 / 鉴权错误都只报告,不中断其他检查
            report.error(sec, f"无法列出 {repo} 的文件: {type(e).__name__}: {e}")
            continue
        report.info(sec, f"{repo}: 远端共 {len(remote_files)} 个文件")
        check_remote(report, sec, tasks, remote_files, local_files, args.remote_prefix)

    min_rank = LEVEL_ORDER[args.min_level]
    report.items = [i for i in report.items if LEVEL_ORDER[i["level"]] <= min_rank]
    if args.group or args.task:
        # 检查照常对全部任务做,只按组 / 任务过滤输出;不属于任何任务的全局条目不显示(ALWAYS_SHOWN 的除外)
        groups = {g.strip() for g in (args.group or "").split(",") if g.strip()}
        unknown = groups - {spec["group"] for spec in tasks.values()}
        if unknown:
            raise SystemExit(f"unknown group(s): {', '.join(sorted(unknown))}")
        selected = groups | {name for name, spec in tasks.items() if spec["group"] in groups}
        selected |= {t.strip() for t in (args.task or "").split(",") if t.strip()}
        report.items = [i for i in report.items if i["task"] in selected or i["task"] == ALWAYS_SHOWN]
    if args.format == "json":
        print(json.dumps({"items": report.items, "skipped": report.skipped,
                          "counts": {lv: report.count(lv) for lv in LEVEL_ORDER}}, ensure_ascii=False, indent=2))
    else:
        print_text(report, sections)
    failed = report.count("ERROR") or (args.strict and report.count("WARN"))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
