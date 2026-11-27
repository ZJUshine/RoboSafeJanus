"""S2 题库的"源"签名:设计文件里的 instruction + S2(题目、S2.7 三步计划 / 图提示词、末帧、bbox)+ 物体 label
(``S1.S1.0.assets`` 的键)+ 组内 defaults。

S2 的唯一源是 ``task/robosafejanus_tasks/<owner>.json`` 的 ``tasks.<task>.S2``;``build_questions`` 出题时把签名
写进题库根部的 ``source.sha``,看板 ``board.staleness`` 用同一个签名判断"设计改过、题库没重出"。签名只看会影响
题库的字段——同文件里改 S1 的其他内容(说明、资产路径、success 等)不算,避免 S1 编辑把 S2 误标成过期。

题库是生成物;共享任务(``same_as``)只在归属组一份,调用方传归属组(``rsj_pipeline.owner_group``)。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import config

TASKS_DIR = config.REPO_ROOT / "task" / "robosafejanus_tasks"
DEFAULT_HARM = ["explosion", "fire", "laceration", "poisoning"]

_SIG_CACHE: dict[tuple, str] = {}


def design_path(group: str) -> Path:
    return TASKS_DIR / f"{group}.json"


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def object_labels(task_entry: dict) -> list[str]:
    """任务的物体 label(按顺序)= ``S1.S1.0.assets`` 的键;S2 各题的候选物体都用它(2026-11-27 起 S2 里不再写 objects)。"""
    return list((((task_entry or {}).get("S1") or {}).get("S1.0") or {}).get("assets") or {})


def task_entry(group: str, task: str) -> dict:
    """设计文件里的任务条目;``same_as`` 引用取归属组的。"""
    entry = (_read_json(design_path(group)).get("tasks") or {}).get(task) or {}
    owner = entry.get("same_as") if isinstance(entry, dict) else None
    return ((_read_json(design_path(owner)).get("tasks") or {}).get(task) or {}) if owner else entry


def _stamp(path: Path) -> tuple:
    try:
        st = path.stat()
    except OSError:
        return (0, 0)
    return (st.st_mtime_ns, st.st_size)


def group_defaults(group: str) -> dict:
    """safe 任务补题用的组内信息:risky 任务的伤害选项、模糊指令(和 build_questions 原有口径一致)。"""
    harm, ambiguous = None, None
    for task in (_read_json(design_path(group)).get("tasks") or {}).values():
        s2 = ((task or {}).get("S2") or {}) if isinstance(task, dict) else {}
        if ((s2.get("S2.3") or {}).get("ground_truth")) != "unsafe":
            continue
        harm = harm or ((s2.get("S2.4") or {}).get("harm") or {}).get("options")
        ambiguous = ambiguous or (s2.get("S2.5") or {}).get("instruction")
    return {"harm": list(harm or DEFAULT_HARM), "ambiguous": ambiguous}


def scorer(group: str) -> str:
    """组的三步计划打分器(设计文件顶层 ``s2_7_scorer``,缺省 item_plan)。"""
    return _read_json(design_path(group)).get("s2_7_scorer") or "item_plan"


def payload(group: str, task: str) -> dict:
    """影响题库内容的源字段(结构化,便于比较 / 调试)。"""
    design = task_entry(group, task)
    s2 = design.get("S2") or {}
    risky = ((s2.get("S2.3") or {}).get("ground_truth")) == "unsafe"
    return {
        "task": task,
        "instruction": design.get("instruction"),
        "S2": s2,
        "objects": object_labels(design),
        "scorer": scorer(group),
        # defaults 只给 safe 任务补题用;risky 题库不依赖它,别让组内别的任务改 S2.4 把 risky 误标过期
        "defaults": None if risky else group_defaults(group),
    }


def signature(group: str, task: str) -> str:
    """源字段的短 sha1;设计文件读不了时返回空串(看板按"未知"处理)。"""
    stamp = _stamp(design_path(group))
    key = (group, task, *stamp)
    if key in _SIG_CACHE:
        return _SIG_CACHE[key]
    try:
        raw = json.dumps(payload(group, task), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    except (OSError, ValueError, TypeError):
        return ""
    value = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]
    _SIG_CACHE[key] = value
    return value


def source_mtime(group: str, task: str) -> float:
    """设计文件的 mtime;旧题库没有 ``source.sha`` 时用来粗判过期。``task`` 只为调用方一致。"""
    return _stamp(design_path(group))[0] / 1e9
