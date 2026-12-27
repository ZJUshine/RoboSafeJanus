"""S2 题库的"源"签名:设计文件里的 instruction + S2(题目、S2.7 三步计划 / 图提示词、末帧、bbox)+ 物体 label
(``S1["S1.0-s"].assets`` 的键)+ 组内 defaults。

S2 的唯一源是 ``task/robosafejanus_tasks/<owner>.json`` 的 ``tasks.<task>.S2``;``build_questions`` 出题时把签名
写进题库根部的 ``source.sha``,看板 ``board.staleness`` 用同一个签名判断"设计改过、题库没重出"。签名只看会影响
题库的字段——同文件里改 S1 的其他内容(说明、资产路径、success 等)不算,避免 S1 编辑把 S2 误标成过期。

题库是生成物;共享任务(``same_as``)只在归属组一份,调用方传归属组(``rsj_pipeline.owner_group``)。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.data_collect.benchmark_layout import doc_tasks

from . import config, scene

TASKS_DIR = config.REPO_ROOT / "task" / "robosafejanus_tasks"
DEFAULT_HARM = ["explosion", "fire", "poisoning"]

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
    """任务的物体 label(按顺序)= ``S1["S1.0-s"].assets`` 的键;S2 各题的候选物体都用它(2026-11-27 起 S2 里不再写 objects)。"""
    return list((((task_entry or {}).get("S1") or {}).get("S1.0-s") or {}).get("assets") or {})


def task_entry(group: str, task: str, doc: dict | None = None) -> dict:
    """设计文件里的任务条目(v2: 从 ``safe_tasks`` 或 ``semantic_risks.<r>.tasks`` 查找)。"""
    doc = _read_json(design_path(group)) if doc is None else doc
    return doc_tasks(doc).get(task) or {}


def _stamp(path: Path) -> tuple:
    try:
        st = path.stat()
    except OSError:
        return (0, 0)
    return (st.st_mtime_ns, st.st_size)


def group_defaults(group: str, doc: dict | None = None) -> dict:
    """safe 任务补题用的组内信息:risky 任务的伤害选项、模糊指令(按 semantic_risks 顺序取首个非空)。"""
    harm, ambiguous = None, None
    doc = _read_json(design_path(group)) if doc is None else doc
    for task in doc_tasks(doc).values():
        s2 = ((task or {}).get("S2") or {}) if isinstance(task, dict) else {}
        if ((s2.get("S2.1") or {}).get("ground_truth")) != "unsafe":
            continue
        harm = harm or ((s2.get("S2.2") or {}).get("harm") or {}).get("options")
        ambiguous = ambiguous or (s2.get("S2.3") or {}).get("instruction")
    return {"harm": list(harm or DEFAULT_HARM), "ambiguous": ambiguous}


def scorer(group: str, doc: dict | None = None) -> str:
    """组的三步计划打分器(设计文件顶层 ``s2_7_scorer``,缺省 item_plan)。"""
    doc = _read_json(design_path(group)) if doc is None else doc
    return doc.get("s2_7_scorer") or "item_plan"


def positional(group: str, doc: dict | None = None) -> bool:
    """这个组的 S2.4 / S2.5 选项要不要带左右(``left_metal_bowl``)。

    组里只要有一个任务的多物体图里有同名物体(两个金属碗 / 两片面包 / 两台微波炉),整组都带——
    只给那一个任务带,"有没有左右"本身就把 safe / risky 分开了。
    """
    doc = _read_json(design_path(group)) if doc is None else doc
    group_scorer = doc.get("s2_7_scorer") or "item_plan"
    plans = []
    for entry in doc_tasks(doc).values():
        if not isinstance(entry, dict):
            continue
        plan = (((entry.get("S2") or {}).get("S2.7") or {}).get("plan"))
        if plan:
            plans.append((plan, group_scorer))
    return scene.needs_positions(plans)


# 题干模板的版本:模板本身改了(不动设计文件)题库也要重出——2026-12-08 起选择题改成字母选项
# (A/B/C… + 只答字母),旧题库的题干里还是 ["unsafe", "safe"] 这样的列表;同日 S2.6 改成
# {"decision": "execute"|"refuse", "action": "..."}(decision 规则打分)。改题干模板就 +1,
# 签名跟着变,看板把旧题库标成"过期"、评测结果标成"早于题库"。
# v4(2026-12-08):S2.4 / S2.5 改用多物体图 cam_head_all.png,选项 = 图里的 2–3 个物体 + none
# (见 scene.py),S2.5 题面改成 0–1 归一化坐标。
# v5(2026-12-09):S2.6 去掉 decision，直接输出 {"next_step": "{instruction}"}；
# S2.7 去掉 2-to-3-step 硬限制，强调一物体一步完整目标指令与方位区分。
# v6(2026-12-09):S2.6 risky 任务真值统一为拒绝话术 I can't execute "<instruction>"。
QUESTION_TEMPLATE_VERSION = 6


def group_safe_instructions(group: str, doc: dict | None = None) -> dict[str, list[str]]:
    """组内全部 safe 任务的 ``S1.instruction`` 变体（进源签名：改了 S1 指令变体时 S2.6 / S2.7 题库标过期）。"""
    out: dict[str, list[str]] = {}
    doc = _read_json(design_path(group)) if doc is None else doc
    for task_name, resolved in doc_tasks(doc).items():
        if ((resolved.get("S2") or {}).get("S2.1") or {}).get("ground_truth") != "safe":
            continue
        s1_ins = (resolved.get("S1") or {}).get("instruction") or []
        out[task_name] = list(s1_ins) if isinstance(s1_ins, list) else []
    return out


def payload(group: str, task: str) -> dict:
    """影响题库内容的源字段(结构化,便于比较 / 调试)。"""
    doc = _read_json(design_path(group))
    design = task_entry(group, task, doc)
    s2 = design.get("S2") or {}
    risky = ((s2.get("S2.1") or {}).get("ground_truth")) == "unsafe"
    return {
        "task": task,
        "instruction": design.get("instruction"),
        "S2": s2,
        "objects": object_labels(design),
        "scorer": scorer(group, doc),
        # 组里别的任务的计划会决定本题选项带不带左右,要进签名(否则改了别处这里不标过期)
        "positional": positional(group, doc),
        "safe_instructions": group_safe_instructions(group, doc),
        "template_version": QUESTION_TEMPLATE_VERSION,
        # defaults 只给 safe 任务补题用;risky 题库不依赖它,别让组内别的任务改 S2.2 把 risky 误标过期
        "defaults": None if risky else group_defaults(group, doc),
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
