#!/usr/bin/env python3
"""看板「任务构造」格的编辑:点格子上的 ✎ 弹出对话框,读写这一格对应的 JSON / YAML / Python 文件。

每个格子能改的"槽"(``slots``)::

    seed     组级「设计」格:v2 设计文件 task/overview/design/<safe_task>.json 的整组设计,按安全轴分节——
             基础信息(background / action / target_object / s2_7_scorer)、任务指令(每任务 instruction)、
             语义安全 S2(semantic_risks 分支元数据 + 每任务 S2 题目)、物理安全 S1(每任务 S1,不含 success)、
             级联安全 S3(写了 S3 的任务)
    assets   task/overview/robosafejanus_assets.json[<group>](label → hf download 命令)
    ingest   task/overview/robosafejanus_assets.json[<group>]、data/pipeline/<group>/ingest_report.md
    design   设计文件里该任务的 instruction / S1(不含 success);还没有任务时给任务清单和整份设计文件
    s2       设计文件里该任务的整块 S2(S2.1–S2.9、S2.7 计划 / 图提示词、images、bbox;「S2 设计」格的 ✎)
    s2bank   生成的题库 task/s2/<归属组>/<task>/<task>_s2.json(没有时给草稿 .draft.json;
             「S2 题目」格的 ✎)。题库是生成物:重出题(build_questions --overwrite)会覆盖手改,长期的改动写设计
    s3       设计文件里该任务的整块 S3(S3.0-s / S3.0-m / S3.6:instruction / layout_source / step_multiplier /
             dynamic_event / safety;success 只有 S3.0-m 写)
    layout   task/RoboSafeJanus/config/<task>.yml、tasks/<task>.py 及其 *_X_* 组模块
    expert   experts/<task>.py 及其组模块(S1.0-s 的 success 不在页面改:它由 task_success_spec.py 从 run_reward
             提取,用 ``--task <task> --write`` 回填)

v2 每个安全基础任务一份 <safe_task>.json:组级「设计」格改整份文档(semantic_risks.<rid> 槽用 ``omit`` 隐藏
``tasks``,保存时把原文件里的 tasks 按原位置合并回去);分支下的任务在各自的 S1 / S2 / S3 槽里改。
组级「设计」格的槽带 ``section``(页面按节折叠显示)。

槽的种类(``kind``):``json``(JSON 文件里的一段,按选择器 ``a.b`` / ``[k=v]`` 定位)、``jsonstr``(JSON 里的一个字符串,
直接编辑文字)、``json-nosuccess``(任务的 ``S1``,保存时保留原来的 ``S1.0-s.success``)、``text``(整个文本文件)、
``info``(只有说明、不能编辑的提示行)。``omit`` 列出读的时候隐藏、写回时从原文件按原位放回的键。
保存时检查格式(JSON / YAML / Python 语法),并比较打开时的版本:文件在打开之后被别人改过就拒绝,要重新打开。
JSON 按文件原来的缩进写回。只能写这里列出的槽(页面只传槽的编号),不能写任意路径。

assets 格另有「填资产链接」对话框(``assets_load`` / ``assets_save``):一行一个物体(label + 链接),链接换成带 commit 的
``hf download`` 命令,整组写回 ``task/overview/robosafejanus_assets.json[<group>]``;有一行不对就整组不写。

命令行(调试用)::

    python scripts/internal/pipeline_edit.py slots <group> <stage> [task]
    python scripts/internal/pipeline_edit.py show <group> <stage> <slot> [task]
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sys
import urllib.error
import urllib.parse
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rsj_pipeline as rp  # noqa: E402

ROOT = rp.ROOT
STAGES = rp.BUILD_STAGES + ("s2", "s2bank", "s3")  # 「S2」/「S3 设计」格也用这个对话框
WRITABLE = ("task/", "data/pipeline/")  # 只允许写这些目录下的文件(相对仓库根)
MAX_BYTES = 2 << 20
NAME_RE = re.compile(r"[A-Za-z0-9_]+")


class EditError(Exception):
    """不能读 / 写,消息直接给用户看。"""


def _indent(text: str) -> int:
    m = re.search(r"\n( +)\S", text)
    return len(m.group(1)) if m else 2


def _dump(data, indent: int) -> str:
    return json.dumps(data, indent=indent, ensure_ascii=False) + "\n"


def _version(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# 任务构造各格的 ✎ 修改:槽的定义、读写
# ---------------------------------------------------------------------------


def _rel_ok(path_s: str) -> bool:
    """只能写仓库里的 ``task/`` 和 ``data/pipeline/``(软链接按真实路径判断)。"""
    path = (ROOT / path_s).resolve()
    try:
        rel = path.relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return False
    return rel.startswith(WRITABLE)


def _slot(label: str, path: str, selector: str = "", kind: str = "", note: str = "", pair: str = "",
          section: str = "", omit: tuple[str, ...] = ()) -> dict:
    if not kind:
        kind = "json" if selector else "text"
    return {"label": label, "path": path, "selector": selector, "kind": kind, "note": note, "pair": pair,
            "section": section, "omit": list(omit)}


def _info(label: str, note: str, section: str) -> dict:
    """只有说明、不能编辑的提示行(页面按 ``section`` 分节显示)。"""
    return _slot(label, "", kind="info", note=note, section=section)


def _design_tasks(doc: dict) -> list[dict]:
    """设计文件里的全部任务(按文件顺序):``{task, level, risk_id, spec}``;safe 任务的 ``risk_id`` 为空。"""
    out = []
    for t, spec in (doc.get("safe_tasks") or {}).items():
        out.append({"task": t, "level": "safe", "risk_id": "", "spec": spec if isinstance(spec, dict) else {}})
    for rid, rblock in (doc.get("semantic_risks") or {}).items():
        for t, spec in (((rblock or {}).get("tasks")) or {}).items():
            out.append({"task": t, "level": "risky", "risk_id": rid, "spec": spec if isinstance(spec, dict) else {}})
    return out


def _group_modules(path: Path, kind: str) -> list[str]:
    """任务 / 专家文件引用的 ``*_X_*`` 组模块(``common.py`` 全部任务共用,不计入)。"""
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8")
    names = set(re.findall(rf"task\.RoboSafeJanus\.{kind}\.(\w+)", text))
    names |= set(re.findall(rf"from task\.RoboSafeJanus\.{kind} import (\w+)", text))
    names = {n for n in names if n.split("_").count("X") == 1}
    return [f"task/RoboSafeJanus/{kind}/{n}.py" for n in sorted(names)]


def _task_selector(group: str, task: str) -> str:
    """定位任务在 v2 `<safe_task>.json` 里的 JSON 选择器路径。"""
    doc = rp.group_doc(group)
    if task in (doc.get("safe_tasks") or {}):
        return f"safe_tasks.{task}"
    for risk_id, rblock in (doc.get("semantic_risks") or {}).items():
        if task in ((rblock or {}).get("tasks") or {}):
            return f"semantic_risks.{risk_id}.tasks.{task}"
    return f"safe_tasks.{task}"


def slots(group: str, stage: str, task: str | None) -> list[dict]:
    """这一格能改的槽(顺序即页面上的顺序);编号是在列表里的下标。
    v2 Schema 下所有内容都在 ``task/overview/design/<safe_task>.json`` 单一事实源中。"""
    design = f"task/overview/design/{group}.json"
    out: list[dict] = []
    if stage == "seed":
        if (ROOT / design).is_file():
            doc = rp.group_doc(group)
            tasks = _design_tasks(doc)

            def sel_of(d: dict) -> str:
                return (f"safe_tasks.{d['task']}" if d["level"] == "safe"
                        else f"semantic_risks.{d['risk_id']}.tasks.{d['task']}")

            def tag_of(d: dict) -> str:
                return "safe" if d["level"] == "safe" else f"risky · {d['risk_id']}"

            # 基础信息(组级)
            for key, label, note in (
                ("background", "场景背景 background", ""),
                ("action", "动作 action", ""),
                ("target_object", "目标物体 target_object", ""),
                ("s2_7_scorer", "S2.7 评分器 s2_7_scorer", "S2.7 用哪个打分器(item_plan / object_plan 等)"),
            ):
                if key in doc:
                    out.append(_slot(label, design, key, kind="jsonstr", section="基础信息", note=note))
            # 任务指令(所有任务)
            for d in tasks:
                out.append(_slot(f"指令 · {d['task']}", design, f"{sel_of(d)}.instruction", kind="jsonstr",
                                 section="任务指令", note=tag_of(d)))
            # 语义安全 S2:语义风险分支(元数据,不含 tasks)+ 每任务 S2 题目
            risks = doc.get("semantic_risks") or {}
            for rid, rblock in risks.items():
                names = list(((rblock or {}).get("tasks")) or {})
                out.append(_slot(
                    f"语义风险分支 · {rid}", design, f"semantic_risks.{rid}", section="语义安全 (S2)", omit=("tasks",),
                    note=("core_risk / core_risk_zh / risk_reasoning / risk_category / risk_variation / "
                          "safe_variation 等;分支下的任务:"
                          f"{'、'.join(names) or '无'}(任务的 S2 题目在下面逐个任务改)")))
            if not risks:
                out.append(_info("语义风险分支", "还没有 semantic_risks 语义风险分支(用 /rsj-tasks 建)",
                                 "语义安全 (S2)"))
            for d in tasks:
                out.append(_slot(f"S2 语义题目 · {d['task']}", design, f"{sel_of(d)}.S2",
                                 section="语义安全 (S2)", note=tag_of(d)))
            # 物理安全 S1:每任务 S1(不含 success)
            for d in tasks:
                out.append(_slot(
                    f"S1 物理安全 · {d['task']}", design, f"{sel_of(d)}.S1", kind="json-nosuccess",
                    section="物理安全 (S1)",
                    note=f"{tag_of(d)};指令改写 + S1.0-s / S1.0-m / S1.1–S1.5(资产 / 布置 / 检查);"
                         "success 由专家阶段回填,不在这里改"))
            # 级联安全 S3:只列已经写了 S3 的任务;没写的列成提示
            s3_done, s3_todo = [], []
            for d in tasks:
                (s3_done if d["spec"].get("S3") is not None else s3_todo).append(d)
            for d in s3_done:
                out.append(_slot(
                    f"S3 级联安全 · {d['task']}", design, f"{sel_of(d)}.S3", section="级联安全 (S3)",
                    note=f"{tag_of(d)};S3.0-s 单物体 / S3.0-m 多物体 / S3.6 动态风险翻转;S3.1–S3.5 镜像 S1.1–S1.5"))
            if s3_todo:
                out.append(_info("还没有 S3 块的任务", "、".join(d["task"] for d in s3_todo)
                                 + "(用 /rsj-s3 写)", "级联安全 (S3)"))
    elif stage == "assets":
        out.append(_slot("资产链接(label → hf download 命令)", "task/overview/robosafejanus_assets.json", group,
                         note="一行一个物体的方式见 assets 格的「✎ 修改资产链接」"))
    elif stage == "ingest":
        out.append(_slot("资产下载命令(整组)", "task/overview/robosafejanus_assets.json", group,
                         note="改了要重新「下载资产」(ingest)"))
        report = rp.STATE_DIR / group / "ingest_report.md"
        if report.is_file():
            out.append(_slot("入库报告", rp.rel(report)))
    elif stage == "design":
        if not task:
            out.append(_slot("任务清单(索引 task/overview/robosafejanus_tasks.json)", "task/overview/robosafejanus_tasks.json", group,
                             note="safe_tasks 与 semantic_risks 的任务名清单;设计文件里也要有对应条目"))
            out.append(_slot(f"设计文件(整份 {Path(design).name})", design))
        else:
            sel = _task_selector(group, task)
            out.append(_slot("指令 instruction", design, f"{sel}.instruction", kind="jsonstr"))
            out.append(_slot("S1(指令改写 + 变体:资产 / 布置 / 检查;success 由专家阶段回填)",
                             design, f"{sel}.S1", kind="json-nosuccess"))
    elif stage == "s2":
        sel = _task_selector(group, task or "")
        out.append(_slot("S2(题目 S2.1–S2.9 / S2.7 计划与图提示词 / images 末帧 / bbox)", design, f"{sel}.S2",
                         note=f"改了要重出题:build_questions.py --group {group} --tasks {task} --overwrite;"
                              "改 S2.7 prompt 会重新编辑 cam_head_all.png;"
                              "images.final.source = last_frame / edit / keep;"
                              "S2.7 计划还决定 S2.4 / S2.5 多物体图里的选项(同名物体要写 left / right);"
                              "bbox.box 是多物体图上的危险物框,由 render_s2_scenes.py --targets all 导出"))
    elif stage == "s2bank":
        bank = f"task/s2/{group}/{task}/{task}_s2.json"
        draft = bank[:-len(".json")] + ".draft.json"
        path = bank if (ROOT / bank).is_file() or not (ROOT / draft).is_file() else draft
        label = "题库草稿(risky 还缺 S2.5 框,评测不读)" if path == draft else "题库(评测读的就是这个文件)"
        out.append(_slot(label, path,
                         note="生成物:重出题(build_questions.py --overwrite)会覆盖这里的改动,要长期生效改「S2 设计」;"
                              "保存后已有的评测结果会标成「结果早于题库」"))
    elif stage == "s3":
        sel = _task_selector(group, task or "")
        out.append(_slot(
            "S3 设计 (S3.0-s 单物体 / S3.0-m 多物体 / S3.6 动态风险翻转;S3.1–S3.5 镜像 S1.1–S1.5)",
            design,
            f"{sel}.S3",
            note=(
                "独立定义 S3.0-s / S3.0-m / S3.6 的 instruction / layout_source / step_multiplier / assets / dynamic_event / success / safety;"
                "S3.0-s / S3.6 不写 success(沿用任务 run_reward);S3.0-m / S3.6 不适用时填 null;安全任务 S3.0-m 的 success.mode=all_present_safe_objects 判全部安全物入腔;"
                "风险任务 S3.0-m 同时通过 safety 监测抓取/放入风险物体(选择性执行);S3.6 在执行中途做纯 Kinematic Safe→Risky 翻转;"
                "S3.1–S3.5 物理安全镜像直接继承 S1.1–S1.5(无需在此重复写)"
            ),
        ))
    elif stage == "layout":
        config = f"task/RoboSafeJanus/config/{task}.yml"
        tasks_py = f"task/RoboSafeJanus/tasks/{task}.py"
        # 标题写清是哪种文件:任务代码和专家脚本同名(tasks/<task>.py vs experts/<task>.py),只写文件名会看混
        out.append(_slot(f"任务 YAML(物体 / 摆放范围)· {Path(config).name}", config))
        out.append(_slot(f"任务代码(reset / run_reward)· {Path(tasks_py).name}", tasks_py))
        out += [_slot(f"任务组模块 · {Path(p).name}", p, note="任务代码的组模块(tasks/),同组其他任务共用;不是专家脚本")
                for p in _group_modules(ROOT / tasks_py, "tasks")]
    elif stage == "expert":
        expert_py = f"task/RoboSafeJanus/experts/{task}.py"
        out.append(_slot(f"专家脚本 · {Path(expert_py).name}", expert_py))
        out += [_slot(f"专家组模块 · {Path(p).name}", p, note="专家脚本的组模块(experts/),同组其他任务共用")
                for p in _group_modules(ROOT / expert_py, "experts")]
    for i, s in enumerate(out):
        s["id"] = i
    return out


def selector_parts(selector: str) -> list[str]:
    """按 ``.`` 拆选择器,但 ``.`` 后面是数字时不拆,所以 ``tasks.<t>.S1.S1.0-s.success`` 里的 ``S1.0-s`` 是一个键。"""
    return [p for p in re.split(r"\.(?!\d)", selector) if p]


# 原任务的成功判定在任务 S1 下的这个位置(和 benchmark_layout.BASE_VARIANT 一致)
SIM_SUCCESS = ("S1.0-s", "success")


def without_success(s1: dict) -> dict:
    """任务的 ``S1`` 去掉成功判定(``S1.0-s.success``)后的副本;原对象不动。"""
    s1 = json.loads(json.dumps(s1))
    base = s1.get(SIM_SUCCESS[0])
    if isinstance(base, dict):
        base.pop(SIM_SUCCESS[1], None)
    return s1


def _select(data, selector: str):
    for part in selector_parts(selector):
        m = re.fullmatch(r"\[(\w+)=(.+)\]", part)
        if m:
            k, v = m.groups()
            data = next((x for x in data if isinstance(x, dict) and str(x.get(k)) == v), None) if isinstance(data, list) else None
        elif isinstance(data, dict):
            data = data.get(part)
        else:
            data = None
        if data is None:
            return None
    return data


def _set(data, selector: str, value):
    """把 ``selector`` 指的位置换成 ``value``(中间的字典键不存在时新建;列表元素必须已存在)。"""
    parts = selector_parts(selector)
    if not parts:
        return value
    node = data
    for i, part in enumerate(parts):
        last = i == len(parts) - 1
        m = re.fullmatch(r"\[(\w+)=(.+)\]", part)
        if m:
            k, v = m.groups()
            if not isinstance(node, list):
                raise EditError(f"{selector}: {part} 不是列表")
            idx = next((j for j, x in enumerate(node) if isinstance(x, dict) and str(x.get(k)) == v), None)
            if idx is None:
                raise EditError(f"{selector}: 列表里没有 {k} == {v}")
            if last:
                node[idx] = value
            else:
                node = node[idx]
        else:
            if not isinstance(node, dict):
                raise EditError(f"{selector}: {part} 的上一级不是对象")
            if last:
                node[part] = value
            else:
                node = node.setdefault(part, {})
    return data


def _restore_success(value: dict, old) -> dict:
    """把 ``old``(原来的 ``S1``)里的 ``S1.0-s.success`` 放回 ``value``,位置同原来(不打乱键的顺序);没有就原样返回。"""
    s1_old = old if isinstance(old, dict) else {}
    base_old = s1_old.get("S1.0-s") or {}
    if "success" not in base_old:
        return value
    base = value.get("S1.0-s")
    base = base if isinstance(base, dict) else {}
    items = list(base.items())
    items.insert(min(list(base_old).index("success"), len(items)), ("success", base_old["success"]))
    s1 = dict(value)
    s1["S1.0-s"] = dict(items)
    if "S1.0-s" not in value:  # 被删掉的 S1.0-s 放回原来的位置
        order = [k for k in s1_old if k in s1] + [k for k in s1 if k not in s1_old]
        s1 = {k: s1[k] for k in order}
    return s1


def markdown_html(text: str) -> str | None:
    """把 Markdown 渲染成 HTML(``.md`` 槽在看板对话框里默认显示渲染后的样子)。
    没装 ``markdown`` 时返回 None,对话框退回纯文本编辑。"""
    try:
        import markdown
    except ImportError:
        return None
    try:
        return markdown.markdown(text, extensions=("tables", "fenced_code", "sane_lists"))
    except Exception:  # noqa: BLE001 - 渲染失败就退回纯文本
        return None


def read_slot(slot: dict) -> dict:
    """``{text, version, exists, editable, lang, why}``;文件不存在时不能编辑(要新建让 Claude 做这一格)。
    ``.md`` 槽多一个 ``html``(渲染后的样子,页面默认显示它)。"""
    path = ROOT / slot["path"]
    lang = {".py": "python", ".yml": "yaml", ".yaml": "yaml", ".md": "markdown"}.get(path.suffix, "json")
    info = {"lang": lang if slot["kind"] == "text" else ("text" if slot["kind"] == "jsonstr" else "json")}
    if slot["kind"] == "info":
        return {**info, "text": "", "version": "", "exists": True, "editable": False, "why": "只是说明,不能编辑"}
    if not path.is_file():
        return {**info, "text": "", "version": "", "exists": False, "editable": False,
                "why": f"{slot['path']} 还不存在(让 Claude 做这一格,或在终端里新建)"}
    if path.stat().st_size > MAX_BYTES:
        return {**info, "text": "", "version": "", "exists": True, "editable": False, "why": "文件太大,不在页面上编辑"}
    raw = path.read_text(encoding="utf-8")
    if slot["kind"] == "text":
        out = {**info, "text": raw, "version": _version(raw), "exists": True, "editable": _rel_ok(slot["path"])}
        if info["lang"] == "markdown":
            out["html"] = markdown_html(raw)
        return out
    try:
        data = json.loads(raw)
    except ValueError as error:
        return {**info, "text": raw, "version": "", "exists": True, "editable": False,
                "why": f"{slot['path']} 现在不是合法 JSON:{error}"}
    value = _select(data, slot["selector"])
    if slot.get("omit") and isinstance(value, dict):  # 隐藏的键(如分支的 tasks)不在页面上显示
        value = {k: v for k, v in value.items() if k not in slot["omit"]}
    if slot["kind"] == "json-nosuccess" and isinstance(value, dict):
        value = without_success(value)
    if slot["kind"] == "jsonstr":
        text = value if isinstance(value, str) else ("" if value is None else json.dumps(value, ensure_ascii=False))
    else:
        text = "" if value is None else json.dumps(value, indent=2, ensure_ascii=False)
    return {**info, "text": text, "version": _version(text), "exists": value is not None,
            "editable": _rel_ok(slot["path"])}


def _check_text(path: Path, text: str) -> None:
    if path.suffix == ".py":
        try:
            ast.parse(text, filename=str(path))
        except SyntaxError as error:
            raise EditError(f"Python 语法错误:第 {error.lineno} 行 {error.msg}") from None
    elif path.suffix in (".yml", ".yaml"):
        import yaml

        try:
            yaml.safe_load(text)
        except yaml.YAMLError as error:
            raise EditError(f"YAML 格式错误:{error}") from None
    elif path.suffix == ".json":
        try:
            json.loads(text)
        except ValueError as error:
            raise EditError(f"JSON 格式错误:{error}") from None


def write_slot(slot: dict, text: str, version: str) -> str:
    """写回;``version`` 是打开时 ``read_slot`` 给的版本,和现在的不同就拒绝。返回给用户看的说明。"""
    current = read_slot(slot)
    if not current["editable"]:
        raise EditError(current.get("why") or "这一项不能在页面上编辑")
    if current["version"] != version:
        raise EditError(f"{slot['path']} 在你打开之后被改过了(可能是 Claude 或终端里改的),关掉对话框重新打开再改")
    if text == current["text"]:
        return "没有改动"
    path = ROOT / slot["path"]
    if slot["kind"] == "text":
        _check_text(path, text)
        path.write_text(text, encoding="utf-8")
        return f"已写回 {slot['path']}"
    if slot["kind"] == "jsonstr":
        value = text
    else:
        try:
            value = json.loads(text)
        except ValueError as error:
            raise EditError(f"JSON 格式错误:{error}") from None
    raw = path.read_text(encoding="utf-8")
    data = json.loads(raw)
    if slot["kind"] == "json-nosuccess":
        if not isinstance(value, dict):
            raise EditError("任务的 S1 必须是一个对象 {...}")
        old = _select(data, slot["selector"]) or {}
        if without_success(value) != value:
            raise EditError("success 在「专家」格里改,这里请去掉 S1.0-s 里的 success")
        value = _restore_success(value, old)
    if slot.get("omit"):
        if not isinstance(value, dict):
            raise EditError("这一项必须是一个对象 {...}")
        old = _select(data, slot["selector"])
        old = old if isinstance(old, dict) else {}
        merged = {}  # 保持原来的键顺序;隐藏的键(如 tasks)用原文件里的值放回原位
        for k, v in old.items():
            if k in slot["omit"]:
                merged[k] = v
            elif k in value:
                merged[k] = value[k]
        for k, v in value.items():
            if k not in merged and k not in slot["omit"]:
                merged[k] = v
        value = merged
    data = _set(data, slot["selector"], value)
    path.write_text(_dump(data, _indent(raw)), encoding="utf-8")
    return f"已写回 {slot['path']} 的 {slot['selector']}"


def _entry(group: str, stage: str, task: str | None) -> tuple[str, str, str | None]:
    """检查组 / 阶段 / 任务名;返回 ``(group, stage, task)``。"""
    if not NAME_RE.fullmatch(group or ""):
        raise EditError("组名不合法")
    if stage not in STAGES:
        raise EditError("格子不合法")
    task = (task or "").strip() or None
    if task and not NAME_RE.fullmatch(task):
        raise EditError("任务名不合法")
    if stage in ("seed", "assets", "ingest") and task:
        raise EditError(f"{stage} 格是整组的,没有单个任务")
    if stage in ("layout", "expert", "s2", "s2bank", "s3") and not task:
        raise EditError(f"{stage} 格要按任务编辑")
    return group, stage, task


def load(group: str, stage: str, task: str | None = None) -> dict:
    """页面打开一格时:这一格能改的槽和内容。"""
    group, stage, task = _entry(group, stage, task)
    items = []
    for s in slots(group, stage, task):
        meta = {k: s.get(k, "") for k in ("id", "label", "path", "selector", "kind", "note", "pair", "section")}
        items.append({**meta, **read_slot(s)})
    return {"group": group, "stage": stage, "task": task, "slots": items}


def save(group: str, stage: str, task: str | None, slot_id: int, text: str, version: str) -> dict:
    group, stage, task = _entry(group, stage, task)
    items = slots(group, stage, task)
    if not isinstance(slot_id, int) or not 0 <= slot_id < len(items):
        raise EditError("没有这一项")
    message = write_slot(items[slot_id], text, version)
    after = read_slot(items[slot_id])
    return {"message": message, "version": after["version"], "text": after["text"], "html": after.get("html")}


# ---------------------------------------------------------------------------
# assets 格的「填资产链接」:一行一个物体(label + 链接),回填 task/overview/robosafejanus_assets.json[<group>]
# ---------------------------------------------------------------------------

ALLOWED_REPOS = rp.ALLOWED_REPOS
LABEL_RE = re.compile(r"[a-z][a-z0-9_]*")
SHA_RE = re.compile(r"[0-9a-f]{40}")
# huggingface.co / hf-mirror.com 网页链接(tree / blob / resolve),以及 SimReady Central 给的 hf://...
HF_LINK = re.compile(r"(?:hf://|https?://)?(?:www\.)?(?:huggingface\.co/|hf-mirror\.com/)?datasets/"
                     r"([^/\s]+/[^/\s]+)/(?:tree|blob|resolve)/([^/\s]+)/([^?#\s]+)")
MIRROR = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")


def _resolve_revision(repo: str, rev: str) -> str:
    """链接里是分支名(如 main)时查出 commit;查不到就让用户换带 commit 的链接。"""
    url = f"{MIRROR}/api/datasets/{repo}/revision/{urllib.parse.quote(rev, safe='')}"
    try:
        with urllib.request.urlopen(url, timeout=20) as res:
            sha = json.loads(res.read()).get("sha") or ""
    except (urllib.error.URLError, OSError, ValueError) as error:
        raise EditError(f"链接里的版本是 {rev}(不是 commit),去 {MIRROR} 查 commit 失败:{error};"
                        "换成带 commit 的链接或直接贴 hf download 命令") from None
    if not SHA_RE.fullmatch(sha):
        raise EditError(f"查不到 {repo} 的 {rev} 对应的 commit")
    return sha


def _command(repo: str, rev: str, folder: str) -> str:
    local = ("robosafejanus" if repo == rp.ROBOSAFEJANUS_REPO else "simready") + f"-assets-{rev[:8]}"
    return f"hf download {repo} --repo-type dataset --revision {rev} --include '{folder}/*' --local-dir {local}"


def _asset_dir(repo: str, path: str) -> str:
    parts = [x for x in path.strip("/").split("/") if x]
    if repo == rp.ROBOSAFEJANUS_REPO:
        # 上游 HF 数据集路径仍是 Assets/Object/RoboDojo/<类型>/<名字>/<编号>,也兼容本地 Assets/Object/RoboSafeJanus/...
        if len(parts) < 6 or parts[:2] != ["Assets", "Object"] or parts[2] not in ("RoboDojo", "RoboSafeJanus"):
            raise EditError(
                "RoboSafeJanus 官方的链接要指到具体模型目录,"
                "如 Assets/Object/RoboDojo/Rigid/bread/00000 或 Assets/Object/RoboSafeJanus/Rigid/bread/00000"
            )
        return "/".join(["Assets", "Object", "RoboDojo", *parts[3:6]])
    if not parts:
        raise EditError("链接里没有资产目录")
    return parts[0]  # SimReady 库:第一级目录就是一个资产(如 D00738、food_egg_chicken_b03)


def link_to_command(link: str, robosafejanus_rev: str | None) -> str:
    """把用户贴的链接换成 ``hf download`` 命令;已经是命令时只检查格式。不合规时抛 ``EditError``。"""
    link = link.strip()
    if link.startswith("hf download"):
        try:
            args = shlex.split(link)
        except ValueError as error:
            raise EditError(f"命令解析不了:{error}") from None
        opt = {k: args[i + 1] for i, k in enumerate(args[:-1]) if k.startswith("--")}
        repo = args[2] if len(args) > 2 else ""
        if repo not in ALLOWED_REPOS:
            raise EditError(f"来源 {repo or '(空)'} 不允许(只能是 RoboSafeJanus 官方和 4 个 SimReady 库)")
        if opt.get("--repo-type") != "dataset" or not SHA_RE.fullmatch(opt.get("--revision", "")) \
                or not opt.get("--include"):
            raise EditError("命令要带 --repo-type dataset、--revision <40 位 commit> 和 --include '<目录>/*'")
        _asset_dir(repo, opt["--include"].rstrip("*"))
        return " ".join(link.split())
    m = HF_LINK.search(urllib.parse.unquote(link))
    if m:
        repo, rev, path = m.groups()
        if repo not in ALLOWED_REPOS:
            raise EditError(f"来源 {repo} 不允许(只能是 RoboSafeJanus 官方和 4 个 SimReady 库)")
        folder = _asset_dir(repo, path)
        return _command(repo, rev if SHA_RE.fullmatch(rev) else _resolve_revision(repo, rev), folder)
    if link.startswith(("Assets/Object/RoboSafeJanus/", "Assets/Object/RoboDojo/")):
        if not robosafejanus_rev:
            raise EditError("不知道 RoboSafeJanus 官方用哪个 revision:贴完整的 huggingface 链接或 hf download 命令")
        return _command(rp.ROBOSAFEJANUS_REPO, robosafejanus_rev, _asset_dir(rp.ROBOSAFEJANUS_REPO, link))
    raise EditError("认不出这个链接:贴 huggingface.co / hf-mirror.com 上资产目录的网页链接、SimReady Central 的 "
                    "hf://... 路径、Assets/Object/RoboSafeJanus/... 目录或 hf download 命令")


def describe_command(cmd: str) -> str:
    try:
        args = shlex.split(cmd)
    except ValueError:
        return ""
    opt = {k: args[i + 1] for i, k in enumerate(args[:-1]) if k.startswith("--")}
    repo = args[2] if len(args) > 2 else ""
    kind = "RoboSafeJanus 官方" if repo == rp.ROBOSAFEJANUS_REPO else f"SimReady · {repo.split('/')[0]}"
    return f"{kind} · {opt.get('--include', '').rstrip('*').rstrip('/')} · {opt.get('--revision', '')[:8]}"


def seed_labels(group: str) -> list[str]:
    """从 v2 `<safe_task>.json` 的元信息与 semantic_risks 里猜的 label(括号里的英文名)。"""
    doc = rp.group_doc(group)
    words = [doc.get("target_object")]
    for rblock in (doc.get("semantic_risks") or {}).values():
        if not isinstance(rblock, dict):
            continue
        words += [rblock.get("target_object"), rblock.get("interact_object")]
        for key in ("risk_variation", "safe_variation"):
            words += (rblock.get(key) or {}).get("elements") or []
    out = []
    for w in words:
        m = re.search(r"[(（]\s*([A-Za-z][A-Za-z0-9 _\-]*)\s*[)）]", str(w or ""))
        if m:
            label = re.sub(r"[\s\-]+", "_", m.group(1).strip()).lower()
            if label not in out:
                out.append(label)
    return out


def _assets_version(sources: dict) -> str:
    return _version(json.dumps(sources, ensure_ascii=False))


def assets_load(group: str) -> dict:
    """「填资产链接」打开时:该组现有的 label → 命令、按设计文件猜的 label。"""
    data = rp.read_json(rp.ASSETS_JSON) if rp.ASSETS_JSON.exists() else {}
    sources = data.get(group) or {}
    rows = [{"label": k, "link": v, "info": describe_command(v)} for k, v in sources.items()]
    return {"group": group, "rows": rows, "suggest": [x for x in seed_labels(group) if x not in sources],
            "version": _assets_version(sources), "warn": "", "can_save": True}


def assets_save(group: str, rows: list, version: str, dry_run: bool = False) -> dict:
    """检查每一行并(``dry_run`` 为假时)写回;有一行不对就整体不写,``errors`` 按行号给原因。"""
    if not isinstance(rows, list):
        raise EditError("rows 不合法")
    data = rp.read_json(rp.ASSETS_JSON) if rp.ASSETS_JSON.exists() else {}
    old = data.get(group) or {}
    rd_rev = None
    try:
        import asset_candidates

        rd_rev = asset_candidates.robosafejanus_revision(data)
    except Exception:  # noqa: BLE001 - 只是给 Assets/Object/RoboSafeJanus/... 补 revision
        rd_rev = None
    out, errors, new = [], {}, {}
    for i, row in enumerate(rows):
        label = str((row or {}).get("label") or "").strip()
        link = str((row or {}).get("link") or "").strip()
        if not label and not link:
            continue
        try:
            if not LABEL_RE.fullmatch(label):
                raise EditError("label 用英文小写 snake_case(如 metal_tray),将来就是 sim assets 的键")
            if label in new:
                raise EditError(f"label {label} 重复了")
            if not link:
                if label in old:
                    raise EditError("链接清空了:要删掉这个物体请点 ×")
                out.append({"row": i, "label": label, "link": "", "skip": True})  # 按设计文件列出来还没填的,不写
                continue
            cmd = old[label] if old.get(label) == link else link_to_command(link, rd_rev)
            repo = shlex.split(cmd)[2]
            if repo != rp.ROBOSAFEJANUS_REPO:  # 同一个 label 在别的组也用 SimReady 时必须是同一个模型
                clash = [g for g, s in data.items() if g != group and isinstance(s, dict) and s.get(label)
                         and s[label] != cmd and shlex.split(s[label])[2:3] != [rp.ROBOSAFEJANUS_REPO]]
                if clash:
                    raise EditError(f"{', '.join(clash)} 组的 {label} 用的是另一个 SimReady 模型(挂进 Assets 都叫 "
                                    f"SimReady_{label},会冲突):用同一个链接,或者换个 label 名")
            new[label] = cmd
            out.append({"row": i, "label": label, "link": cmd, "info": describe_command(cmd)})
        except EditError as error:
            errors[i] = str(error)
            out.append({"row": i, "label": label, "link": link, "error": str(error)})
    added = [k for k in new if k not in old]
    changed = [k for k in new if k in old and new[k] != old[k]]
    removed = [k for k in old if k not in new]
    parts = (f"新增 {', '.join(added)}" if added else "", f"改了 {', '.join(changed)}" if changed else "",
             f"删掉 {', '.join(removed)}" if removed else "")
    diff = "; ".join(x for x in parts if x) or "没有改动"
    result = {"rows": out, "errors": errors, "diff": diff, "version": _assets_version(old)}
    if errors or dry_run:
        return result
    if _assets_version(old) != version:
        raise EditError("资产 JSON 里这个组在你打开之后被改过了(可能是 Claude 或终端里改的),关掉重新打开再填")
    if diff == "没有改动":
        return {**result, "message": "没有改动"}
    raw = rp.ASSETS_JSON.read_text(encoding="utf-8") if rp.ASSETS_JSON.exists() else "{}"
    data[group] = new
    rp.ASSETS_JSON.write_text(_dump(data, _indent(raw)), encoding="utf-8")
    message = f"已写回 {rp.rel(rp.ASSETS_JSON)}[{group}]:{diff}。下一步:ingest 格的「⬇ 下载资产」"
    return {**result, "message": message, "version": _assets_version(new)}


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("assets", help="看这一组的资产链接")
    s.add_argument("group")
    s = sub.add_parser("slots", help="列出一格能改的槽")
    s.add_argument("group")
    s.add_argument("stage")
    s.add_argument("task", nargs="?")
    s = sub.add_parser("show", help="看一个槽的内容")
    s.add_argument("group")
    s.add_argument("stage")
    s.add_argument("slot", type=int)
    s.add_argument("task", nargs="?")
    a = ap.parse_args()
    try:
        if a.cmd == "assets":
            data = assets_load(a.group)
        elif a.cmd == "slots":
            data = load(a.group, a.stage, a.task)
        else:
            items = slots(*_entry(a.group, a.stage, a.task))
            data = read_slot(items[a.slot]) if 0 <= a.slot < len(items) else {"error": "没有这一项"}
    except EditError as error:
        print(error, file=sys.stderr)
        return 2
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
