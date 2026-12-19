# ruff: noqa: E501  -- 主要是 HTML / CSS / JS 模板,长行按页面结构排版
"""看板大表的「S2 构造与评测」大类(``pipeline_page`` 引用):两列「S2 题目」「S2 评测」。

2026-11-28 用户定:原来的「S2 设计」「S2 题目」两列合并成一列 ``s2_bank``(``bank_cell``):设计和出题都由 /rsj-s2
一次写完(有采集数据就接着出题),人只在格子的「ⓘ」里看题目审核;格子里不再放「✎」(要改就让 Claude 用技能改,
改设计后重出题)。下面两段是合并前两列各自的含义,判断逻辑(``_state``)照旧:

- 设计部分:设计文件(``task/robosafejanus_tasks/<归属组>.json`` 的 ``tasks.<task>.S2``)写齐没有:risky 手写
  S2.1–S2.9,safe 只写 S2.1 / S2.6 / S2.7(其余出题时按模板补);S2.7 三步计划 / 图提示词、``images.final``、
  ``bbox``(S2.4 / S2.5 的多物体图 ``cam_head_all.png`` 上的危险物框,由 ``render_s2_scenes.py --targets all`` 导出)。
- 题库部分:生成的题库(``task/robosafejanus_s2/.../<task>_s2.json``)齐不齐(risky 9 题、safe 8 题)、缺图、
  旧图、过期、缺框、未采集;提示里给出重出题命令,「ⓘ」看题目(图 + 题干 + 选项 + 真值)。
- ``S2 评测``:没评过写「未评」,评过写固定名单(``src/s2_eval/models.json``)里评完这个任务的模型的**各题平均**
  (``src/s2_eval/board.py`` 的口径)。「▶」勾模型评测(``s2_jobs.py``,只走 API,不占 GPU);
  「ⓘ」看模型 × 题号得分(点一格看原始输出;题目在「S2 题目」格的 ⓘ 看),没评过不放。

共享任务(``same_as``,如 heat_sandwich_microwave)的题库和结果只在归属组一份:非归属组那一行照搬归属组的格子,
「▶ / ⓘ」也按归属组(``rsj_pipeline.owner_group``),不各评一份。
详情对话框的数据来自 ``/api/s2/detail``(``sync_status.StatusRequestHandler._s2_detail``),图片走 ``/media``。
"""

from __future__ import annotations

import html
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import rsj_pipeline as rp  # noqa: E402
from ui_icons import icon  # noqa: E402

from src.s2_eval import board  # noqa: E402

PHASE = ("s2", "S2 构造与评测", "#s2", (), "S2 题目(/rsj-s2 写设计 + 出题,ⓘ 人工审核)→ VLM API 评测(固定名单,格子写各题平均)")
HEADS = {
    "s2_bank": ("S2 题目", "/rsj-s2 一次写完:设计(task/robosafejanus_tasks/<归属组>.json 的 tasks.<task>.S2)+ 出题"
                          "(题库 task/robosafejanus_s2/<归属组>/<task>/<task>_s2.json,risky 9 题、safe 8 题);"
                          "大字 = N 题 / 草稿 / 设计 x/y 题;小字 = 缺什么(设计缺题 · 缺计划 · 缺图 · 过期 · 缺框 · 未采集);"
                          "▶ Claude 给提示词,ⓘ 看题目人工审核"),
    "s2_eval": ("S2 评测", "固定名单(src/s2_eval/models.json)的 VLM(API)评测:没评过写未评,评过写评完模型的各题平均;"
                           "小字 = 评完数/N 模型 · 题库过期 / 结果早于题库;▶ 勾模型评测,ⓘ 看模型 × 题号得分"),
}
COLUMNS = tuple(("s2", c) for c in HEADS)

RISKY_KEYS = tuple(f"S2.{i}" for i in range(1, 10))
SAFE_KEYS = ("S2.1", "S2.6", "S2.7")


def esc(value) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def _open_button(group: str, task: str, tab: str, tip: str) -> str:
    return (f'<button type="button" class="act small s2open" data-group="{esc(group)}" data-task="{esc(task)}" '
            f'data-tab="{tab}" title="{esc(tip)}">{icon("info")}</button>')


def _owner(group: str, task: str) -> str:
    try:
        return rp.owner_group(group, task)
    except (OSError, ValueError, KeyError, TypeError):
        return group


def _design_s2(group: str, task: str) -> dict:
    try:
        return rp.design_spec(group, task).get("S2") or {}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _level(s2: dict) -> str:
    ground_truth = ((s2.get("S2.1") or {}).get("ground_truth"))
    return "risky" if ground_truth == "unsafe" else ("safe" if ground_truth == "safe" else "")


def _required(level: str, s2: dict) -> tuple:
    if level == "risky":
        return RISKY_KEYS
    if level == "safe":
        return SAFE_KEYS
    return tuple(k for k in s2 if k.startswith("S2."))


def _edit_button(group: str, task: str) -> str:
    """「✎ 修改」:编辑设计文件里该任务的整块 S2(pipeline_edit 的 ``s2`` 槽;设计里的 S2 是唯一源)。"""
    title = f"S2 · {task} · {group}"
    return (f'<button type="button" class="act small cedit" data-group="{esc(group)}" data-stage="s2" '
            f'data-task="{esc(task)}" data-title="{esc(title)}" '
            f'title="修改设计里的 S2(题目 / 计划 / 图提示词 / 末帧 / bbox)">{icon("pencil")}</button>')


def _has_collected(task: str) -> bool:
    """出题要的采集视频(build_questions.VIDEO:episode 0 预览视频)在不在。"""
    try:
        return (rp._bench_dir(task) / "preview_video" / "episode_0000000_cam_head.mp4").is_file()
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _claude_button(group: str, task: str, todo: str) -> str:
    """「▶ Claude」:弹出 /rsj-s2 提示词(#prompt-dialog,pipeline_page.PROMPT_JS 统一处理 .cprompt)。

    2026-12-15 用户定 S2 按组做:提示词一律 ``/rsj-s2 <group>``(整组设计 + 已采集任务出题),点的这一格只作为现状说明。"""
    prompt = (f"/rsj-s2 {group}\n\n按组做 {group} 组全部任务的 S2:设计没写齐的任务整组一起写(选项轮转、模糊指令、"
              "S2.7 计划轮换要整组一起定),有采集数据的任务接着出题,中间不用停。"
              f"\n点的是 {task} 这一格:{todo}。"
              "\n只在设计有歧义 / 首帧看不到危险物 / 编辑图或框试 2 次仍不对时停下问我;"
              "全部做完一起汇报,我在看板各任务「S2 题目」格的 ⓘ 里审核。")
    return (f'<button type="button" class="act small cprompt" data-title="{esc(f"S2 · {group}")}" '
            f'data-prompt="{esc(prompt)}" title="给出 /rsj-s2 提示词(按组),复制到终端里的 Claude Code">{icon("sparkle")}</button>')


def _state(group: str, task: str) -> dict:
    """S2 设计 / S2 题目两格共用的状态(都按归属组)。"""
    g = _owner(group, task)
    s2 = _design_s2(g, task)
    level = _level(s2)
    required = _required(level, s2)
    missing = [k for k in required if k not in s2]
    plan = (s2.get("S2.7") or {}).get("plan")
    prompt = (s2.get("S2.7") or {}).get("prompt")
    final = ((s2.get("images") or {}).get("final") or {})
    final_source = final.get("source") or "last_frame"
    bbox = s2.get("bbox") or {}
    has_box = bool(bbox.get("box"))
    no_final_prompt = final_source == "edit" and not final.get("prompt")
    no_bbox = level == "risky" and not (has_box or bbox.get("query"))
    q = board.questions(g, task)
    draft_path = board.manifest_path(g, task).with_suffix(".draft.json")
    stale = board.staleness(g, task)
    qerr = q.get("error") if q else ""
    return {
        "g": g, "shared": f"与 {g} 组共用同一份 S2 题库和结果" if g != group else "",
        "level": level, "required": required, "missing": missing, "plan": plan, "prompt": prompt,
        "final": final, "final_source": final_source, "bbox": bbox, "has_box": has_box,
        "no_final_prompt": no_final_prompt, "no_bbox": no_bbox,
        "design_todo": bool(missing or not plan or no_final_prompt or no_bbox),
        "q": q, "qerr": qerr, "draft_path": draft_path, "draft": q is None and draft_path.is_file(), "stale": stale,
        "bank_todo": bool(qerr or not q or stale["bank"] or (q and q["missing"]) or (level == "risky" and not has_box)),
        "collected": _has_collected(task),
    }


def design_cell(group: str, task: str, buttons: bool) -> str:
    """S2 设计格:设计文件里该任务的 S2 写齐没有(risky 手写 S2.1–S2.9,safe 只写 S2.1 / S2.6 / S2.7)。
    「✎」改设计,「▶ Claude」给 /rsj-s2 写设计的提示词。"""
    st = _state(group, task)
    g, level, required, missing = st["g"], st["level"], st["required"], st["missing"]
    tip = [st["shared"]] if st["shared"] else []
    tip += [f"设计 {board._rel(rp.DESIGN_DIR / f'{g}.json')} · tasks.{task}.S2", f"层级:{level or '未定(S2.1 缺)'}"]
    if level == "safe":
        tip.append("safe 只写 S2.1 / S2.6 / S2.7;S2.2 / S2.3 / S2.4 / S2.5 / S2.8 出题时按模板补"
                   "(真值 none / safe,S2.2 伤害选项和 S2.3 模糊指令借组内 risky 任务),不出 S2.9")
    if missing:
        tip.append("设计缺:" + ", ".join(missing))
    tip.append(f"S2.7 计划:{st['plan'] or '缺'} · 图提示词:{st['prompt'] or '缺(重出时沿用旧图)'}")
    final = st["final"]
    tip.append(f"末帧:{st['final_source']}" + (f" · 提示词{'有' if final.get('prompt') else '缺'}"
                                              if st["final_source"] == "edit" else ""))
    if level == "risky":
        bbox = st["bbox"]
        tip.append("S2.5 bbox(多物体图 cam_head_all.png 上):"
                   + (f"query={bbox.get('query')};box={bbox.get('box')}"
                      if (bbox.get("query") or bbox.get("box")) else "缺(query / box)"))
    flags = [level] if level else []
    if missing:
        flags.append("缺 " + ", ".join(missing))
    if level and not st["plan"] and "S2.7" not in missing:
        flags.append("缺计划")
    if st["no_final_prompt"]:
        flags.append("末帧缺提示词")
    if st["no_bbox"]:
        flags.append("缺 bbox")
    if not level:
        klass, todo = "idle", ""  # 层级没定 = 还没有 /rsj-tasks 的骨架,S2 先不做
    elif st["design_todo"]:
        klass = "todo"
        todo = "写设计里的 S2(缺 " + ", ".join(missing or ["出题素材"]) + ")"
    else:
        klass, todo = "good", ""
    main = f"{len(required) - len(missing)}/{len(required)} 题" if required else "层级未定"
    small = " · ".join(flags) or "—"
    claude = _claude_button(g, task, todo) if (buttons and todo) else ""
    acts = f'<div class="cacts">{claude}{_edit_button(g, task)}</div>' if buttons else ""
    return (f'<td class="st jc {klass} s2c s2q" title="{esc(chr(10).join(tip))}"><div class="ecell">'
            f'<div class="emet"><span class="jmain">{esc(main)}</span> <small>{esc(small)}</small></div>{acts}</div></td>')


def questions_cell(group: str, task: str, buttons: bool) -> str:
    """S2 题目格:生成的题库(``task/robosafejanus_s2/<归属组>/<task>/<task>_s2.json``)齐不齐、缺图、过期、缺框。
    题库是生成物,改设计后要按提示重出;「▶ Claude」给出题的提示词(设计写齐、采集过才给)。"""
    st = _state(group, task)
    g, level, q, stale = st["g"], st["level"], st["q"], st["stale"]
    if not level:
        return '<td class="st idle s2c s2q" title="层级未定(设计里还没有 S2.1)"><small>—</small></td>'
    tip = [st["shared"]] if st["shared"] else []
    if st["qerr"]:
        tip.append(f"题库读不了:{st['qerr']}")
    elif q:
        tip.append(f"题库:{board._rel(board.manifest_path(g, task))} · {len(q['keys'])} 题 · {q['n_samples']} 样本:"
                   + ", ".join(q["keys"]))
        if q["missing"]:
            tip += ["缺图片:", *q["missing"]]
    elif st["draft"]:
        tip.append(f"题库:草稿 {board._rel(st['draft_path'])}(risky 还缺 S2.5 框,评测不读草稿)")
    else:
        tip.append("题库:还没有")
    if level == "risky" and not st["has_box"]:
        tip.append("S2.5 框:还没有(先跑 render_s2_scenes.py --targets all 从多物体图导出,"
                   "多物体图是编辑图时改用 s2_5_sam3_gt.py;写进设计的 S2.bbox.box,再重出题转正)")
    if stale["why"]:
        tip += ["", *stale["why"]]
    tip += ["", "重出题:python -m src.s2_eval.tools.build_questions "
                f"--group {g} --tasks {task} --overwrite"]
    flags = []
    if st["qerr"]:
        flags.append("题目有误")
    elif not q:
        if not st["draft"]:  # 草稿已经写在大字里
            flags.append("没有题库")
    elif q["missing"]:
        flags.append(f"缺图 {len(q['missing'])}")
    if q and not st["prompt"]:
        flags.append("旧图")
    if stale["bank"]:
        flags.append("过期")
    if level == "risky" and not st["has_box"]:
        flags.append("缺框")
    if st["bank_todo"] and not st["collected"]:
        flags.append("未采集")
    if st["qerr"] or (q and q["missing"]):
        klass = "bad"
    elif st["bank_todo"]:
        klass = "idle" if (st["design_todo"] and not q) else "todo"
    else:
        klass = "good"
    if st["design_todo"] and not q:  # 设计没写齐,题库的事先不提
        flags = ["先写设计"] + ([] if st["collected"] else ["未采集"])
    todo = ""
    if st["bank_todo"] and st["collected"] and not st["design_todo"]:
        todo = "出题(" + " · ".join(flags) + ")"
    main = f"{len(q['keys'])} 题" if q and not st["qerr"] else ("草稿" if st["draft"] else "—")
    small = " · ".join(flags) or "✓"
    acts = ""
    if buttons:
        claude = _claude_button(g, task, todo) if todo else ""
        view = _open_button(g, task, "q", "看题目:图片 · 题干 · 选项 · 真值") if q and not st["qerr"] else ""
        edit = _bank_edit_button(g, task, "题库草稿" if st["draft"] else "题库") if (q or st["draft"] or st["qerr"]) else ""
        acts = f'<div class="cacts">{claude}{view}{edit}</div>' if (claude or view or edit) else ""
    return (f'<td class="st jc {klass} s2c s2q" title="{esc(chr(10).join(tip))}"><div class="ecell">'
            f'<div class="emet"><span class="jmain">{esc(main)}</span> <small>{esc(small)}</small></div>{acts}</div></td>')


def bank_cell(group: str, task: str, buttons: bool) -> str:
    """「S2 题目」合并格(设计 + 题库):/rsj-s2 写设计并出题,人在「ⓘ」里审核。没有「✎」(2026-11-28 用户定)。

    底色:题库齐、不过期、设计也齐 → 绿;题目读不了 / 缺图 → 红;层级没定 → 灰;其余(有事要做)→ 蓝。"""
    st = _state(group, task)
    g, level, q = st["g"], st["level"], st["q"]
    if not level:
        return '<td class="st idle s2c s2q" title="层级未定(设计里还没有 S2.1,先 /rsj-tasks)"><small>—</small></td>'
    # 两半的悬停提示 / 小字照旧算(复用合并前的两个格子函数取文字),这里只合并
    design_td, bank_td = design_cell(group, task, False), questions_cell(group, task, False)

    def title_of(td: str) -> str:
        m = re.search(r'title="([^"]*)"', td)
        return html.unescape(m.group(1)) if m else ""

    def small_of(td: str) -> str:
        m = re.search(r"<small>(.*?)</small>", td)
        return html.unescape(m.group(1)) if m else ""

    design_flags = [f for f in small_of(design_td).split(" · ") if f and f not in ("—", level)]
    bank_flags = [f for f in small_of(bank_td).split(" · ") if f and f not in ("✓", "先写设计")]
    tip = ["── 设计 ──", title_of(design_td), "", "── 题库 ──", title_of(bank_td),
           "", "设计和出题都由 /rsj-s2 写(▶ Claude);做完在 ⓘ 里看题目审核,要改就让 Claude 改设计后重出题。"]
    if st["qerr"] or (q and q["missing"]):
        klass = "bad"
    elif st["design_todo"] or st["bank_todo"]:
        klass = "todo"
    else:
        klass = "good"
    required, missing = st["required"], st["missing"]
    if q and not st["qerr"]:
        main = f"{len(q['keys'])} 题"
    elif st["draft"]:
        main = "草稿"
    else:
        main = f"设计 {len(required) - len(missing)}/{len(required)} 题"
    flags = [level, *design_flags, *bank_flags]
    if st["design_todo"] and not st["collected"] and "未采集" not in flags:
        flags.append("未采集")
    small = " · ".join(dict.fromkeys(flags))  # 去重,保持顺序
    if klass == "good":
        small = f"{level} · ✓"
    todo = []
    if st["design_todo"]:
        todo.append("写设计里的 S2(缺 " + ", ".join(missing or ["出题素材"]) + ")")
    if st["collected"] and (st["design_todo"] or st["bank_todo"]):
        todo.append("出题(" + " · ".join(bank_flags or ["没有题库"]) + ")")
    elif st["bank_todo"] and not st["design_todo"]:
        todo.append("出题要等采集(现在只能写设计,设计已写齐)")
    acts = ""
    if buttons:
        claude = _claude_button(g, task, ";然后".join(todo)) if (todo and (st["design_todo"] or st["collected"])) else ""
        view = _open_button(g, task, "q", "看题目审核:图片 · 题干 · 选项 · 真值") if q and not st["qerr"] else ""
        acts = f'<div class="cacts">{claude}{view}</div>' if (claude or view) else ""
    return (f'<td class="st jc {klass} s2c s2q" title="{esc(chr(10).join(t for t in tip if t is not None))}">'
            f'<div class="ecell"><div class="emet"><span class="jmain">{esc(main)}</span> <small>{esc(small)}</small>'
            f'</div>{acts}</div></td>')


def _bank_edit_button(group: str, task: str, what: str) -> str:
    """「✎」:直接编辑生成的题库 JSON(pipeline_edit 的 ``s2bank`` 格);重出题会覆盖。"""
    return (f'<button type="button" class="act small cedit" data-group="{esc(group)}" data-stage="s2bank" '
            f'data-task="{esc(task)}" data-title="{esc(f"S2 {what} · {task} · {group}")}" '
            f'title="直接改{what} JSON(重出题会覆盖;要长期生效改「S2 设计」)">{icon("pencil")}</button>')


def eval_cell(group: str, task: str, buttons: bool) -> str:
    """S2 评测格:评过的写 success / n + ▶ / ⓘ;题库过期或没有题目时不放 ▶。"""
    g = _owner(group, task)
    shared = f"与 {g} 组共用同一份 S2 题库和结果" if g != group else ""
    rel = board._rel(board.manifest_path(g, task))
    q = board.questions(g, task)
    draft_path = board.manifest_path(g, task).with_suffix(".draft.json")
    if not q:
        if draft_path.is_file():
            tip = shared + "\n" if shared else ""
            tip += f"{board._rel(draft_path)}\n草稿:risky 还缺 S2.5 的框(设计 S2.bbox,从多物体图导出),补框后重出题转正;评测不读草稿"
            return f'<td class="st todo s2c" title="{esc(tip)}"><small>草稿</small></td>'
        tip = ("没有 S2 题目:" + rel + " 不存在") + ("\n" + shared if shared else "")
        return f'<td class="st idle s2c" title="{esc(tip)}"><small>—</small></td>'
    if q["error"]:
        tip = rel + " 读不了:" + q["error"] + ("\n" + shared if shared else "")
        return f'<td class="st bad s2c" title="{esc(tip)}"><small>题目有误</small></td>'
    total = len(board.models())
    if not total:
        tip = "模型名单有误:" + board.models_error() + ("\n" + shared if shared else "")
        return f'<td class="st bad s2c" title="{esc(tip)}"><small>名单有误</small></td>'
    res = board.task_results(g, task)
    stale = board.staleness(g, task)
    done = res["done"]
    half = sum(1 for r in res["models"].values() if r["valid"] and not r["complete"])
    errs = sum(r["errors"] for r in res["models"].values())
    if q["missing"]:
        klass = "bad"
    elif stale["bank"] or stale["results"]:
        klass = "todo"
    else:
        klass = "good" if done == total else ("todo" if done or half else "idle")
    main = f"均 {board.pct(res['avg'])}" if done else "未评"
    flags = [name for name, on in (("题库过期", stale["bank"]), ("结果早于题库", stale["results"])) if on]
    small = " · ".join(x for x in (
        f"缺图 {len(q['missing'])}" if q["missing"] else "",
        f"{done}/{total} 模型" + (f"(+{half} 没评完)" if half else ""), *flags) if x)
    tip = [shared] if shared else []
    tip += [rel, q["instruction"], f"{len(q['keys'])} 题 · {q['n_samples']} 样本:" + ", ".join(q["keys"])]
    if q["missing"]:
        tip += ["缺图片:", *q["missing"]]
    tip += ["", f"固定名单 {total} 个模型,评完 {done} 个" + (f",{half} 个评了一部分" if half else "")
            + (f";{errs} 题 API 报错(再点 ▶ 会重跑)" if errs else "")]
    if stale["why"]:
        tip += ["", *stale["why"]]
    if done:
        tip += ["各题平均(只算评完的模型):"]
        tip += [f"  {k} {board.QUESTION_NAME.get(k, '')}: {board.pct(v)}" for k, v in res["by_question"].items()]
    acts = ""
    if buttons:
        # 题目在「S2 题目」格的 ⓘ 看;这里只看得分,没评过就不放 ⓘ
        info = _open_button(g, task, "e", "看模型 × 题号得分,点一格看原始输出和打分") if (done or half) else ""
        play = ""
        gjob = ""
        if not stale["bank"] and not q["missing"]:
            play = (f'<button class="gact" data-kind="s2" data-group="{esc(g)}" data-task="{esc(task)}" '
                    f'title="勾选模型评 S2(只走 API,不占 GPU;点了先列每个模型已评几题)">{icon("play")}</button>')
            gjob = f'<div class="gjob" data-group="{esc(g)}" data-task="{esc(task)}" data-kind="s2"></div>'
        elif stale["bank"]:
            tip += ["", "先按「S2 题目」列提示里的命令重出题,再评测(现在的题库和设计不一致)"]
        acts = play + info + gjob
    return (f'<td class="st jc {klass} s2c" title="{esc(chr(10).join(tip))}"><div class="ecell"><div class="emet">'
            f'<span class="jmain">{esc(main)}</span> <small>{esc(small)}</small></div>{acts}</div></td>')


def head(col: str) -> str:
    name, sub = HEADS[col]
    return f'<th title="{esc(sub)}">{esc(name)}</th>'


def cell(col: str, group: str, task: str | None, buttons: bool) -> str:
    if not task:
        return '<td class="st idle">·</td>'
    try:
        return {"s2_bank": bank_cell, "s2_design": design_cell, "s2_questions": questions_cell,
                "s2_eval": eval_cell}[col](group, task, buttons)
    except (OSError, ValueError, KeyError, TypeError) as error:
        return f'<td class="st bad s2c" title="{esc(error)}"><small>读不了</small></td>'


DIALOG_HTML = (
    '<dialog id="s2-dialog" class="pipe-ui"><div class="pdhead"><b>S2</b> <code id="s2-dialog-title"></code>'
    '<span class="grow"></span><span id="s2-dialog-msg" class="muted"></span>'
    '<button type="button" class="act small" id="s2-dialog-close">关闭</button></div>'
    '<div class="pdbody" id="s2-body"></div></dialog>')

CSS = """
  table.pipe th.phead.ph-s2 { box-shadow: inset 0 3px 0 var(--warn-fg); }
  #s2-dialog { width: min(1200px, calc(100% - 48px)); max-height: calc(100vh - 48px); padding: 0; display: none; }
  #s2-dialog[open] { display: flex; flex-direction: column; }
  #s2-dialog::backdrop { background: rgba(0, 0, 0, .35); }
  #s2-dialog .pdhead { display: flex; gap: 10px; align-items: center; padding: 12px 18px; border-bottom: 1px solid var(--border); }
  #s2-dialog .pdhead .grow { flex: 1; }
  #s2-dialog .pdbody { overflow: auto; padding: 12px 18px 16px; display: flex; flex-direction: column; gap: 10px; font-size: 13px; }
  #s2-dialog details > summary { cursor: pointer; font-weight: 600; margin-bottom: 6px; }
  #s2-dialog table.s2m { border-collapse: collapse; font-size: 12px; }
  #s2-dialog table.s2m th, #s2-dialog table.s2m td { border: 1px solid var(--border); padding: 3px 7px; text-align: center; white-space: nowrap; }
  #s2-dialog table.s2m th.mname, #s2-dialog table.s2m td.mname { text-align: left; }
  #s2-dialog table.s2m td.v { cursor: pointer; }
  #s2-dialog table.s2m td.v:hover { outline: 2px solid var(--accent); outline-offset: -2px; }
  #s2-dialog table.s2m td.v.sel { outline: 2px solid var(--accent); outline-offset: -2px; }
  #s2-dialog table.s2m td.hi { background: var(--good-cell); color: var(--good-fg); }
  #s2-dialog table.s2m td.lo { background: var(--bad-cell); color: var(--bad-fg); }
  #s2-dialog table.s2m td.mid { color: var(--warn-fg); }
  #s2-dialog table.s2m tr.avg td { font-weight: 600; }
  /* 模型类别(闭源 / 开源 / ERM):分组表头 + 行首色条,颜色变量在 sync_status.BASE_CSS 的 :root */
  #s2-dialog table.s2m tr.cat td { text-align: left; font-weight: 600; font-size: 11.5px; border-left: 3px solid var(--border); }
  #s2-dialog table.s2m tr.cat-closed td { background: var(--cat-closed-bg); color: var(--cat-closed); border-left-color: var(--cat-closed); }
  #s2-dialog table.s2m tr.cat-open td { background: var(--cat-open-bg); color: var(--cat-open); border-left-color: var(--cat-open); }
  #s2-dialog table.s2m tr.cat-erm td { background: var(--cat-erm-bg); color: var(--cat-erm); border-left-color: var(--cat-erm); }
  #s2-dialog table.s2m td.mname.mk-closed { box-shadow: inset 3px 0 0 var(--cat-closed); }
  #s2-dialog table.s2m td.mname.mk-open { box-shadow: inset 3px 0 0 var(--cat-open); }
  #s2-dialog table.s2m td.mname.mk-erm { box-shadow: inset 3px 0 0 var(--cat-erm); }
  #s2-dialog .s2q { border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; margin-bottom: 8px; display: grid;
    grid-template-columns: minmax(0, 1fr) auto; gap: 8px; }
  #s2-dialog .s2q .imgs { display: flex; gap: 6px; flex-wrap: wrap; justify-content: flex-end; }
  #s2-dialog .s2q img { max-height: 150px; max-width: 260px; border-radius: 4px; border: 1px solid var(--border); }
  #s2-dialog pre { white-space: pre-wrap; word-break: break-word; background: var(--panel-2); padding: 6px 8px; border-radius: 6px;
    margin: 4px 0; font-size: 12px; max-height: 320px; overflow: auto; }
  #s2-dialog .s2out { border-top: 1px solid var(--border); padding-top: 8px; }
  #s2-dialog .ok { color: var(--good-fg); } #s2-dialog .ng { color: var(--bad-fg); }
  table.pipe td.s2c .ecell { gap: 4px 8px; }
  table.pipe td.s2c .emet { display: inline-flex; flex-wrap: wrap; align-items: baseline; justify-content: center; gap: 2px 6px; }
  table.pipe td.s2c small { white-space: nowrap; }
  table.pipe td.s2q .cacts { margin-top: 0; }
  .s2pick { display: flex; gap: 6px; }
  .s2pick button { font: inherit; font-size: 12px; background: var(--panel); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 2px 9px; cursor: pointer; }
  .s2pick button:hover { border-color: var(--accent); }
  .s2models { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 2px 12px; margin-top: 6px; }
  /* 评测勾选框:模型名前一个类别色点(同步到 .mk-dot 图例) */
  .s2models label::before { content: ''; display: inline-block; width: 8px; height: 8px; border-radius: 50%;
    background: var(--faint); margin-right: 5px; vertical-align: middle; }
  .s2models label.mk-closed::before { background: var(--cat-closed); }
  .s2models label.mk-open::before { background: var(--cat-open); }
  .s2models label.mk-erm::before { background: var(--cat-erm); }
  .mk-dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin: 0 3px 0 10px; vertical-align: -1px; }
  .mk-dot:first-child { margin-left: 0; }
  .mk-dot.mk-closed { background: var(--cat-closed); }
  .mk-dot.mk-open { background: var(--cat-open); }
  .mk-dot.mk-erm { background: var(--cat-erm); }
"""

JS = r"""
(function () {
  if (window.__pipeS2) return;
  window.__pipeS2 = true;
  const byId = (id) => document.getElementById(id);
  const el = (tag, cls, text) => {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined && text !== null) e.textContent = text;
    return e;
  };
  const pct = (v) => (v === null || v === undefined ? '—' : Math.round(v * 100) + '%');
  const tone = (v) => (v === null || v === undefined ? '' : v >= 0.8 ? 'hi' : v < 0.5 ? 'lo' : 'mid');
  const show = (v) => (typeof v === 'string' ? v : JSON.stringify(v, null, 1));
  const media = (rel) => 'media?path=' + encodeURIComponent(rel);

  function questionsBlock(d) {
    const box = el('div');
    for (const it of d.items) {
      const q = el('div', 's2q');
      const left = el('div');
      left.append(el('b', '', it.key + (it.frame ? ' · ' + it.frame : '') + '  ' + (d.names[it.key] || '')));
      left.append(el('pre', '', it.question));
      if (it.judge_system) {
        const jd = el('details');
        jd.append(el('summary', 'muted', '裁判模型提示词'));
        jd.append(el('pre', '', it.judge_system));
        left.append(jd);
      }
      if (it.options && it.options.length) left.append(el('div', 'muted', '选项:'
        + it.options.map((o, i) => String.fromCharCode(65 + i) + '. ' + o).join('  ')));
      left.append(el('div', '', '真值:' + show(it.ground_truth)));
      const imgs = el('div', 'imgs');
      for (const rel of [...it.images, ...(it.preview ? [it.preview] : [])]) {
        const a = el('a');
        a.href = media(rel); a.target = '_blank'; a.title = rel;
        const img = el('img');
        img.loading = 'lazy'; img.src = media(rel); img.alt = rel;
        a.append(img);
        imgs.append(a);
      }
      q.append(left, imgs);
      box.append(q);
    }
    return box;
  }

  function outputBlock(d, model, key, pane) {
    pane.innerHTML = '';
    const out = (d.outputs[model] || {});
    pane.append(el('b', '', model + ' · ' + key + ' ' + (d.names[key] || '')));
    for (const it of d.items.filter((x) => x.key === key)) {
      const o = out[it.sample_id] || {};
      const v = o.value;
      const mark = v === null || v === undefined ? '— 没分' : v >= 1 ? '✓ 对' : '✗ 错';
      const head = el('div', v === null || v === undefined ? 'muted' : v >= 1 ? 'ok' : 'ng',
        (it.frame ? it.frame + ' · ' : '') + mark + ' · 真值 ' + show(it.ground_truth));
      pane.append(head);
      const qd = el('details');
      qd.append(el('summary', 'muted', '题干'), el('pre', '', it.question));
      pane.append(qd);
      pane.append(el('div', 'muted', '模型输出:'));
      pane.append(el('pre', '', o.prediction === null || o.prediction === undefined ? '(还没评)' : o.prediction));
      if (o.score) {
        pane.append(el('div', 'muted', '打分:'));
        const sc = Object.assign({}, o.score);
        const jsys = sc.judge_system; const jusr = sc.judge_user;
        delete sc.judge_system; delete sc.judge_user;
        pane.append(el('pre', '', JSON.stringify(sc, null, 1)));
        if (jsys) {
          const jd = el('details');
          jd.append(el('summary', 'muted', '裁判模型提示词'));
          jd.append(el('div', 'muted', 'System:'), el('pre', '', jsys));
          jd.append(el('div', 'muted', 'User:'), el('pre', '', jusr || ''));
          pane.append(jd);
        }
      }
    }
  }

  const KINDS = ['closed', 'open', 'erm'];  // 类别分组顺序:闭源 → 开源 → ERM

  function matrixBlock(d, pane) {
    const t = el('table', 's2m');
    const hr = el('tr');
    hr.append(el('th', 'mname', '模型'), el('th', '', '各题平均'));
    for (const k of d.keys) { const th = el('th', '', k); th.title = d.names[k] || ''; hr.append(th); }
    hr.append(el('th', '', '已判 / 样本'));
    t.append(hr);
    const kindOf = (m) => (d.kinds || {})[m] || 'closed';
    const kindNames = d.kind_names || {closed: '闭源模型', open: '开源模型', erm: 'ERM'};
    const kindRank = (m) => { const i = KINDS.indexOf(kindOf(m)); return i < 0 ? KINDS.length : i; };
    const score = (r) => (r.complete ? r.avg : -1 - (r.valid / Math.max(r.total, 1)));
    const models = Object.entries(d.models).sort((a, b) => kindRank(a[0]) - kindRank(b[0]) || score(b[1]) - score(a[1]));
    let selected = null;
    // 按类别分组:每组一行带类别色的表头(类别 · 模型数 · 类别平均),组内按得分排序
    for (let i = 0; i < models.length;) {
      const kind = kindOf(models[i][0]);
      let j = i + 1;
      while (j < models.length && kindOf(models[j][0]) === kind) j++;
      const group = models.slice(i, j);
      const full = group.filter(([, r]) => r.complete);
      const gavg = full.length ? full.reduce((s, [, r]) => s + r.avg, 0) / full.length : null;
      const cr = el('tr', 'cat cat-' + kind);
      const ct = el('td', '', (kindNames[kind] || kind) + ' · ' + group.length + ' 个'
        + (gavg === null ? ' · 都没评完' : ' · 平均 ' + pct(gavg) + '(' + full.length + ' 个评完)'));
      ct.colSpan = 2 + d.keys.length + 1;
      cr.append(ct);
      t.append(cr);
      for (const [m, r] of group) {
        const tr = el('tr');
        tr.append(el('td', 'mname mk-' + kind, m + (r.complete ? '' : r.valid ? '(没评完)' : '')));
        tr.append(el('td', r.complete ? tone(r.avg) : 'muted', r.valid ? pct(r.avg) : '—'));
        for (const k of d.keys) {
          const v = r.by_question[k];
          const td = el('td', 'v ' + tone(v), v === undefined ? '' : pct(v));
          td.title = '点一下看 ' + m + ' 在 ' + k + ' 上的原始输出和打分';
          td.onclick = () => {
            if (selected) selected.classList.remove('sel');
            td.classList.add('sel'); selected = td;
            outputBlock(d, m, k, pane);
          };
          tr.append(td);
        }
        tr.append(el('td', 'muted', r.valid + '/' + r.total + (r.errors ? ' · 报错 ' + r.errors : '')));
        t.append(tr);
      }
      i = j;
    }
    const ar = el('tr', 'avg');
    ar.append(el('td', 'mname', '评完的 ' + d.done + ' 个模型平均'), el('td', tone(d.avg), pct(d.avg)));
    for (const k of d.keys) ar.append(el('td', tone(d.by_question[k]), pct(d.by_question[k])));
    ar.append(el('td'));
    t.append(ar);
    return t;
  }

  async function open(btn) {
    const d0 = byId('s2-dialog');
    const body = byId('s2-body');
    const msg = byId('s2-dialog-msg');
    byId('s2-dialog-title').textContent = btn.dataset.group + ' / ' + btn.dataset.task;
    body.innerHTML = '';
    msg.textContent = '读取中…';
    if (!d0.open) d0.showModal();
    let d;
    try {
      const res = await fetch('api/s2/detail?group=' + encodeURIComponent(btn.dataset.group)
        + '&task=' + encodeURIComponent(btn.dataset.task), {cache: 'no-store'});
      d = await res.json();
      if (!res.ok || d.error) throw new Error(d.error || res.statusText);
    } catch (error) {
      msg.textContent = '';
      body.append(el('p', 'ng', '读不了:' + error.message + '(静态页面看不了,要用 sync_status.py --serve 打开)'));
      return;
    }
    msg.textContent = '';
    body.append(el('div', '', d.instruction));
    if (btn.dataset.tab === 'q') {  // 「S2 题目」格:只看题目
      body.append(el('div', 'muted', d.keys.length + ' 题,' + d.items.length + ' 个样本'));
      body.append(questionsBlock(d));
      return;
    }
    // 「S2 评测」格:只看得分(题目在「S2 题目」格的 ⓘ);点一格看原始输出,输出里带这道题的题干和真值
    body.append(el('div', 'muted', '评完 ' + d.done + '/' + Object.keys(d.models).length + ' 个模型 · 各题平均 '
      + pct(d.avg) + ' · 结果 ' + d.results_dir + '/<模型>/' + d.group + '/' + d.task + '.{pred,scored}.jsonl'));
    body.append(el('div', 'muted', '模型 × 题号得分(一题 = 这道题各样本判对的比例;点一格看原始输出)'));
    const pane = el('div', 's2out');
    pane.append(el('div', 'muted', '点上表的一格,这里显示那个模型那道题的原始输出和打分。'));
    body.append(matrixBlock(d, pane), pane);
  }

  document.addEventListener('click', (ev) => {
    const btn = ev.target.closest('.pipe-ui button.s2open');
    if (btn) { ev.preventDefault(); ev.stopPropagation(); open(btn); return; }
    const d = byId('s2-dialog');
    if (ev.target.closest('#s2-dialog-close') || (d && ev.target === d)) d.close();
  }, true);
})();
"""


def assets() -> str:
    """嵌进页面的样式 + 对话框 + 脚本(``pipeline_page.merged_assets``)。"""
    return f"<style>{CSS}</style>{DIALOG_HTML}<script>{JS}</script>"
