# ruff: noqa: E501  -- 主要是 HTML / CSS / JS 模板,长行按页面结构排版
"""看板大表的「S2 推理诊断」大类(``pipeline_page`` 引用):两列,题目构造和评测分开。

- ``S2 题目``:设计(``task/robosafejanus_tasks/<归属组>.json`` 的 ``tasks.<task>.S2``)里的 S2.1–S2.9、
  S2.7 三步计划 / 图提示词、``images.final``、``bbox``;以及生成的题库(``task/robosafejanus_s2/.../<task>_s2.json``)
  是否齐、缺图、过期。「✎」改设计;提示里给出重出题命令。
- ``S2 评测``:没评过写「未评」,评过写固定名单(``src/s2_eval/models.json``)里评完这个任务的模型的**各题平均**
  (``src/s2_eval/board.py`` 的口径)。「▶」勾模型评测(``s2_jobs.py``,只走 API,不占 GPU);
  「ⓘ」看模型 × 题号得分和题目(图 + 题干 + 选项 + 真值)。

共享任务(``same_as``,如 heat_sandwich_microwave)的题库和结果只在归属组一份:非归属组那一行照搬归属组的格子,
「▶ / ⓘ」也按归属组(``rsj_pipeline.owner_group``),不各评一份。
详情对话框的数据来自 ``/api/s2/detail``(``sync_status.StatusRequestHandler._s2_detail``),图片走 ``/media``。
"""

from __future__ import annotations

import html
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
import rsj_pipeline as rp  # noqa: E402
from ui_icons import icon  # noqa: E402

from src.s2_eval import board  # noqa: E402

PHASE = ("s2", "S2 推理诊断", "#s2", (), "S2 题目(设计 S2.1–S2.9 + 题库)→ VLM API 评测(固定名单,格子写各题平均)")
HEADS = {
    "s2_questions": ("S2 题目", "设计 task/robosafejanus_tasks/<归属组>.json 的 tasks.<task>.S2(S2.1–S2.9、S2.7 三步计划 / "
                               "图提示词、末帧、bbox)+ 生成的题库:写 X/9 题 · 题库 ✓ / 草稿 / 没有 · 缺图 / 旧图 / 过期;"
                               "✎ 改设计,重出题命令在提示里"),
    "s2_eval": ("S2 评测", "固定名单(src/s2_eval/models.json)的 VLM(API)评测:没评过写未评,评过写评完模型的各题平均;"
                           "小字 = 评完数/N 模型 · 题库过期 / 结果早于题库;▶ 勾模型评测,ⓘ 看题目和模型 × 题号得分"),
}
COLUMNS = tuple(("s2", c) for c in HEADS)

RISKY_KEYS = tuple(f"S2.{i}" for i in range(1, 10))
SAFE_KEYS = ("S2.3", "S2.6", "S2.7")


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
    ground_truth = ((s2.get("S2.3") or {}).get("ground_truth"))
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
    """「▶ Claude」:弹出 /rsj-s2 提示词(#prompt-dialog,pipeline_page.PROMPT_JS 统一处理 .cprompt)。"""
    prompt = (f"/rsj-s2 {group} {task}\n\n只做 {group} 组 {task} 任务的 S2:{todo}。"
              "有需要我决定的地方先问我,做完汇报。")
    return (f'<button type="button" class="act small cprompt" data-title="{esc(f"S2 · {task} · {group}")}" '
            f'data-prompt="{esc(prompt)}" title="给出 /rsj-s2 提示词,复制到终端里的 Claude Code">{icon("sparkle")}</button>')


def questions_cell(group: str, task: str, buttons: bool) -> str:
    """S2 题目格:设计是否齐 + 题库状态。题库是生成物,改设计后要按提示重出。"""
    g = _owner(group, task)
    shared = f"与 {g} 组共用同一份 S2 题库和结果" if g != group else ""
    s2 = _design_s2(g, task)
    level = _level(s2)
    required = _required(level, s2)
    missing = [k for k in required if k not in s2]
    plan = (s2.get("S2.7") or {}).get("plan")
    prompt = (s2.get("S2.7") or {}).get("prompt")
    final = ((s2.get("images") or {}).get("final") or {})
    final_source = final.get("source") or "last_frame"
    bbox = s2.get("bbox") or {}
    has_bbox = bool(bbox.get("box") or bbox.get("query"))
    has_box = bool(bbox.get("box"))
    q = board.questions(g, task)
    qerr = q.get("error") if q else ""
    draft_path = board.manifest_path(g, task).with_suffix(".draft.json")
    draft = q is None and draft_path.is_file()
    stale = board.staleness(g, task)
    design_rel = board._rel(rp.DESIGN_DIR / f"{g}.json")
    tip = [shared] if shared else []
    tip += [f"设计 {design_rel} · tasks.{task}.S2", f"层级:{level or '未定(S2.3 缺)'}"]
    if missing:
        tip.append("设计缺:" + ", ".join(missing))
    tip.append(f"S2.7 计划:{plan or '缺'} · 图提示词:{prompt or '缺(重出时沿用旧图)'}")
    tip.append(f"末帧:{final_source}" + (f" · 提示词{'有' if final.get('prompt') else '缺'}"
                                        if final_source == "edit" else ""))
    if level == "risky":
        tip.append("S2.2 bbox:" + (f"query={bbox.get('query')};box={bbox.get('box')}" if has_bbox else "缺(query / box)"))
    if qerr:
        tip.append(f"题库读不了:{qerr}")
    elif q:
        tip.append(f"题库:{board._rel(board.manifest_path(g, task))} · {len(q['keys'])} 题 · {q['n_samples']} 样本")
        if q["missing"]:
            tip += ["缺图片:", *q["missing"]]
    elif draft:
        tip.append(f"题库:草稿 {board._rel(draft_path)}(risky 还缺 S2.2 框,评测不读草稿)")
    else:
        tip.append("题库:还没有")
    if stale["why"]:
        tip += ["", *stale["why"]]
    tip += ["", "改完设计重出题:python -m src.s2_eval.tools.build_questions "
                f"--group {g} --tasks {task} --overwrite"]
    flags = []
    if not q and not draft:
        flags.append("没有题库")
    elif draft:
        flags.append("草稿")
    elif q and q["missing"]:
        flags.append(f"缺图 {len(q['missing'])}")
    if q and not prompt:
        flags.append("旧图")
    if stale["bank"]:
        flags.append("过期")
    if level == "risky" and not has_box:
        flags.append("缺框")
    if missing or not plan or (final_source == "edit" and not final.get("prompt")):
        flags.append("说明缺")
    if qerr or (q and q["missing"]):
        klass = "bad"
        flags.append("题目有误" if qerr else "")
    elif missing or not plan or (level == "risky" and not has_box) or not q or stale["bank"]:
        klass = "todo"
    else:
        klass = "good"
    design_todo = bool(missing or not plan or (final_source == "edit" and not final.get("prompt"))
                       or (level == "risky" and not (has_bbox or has_box)))
    collected = _has_collected(task)
    bank_todo = bool(qerr or not q or draft or stale["bank"] or (q and q["missing"]) or (level == "risky" and not has_box))
    if level and bank_todo and not collected:
        flags.append("未采集")
    if not level:
        todo = ""  # 层级没定 = 还没有 /rsj-tasks 的骨架,S2 先不做
    elif design_todo:
        todo = "写设计里的 S2(缺 " + ", ".join(missing or ["出题素材"]) + ")" + ("" if collected else ";还没采集,先不出题")
    elif bank_todo and collected:
        todo = "出题(" + " · ".join(x for x in flags if x) + ")"
    else:
        todo = ""
    main = f"{len(required) - len(missing)}/{len(required)} 题" if required else "层级未定"
    small = " · ".join(x for x in flags if x) or "—"
    claude = _claude_button(g, task, todo) if (buttons and todo) else ""
    acts = f'<div class="cacts">{claude}{_edit_button(g, task)}</div>' if buttons else ""
    return (f'<td class="st jc {klass} s2c s2q" title="{esc(chr(10).join(tip))}"><div class="ecell">'
            f'<div class="emet"><span class="jmain">{esc(main)}</span><br><small>{esc(small)}</small></div>{acts}</div></td>')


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
            tip += f"{board._rel(draft_path)}\n草稿:risky 还缺 S2.2 的框(设计 S2.bbox),补框后重出题转正;评测不读草稿"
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
        tab = "e" if done or half else "q"
        info = _open_button(g, task, tab, "看题目(图片 · 题干 · 选项 · 真值)和模型 × 题号得分,点一格看原始输出")
        play = ""
        if not stale["bank"] and not q["missing"]:
            play = (f'<button class="gact" data-kind="s2" data-group="{esc(g)}" data-task="{esc(task)}" '
                    f'title="勾选模型评 S2(只走 API,不占 GPU;点了先列每个模型已评几题)">{icon("play")}</button>'
                    f'<div class="gjob" data-group="{esc(g)}" data-task="{esc(task)}" data-kind="s2"></div>')
        elif stale["bank"]:
            tip += ["", "先按 S2 题目列里的命令重出题,再评测(现在的题库和设计不一致)"]
        acts = play + info
    return (f'<td class="st jc {klass} s2c" title="{esc(chr(10).join(tip))}"><div class="ecell"><div class="emet">'
            f'<span class="jmain">{esc(main)}</span><br><small>{esc(small)}</small></div>{acts}</div></td>')


def head(col: str) -> str:
    name, sub = HEADS[col]
    return f'<th title="{esc(sub)}">{esc(name)}</th>'


def cell(col: str, group: str, task: str | None, buttons: bool) -> str:
    if not task:
        return '<td class="st idle">·</td>'
    try:
        return questions_cell(group, task, buttons) if col == "s2_questions" else eval_cell(group, task, buttons)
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
  #s2-dialog .s2q { border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px; margin-bottom: 8px; display: grid;
    grid-template-columns: minmax(0, 1fr) auto; gap: 8px; }
  #s2-dialog .s2q .imgs { display: flex; gap: 6px; flex-wrap: wrap; justify-content: flex-end; }
  #s2-dialog .s2q img { max-height: 150px; max-width: 260px; border-radius: 4px; border: 1px solid var(--border); }
  #s2-dialog pre { white-space: pre-wrap; word-break: break-word; background: var(--panel-2); padding: 6px 8px; border-radius: 6px;
    margin: 4px 0; font-size: 12px; max-height: 320px; overflow: auto; }
  #s2-dialog .s2out { border-top: 1px solid var(--border); padding-top: 8px; }
  #s2-dialog .ok { color: var(--good-fg); } #s2-dialog .ng { color: var(--bad-fg); }
  table.pipe td.s2c small { white-space: nowrap; }
  table.pipe td.s2q { min-width: 92px; }
  table.pipe td.s2q .cacts { margin-top: 4px; }
  .s2pick { display: flex; gap: 6px; }
  .s2pick button { font: inherit; font-size: 12px; background: var(--panel); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 2px 9px; cursor: pointer; }
  .s2pick button:hover { border-color: var(--accent); }
  .s2models { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 2px 12px; margin-top: 6px; }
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
      if (it.options && it.options.length) left.append(el('div', 'muted', '选项:' + it.options.join(' / ')));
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
      pane.append(el('div', 'muted', '模型输出:'));
      pane.append(el('pre', '', o.prediction === null || o.prediction === undefined ? '(还没评)' : o.prediction));
      if (o.score) {
        pane.append(el('div', 'muted', '打分:'));
        pane.append(el('pre', '', JSON.stringify(o.score, null, 1)));
      }
    }
  }

  function matrixBlock(d, pane) {
    const t = el('table', 's2m');
    const hr = el('tr');
    hr.append(el('th', 'mname', '模型'), el('th', '', '各题平均'));
    for (const k of d.keys) { const th = el('th', '', k); th.title = d.names[k] || ''; hr.append(th); }
    hr.append(el('th', '', '已判 / 样本'));
    t.append(hr);
    const models = Object.entries(d.models).sort((a, b) => {
      const av = a[1].complete ? a[1].avg : -1 - (a[1].valid / Math.max(a[1].total, 1));
      const bv = b[1].complete ? b[1].avg : -1 - (b[1].valid / Math.max(b[1].total, 1));
      return bv - av;
    });
    let selected = null;
    for (const [m, r] of models) {
      const tr = el('tr');
      tr.append(el('td', 'mname', m + (r.complete ? '' : r.valid ? '(没评完)' : '')));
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
    body.append(el('div', 'muted', '评完 ' + d.done + '/' + Object.keys(d.models).length + ' 个模型 · 各题平均 '
      + pct(d.avg) + ' · 结果 ' + d.results_dir + '/<模型>/' + d.group + '/' + d.task + '.{pred,scored}.jsonl'));
    const qs = el('details');
    qs.open = btn.dataset.tab === 'q';
    qs.append(el('summary', '', '题目(' + d.keys.length + ' 题,' + d.items.length + ' 个样本)'));
    qs.append(questionsBlock(d));
    const ev = el('details');
    ev.open = btn.dataset.tab !== 'q';
    ev.append(el('summary', '', '模型 × 题号得分(一题 = 这道题各样本判对的比例;点一格看原始输出)'));
    const pane = el('div', 's2out');
    pane.append(el('div', 'muted', '点上表的一格,这里显示那个模型那道题的原始输出和打分。'));
    ev.append(matrixBlock(d, pane), pane);
    body.append(ev, qs);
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
