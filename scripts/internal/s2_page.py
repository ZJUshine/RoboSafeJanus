# ruff: noqa: E501  -- 主要是 HTML / CSS / JS 模板,长行按页面结构排版
"""看板大表的「S2 推理诊断」大类(``pipeline_page`` 引用):一列(题目和评测合在一格,2026-11-26 用户定)+ 详情对话框。

格子(``s2``):题目在 ``task/robosafejanus_s2/<group>/<task>/<task>_s2.json``(S2 题目以这里为准);没评过写「N 题」,
评过写固定名单(``src/s2_eval/models.json``,改了不用重启看板)里评完这个任务的模型的**各题平均**
(``src/s2_eval/board.py`` 的口径);小字 = 题数(缺图时写缺几张)· 评完数/N 模型。
「▶」弹出计划对话框勾模型,确认后后台跑(``s2_jobs.py``,只走 API,不选机器 / GPU);
「ⓘ」打开详情:模型 × 题号得分(点一格看原始输出和打分)+ 题目(图 + 题干 + 选项 + 真值)。

同名任务在两个组里各有一份 S2 题目(如 heat_sandwich_microwave),按组分别显示,不照搬归属组。
详情对话框的数据来自 ``/api/s2/detail``(``sync_status.StatusRequestHandler._s2_detail``),图片走 ``/media``。
"""

from __future__ import annotations

import html
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from ui_icons import icon  # noqa: E402

from src.s2_eval import board  # noqa: E402

PHASE = ("s2", "S2 推理诊断", "#s2", (), "S2 题目(task/robosafejanus_s2)→ VLM API 评测(固定名单,格子写各题平均)")
HEADS = {"s2": ("S2", "题目 task/robosafejanus_s2/<group>/<task>/<task>_s2.json + 固定名单(src/s2_eval/models.json)的 VLM(API)评测:"
                     "没评过写题数,评过写评完模型的各题平均;小字 = 题数 / 缺图 · 评完数/N 模型;"
                     "▶ 勾模型评测,ⓘ 看题目和模型 × 题号得分")}
COLUMNS = tuple(("s2", c) for c in HEADS)


def esc(value) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def _open_button(group: str, task: str, tab: str, tip: str) -> str:
    return (f'<button type="button" class="act small s2open" data-group="{esc(group)}" data-task="{esc(task)}" '
            f'data-tab="{tab}" title="{esc(tip)}">{icon("info")}</button>')


def s2_cell(group: str, task: str, buttons: bool) -> str:
    """题目和评测合在一格:没评过写「N 题」,评过写「均 xx%」;小字是题数 / 缺图 · 评完数/N 模型。"""
    rel = board._rel(board.manifest_path(group, task))
    q = board.questions(group, task)
    if not q:
        draft = board.manifest_path(group, task).with_suffix(".draft.json")
        if draft.is_file():  # build_questions.py 出了题,risky 还缺 S2.2 的框(等 SAM3),评测不读草稿
            tip = f"{board._rel(draft)}\n草稿:还没有 S2.2 的框,补进 s2_group.json 后重跑 build_questions.py 转正(评测不读草稿)"
            return f'<td class="st todo s2c" title="{esc(tip)}"><span class="cmain">草稿</span><br><small>缺 S2.2 框</small></td>'
        return f'<td class="st idle s2c" title="{esc("没有 S2 题目:" + rel + " 不存在")}"><small>—</small></td>'
    if q["error"]:
        return (f'<td class="st bad s2c" title="{esc(rel + " 读不了:" + q["error"])}">'
                f'<span class="cmain">题目有误</span></td>')
    tip = [rel, q["instruction"], f"{len(q['keys'])} 题 · {q['n_samples']} 样本:" + ", ".join(q["keys"])]
    tip += ["缺图片:", *q["missing"]] if q["missing"] else []
    total = len(board.models())
    if not total:
        tip.insert(0, "模型名单有误:" + board.models_error())
        return f'<td class="st bad s2c" title="{esc(chr(10).join(tip))}"><small>名单有误</small></td>'
    res = board.task_results(group, task)
    done = res["done"]
    half = sum(1 for r in res["models"].values() if r["valid"] and not r["complete"])
    errs = sum(r["errors"] for r in res["models"].values())
    if q["missing"]:
        klass = "bad"
    else:
        klass = "good" if done == total else ("todo" if done or half else "idle")
    main = f"均 {board.pct(res['avg'])}" if done else f"{len(q['keys'])} 题"
    small = " · ".join(x for x in (
        f"缺图 {len(q['missing'])}" if q["missing"] else (f"{len(q['keys'])} 题" if done else ""),
        f"{done}/{total} 模型" + (f"(+{half} 没评完)" if half else "")) if x)
    tip += ["", f"固定名单 {total} 个模型,评完 {done} 个" + (f",{half} 个评了一部分" if half else "")
            + (f";{errs} 题 API 报错(再点 ▶ 会重跑)" if errs else "")]
    if done:
        tip += ["各题平均(只算评完的模型):"]
        tip += [f"  {k} {board.QUESTION_NAME.get(k, '')}: {board.pct(v)}" for k, v in res["by_question"].items()]
    acts = ""
    if buttons:
        tab = "e" if done or half else "q"
        acts = (f'<button class="gact" data-kind="s2" data-group="{esc(group)}" data-task="{esc(task)}" '
                f'title="勾选模型评 S2(只走 API,不占 GPU;点了先列每个模型已评几题)">{icon("play")}</button>'
                + _open_button(group, task, tab, "看题目(图片 · 题干 · 选项 · 真值)和模型 × 题号得分,点一格看原始输出")
                + f'<div class="gjob" data-group="{esc(group)}" data-task="{esc(task)}" data-kind="s2"></div>')
    return (f'<td class="st jc {klass} s2c" title="{esc(chr(10).join(tip))}"><div class="ecell"><div class="emet">'
            f'<span class="jmain">{esc(main)}</span><br><small>{esc(small)}</small></div>{acts}</div></td>')


def head(col: str) -> str:
    name, sub = HEADS[col]
    return f'<th title="{esc(sub)}">{esc(name)}</th>'


def cell(col: str, group: str, task: str | None, buttons: bool) -> str:
    if not task:
        return '<td class="st idle">·</td>'
    try:
        return s2_cell(group, task, buttons)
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
