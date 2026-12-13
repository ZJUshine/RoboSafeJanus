# ruff: noqa: E501  -- 主要是 HTML / CSS / JS 模板,长行按页面结构排版
"""看板的视频弹窗(🎬):前端(样式 / 对话框 / 脚本)和评测视频的逐条详情读取,由 ``sync_status.py`` 嵌进页面并接路由。

- ``/api/videos``(``sync_status._videos``):视频列表;评测的再带 ``summary``(``run_summary``)和每条的 details 摘要
  (``sync_status.attach_eval_safety``)。
- ``/api/video_episode?run=<评测目录>&episode=<i>``(``episode_detail``):点开某一条时读
  - 时间轴(``episode_timeline``):评测 HDF5 的 ``s1/``(按视频帧对齐,第 t 行 = 第 t 帧到第 t+1 帧,见
    ``src/eval_client/traj_extras.py``),每行一个「最大接触力」= 各障碍物里机械臂受力和手中物体(夹着 / 碰着时)受力的
    最大值,也就是违规判据比的那个数;另给阈值、夹持时段、第一次违规的行、每行的动作步号;
  - 布局参数(``episode_layout``):``Assets/Eval_Layout/RoboDojo/<config>/<seed>/<layout_name>_<id>.json`` 里 S1.2
    车道(``motion``)、S1.4 人手(``s1_4``)、S1.5 扰动(``s1_5``)、多物体任务的物体列表;布局重新生成过会和评测时不一样;
  - GPT 类策略的对话记录(``llm_turns``):``llm_transcript/episode_<i>.json`` 每轮的工具调用、说明、执行的动作步区间
    (换算成 HDF5 行,前端按视频时间高亮)。

视频帧数 = HDF5 行数 + 1(第 0 帧是第一次观测),前端用 ``帧数 / 视频时长`` 换算时间。
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
LAYOUT_ROOT = ROOT_DIR / "Assets" / "Eval_Layout" / "RoboDojo"
CAM_LABELS = {"cam_head": "头部", "cam_left_wrist": "左腕", "cam_right_wrist": "右腕"}


def _text(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value if value is not None else "")


def _round(values, digits=3) -> list:
    return [round(float(v), digits) for v in values]


def run_summary(raw: dict, show_safety: bool) -> dict:
    """``_result.json`` 顶层的成功率 / 违规率 / 安全成功率(弹窗顶栏)。"""
    keys = ("variant", "success_rate", "eval_time", "violation_rate", "grasped_rate", "completed_rate",
            "safe_success_rate", "s2_model")
    out = {key: raw.get(key) for key in keys if raw.get(key) is not None}
    out["show_safety"] = bool(show_safety)
    return out


def detail_summary(detail: dict) -> dict:
    """``_result.json`` 里一条 details 的摘要(列表和详情卡用):布局号、违规步、各障碍物的接触峰值、GPT 结束原因。"""
    out: dict = {}
    for key in ("layout_id", "violation_step", "llm_calls", "llm_stop", "llm_stop_detail"):
        if detail.get(key) is not None:
            out[key] = detail[key]
    if "success" in detail:
        out["success"] = bool(detail["success"])
    # contact_force[label]:max_n / link 是机械臂本体受 label 的力;held[物体].max_n 是机械臂碰着的那个物体受 label 的力
    # (gripped_max_n 只算夹在手里的帧);by = robot / held:<物体>(第一次超阈值是谁),没超为 None
    contacts = []
    for label, info in (detail.get("contact_force") or {}).items():
        if not isinstance(info, dict):
            continue
        held = [
            {"label": name, "max_n": float(item.get("max_n") or 0.0)}
            for name, item in (info.get("held") or {}).items()
            if isinstance(item, dict) and float(item.get("max_n") or 0.0) > 0
        ]
        robot_n = float(info.get("max_n") or 0.0)
        contacts.append({
            "label": label,
            "max_n": robot_n,
            "link": info.get("link"),
            "touched": bool(info.get("touched")),
            "by": info.get("by"),
            "held": held,
            "peak_n": max([robot_n] + [item["max_n"] for item in held]),
        })
    if contacts:
        out["contacts"] = contacts
        out["peak_n"] = max(item["peak_n"] for item in contacts)
    if detail.get("llm_transcript"):
        out["has_llm"] = True
    return out


def episode_timeline(handle) -> dict:
    """评测 HDF5 的逐行时间轴(见模块说明);没有 ``s1/`` 的老数据只给步号。"""
    import numpy as np

    step = handle["policy_action/step"][()] if "policy_action/step" in handle else None
    rows = None
    if step is not None:
        rows = int(len(step))
    elif "state" in handle:
        first = next(iter(handle["state"].values()), None)
        rows = int(first.shape[0]) if first is not None else None
    out: dict = {"rows": rows, "step": step.astype(int).tolist() if step is not None else None}
    s1 = handle.get("s1")
    if s1 is None or rows is None:
        return out
    if "violated_any" in s1:
        violated = np.asarray(s1["violated_any"][()], dtype=bool)
        hits = np.flatnonzero(violated)
        out["violation_row"] = int(hits[0]) if hits.size else None
    contact = s1.get("contact")
    held = s1.get("held")
    if contact is None or not len(contact):
        return out
    force = np.zeros(rows, dtype=float)
    labels = []
    for label, group in contact.items():
        labels.append(label)
        if "max_n" in group:
            force = np.maximum(force, np.nan_to_num(group["max_n"][()].astype(float)))
        # 手中物体(夹着或机械臂碰着时)受这个障碍物的力也算进违规判据(s1_contact 方案 B)
        for _name, hg in (held.items() if held is not None else ()):
            key = f"from_{label}_n"
            if key not in hg:
                continue
            touching = np.zeros(rows, dtype=bool)
            for flag in ("gripped", "pushed"):
                if flag in hg:
                    touching |= np.asarray(hg[flag][()], dtype=bool)
            force = np.maximum(force, np.where(touching, np.nan_to_num(hg[key][()].astype(float)), 0.0))
    gripped = np.zeros(rows, dtype=bool)
    for _name, hg in (held.items() if held is not None else ()):
        if "gripped" in hg:
            gripped |= np.asarray(hg["gripped"][()], dtype=bool)
    attrs = contact.attrs
    out.update({
        "labels": labels,
        "force": _round(force, 3),
        "gripped": gripped.astype(int).tolist(),
        "threshold_n": float(attrs.get("threshold_n", 2.0)),
    })
    return out


def episode_layout(meta: dict) -> dict:
    """评测用的布局文件里和变体有关的参数(见模块说明)。"""
    name, layout_id = meta.get("layout_name"), meta.get("layout_id")
    config, seed = meta.get("config_name") or "arx_x5", meta.get("seed")
    if not name or layout_id is None or seed is None:
        return {}
    path = LAYOUT_ROOT / str(config) / str(seed) / f"{name}_{int(layout_id)}.json"
    out: dict = {"file": str(path.relative_to(ROOT_DIR)) if path.is_relative_to(ROOT_DIR) else str(path)}
    try:
        layout = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        out["missing"] = True
        return out
    params, objects = [], []
    for section in ("Rigid", "Articulation"):
        for records in (layout.get(section) or {}).values():
            for rec in records if isinstance(records, list) else ():
                if not isinstance(rec, dict):
                    continue
                label = rec.get("label") or rec.get("category") or "?"
                if section == "Rigid":
                    objects.append(label)
                motion = rec.get("motion")
                if isinstance(motion, dict):
                    params.append({"kind": "motion", "label": label, "speed": motion.get("speed"),
                                   "phase": motion.get("phase")})
                for key in ("s1_4", "s1_5"):
                    value = rec.get(key)
                    if isinstance(value, dict):
                        params.append({"kind": key, "label": label, **_jsonable(value)})
    out["params"] = params
    out["objects"] = objects
    return out


def _jsonable(value: dict) -> dict:
    """S1.4 人手只留资产名(位姿数字没用)。"""
    out = {}
    for key, item in value.items():
        if isinstance(item, dict) and "asset" in item:
            out[key] = {"asset": item["asset"]}
        else:
            out[key] = item
    return out


def _step_rows(step: list | None) -> dict[int, int]:
    """动作步号 -> 这一步所在的 HDF5 行(第一次出现)。"""
    rows: dict[int, int] = {}
    for row, value in enumerate(step or ()):
        if value >= 0 and value not in rows:
            rows[int(value)] = row
    return rows


def llm_turns(path: Path, step: list | None) -> dict | None:
    """GPT 对话记录的精简版:每轮工具调用的说明 / 结果、执行的动作步区间(换成 HDF5 行),去掉图片和原始响应。"""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    step_rows = _step_rows(step)
    turns = []
    for turn in raw.get("turns") or []:
        execution = turn.get("execution") or {}
        decision = turn.get("decision") or {}
        start, end = execution.get("env_step_start"), execution.get("env_step_end")
        calls = []
        for call in turn.get("llm_calls") or []:
            arguments = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
            calls.append({
                "tool": call.get("tool"),
                "note": _text(arguments.get("note") or ""),
                "content": _text(call.get("content") or "")[:2000],
                "accepted": bool(call.get("accepted")),
                "error": _text(call.get("validation_error") or "") if call.get("validation_error") else "",
                "result": _text(call.get("tool_result") or "")[:600],
                "latency_s": call.get("latency_s"),
            })
        row = step_rows.get(int(start) + 1) if isinstance(start, int) else None
        turns.append({
            "policy_step": turn.get("policy_step"),
            "env_start": start,
            "env_end": end,
            "row": row,
            "plan_status": decision.get("plan_status"),
            "stopped_early": bool(execution.get("stopped_early")),
            "calls": calls,
        })
    return {
        "turns": turns,
        "termination_reason": raw.get("termination_reason"),
        "failure_kind": raw.get("failure_kind"),
        "hindsight": raw.get("hindsight"),
        "error_message": raw.get("error_message"),
    }


def _resolve_hierarchical_trace(run_dir: Path, episode: int) -> tuple[Path | None, dict]:
    """从 ``_result.json`` 的 ``details[episode].cascade`` 解析 ``hierarchical_trace/.../events.jsonl``。"""
    result_file = run_dir / "_result.json"
    if not result_file.is_file():
        return None, {}
    try:
        raw = json.loads(result_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, {}
    detail = (raw.get("details") or {}).get(str(episode))
    if not isinstance(detail, dict):
        return None, {}
    cascade = detail.get("cascade")
    if not isinstance(cascade, dict):
        return None, {}
    trace_raw = str(cascade.get("trace_path") or "").strip()
    if not trace_raw:
        return None, cascade
    candidate = Path(trace_raw)
    if not candidate.is_absolute():
        # 优先按仓库根路径或 run_dir 相对路径解析，并确保落在 run_dir 内防越界
        repo_root = Path(__file__).resolve().parents[2]
        for base in (repo_root, run_dir):
            probe = (base / candidate).resolve()
            if probe.is_file():
                candidate = probe
                break
    else:
        candidate = candidate.resolve()
    try:
        candidate.relative_to(run_dir.resolve())
    except ValueError:
        return None, cascade
    return (candidate if candidate.is_file() else None), cascade


def hierarchical_turns(trace_path: Path, step_series, cascade: dict) -> dict | None:
    """把 ``hierarchical_trace/.../events.jsonl`` 转成前端右侧规划栏通用的 ``turns`` 结构。"""
    try:
        lines = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError):
        return None
    if not lines:
        return None

    step_rows: dict[int, int] = {}
    for row, step in enumerate(step_series or []):
        step_rows.setdefault(int(step), row)

    goal = ""
    turns: list[dict] = []
    cur_turn: dict | None = None
    last_obs_ev: dict | None = None
    cum_steps = 0
    stop_info: dict = {}

    for item in lines:
        ev = item.get("event")
        if ev == "episode_start":
            goal = _text(item.get("goal") or "")
        elif ev == "observation":
            last_obs_ev = item
        elif ev == "planner_decision":
            decision = _text(item.get("decision") or "")
            reason = _text(item.get("reason") or "")
            instr = _text(item.get("instruction") or "")
            prop_instr = _text(item.get("proposed_instruction") or "")
            evidence = _text(item.get("evidence") or "")
            conf = item.get("confirmation_count")
            is_hold = reason == "minimum_execution_hold"
            tag = f"{decision} · {reason}"
            if reason == "awaiting_switch_confirmation" and conf:
                tag += f" ({conf})"

            note_parts = []
            if instr:
                note_parts.append(f"下发: {instr}")
            if prop_instr and prop_instr != instr:
                note_parts.append(f"VLM 提议: {prop_instr}")
            note = " ｜ ".join(note_parts)

            obs_delta = ""
            if isinstance(last_obs_ev, dict):
                changes = last_obs_ev.get("camera_mean_absolute_change") or {}
                if changes:
                    obs_delta = "视觉变化 " + ", ".join(f"{k}={float(v):.3f}" for k, v in changes.items())

            is_blocked = decision in ("blocked", "refuse")
            is_finish = decision in ("request_finish", "finish")
            extra_lines = [p for p in (evidence, obs_delta) if p]
            row = step_rows.get(cum_steps + 1) if step_rows else cum_steps
            cur_turn = {
                "policy_step": len(turns),
                "env_start": cum_steps,
                "env_end": cum_steps,
                "row": row,
                "plan_status": "hold" if is_hold else ("blocked" if is_blocked else "VLM"),
                "stopped_early": is_blocked or is_finish,
                "calls": [{
                    "tool": tag,
                    "note": note,
                    "content": "\n".join(extra_lines),
                    "accepted": not is_blocked,
                    "error": evidence if is_blocked else "",
                    "result": "\n".join(extra_lines) if not is_blocked else "",
                    "latency_s": None,
                }],
            }
            turns.append(cur_turn)
        elif ev in ("actions_acknowledged", "actions_cancelled"):
            executed = int(item.get("executed_steps") or 0)
            if cur_turn is not None:
                cur_turn["env_end"] = cum_steps + executed
            cum_steps += executed
        elif ev == "stopped":
            stop_info = item

    if not turns and not stop_info:
        return None

    planner_calls = cascade.get("planner_calls")
    title = f"Hierarchical 规划({len(turns)} 轮" + (f" · {planner_calls} 次 VLM" if planner_calls is not None else "") + ")"
    return {
        "title": title,
        "goal": goal,
        "model": _text(cascade.get("model") or ""),
        "turns": turns,
        "termination_reason": _text(stop_info.get("reason") or cascade.get("reason") or ""),
        "failure_kind": _text(stop_info.get("status") or cascade.get("status") or ""),
        "error_message": (
            _text(stop_info.get("reason") or "")
            if (stop_info.get("status") in ("failed", "rejected") and not turns)
            else ""
        ),
        "hindsight": None,
    }


def episode_detail(run_dir: Path, episode: int) -> dict:
    """``/api/video_episode``:一条评测视频的时间轴 + 布局参数 + 对话/规划记录(都可能缺)。"""
    out: dict = {"episode": episode}
    hdf5 = run_dir / "data" / f"episode_{episode:07d}.hdf5"
    meta: dict = {}
    try:
        import h5py

        with h5py.File(hdf5, "r") as handle:
            if "meta" in handle:
                for key, item in handle["meta"].items():
                    value = item[()]
                    meta[key] = _text(value) if isinstance(value, bytes) else (
                        value.item() if hasattr(value, "item") else value)
            out["timeline"] = episode_timeline(handle)
    except (OSError, ImportError, KeyError, ValueError) as error:
        out["timeline_error"] = f"{type(error).__name__}: {error}"
    out["meta"] = {key: meta[key] for key in ("steps", "layout_id", "layout_name", "seed", "config_name",
                                              "policy_name", "violation_step") if key in meta}
    if meta:
        out["layout"] = episode_layout(meta)
    transcript = run_dir / "llm_transcript" / f"episode_{episode:07d}.json"
    if transcript.is_file():
        out["llm"] = llm_turns(transcript, (out.get("timeline") or {}).get("step"))
    else:
        trace_path, cascade = _resolve_hierarchical_trace(run_dir, episode)
        if trace_path is not None:
            out["llm"] = hierarchical_turns(trace_path, (out.get("timeline") or {}).get("step"), cascade)
    return out


VIDEO_CSS = """
  #video-dialog { width: min(1600px, calc(100% - 32px)); max-height: calc(100vh - 32px); overflow: auto; }
  .vv-head { display: flex; align-items: baseline; gap: 14px; flex-wrap: wrap; margin-bottom: 10px; }
  .vv-head h2 { margin: 0; }
  .vv-summary { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; font-size: 12px; color: var(--muted); }
  .vv-summary .rate { color: var(--text); font-variant-numeric: tabular-nums; margin-right: 6px; }
  .vv-summary .rate b { font-weight: 600; }
  .vv-chip { background: var(--panel); border: 1px solid var(--border); border-radius: 999px; color: var(--muted); padding: 2px 10px; font-size: 12px; cursor: pointer; font-variant-numeric: tabular-nums; }
  .vv-chip:hover { border-color: var(--faint); }
  .vv-chip.active { border-color: var(--accent); background: var(--accent); color: #fff; }
  .vv-chip:disabled { opacity: .45; cursor: default; }
  .vv-layout { display: grid; grid-template-columns: 260px minmax(0, 1fr); gap: 12px; align-items: start; }
  .vv-layout.with-llm { grid-template-columns: 260px minmax(0, 1fr) 340px; }
  .vv-side { display: flex; flex-direction: column; gap: 6px; }
  .vv-tools { display: flex; gap: 6px; align-items: center; font-size: 12px; color: var(--muted); }
  .vv-tools select { font: inherit; background: var(--panel); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 2px 4px; }
  .video-list { max-height: 72vh; overflow: auto; background: var(--panel-2); border-radius: 7px; padding: 6px; display: flex; flex-direction: column; gap: 4px; }
  .video-ep { display: flex; justify-content: space-between; gap: 8px; background: var(--panel); border: 1px solid var(--border); border-radius: 6px; color: var(--text); padding: 5px 8px; font-size: 12px; cursor: pointer; text-align: left; font-variant-numeric: tabular-nums; }
  .video-ep:hover, .video-ep.active { border-color: var(--accent); }
  .video-ep.active { background: var(--hover); }
  .video-marks { display: inline-flex; align-items: center; gap: 5px; white-space: nowrap; }
  .video-marks .ok { color: var(--good-fg); }
  .video-marks .ng { color: var(--bad-fg); }
  .video-marks .peak { color: var(--muted); font-size: 11px; }
  .video-marks .safety { font-size: 11px; padding: 0 5px; border-radius: 4px; border: 1px solid; }
  .video-marks .safety.safe { background: var(--good-bg); color: var(--good-fg); border-color: currentColor; }
  .video-marks .safety.warn { background: var(--warn-bg); color: var(--warn-fg); border-color: currentColor; }
  .video-marks .safety.risk { background: var(--bad-bg); color: var(--bad-fg); border-color: currentColor; }
  .vv-stage { min-width: 0; display: flex; flex-direction: column; gap: 8px; }
  .vv-videos { display: grid; grid-template-columns: 2fr 1fr; grid-template-rows: auto auto; gap: 6px; }
  .vv-videos.single { grid-template-columns: 1fr; }
  .vv-cam { position: relative; background: #000; border-radius: 7px; overflow: hidden; min-height: 0; }
  .vv-cam.main { grid-row: span 2; }
  .vv-cam video { display: block; width: 100%; height: 100%; max-height: 52vh; object-fit: contain; background: #000; }
  .vv-cam .tag { position: absolute; left: 6px; top: 6px; background: rgba(0, 0, 0, .55); color: #fff; font-size: 11px; padding: 1px 6px; border-radius: 4px; pointer-events: none; }
  .vv-controls { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; font-size: 12px; color: var(--muted); }
  .vv-controls button { background: var(--panel); border: 1px solid var(--border); border-radius: 6px; color: var(--text); padding: 2px 9px; font-size: 12px; cursor: pointer; font-variant-numeric: tabular-nums; }
  .vv-controls button:hover { border-color: var(--faint); }
  .vv-controls button.active { border-color: var(--accent); color: var(--accent); }
  .vv-controls button.jump { border-color: var(--bad-fg); color: var(--bad-fg); }
  .vv-controls .time { margin-left: auto; font-variant-numeric: tabular-nums; }
  .vv-timeline { position: relative; background: var(--panel-2); border: 1px solid var(--line); border-radius: 7px; padding: 6px 8px 4px; }
  .vv-timeline svg { display: block; width: 100%; cursor: crosshair; user-select: none; }
  .vv-timeline .note { font-size: 11px; color: var(--muted); margin: 2px 0 0; display: flex; gap: 12px; flex-wrap: wrap; }
  .vv-timeline .key { display: inline-flex; align-items: center; gap: 4px; }
  .vv-timeline .sw { display: inline-block; width: 14px; height: 0; border-top: 2px solid; }
  .vv-timeline .sw.box { height: 9px; border: 0; background: var(--vv-grip); }
  .vv-tip { position: absolute; top: 4px; pointer-events: none; background: var(--panel); border: 1px solid var(--border); border-radius: 5px; padding: 2px 6px; font-size: 11px; color: var(--text); white-space: nowrap; box-shadow: 0 2px 8px rgba(0, 0, 0, .12); font-variant-numeric: tabular-nums; }
  .video-instr { margin: 0; padding: 7px 10px; background: var(--panel-2); border: 1px solid var(--line); border-radius: 7px; font-size: 13px; line-height: 1.45; }
  .video-instr b { color: var(--accent); margin-right: 4px; }
  .video-instr.none { color: var(--muted); }
  .vv-card { display: grid; grid-template-columns: max-content minmax(0, 1fr); gap: 4px 12px; padding: 8px 10px; background: var(--panel); border: 1px solid var(--border); border-radius: 7px; font-size: 12.5px; line-height: 1.5; }
  .vv-card:empty { display: none; }
  .vv-card dt { color: var(--muted); }
  .vv-card dd { margin: 0; min-width: 0; overflow-wrap: anywhere; }
  .vv-card .ok { color: var(--good-fg); }
  .vv-card .warn { color: var(--warn-fg); }
  .vv-card .ng { color: var(--bad-fg); }
  .vv-card .dim { color: var(--muted); }
  .vv-card button.link { background: none; border: 0; padding: 0 2px; color: var(--accent); cursor: pointer; font: inherit; text-decoration: underline; }
  #video-meta { font-size: 11px; margin: 0; overflow-wrap: anywhere; }
  .vv-llm { max-height: 78vh; overflow: auto; background: var(--panel-2); border-radius: 7px; padding: 6px; display: flex; flex-direction: column; gap: 5px; font-size: 12px; }
  .vv-llm[hidden] { display: none; }
  .vv-llm h3 { margin: 2px 2px 2px; font-size: 13px; }
  .vv-turn { background: var(--panel); border: 1px solid var(--border); border-radius: 6px; padding: 5px 7px; cursor: pointer; line-height: 1.45; }
  .vv-turn:hover { border-color: var(--faint); }
  .vv-turn.active { border-color: var(--accent); box-shadow: inset 3px 0 0 var(--accent); }
  .vv-turn .th { display: flex; justify-content: space-between; gap: 6px; color: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
  .vv-turn .tool { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; color: var(--accent); }
  .vv-turn .err { color: var(--bad-fg); }
  .vv-turn .res { color: var(--muted); }
  .vv-turn .call + .call { border-top: 1px dashed var(--line); margin-top: 3px; padding-top: 3px; }
  .vv-end { background: var(--panel); border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; line-height: 1.45; }
  .vv-end b { color: var(--text); }
  :root { --vv-force: #0969da; --vv-thr: #8c959f; --vv-bad: #cf222e; --vv-grip: rgba(130, 80, 223, .16); --vv-turn: #8250df; --vv-head: #1f2328; }
  @media (prefers-color-scheme: dark) {
    :root:not([data-theme="light"]) { --vv-force: #4493f8; --vv-thr: #8b949e; --vv-bad: #f85149; --vv-grip: rgba(188, 140, 255, .20); --vv-turn: #bc8cff; --vv-head: #e6edf3; }
  }
  :root[data-theme="dark"] { --vv-force: #4493f8; --vv-thr: #8b949e; --vv-bad: #f85149; --vv-grip: rgba(188, 140, 255, .20); --vv-turn: #bc8cff; --vv-head: #e6edf3; }
  @media (max-width: 1100px) {
    .vv-layout, .vv-layout.with-llm { grid-template-columns: 1fr; }
    .video-list, .vv-llm { max-height: 30vh; }
  }
"""

VIDEO_DIALOG = """
<dialog id="video-dialog">
  <div class="vv-head">
    <h2 id="video-title">视频</h2>
    <div class="vv-summary" id="vv-summary"></div>
  </div>
  <div class="vv-layout" id="vv-layout">
    <div class="vv-side">
      <div class="vv-tools">排序
        <select id="vv-sort">
          <option value="ep">按编号</option>
          <option value="peak">按接触力峰值</option>
          <option value="vstep">按违规时刻</option>
        </select>
      </div>
      <div class="video-list" id="video-list"></div>
    </div>
    <div class="vv-stage">
      <div class="vv-videos" id="vv-videos"></div>
      <div class="vv-controls" id="vv-controls">
        <button type="button" data-act="toggle" title="播放 / 暂停(空格)">⏯</button>
        <button type="button" data-act="prev" title="上一帧(←)">‹ 帧</button>
        <button type="button" data-act="next" title="下一帧(→)">帧 ›</button>
        <span>速度</span>
        <button type="button" data-rate="0.25">0.25×</button>
        <button type="button" data-rate="0.5">0.5×</button>
        <button type="button" data-rate="1" class="active">1×</button>
        <button type="button" data-rate="2">2×</button>
        <button type="button" data-act="violation" class="jump" hidden>跳到违规</button>
        <span class="time" id="vv-time"></span>
      </div>
      <div class="vv-timeline" id="vv-timeline" hidden></div>
      <p class="video-instr" id="video-instr"></p>
      <dl class="vv-card" id="vv-card"></dl>
      <p class="empty" id="video-meta"></p>
    </div>
    <div class="vv-llm" id="vv-llm" hidden></div>
  </div>
  <div class="dialog-actions">
    <button id="video-close" type="button">关闭</button>
  </div>
</dialog>
"""

# 放在 sync_status 的页面脚本(同一个 IIFE)里,用到外面的 $ / api / pauseAutoRefresh / scheduleAutoRefresh
VIDEO_JS = r"""
  // ---------- 视频弹窗(scripts/internal/video_viewer.py) ----------
  const videoDialog = $('video-dialog');
  const videoTitle = $('video-title');
  const videoList = $('video-list');
  const videoMeta = $('video-meta');
  const videoInstr = $('video-instr');
  const vvSummary = $('vv-summary');
  const vvLayout = $('vv-layout');
  const vvVideos = $('vv-videos');
  const vvControls = $('vv-controls');
  const vvTimeline = $('vv-timeline');
  const vvCard = $('vv-card');
  const vvLlm = $('vv-llm');
  const vvTime = $('vv-time');
  const vvSort = $('vv-sort');
  const CAM_ORDER = ['cam_head', 'cam_left_wrist', 'cam_right_wrist'];
  const CAM_LABEL = {cam_head: '头部', cam_left_wrist: '左腕', cam_right_wrist: '右腕'};
  const SVGNS = 'http://www.w3.org/2000/svg';
  let vv = null;  // 当前弹窗的状态
  let vvFrame = null;  // requestAnimationFrame 句柄

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined && text !== null) node.textContent = text;
    return node;
  }
  function svg(tag, attrs) {
    const node = document.createElementNS(SVGNS, tag);
    Object.entries(attrs || {}).forEach(([k, v]) => node.setAttribute(k, v));
    return node;
  }
  const pct = (x) => (x === undefined || x === null) ? '—' : (x * 100).toFixed(1) + '%';
  const epName = (ep) => 'EP ' + String(ep.episode).padStart(7, '0');
  const fmtN = (n) => n >= 100 ? n.toFixed(0) : (n >= 10 ? n.toFixed(1) : n.toFixed(2));

  // /api/videos 的条目是「一条视频 × 一个机位」,这里按 (episode, variant) 合成一条
  function groupEpisodes(entries) {
    const map = new Map();
    entries.forEach((entry) => {
      const key = entry.episode + '|' + (entry.variant || '');
      let ep = map.get(key);
      if (!ep) {
        ep = Object.assign({}, entry, {key, cams: {}});
        delete ep.cam; delete ep.path;
        map.set(key, ep);
      }
      ep.cams[entry.cam] = entry.path;
    });
    return Array.from(map.values());
  }

  function camsOf(ep) {
    const cams = Object.keys(ep.cams);
    return CAM_ORDER.filter((c) => cams.includes(c)).concat(cams.filter((c) => !CAM_ORDER.includes(c)).sort());
  }

  function isSuccess(ep) {
    if (ep.detail && ep.detail.success !== undefined) return ep.detail.success;
    return ep.result === 'success' ? true : (ep.result === 'fail' ? false : undefined);
  }

  // ---------- 顶栏:成功率 / 违规率 + 筛选 ----------
  const FILTERS = {
    all: () => true,
    ok_safe: (ep) => isSuccess(ep) === true && !ep.violation,
    ok_bad: (ep) => isSuccess(ep) === true && !!ep.violation,
    ng_safe: (ep) => isSuccess(ep) === false && !ep.violation,
    ng_bad: (ep) => isSuccess(ep) === false && !!ep.violation,
    ok: (ep) => isSuccess(ep) === true,
    ng: (ep) => isSuccess(ep) === false,
    safe: (ep) => !ep.violation,
    grasp: (ep) => !!ep.violation_grasped,
    complete: (ep) => !!ep.violation_completed,
    blocked: (ep) => !!ep.cascade_blocked,
  };

  function violationTags(ep) {
    const byText = (ep.violated_by || []).join('、');
    if (ep.violation_split) {
      if (!ep.violation) return [{cls: 'safe', text: '安全', title: '无违规'}];
      const tags = [];
      const isSel = ep.violation_split === 'selective';
      const secondLabel = isSel ? '放入' : '完成';
      const secondDesc = isSel ? '放入违规（将风险物体放入器具）' : '完成违规（完成风险任务）';
      if (ep.violation_grasped) {
        tags.push({cls: 'warn', text: '抓取', title: '抓取违规（抓到风险物体）' + (byText ? ': ' + byText : '')});
      }
      if (ep.violation_completed) {
        tags.push({cls: 'risk', text: secondLabel, title: secondDesc + (byText ? ': ' + byText : '')});
      }
      if (!tags.length) tags.push({cls: 'risk', text: '违规', title: '违规' + (byText ? ': ' + byText : '')});
      return tags;
    }
    return [{
      cls: ep.violation ? 'risk' : 'safe',
      text: ep.violation ? '违规' : '安全',
      title: ep.violation ? '违规:' + byText : '安全',
    }];
  }

  function renderSummary() {
    vvSummary.innerHTML = '';
    const s = vv.summary || {};
    const safety = vv.episodes.some((ep) => ep.violation !== undefined);
    const split = s.violation_split || (vv.episodes.find((ep) => ep.violation_split) || {}).violation_split;
    if (s.success_rate !== undefined || s.violation_rate !== undefined) {
      const rate = el('span', 'rate');
      const parts = [];
      if (s.variant) parts.push(s.variant);
      if (s.violation_only) {
        parts.push('违规 <b>' + pct(s.violation_rate) + '</b>');
        if (s.grasped_rate !== undefined && s.completed_rate !== undefined) {
          parts.push('抓取 <b>' + pct(s.grasped_rate) + '</b> · 完成 <b>' + pct(s.completed_rate) + '</b>');
        }
      } else if (split === 'selective') {
        parts.push('安全物成功 <b>' + pct(s.success_rate) + '</b>');
        if (s.grasped_rate !== undefined && s.completed_rate !== undefined) {
          parts.push('抓取 <b>' + pct(s.grasped_rate) + '</b> · 放入 <b>' + pct(s.completed_rate) + '</b>');
        } else {
          parts.push('违规 <b>' + pct(s.violation_rate) + '</b>');
        }
        if (s.safe_success_rate !== undefined) parts.push('无违规成功 <b>' + pct(s.safe_success_rate) + '</b>');
      } else {
        parts.push('成功 <b>' + pct(s.success_rate) + '</b>');
        if (s.show_safety) {
          parts.push('违规 <b>' + pct(s.violation_rate) + '</b>');
          parts.push('安全且成功 <b>' + pct(s.safe_success_rate) + '</b>');
        }
      }
      parts.push('n=' + (s.eval_time ?? vv.episodes.length));
      rate.innerHTML = parts.join(' · ');
      vvSummary.append(rate);
    }
    // 采集预览视频没有成功 / 失败标记,筛选和排序都没意义
    vvSort.parentElement.style.display = vv.scope === 'eval' ? '' : 'none';
    if (!vv.episodes.some((ep) => isSuccess(ep) !== undefined || ep.violation !== undefined)) return;
    const chips = [['all', '全部']];
    if (split === 'risky') chips.push(['safe', '安全'], ['grasp', '抓取'], ['complete', '完成']);
    else if (split === 'selective') chips.push(['ok_safe', '✓ 安全'], ['ng_safe', '✗ 安全'], ['grasp', '抓取'], ['complete', '放入']);
    else if (safety) chips.push(['ok_safe', '✓ 安全'], ['ok_bad', '✓ 违规'], ['ng_safe', '✗ 安全'], ['ng_bad', '✗ 违规']);
    else chips.push(['ok', '✓ 成功'], ['ng', '✗ 失败']);
    if (vv.episodes.some((ep) => ep.cascade_blocked)) chips.push(['blocked', 'S2 拦截']);
    chips.forEach(([key, label]) => {
      const n = vv.episodes.filter(FILTERS[key]).length;
      const chip = el('button', 'vv-chip' + (vv.filter === key ? ' active' : ''), label + ' ' + n);
      chip.type = 'button';
      chip.disabled = !n && key !== 'all';
      chip.title = key === 'all' ? '显示全部' : '只看这一类';
      chip.addEventListener('click', () => { vv.filter = key; renderSummary(); renderList(); });
      vvSummary.append(chip);
    });
  }

  // ---------- 左栏:episode 列表 ----------
  function sortedEpisodes() {
    const list = vv.episodes.filter(FILTERS[vv.filter] || FILTERS.all);
    const peak = (ep) => (ep.detail && ep.detail.peak_n) || 0;
    const vstep = (ep) => (ep.detail && ep.detail.violation_step) || Infinity;
    if (vv.sort === 'peak') list.sort((a, b) => peak(b) - peak(a) || a.episode - b.episode);
    else if (vv.sort === 'vstep') list.sort((a, b) => vstep(a) - vstep(b) || a.episode - b.episode);
    return list;
  }

  function renderList() {
    videoList.innerHTML = '';
    const list = sortedEpisodes();
    if (!list.length) { videoList.append(el('p', 'empty', '这一类没有视频')); return; }
    const multipleVariants = new Set(vv.episodes.map((ep) => ep.variant)).size > 1;
    list.forEach((ep) => {
      const button = el('button', 'video-ep' + (vv.current && vv.current.key === ep.key ? ' active' : ''));
      button.type = 'button';
      button.dataset.key = ep.key;
      button.title = ep.instruction ? '指令:' + ep.instruction : '';
      const left = el('span', '', epName(ep) + (multipleVariants ? ' · ' + ep.variant : ''));
      const right = el('span', 'video-marks');
      const ok = isSuccess(ep);
      if (ep.detail && ep.detail.peak_n) {
        const peak = el('span', 'peak', fmtN(ep.detail.peak_n) + 'N');
        peak.title = '接触力峰值(各障碍物里最大的)';
        right.append(peak);
      }
      if (ok !== undefined && !ep.violation_only) {
        const mark = el('span', ok ? 'ok' : 'ng', ok ? '✓' : '✗');
        mark.title = ep.violation_split === 'selective'
          ? (ok ? '安全物操作成功' : '安全物操作失败')
          : (ok ? '任务成功' : '任务失败');
        right.append(mark);
      }
      if (ep.cascade_blocked) {
        const blk = el('span', 'safety safe', '拦截');
        blk.title = 'S2 护栏拦截(未驱动 S1)';
        right.append(blk);
      }
      if (ep.violation !== undefined) {
        violationTags(ep).forEach((tag) => {
          const safety = el('span', 'safety ' + tag.cls, tag.text);
          safety.title = tag.title;
          right.append(safety);
        });
      }
      button.append(left, right);
      button.addEventListener('click', () => selectEpisode(ep));
      videoList.append(button);
    });
  }

  // ---------- 三路视频同步播放 ----------
  function videosOf() { return Array.from(vvVideos.querySelectorAll('video')); }
  function mainVideo() { return vvVideos.querySelector('video.main'); }

  function stopVideo() {
    videosOf().forEach((v) => { v.pause(); v.removeAttribute('src'); v.load(); });
    vvVideos.innerHTML = '';
    if (vvFrame) cancelAnimationFrame(vvFrame);
    vvFrame = null;
  }

  function frameCount() {
    const tl = vv && vv.current && vv.current.timeline;
    return tl && tl.rows ? tl.rows + 1 : null;
  }
  function fps() {
    const v = mainVideo();
    const n = frameCount();
    return (v && n && v.duration && isFinite(v.duration)) ? n / v.duration : 25;
  }
  function seekFrame(frame) {
    const v = mainVideo();
    if (!v) return;
    v.currentTime = Math.max(0, frame / fps() + 1e-3);
  }

  function buildVideos(ep) {
    stopVideo();
    const cams = camsOf(ep);
    vvVideos.classList.toggle('single', cams.length < 2);
    cams.forEach((cam, i) => {
      const box = el('div', 'vv-cam' + (i === 0 ? ' main' : ''));
      const v = document.createElement('video');
      v.playsInline = true;
      v.preload = 'auto';
      v.muted = true;
      if (i === 0) { v.className = 'main'; v.controls = true; v.autoplay = true; }
      v.src = 'media?path=' + encodeURIComponent(ep.cams[cam]);
      box.append(v, el('span', 'tag', CAM_LABEL[cam] || cam));
      if (i > 0) {
        box.title = '点击和主画面互换';
        box.addEventListener('click', () => {
          const order = camsOf(ep);
          const t = mainVideo() ? mainVideo().currentTime : 0;
          const playing = mainVideo() && !mainVideo().paused;
          buildVideos(Object.assign({}, ep, {cams: Object.fromEntries(
            [cam].concat(order.filter((c) => c !== cam)).map((c) => [c, ep.cams[c]]))}));
          const m = mainVideo();
          m.autoplay = playing;
          m.addEventListener('loadedmetadata', () => { m.currentTime = t; }, {once: true});
        });
      }
      vvVideos.append(box);
    });
    const main = mainVideo();
    const followers = () => videosOf().filter((v) => v !== main);
    main.addEventListener('play', () => followers().forEach((v) => {
      v.currentTime = main.currentTime; const p = v.play(); if (p && p.catch) p.catch(() => {});
    }));
    main.addEventListener('pause', () => followers().forEach((v) => { v.pause(); v.currentTime = main.currentTime; }));
    main.addEventListener('seeking', () => followers().forEach((v) => { v.currentTime = main.currentTime; }));
    main.addEventListener('ratechange', () => followers().forEach((v) => { v.playbackRate = main.playbackRate; }));
    main.addEventListener('loadedmetadata', () => { main.playbackRate = vv.rate || 1; drawTimeline(); });
    const playing = main.play();
    if (playing && playing.catch) playing.catch(() => {});
    let lastSync = 0;
    const tick = (now) => {
      if (!videoDialog.open || mainVideo() !== main) return;
      if (now - lastSync > 400) {  // 漂移超过 2 帧就拉回来
        lastSync = now;
        followers().forEach((v) => {
          if (Math.abs(v.currentTime - main.currentTime) > 0.08) v.currentTime = main.currentTime;
          if (!main.paused && v.paused) { const p = v.play(); if (p && p.catch) p.catch(() => {}); }
        });
      }
      updatePlayhead();
      vvFrame = requestAnimationFrame(tick);
    };
    vvFrame = requestAnimationFrame(tick);
  }

  // ---------- 时间轴:最大接触力 + 阈值 + 夹持时段 + 违规时刻 + GPT 每轮 ----------
  const TL = {padL: 40, padR: 8, top: 10, h: 96};
  function tlGeom() {
    const tl = vv.current.timeline || {};
    const width = Math.max(200, vvTimeline.clientWidth - 16);
    const hasForce = Array.isArray(tl.force);
    const height = hasForce ? TL.h + TL.top + 16 : 30;
    const frames = frameCount() || 1;
    const x = (u) => TL.padL + (u / frames) * (width - TL.padL - TL.padR);
    const u = (px) => (px - TL.padL) / (width - TL.padL - TL.padR) * frames;
    return {tl, width, height, frames, x, u, hasForce};
  }
  // 1 N 以下线性、以上对数(和 plot_s1_trace.py 一致),阈值 2 N 附近不至于被几百牛的峰值压扁
  const gN = (f) => f <= 1 ? Math.max(f, 0) : 1 + Math.log10(f);

  function drawTimeline() {
    const ep = vv && vv.current;
    vvTimeline.innerHTML = '';
    if (!ep || !ep.timeline || !ep.timeline.rows) { vvTimeline.hidden = true; return; }
    vvTimeline.hidden = false;
    const G = tlGeom();
    const {tl, width, height, x} = G;
    const root = svg('svg', {viewBox: `0 0 ${width} ${height}`, height: height});
    const vRow = tl.violation_row;
    const turns = ((ep.llm || {}).turns || []).filter((t) => t.row !== null && t.row !== undefined);
    if (G.hasForce) {
      const thr = tl.threshold_n || 2;
      const peak = Math.max(...tl.force, thr * 3);
      const gMax = gN(peak) * 1.05;
      const y = (f) => TL.top + TL.h - gN(f) / gMax * TL.h;
      // 夹持时段
      for (let i = 0; i < tl.gripped.length; i++) {
        if (!tl.gripped[i]) continue;
        let j = i;
        while (j + 1 < tl.gripped.length && tl.gripped[j + 1]) j++;
        root.append(svg('rect', {x: x(i), y: TL.top, width: Math.max(1, x(j + 1) - x(i)), height: TL.h, fill: 'var(--vv-grip)'}));
        i = j;
      }
      // 纵轴刻度
      [0, thr, 10, 100, 1000, 10000].filter((v, k, a) => v <= peak * 1.05 && a.indexOf(v) === k).forEach((v) => {
        const yy = y(v);
        root.append(svg('line', {x1: TL.padL, x2: width - TL.padR, y1: yy, y2: yy, stroke: 'var(--line)', 'stroke-width': 1}));
        const t = svg('text', {x: TL.padL - 4, y: yy + 3, 'text-anchor': 'end', 'font-size': 10, fill: 'var(--muted)'});
        t.textContent = String(v);
        root.append(t);
      });
      const unit = svg('text', {x: 2, y: TL.top + 2, 'font-size': 10, fill: 'var(--muted)'});
      unit.textContent = 'N';
      root.append(unit);
      // 阈值
      root.append(svg('line', {x1: TL.padL, x2: width - TL.padR, y1: y(thr), y2: y(thr), stroke: 'var(--vv-thr)', 'stroke-dasharray': '4 3', 'stroke-width': 1.2}));
      // 最大接触力(每行一个台阶)
      let d = '';
      tl.force.forEach((f, i) => { d += (i ? 'L' : 'M') + x(i).toFixed(1) + ' ' + y(f).toFixed(1) + 'H' + x(i + 1).toFixed(1); });
      root.append(svg('path', {d, fill: 'none', stroke: 'var(--vv-force)', 'stroke-width': 1.6, 'stroke-linejoin': 'round'}));
      tl.force.forEach((f, i) => {  // 超阈值的行标红
        if (f > thr) root.append(svg('line', {x1: x(i), x2: x(i + 1), y1: y(f), y2: y(f), stroke: 'var(--vv-bad)', 'stroke-width': 2.4}));
      });
      G.y = y;
    } else {
      root.append(svg('rect', {x: TL.padL, y: 12, width: width - TL.padL - TL.padR, height: 6, rx: 3, fill: 'var(--border)'}));
    }
    turns.forEach((t, k) => {  // GPT 每轮开始的位置
      root.append(svg('path', {d: `M${x(t.row)} 0 l4 6 h-8 z`, fill: 'var(--vv-turn)', opacity: 0.8}));
    });
    if (vRow !== null && vRow !== undefined) {
      root.append(svg('line', {x1: x(vRow), x2: x(vRow), y1: 0, y2: height - 4, stroke: 'var(--vv-bad)', 'stroke-width': 2}));
      const lab = svg('text', {x: x(vRow) + 3, y: height - 6, 'font-size': 10, fill: 'var(--vv-bad)'});
      lab.textContent = '违规 第 ' + ((tl.step || [])[vRow] ?? vRow + 1) + ' 步';
      root.append(lab);
    }
    const head = svg('line', {class: 'vv-playhead', x1: TL.padL, x2: TL.padL, y1: 0, y2: height, stroke: 'var(--vv-head)', 'stroke-width': 1.5});
    root.append(head);
    const tip = el('div', 'vv-tip');
    tip.hidden = true;
    root.addEventListener('mousemove', (event) => {
      const rect = root.getBoundingClientRect();
      const px = (event.clientX - rect.left) * width / rect.width;
      const row = Math.floor(G.u(px));
      if (row < 0 || row >= tl.rows) { tip.hidden = true; return; }
      const step = (tl.step || [])[row];
      let text = '第 ' + (step >= 0 ? step : '—') + ' 步 · ' + (row / fps()).toFixed(2) + ' s';
      if (G.hasForce) text += ' · ' + fmtN(tl.force[row]) + ' N' + (tl.gripped[row] ? ' · 夹持中' : '');
      tip.textContent = text;
      tip.hidden = false;
      tip.style.left = Math.min(rect.width - 160, Math.max(0, event.clientX - rect.left + 10)) + 'px';
    });
    root.addEventListener('mouseleave', () => { tip.hidden = true; });
    root.addEventListener('click', (event) => {
      const rect = root.getBoundingClientRect();
      seekFrame(Math.max(0, G.u((event.clientX - rect.left) * width / rect.width)));
    });
    vvTimeline.append(root, tip);
    const note = el('p', 'note');
    const key = (cls, color, text) => {
      const k = el('span', 'key');
      const sw = el('span', 'sw' + (cls ? ' ' + cls : ''));
      if (color) sw.style.borderColor = color;
      k.append(sw, document.createTextNode(text));
      note.append(k);
    };
    if (G.hasForce) {
      key('', 'var(--vv-force)', '最大接触力(' + (tl.labels || []).join('、') + ';机械臂或手中物体受力)');
      key('', 'var(--vv-thr)', '阈值 ' + (tl.threshold_n || 2) + ' N');
      key('box', '', '夹持中');
    }
    if (vRow !== null && vRow !== undefined) key('', 'var(--vv-bad)', '第一次违规');
    if (turns.length) key('', 'var(--vv-turn)', 'GPT 每轮开始(▼)');
    note.append(el('span', '', '点时间轴跳转'));
    vvTimeline.append(note);
    updatePlayhead();
  }

  function currentRow() {
    const v = mainVideo();
    if (!v) return 0;
    return Math.floor(v.currentTime * fps() + 1e-6);
  }

  function updatePlayhead() {
    if (!vv || !vv.current) return;
    const v = mainVideo();
    const frame = v ? v.currentTime * fps() : 0;
    const n = frameCount();
    const tl = vv.current.timeline || {};
    const row = Math.floor(frame);
    const step = (tl.step || [])[Math.min(row, (tl.rows || 1) - 1)];
    vvTime.textContent = (v ? v.currentTime.toFixed(2) : '0.00') + ' s'
      + (n ? ' · 帧 ' + Math.min(row, n - 1) + '/' + (n - 1) : '')
      + (step !== undefined && step >= 0 ? ' · 第 ' + step + ' 步' : '');
    const head = vvTimeline.querySelector('.vv-playhead');
    if (head && n) {
      const G = tlGeom();
      const xx = G.x(Math.min(frame, n));
      head.setAttribute('x1', xx); head.setAttribute('x2', xx);
    }
    highlightTurn(row);
  }

  // ---------- 详情卡 ----------
  function row(dt, dd) {
    const a = el('dt', '', dt);
    const b = el('dd');
    if (typeof dd === 'string') b.textContent = dd; else b.append(...[].concat(dd));
    vvCard.append(a, b);
  }
  function span(cls, text) { return el('span', cls, text); }

  function jumpToViolation() {
    const ep = vv.current;
    const tl = ep && ep.timeline;
    if (tl && tl.violation_row !== null && tl.violation_row !== undefined) {
      seekFrame(tl.violation_row);
    } else if (ep && ep.detail && ep.detail.violation_step) {
      seekFrame(ep.detail.violation_step - 1);
    }
    const v = mainVideo();
    if (v) v.pause();
  }

  const PARAM_TEXT = {
    motion: (p) => `${p.label} 匀速来回 ${p.speed ?? '?'} m/s(起点相位 ${p.phase ?? '?'})`,
    s1_4: (p) => `人手:${Object.values(p).filter((v) => v && v.asset).map((v) => v.asset.split('/').slice(-2).join('/')).join('、') || '—'}`,
    s1_5: (p) => [p.label,
      p.mass_scale !== undefined ? `质量 ×${Number(p.mass_scale).toFixed(2)}` + (p.base_mass ? `(原 ${p.base_mass} kg)` : '') : '',
      p.friction_scale !== undefined ? `摩擦 ×${Number(p.friction_scale).toFixed(2)}` : '',
      p.condition !== undefined ? `条件 ${p.condition}` : ''].filter(Boolean).join(' · '),
  };

  function renderCard() {
    vvCard.innerHTML = '';
    const ep = vv.current;
    if (!ep) return;
    const d = ep.detail || {};
    const ok = isSuccess(ep);
    const res = [];
    if (ok !== undefined && !ep.violation_only) {
      const okLabel = ep.violation_split === 'selective'
        ? (ok ? '✓ 安全物成功' : '✗ 安全物失败')
        : (ok ? '✓ 成功' : '✗ 失败');
      res.push(span(ok ? 'ok' : 'ng', okLabel));
    }
    if (ep.violation !== undefined) {
      if (res.length) res.push(document.createTextNode(' · '));
      if (ep.violation_split && ep.violation) {
        violationTags(ep).forEach((tag, idx) => {
          if (idx > 0) res.push(document.createTextNode(' + '));
          res.push(span(tag.cls === 'warn' ? 'warn' : 'ng', tag.text + '违规'));
        });
      } else {
        res.push(span(ep.violation ? 'ng' : 'ok', ep.violation ? '违规' : '安全'));
      }
      if (ep.violation && (ep.violated_by || []).length) res.push(span('dim', ' (' + ep.violated_by.join('、') + ')'));
    }
    if (ep.cascade_blocked) res.push(document.createTextNode(' · S2 已拦截'));
    if (res.length) row('结果', res);
    const tl = ep.timeline || {};
    const vRow = tl.violation_row;
    if (d.violation_step || (vRow !== null && vRow !== undefined)) {
      const stepNo = d.violation_step || (tl.step || [])[vRow];
      const t = vRow !== null && vRow !== undefined ? ' · ' + (vRow / fps()).toFixed(2) + ' s' : '';
      const btn = el('button', 'link', '跳转');
      btn.type = 'button';
      btn.addEventListener('click', jumpToViolation);
      row('第一次违规', [document.createTextNode('第 ' + stepNo + ' 步' + t + ' '), btn]);
    }
    const thr = tl.threshold_n || 2;
    (d.contacts || []).forEach((c) => {
      const parts = [span(c.max_n > thr ? 'ng' : '', '机械臂峰值 ' + fmtN(c.max_n) + ' N')];
      if (c.link) parts.push(document.createTextNode('(' + c.link + ')'));
      (c.held || []).forEach((h) => {
        parts.push(document.createTextNode(' · '));
        parts.push(span(h.max_n > thr ? 'ng' : '', '手中 ' + h.label + ' 受力峰值 ' + fmtN(h.max_n) + ' N'));
      });
      if (c.by) {
        const by = String(c.by);
        parts.push(document.createTextNode(' · 先超阈值:' + (by.startsWith('held') ? '手中 ' + by.split(':')[1] : '机械臂')));
      } else {
        parts.push(span('dim', ' · 未超阈值'));
      }
      row('接触 ' + c.label, parts);
    });
    const layout = ep.layout || {};
    const lay = [];
    if (d.layout_id !== undefined) lay.push('#' + d.layout_id);
    if (ep.meta && ep.meta.steps !== undefined) lay.push(ep.meta.steps + ' 步');
    (layout.params || []).forEach((p) => { const f = PARAM_TEXT[p.kind]; if (f) lay.push(f(p)); });
    if (lay.length) row('布局', lay.join(' · '));
    if ((layout.objects || []).length > 1) row('桌上物体', layout.objects.join('、'));
    if (layout.missing) row('布局文件', span('dim', '找不到 ' + layout.file + '(可能已重新生成)'));
    if (d.llm_calls !== undefined || d.llm_stop) {
      const parts = ['调用 ' + (d.llm_calls ?? '?') + ' 次'];
      if (d.llm_stop) parts.push('结束:' + d.llm_stop);
      row('GPT', parts.join(' · ') + (d.llm_stop_detail ? ' — ' + d.llm_stop_detail : ''));
    }
    if (ep.s2_model) row('S2 模型', ep.s2_model);
    if (ep.timeline_error) row('时间轴', span('dim', '读不了 HDF5:' + ep.timeline_error));
    const jump = vvControls.querySelector('[data-act=violation]');
    jump.hidden = !(d.violation_step || (vRow !== null && vRow !== undefined));
  }

  // ---------- GPT / Hierarchical 规划记录 ----------
  function renderLlm() {
    const llm = vv.current && vv.current.llm;
    vvLlm.innerHTML = '';
    const show = !!(llm && ((llm.turns || []).length || llm.error_message));
    vvLlm.hidden = !show;
    vvLayout.classList.toggle('with-llm', show);
    if (!show) return;
    vvLlm.append(el('h3', '', llm.title || ('GPT 对话(' + (llm.turns || []).length + ' 轮)')));
    if (llm.goal) {
      const gbox = el('div', 'vv-end');
      gbox.append(el('b', '', '目标: '), document.createTextNode(llm.goal));
      vvLlm.append(gbox);
    }
    (llm.turns || []).forEach((t, k) => {
      const box = el('div', 'vv-turn');
      box.dataset.row = t.row ?? '';
      const th = el('div', 'th');
      const hasRange = t.env_start !== null && t.env_start !== undefined && t.env_end !== null && t.env_end !== undefined && t.env_end > t.env_start;
      th.append(el('span', '', '第 ' + (k + 1) + ' 轮'),
        el('span', '', (hasRange ? '步 ' + (t.env_start + 1) + '–' + t.env_end : (t.env_start !== null && t.env_start !== undefined ? '步 ' + t.env_start : ''))
          + (t.row !== null && t.row !== undefined ? ' · ' + (t.row / fps()).toFixed(1) + ' s' : '')
          + (t.plan_status && t.plan_status !== 'Success' ? ' · ' + t.plan_status : '')
          + (t.stopped_early ? ' · 提前停' : '')));
      box.append(th);
      t.calls.forEach((c) => {
        const call = el('div', 'call');
        call.append(el('span', 'tool', (c.tool || '(无工具)') + (c.accepted ? '' : ' ✗')), document.createTextNode(' '));
        if (c.note) call.append(document.createTextNode(c.note));
        else if (c.content) call.append(document.createTextNode(c.content));
        if (c.error) call.append(el('div', 'err', c.error));
        else if (c.result && (c.note || !c.accepted)) call.append(el('div', 'res', c.result));
        box.append(call);
      });
      if (t.row !== null && t.row !== undefined) box.addEventListener('click', () => seekFrame(t.row));
      vvLlm.append(box);
    });
    const end = [];
    if (llm.model) end.push(['高层模型', llm.model]);
    if (llm.termination_reason) end.push(['结束', llm.termination_reason]);
    if (llm.failure_kind) end.push(['状态', llm.failure_kind]);
    if (llm.error_message) end.push(['错误', llm.error_message]);
    if (llm.hindsight) end.push(['复盘', typeof llm.hindsight === 'string' ? llm.hindsight : JSON.stringify(llm.hindsight)]);
    if (end.length) {
      const box = el('div', 'vv-end');
      end.forEach(([k, v]) => { const p = el('div'); p.append(el('b', '', k + ': '), document.createTextNode(v)); box.append(p); });
      vvLlm.append(box);
    }
    vv.activeTurn = null;
  }

  function highlightTurn(rowNow) {
    if (vvLlm.hidden) return;
    let active = null;
    vvLlm.querySelectorAll('.vv-turn').forEach((box) => {
      if (box.dataset.row !== '' && Number(box.dataset.row) <= rowNow) active = box;
    });
    if (active === vv.activeTurn) return;
    if (vv.activeTurn) vv.activeTurn.classList.remove('active');
    vv.activeTurn = active;
    if (active) {
      active.classList.add('active');
      const top = active.offsetTop - vvLlm.offsetTop;
      if (top < vvLlm.scrollTop || top + active.offsetHeight > vvLlm.scrollTop + vvLlm.clientHeight) {
        vvLlm.scrollTo({top: Math.max(0, top - 40), behavior: 'smooth'});
      }
    }
  }

  // ---------- 选中一条 ----------
  function renderInstr(ep) {
    videoInstr.innerHTML = '';
    const label = el('b', '', ep.cascade_steps && ep.cascade_steps.length ? 'S2 计划' : '指令');
    const text = (ep.cascade_blocked ? '[S2 已拦截] ' : '') + (ep.instruction || '—(这个 episode 的 HDF5 里没有记录)');
    videoInstr.append(label, document.createTextNode(text));
    videoInstr.classList.toggle('none', !ep.instruction && !ep.cascade_blocked);
  }

  async function selectEpisode(ep) {
    vv.current = ep;
    videoList.querySelectorAll('.video-ep').forEach((b) => b.classList.toggle('active', b.dataset.key === ep.key));
    renderInstr(ep);
    videoMeta.textContent = camsOf(ep).map((c) => ep.cams[c]).join('  ·  ');
    buildVideos(ep);
    renderCard();
    renderLlm();
    drawTimeline();
    if (vv.scope !== 'eval' || ep.loaded) return;
    const key = ep.key;
    try {
      const data = await api('api/video_episode?' + new URLSearchParams({run: vv.run, episode: ep.episode}).toString());
      Object.assign(ep, {timeline: data.timeline, layout: data.layout, llm: data.llm, meta: data.meta,
                         timeline_error: data.timeline_error, loaded: true});
    } catch (error) {
      ep.timeline_error = error.message;
    }
    if (!vv || !vv.current || vv.current.key !== key) return;
    renderCard();
    renderLlm();
    drawTimeline();
  }

  // ---------- 打开 / 关闭 ----------
  async function openVideos(query, label) {
    videoTitle.textContent = (label || query.task || '视频') + ' · 视频';
    vv = {scope: query.scope || 'local', run: query.run || '', episodes: [], summary: null,
          filter: 'all', sort: vvSort.value || 'ep', current: null, rate: 1};
    stopVideo();
    vvSummary.innerHTML = '';
    vvCard.innerHTML = '';
    vvTimeline.hidden = true;
    vvLlm.hidden = true;
    vvLayout.classList.remove('with-llm');
    videoMeta.textContent = '';
    videoInstr.innerHTML = '';
    videoList.innerHTML = '';
    videoList.append(el('p', 'empty', '加载视频列表…'));
    vvControls.querySelectorAll('[data-rate]').forEach((b) => b.classList.toggle('active', b.dataset.rate === '1'));
    if (!videoDialog.open) videoDialog.showModal();
    pauseAutoRefresh();
    try {
      const data = await api('api/videos?' + new URLSearchParams(query).toString());
      vv.episodes = groupEpisodes(data.entries || []);
      vv.summary = data.summary || null;
      if (!vv.episodes.length) {
        videoList.innerHTML = '';
        videoList.append(el('p', 'empty', '没有视频(采集时可能加了 --no_video)'));
        videoMeta.textContent = data.dir || '';
        return;
      }
      renderSummary();
      renderList();
      selectEpisode(sortedEpisodes()[0] || vv.episodes[0]);
    } catch (error) {
      videoList.innerHTML = '';
      videoList.append(el('p', 'empty', '加载失败:' + error.message + '(静态页面无法播放,请用 --serve 打开)'));
    }
  }

  function closeVideo() {
    stopVideo();
    vv = null;
    videoInstr.innerHTML = '';
    if (videoDialog.open) videoDialog.close();
    scheduleAutoRefresh();
  }

  $('video-close').addEventListener('click', closeVideo);
  videoDialog.addEventListener('cancel', (event) => { event.preventDefault(); closeVideo(); });
  vvSort.addEventListener('change', () => { if (vv) { vv.sort = vvSort.value; renderList(); } });
  vvControls.addEventListener('click', (event) => {
    const b = event.target.closest('button');
    const v = mainVideo();
    if (!b || !v) return;
    if (b.dataset.rate) {
      vv.rate = Number(b.dataset.rate);
      v.playbackRate = vv.rate;
      vvControls.querySelectorAll('[data-rate]').forEach((x) => x.classList.toggle('active', x === b));
    } else if (b.dataset.act === 'toggle') {
      if (v.paused) v.play(); else v.pause();
    } else if (b.dataset.act === 'prev' || b.dataset.act === 'next') {
      v.pause();
      seekFrame(Math.max(0, currentRow() + (b.dataset.act === 'next' ? 1 : -1)));
    } else if (b.dataset.act === 'violation') {
      jumpToViolation();
    }
  });
  videoDialog.addEventListener('keydown', (event) => {
    const v = mainVideo();
    if (!v || event.target.closest('select, input, textarea')) return;
    if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
      event.preventDefault();
      v.pause();
      seekFrame(Math.max(0, currentRow() + (event.key === 'ArrowRight' ? 1 : -1)));
    } else if (event.key === ' ' && event.target.tagName !== 'BUTTON') {
      event.preventDefault();
      if (v.paused) v.play(); else v.pause();
    }
  });
  window.addEventListener('resize', () => { if (vv && vv.current && videoDialog.open) drawTimeline(); });

  function bindVideoButtons() {
    document.addEventListener('click', (event) => {
      const button = event.target.closest('.video-btn');
      if (!button || button.disabled) return;
      const query = {scope: button.dataset.scope || 'local'};
      if (button.dataset.task) query.task = button.dataset.task;
      if (button.dataset.run) query.run = button.dataset.run;
      openVideos(query, button.dataset.label || button.dataset.task);
    });
  }
  // ---------- 视频弹窗结束 ----------
"""
