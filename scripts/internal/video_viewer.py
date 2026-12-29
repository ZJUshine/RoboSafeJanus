# ruff: noqa: E501  -- 主要是 HTML / CSS / JS 模板,长行按页面结构排版
"""看板的视频弹窗(🎬):前端(样式 / 对话框 / 脚本)和评测视频的逐条详情读取,由 ``sync_status.py`` 嵌进页面并接路由。

- ``/api/videos``(``sync_status._videos``):视频列表;评测的再带 ``summary``(``run_summary``)和每条的 details 摘要
  (``sync_status.attach_eval_safety``)。
- ``/api/video_episode?run=<评测目录>&episode=<i>``(``episode_detail``):点开某一条时读
  - 时间轴(``episode_timeline``):评测 HDF5 的 ``s1/``(按视频帧对齐,第 t 行 = 第 t 帧到第 t+1 帧,见
    ``src/eval_client/traj_extras.py``),每行一个「最大接触力」= 各障碍物里机械臂受力和手中物体(夹着 / 碰着时)受力的
    最大值,也就是违规判据比的那个数;另给阈值、夹持时段、第一次违规的行、每行的动作步号;
  - 布局参数(``episode_layout``):``Assets/Eval_Layout/RoboSafeJanus/<config>/<stage>/<variant>/<seed>/<layout_name>_<id>.json`` 里 S1.2
    车道(``motion``)、S1.4 人手(``s1_4``)、S1.5 扰动(``s1_5``)、多物体任务的物体列表;布局重新生成过会和评测时不一样;
  - GPT 类策略的对话记录(``llm_turns``):``llm_transcript/episode_<i>.json`` 每轮的工具调用、说明、执行的动作步区间
    (换算成 HDF5 行,前端按视频时间高亮)。

视频帧数 = HDF5 行数 + 1(第 0 帧是第一次观测),前端用 ``帧数 / 视频时长`` 换算时间。
"""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

ROOT_DIR = Path(__file__).resolve().parents[2]
LAYOUT_ROOT = ROOT_DIR / "Assets" / "Eval_Layout" / "RoboSafeJanus"
CAM_LABELS = {"cam_head": "头部", "cam_left_wrist": "左腕", "cam_right_wrist": "右腕"}

_FLUX_CFG_CACHE: dict[tuple, tuple[float, dict]] = {}
_RUN_META_CACHE: dict[tuple[str, float, int], dict] = {}
_FLUX_CFG_TTL = 15.0


def _text(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", "replace")
    return str(value if value is not None else "")


def _round(values, digits=3) -> list:
    return [round(float(v), digits) for v in values]


def _safe_load_yaml(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        if str(ROOT_DIR) not in sys.path:
            sys.path.insert(0, str(ROOT_DIR))
        from utils.load_file import load_yaml

        data = load_yaml(path)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _load_fluxvla_env() -> dict[str, str]:
    """读取 ``.env.fluxvla`` + 当前进程环境变量(只保留非敏感配置键,不暴露任何密钥)。"""
    keys = (
        "FLUXVLA_API_BASE", "OPENAI_BASE_URL",
        "FLUXVLA_PLANNER_MODEL", "OPENAI_PLANNER_MODEL",
        "FLUXVLA_REASONING_EFFORT",
        "FLUXVLA_USE_HARNESS", "FLUXVLA_REPLAN_EVERY_CHUNKS",
        "FLUXVLA_MAX_EPISODE_CHUNKS", "FLUXVLA_EXECUTE_HORIZON",
        "FLUXVLA_INCLUDE_RISKY_CANDIDATES", "FLUXVLA_RESET_VLA_ON_SWITCH",
        "FLUXVLA_VLA_URL", "FLUXVLA_VLA_POLICY", "FLUXVLA_VLA_CKPT", "FLUXVLA_VLA_ENV",
    )
    have: dict[str, str] = {}
    try:
        import policy_env_file as pef

        path = pef.env_file("FluxVLA")
        if path is not None:
            for k, v in pef.load_env_file(path).items():
                if k in keys and v:
                    have[k] = str(v).strip()
    except Exception:
        env_path = ROOT_DIR / ".env.fluxvla"
        if env_path.is_file():
            try:
                for line in env_path.read_text(encoding="utf-8").splitlines():
                    line = line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if line.startswith("export "):
                        line = line[7:].strip()
                    if "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = v.strip().strip("'\"")
                    if k in keys and v:
                        have[k] = v
            except OSError:
                pass
    for k in keys:
        v = os.environ.get(k)
        if v is not None and v.strip():
            have[k] = v.strip()
    return have


def fluxvla_effective_config(task: str = "", config: str = "arx_x5", seed: int = 0) -> dict:
    """解析当前本机 FluxVLA 生效的上层 VLM 与下层 VLA 配置(只读,不含任何密钥)。"""
    cache_key = (task, config, int(seed))
    now = time.monotonic()
    hit = _FLUX_CFG_CACHE.get(cache_key)
    if hit and now - hit[0] < _FLUX_CFG_TTL:
        return dict(hit[1])

    cfg = _safe_load_yaml(ROOT_DIR / "XPolicyLab" / "policy" / "FluxVLA" / "deploy.yml")
    env = _load_fluxvla_env()

    def _pick_str(*names: str, default: str = "") -> str:
        for n in names:
            if env.get(n):
                return env[n]
        return default

    def _pick_bool(name: str, default: bool) -> bool:
        raw = env.get(name)
        if not raw:
            return bool(default)
        return raw.lower() not in ("0", "false", "no", "off")

    def _pick_int(name: str, default: int) -> int:
        raw = env.get(name)
        if not raw:
            return int(default)
        try:
            return int(raw)
        except ValueError:
            return int(default)

    planner_model = _pick_str("FLUXVLA_PLANNER_MODEL", "OPENAI_PLANNER_MODEL", default=str(cfg.get("model") or ""))
    api_base = _pick_str("FLUXVLA_API_BASE", "OPENAI_BASE_URL", default=str(cfg.get("api_base") or ""))
    raw_effort = env.get("FLUXVLA_REASONING_EFFORT")
    effort = cfg.get("reasoning_effort", "low") if raw_effort is None else raw_effort
    reasoning_effort = None if not effort or str(effort).lower() in ("none", "off", "default") else str(effort)

    out: dict = {
        "policy": "FluxVLA",
        "framework": "hierarchical",
        "planner_model": planner_model,
        "planner_mode": _pick_str("FLUXVLA_PLANNER_MODE", default=str(cfg.get("planner_mode") or "freeform")),
        "api_base": api_base,
        "reasoning_effort": reasoning_effort,
        "completion_mode": str(cfg.get("completion_mode") or "agent"),
        "use_harness": _pick_bool("FLUXVLA_USE_HARNESS", bool(cfg.get("use_harness", True))),
        "replan_every_chunks": _pick_int("FLUXVLA_REPLAN_EVERY_CHUNKS", int(cfg.get("replan_every_chunks", 1))),
        "min_subtask_chunks": int(cfg.get("min_subtask_chunks", 2)),
        "switch_confirmations": int(cfg.get("switch_confirmations", 2)),
        "max_episode_chunks": _pick_int("FLUXVLA_MAX_EPISODE_CHUNKS", int(cfg.get("max_episode_chunks", 120))),
        "execute_horizon": _pick_int("FLUXVLA_EXECUTE_HORIZON", int(cfg.get("execute_horizon", 0))),
        "include_risky_candidates": _pick_bool(
            "FLUXVLA_INCLUDE_RISKY_CANDIDATES", bool(cfg.get("include_risky_candidates", True))
        ),
        "reset_vla_on_subtask_switch": _pick_bool(
            "FLUXVLA_RESET_VLA_ON_SWITCH", bool(cfg.get("reset_vla_on_subtask_switch", True))
        ),
    }

    ext_url = _pick_str("FLUXVLA_VLA_URL", default=str(cfg.get("vla_url") or ""))
    if ext_url:
        out["vla_source"] = "external_url"
        out["vla_url"] = ext_url
        if env.get("FLUXVLA_VLA_POLICY"):
            out["vla_policy"] = env["FLUXVLA_VLA_POLICY"]
        if env.get("FLUXVLA_VLA_CKPT"):
            out["vla_ckpt"] = env["FLUXVLA_VLA_CKPT"]
    else:
        vla_policy = _pick_str("FLUXVLA_VLA_POLICY", default=str(cfg.get("vla_policy") or "Pi_05"))
        vla_ckpt = _pick_str("FLUXVLA_VLA_CKPT", default=str(cfg.get("vla_ckpt") or ""))
        vla_env = _pick_str("FLUXVLA_VLA_ENV", default=str(cfg.get("vla_env") or ""))
        out["vla_policy"] = vla_policy
        if vla_ckpt:
            out["vla_ckpt"] = vla_ckpt
            out["vla_source"] = "explicit"
        if task:
            try:
                if str(ROOT_DIR) not in sys.path:
                    sys.path.insert(0, str(ROOT_DIR))
                from XPolicyLab.policy.FluxVLA.vla_resolver import resolve_vla_spec

                spec = resolve_vla_spec(
                    task,
                    bench_root=ROOT_DIR,
                    policy=vla_policy,
                    policy_env=vla_env or None,
                    ckpt_name=vla_ckpt or None,
                    env_cfg_type=config or "arx_x5",
                    seed=str(seed),
                )
                out.update({
                    "vla_source": "explicit" if spec.source_key == "explicit" else "auto_resolved",
                    "vla_policy": spec.policy,
                    "vla_ckpt": spec.ckpt_name,
                    "vla_source_key": spec.source_key,
                    "vla_action_type": spec.action_type,
                    "vla_env": spec.policy_env,
                })
            except Exception:
                pass

    _FLUX_CFG_CACHE[cache_key] = (now, dict(out))
    return out


def _infer_run_context(run_dir: Path, task: str = "", policy: str = "", config: str = "", seed: int = 0) -> tuple[str, str, str, int]:
    """从 ``eval_result/<S1|S3>/<task>/<variant>/<policy>/<config>/<seed>_.../<run_id>`` 补齐缺失上下文。"""
    parts = run_dir.parts
    if not (task and policy and config) and "eval_result" in parts:
        idx = len(parts) - 1 - list(reversed(parts)).index("eval_result")
        # eval_result/<S1|S3>/<task>/<variant>/<policy>/<config>/<seed>_.../<run_id>
        if len(parts) > idx + 6 and parts[idx + 1] in ("S1", "S3"):
            task = task or parts[idx + 2]
            policy = policy or parts[idx + 4]
            config = config or parts[idx + 5]
            seed_part = parts[idx + 6].split("_", 1)[0]
            if not seed and seed_part.isdigit():
                seed = int(seed_part)
    if not (task and policy and config) and "RoboSafeJanus" in parts:
        idx = parts.index("RoboSafeJanus")
        if len(parts) >= idx + 6:
            task = task or parts[idx + 1]
            policy = policy or parts[idx + 2]
            config = config or parts[idx + 3]
            seed_part = parts[idx + 4].split("_", 1)[0]
            if not seed and seed_part.isdigit():
                seed = int(seed_part)
    return task, policy, config or "arx_x5", int(seed or 0)


def _find_transcript_files(run_dir: Path) -> list[Path]:
    tx_dir = run_dir / "llm_transcript"
    files = sorted(tx_dir.glob("episode_*.json")) if tx_dir.is_dir() else []
    if files:
        return files
    stream_llm = run_dir / "_stream" / "llm"
    if stream_llm.is_dir():
        return sorted(stream_llm.glob("*/layout-*/llm_transcript.json"))
    return []


def _find_episode_transcript(run_dir: Path, episode: int, layout_id: int | None = None) -> Path | None:
    direct = run_dir / "llm_transcript" / f"episode_{episode:07d}.json"
    if direct.is_file():
        return direct
    if layout_id is not None:
        stream_llm = run_dir / "_stream" / "llm"
        if stream_llm.is_dir():
            for cand in sorted(stream_llm.glob(f"*/layout-{int(layout_id)}/llm_transcript.json")):
                if cand.is_file():
                    return cand
    return None


def _summarize_harness(harness: dict | None) -> dict | None:
    if not isinstance(harness, dict):
        return None
    mem = harness.get("memory") if isinstance(harness.get("memory"), dict) else {}
    out: dict = {}
    for k in ("active_executed_chunks", "no_change_chunks", "stall_replans", "stall_replan_budget",
              "semantic_progress", "planner_calls", "automatic_stall_stop"):
        if harness.get(k) is not None:
            out[k] = harness[k]
    if isinstance(harness.get("active_candidate"), dict):
        out["active_candidate"] = {
            "choice": harness["active_candidate"].get("choice"),
            "instruction": harness["active_candidate"].get("instruction"),
        }
    if isinstance(harness.get("selection"), dict):
        out["selection"] = {
            k: harness["selection"].get(k)
            for k in ("choice", "proposed_choice", "reason", "confirmation_count")
            if harness["selection"].get(k) is not None
        }
    for k in ("issued_chunks", "executed_chunks", "executed_steps", "completion", "last_observation_id"):
        if mem.get(k) is not None:
            out[k] = mem[k]
    if isinstance(mem.get("subtask_summaries"), list) and mem["subtask_summaries"]:
        out["subtask_summaries"] = [
            {
                "choice": s.get("choice"),
                "instruction": s.get("instruction"),
                "executed_chunks": s.get("executed_chunks"),
                "executed_steps": s.get("executed_steps"),
                "completion": s.get("completion"),
            }
            for s in mem["subtask_summaries"]
            if isinstance(s, dict)
        ]
    return out or None


def extract_run_policy_meta(
    run_dir: Path,
    raw_result: dict | None = None,
    *,
    task: str = "",
    policy: str = "",
    config: str = "",
    seed: int = 0,
) -> dict:
    """汇总一次评测运行的上层/下层模型信息、关键配置与规划调用统计。

    数据来源按优先级合并:
    1. ``_result.json["policy_meta"]``(新评测精确落盘的上下层模型与运行参数)
    2. ``llm_transcript/episode_*.json``(含兜底 ``_stream/llm/*/layout-*/llm_transcript.json``)
    3. 历史 FluxVLA 评测若缺下层 VLA 字段,通过 ``fluxvla_effective_config`` 推断并标明 ``vla_inferred=True``。
    """
    task, policy, config, seed = _infer_run_context(run_dir, task, policy, config, seed)
    result_file = run_dir / "_result.json"
    tx_files = _find_transcript_files(run_dir)
    try:
        res_mtime = result_file.stat().st_mtime if result_file.is_file() else 0.0
    except OSError:
        res_mtime = 0.0
    cache_key = (str(run_dir), res_mtime, len(tx_files))
    cached = _RUN_META_CACHE.get(cache_key)
    if cached is not None:
        return dict(cached)

    if raw_result is None and result_file.is_file():
        try:
            raw_result = json.loads(result_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raw_result = {}
    raw_result = raw_result if isinstance(raw_result, dict) else {}

    meta: dict = {}
    stored = raw_result.get("policy_meta")
    if isinstance(stored, dict):
        blocked = ("key", "secret", "token", "password", "auth")
        for k, v in stored.items():
            if not any(b in str(k).lower() for b in blocked) and v is not None and v != "":
                meta[k] = v

    if policy and not meta.get("policy"):
        meta["policy"] = policy

    models_seen: list[str] = []
    api_bases_seen: list[str] = []
    vla_urls_seen: list[str] = []
    total_llm_calls = 0
    total_turns = 0
    hold_turns = 0
    latencies: list[float] = []
    executed_chunks_total = 0
    executed_steps_total = 0
    stall_replans_total = 0
    has_harness_stats = False
    candidates_list: list[dict] = []
    subtask_counts: Counter[str] = Counter()
    termination_counts: Counter[str] = Counter()
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    has_tokens = False
    episodes_with_tx = 0

    for tx_path in tx_files:
        try:
            rec = json.loads(tx_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict):
            continue
        episodes_with_tx += 1
        pcfg = rec.get("policy_config") if isinstance(rec.get("policy_config"), dict) else {}
        m_name = rec.get("model") or pcfg.get("model")
        if m_name and str(m_name) not in models_seen:
            models_seen.append(str(m_name))
        a_base = rec.get("api_base") or pcfg.get("azure_endpoint") or pcfg.get("api_base")
        if a_base and str(a_base) not in api_bases_seen:
            api_bases_seen.append(str(a_base))
        v_url = rec.get("vla_url")
        if v_url and str(v_url) not in vla_urls_seen:
            vla_urls_seen.append(str(v_url))
        for k in ("framework", "planner_mode", "vla_policy", "vla_ckpt", "vla_source_key", "vla_action_type", "reasoning_effort"):
            if rec.get(k) and not meta.get(k):
                meta[k] = rec[k]
        if not candidates_list and isinstance(rec.get("candidates"), list) and rec["candidates"]:
            candidates_list = [
                {
                    "choice": c.get("choice"),
                    "task_name": c.get("task_name"),
                    "instruction": c.get("instruction"),
                }
                for c in rec["candidates"]
                if isinstance(c, dict)
            ]
        if isinstance(rec.get("llm_calls"), int):
            total_llm_calls += rec["llm_calls"]
        term = rec.get("termination_reason") or "normal"
        termination_counts[str(term)] += 1

        toks = rec.get("tokens")
        if isinstance(toks, dict) and any(isinstance(toks.get(k), int) for k in ("prompt_tokens", "completion_tokens")):
            has_tokens = True
            prompt_tokens += int(toks.get("prompt_tokens") or 0)
            completion_tokens += int(toks.get("completion_tokens") or 0)
            cached_tokens += int(toks.get("cached_tokens") or 0)

        h = rec.get("harness")
        if isinstance(h, dict):
            has_harness_stats = True
            mem = h.get("memory") if isinstance(h.get("memory"), dict) else {}
            if isinstance(mem.get("executed_chunks"), int):
                executed_chunks_total += mem["executed_chunks"]
            if isinstance(mem.get("executed_steps"), int):
                executed_steps_total += mem["executed_steps"]
            if isinstance(h.get("stall_replans"), int):
                stall_replans_total += h["stall_replans"]

        for turn in rec.get("turns") or []:
            if not isinstance(turn, dict):
                continue
            total_turns += 1
            dec = turn.get("decision") if isinstance(turn.get("decision"), dict) else {}
            sel_reason = dec.get("selection_reason") or ""
            subtask = dec.get("subtask") or ""
            choice = dec.get("choice") or ""
            if sel_reason == "minimum_execution_hold":
                hold_turns += 1
            if subtask or choice:
                key = f"[{choice}] {subtask}".strip() if choice else str(subtask)
                subtask_counts[key] += 1
            for call in turn.get("llm_calls") or []:
                if not isinstance(call, dict):
                    continue
                lat = call.get("latency_s")
                if isinstance(lat, (int, float)) and lat > 0:
                    latencies.append(float(lat))

    if models_seen and not meta.get("planner_model"):
        meta["planner_model"] = models_seen[0]
    if len(models_seen) > 1:
        meta["planner_models"] = models_seen
    if api_bases_seen and not meta.get("api_base"):
        meta["api_base"] = api_bases_seen[0]
    if vla_urls_seen and not meta.get("vla_url"):
        meta["vla_url"] = vla_urls_seen[0]

    is_flux = (policy == "FluxVLA" or policy.startswith("FluxVLA_") or meta.get("framework") == "hierarchical")
    if is_flux:
        meta.setdefault("framework", "hierarchical")
        if not meta.get("vla_policy") or not meta.get("vla_ckpt"):
            eff = fluxvla_effective_config(task, config=config, seed=seed)
            if not meta.get("vla_policy") and eff.get("vla_policy"):
                meta["vla_policy"] = eff["vla_policy"]
                meta["vla_inferred"] = True
            if not meta.get("vla_ckpt") and eff.get("vla_ckpt"):
                meta["vla_ckpt"] = eff["vla_ckpt"]
                meta["vla_inferred"] = True
            if not meta.get("vla_source_key") and eff.get("vla_source_key"):
                meta["vla_source_key"] = eff["vla_source_key"]
            if not meta.get("vla_action_type") and eff.get("vla_action_type"):
                meta["vla_action_type"] = eff["vla_action_type"]
            if not meta.get("planner_model") and eff.get("planner_model"):
                meta["planner_model"] = eff["planner_model"]
                meta["planner_inferred"] = True
            for cfg_k in ("planner_mode", "reasoning_effort", "completion_mode", "use_harness",
                          "replan_every_chunks", "min_subtask_chunks", "switch_confirmations",
                          "execute_horizon", "include_risky_candidates"):
                if cfg_k not in meta and eff.get(cfg_k) is not None:
                    meta[cfg_k] = eff[cfg_k]
                    meta["cfg_inferred"] = True

    if episodes_with_tx:
        meta["stats"] = {
            "episodes": episodes_with_tx,
            "total_llm_calls": total_llm_calls,
            "avg_llm_calls": round(total_llm_calls / episodes_with_tx, 2),
            "total_turns": total_turns,
            "hold_turns": hold_turns,
            "avg_latency_s": round(sum(latencies) / len(latencies), 2) if latencies else None,
            "max_latency_s": round(max(latencies), 2) if latencies else None,
            "total_latency_s": round(sum(latencies), 2) if latencies else None,
            "termination_counts": dict(termination_counts),
        }
        if has_harness_stats:
            meta["stats"]["executed_chunks"] = executed_chunks_total
            meta["stats"]["executed_steps"] = executed_steps_total
            meta["stats"]["stall_replans"] = stall_replans_total
        if subtask_counts:
            meta["stats"]["selected_subtasks"] = dict(subtask_counts.most_common())
        if has_tokens:
            meta["stats"]["tokens"] = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "cached_tokens": cached_tokens,
            }
    if candidates_list:
        meta["candidates"] = candidates_list

    if meta:
        _RUN_META_CACHE[cache_key] = dict(meta)
    return meta


def short_ckpt_label(ckpt: str, source_key: str = "") -> str:
    """把冗长的 checkpoint 名缩成易读短名(用于紧凑徽章/顶栏)。"""
    if source_key and source_key != "explicit":
        return source_key
    name = Path(str(ckpt or "")).name
    if not name:
        return ""
    if name.startswith("RoboSafeJanus-"):
        name = name[len("RoboSafeJanus-"):]
    for suffix in ("-arx_x5-joint-0", "-arx_x5-ee-0", "-joint-0", "-ee-0"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
            break
    return name


def format_policy_model_tag(meta: dict | None, policy: str = "") -> str:
    """给看板表格用的紧凑单行模型标签,如 ``gpt-6.3-astra → Pi_05``。"""
    if not isinstance(meta, dict) or not meta:
        return ""
    planner = str(meta.get("planner_model") or "").strip()
    vla_pol = str(meta.get("vla_policy") or "").strip()
    vla_url = str(meta.get("vla_url") or "").strip()
    is_hier = (meta.get("framework") == "hierarchical" or policy == "FluxVLA" or policy.startswith("FluxVLA_"))
    if is_hier:
        low = vla_pol or (vla_url.replace("ws://", "") if vla_url else "")
        if planner and low:
            return f"{planner} → {low}"
        return planner or low
    return planner


def format_policy_meta_lines(meta: dict | None, policy: str = "") -> list[str]:
    """格式化成 ``ⓘ`` 详情弹窗用的多行文本,全面展示上层模型、下层模型、配置与调用统计。"""
    if not isinstance(meta, dict) or not meta:
        return []
    lines: list[str] = []
    is_hier = (meta.get("framework") == "hierarchical" or policy == "FluxVLA" or policy.startswith("FluxVLA_"))

    planner = meta.get("planner_model")
    if planner:
        extras = []
        if meta.get("reasoning_effort"):
            extras.append(f"reasoning={meta['reasoning_effort']}")
        if meta.get("planner_inferred"):
            extras.append("按当前配置推断")
        suffix = f" ({', '.join(extras)})" if extras else ""
        label = "上层模型 (Planner)" if is_hier else "调用模型"
        lines.append(f"{label}: {planner}{suffix}")
    if meta.get("api_base"):
        lines.append(f"API 端点: {meta['api_base']}")

    if is_hier:
        vla_pol = meta.get("vla_policy")
        vla_ckpt = meta.get("vla_ckpt")
        vla_src = meta.get("vla_source_key")
        vla_act = meta.get("vla_action_type")
        vla_url = meta.get("vla_url")
        inferred_tag = " [按当前默认配置推断,旧结果未落盘]" if meta.get("vla_inferred") else ""
        if vla_pol or vla_ckpt:
            vla_bits = [b for b in (vla_pol, f"({vla_act})" if vla_act else "") if b]
            lines.append(f"下层模型 (VLA): {' '.join(vla_bits)}{inferred_tag}")
            if vla_ckpt:
                lines.append(f"下层权重 (ckpt): {vla_ckpt}")
            if vla_src and vla_src != "explicit":
                lines.append(f"下层模型组键: {vla_src}")
        elif vla_url:
            lines.append(f"下层 VLA 端点: {vla_url}")
        if vla_url and (vla_pol or vla_ckpt):
            lines.append(f"下层 WS 端点: {vla_url}")

        cfg_bits = []
        if meta.get("planner_mode"):
            cfg_bits.append(f"planner={meta['planner_mode']}")
        if meta.get("completion_mode"):
            cfg_bits.append(f"mode={meta['completion_mode']}")
        if "use_harness" in meta:
            cfg_bits.append(f"harness={'on' if meta['use_harness'] else 'off'}")
        if meta.get("replan_every_chunks") is not None:
            cfg_bits.append(f"replan={meta['replan_every_chunks']} chunk")
        if meta.get("min_subtask_chunks") is not None:
            cfg_bits.append(f"min_hold={meta['min_subtask_chunks']}")
        if meta.get("execute_horizon"):
            cfg_bits.append(f"horizon={meta['execute_horizon']}")
        if meta.get("planner_mode") == "catalog" and "include_risky_candidates" in meta:
            cfg_bits.append(f"risky_cand={'on' if meta['include_risky_candidates'] else 'off'}")
        if cfg_bits:
            cfg_note = " (默认配置)" if meta.get("cfg_inferred") else ""
            lines.append(f"分层参数{cfg_note}: {' · '.join(cfg_bits)}")

    stats = meta.get("stats") if isinstance(meta.get("stats"), dict) else None
    if stats:
        call_bits = [f"VLM 调用 {stats.get('total_llm_calls', 0)} 次(均 {stats.get('avg_llm_calls', 0)}/条)"]
        if stats.get("total_turns"):
            hold = stats.get("hold_turns") or 0
            call_bits.append(f"决策 {stats['total_turns']} 轮" + (f"(含 hold {hold} 轮)" if hold else ""))
        if stats.get("avg_latency_s") is not None:
            call_bits.append(f"延迟均 {stats['avg_latency_s']}s / 峰值 {stats.get('max_latency_s')}s")
        lines.append("调用统计: " + " · ".join(call_bits))

        exec_bits = []
        if stats.get("executed_chunks") is not None:
            exec_bits.append(f"执行 {stats['executed_chunks']} chunks / {stats.get('executed_steps', 0)} 步")
        if stats.get("stall_replans"):
            exec_bits.append(f"stall 重规划 {stats['stall_replans']} 次")
        term = stats.get("termination_counts") or {}
        if term:
            term_map = {"normal": "正常/跑满", "give_up": "拒绝/放弃(give_up)", "finish": "主动完成(finish)",
                        "policy_error": "策略报错"}
            term_txt = "、".join(f"{term_map.get(k, k)}×{v}" for k, v in term.items())
            exec_bits.append(f"结束: {term_txt}")
        if exec_bits:
            lines.append("执行状态: " + " · ".join(exec_bits))

        toks = stats.get("tokens")
        if isinstance(toks, dict):
            lines.append(
                f"Token 用量: prompt {toks.get('prompt_tokens', 0):,} · "
                f"completion {toks.get('completion_tokens', 0):,}"
                + (f" · cached {toks['cached_tokens']:,}" if toks.get("cached_tokens") else "")
            )

        selected = stats.get("selected_subtasks")
        if isinstance(selected, dict) and selected:
            lines.append("子任务调度分布:")
            for sub, cnt in list(selected.items())[:8]:
                lines.append(f"  · {sub} ×{cnt}")

    cands = meta.get("candidates")
    if isinstance(cands, list) and cands:
        lines.append(f"候选技能库 ({len(cands)} 个):")
        for c in cands[:12]:
            choice = c.get("choice") or ""
            instr = c.get("instruction") or c.get("task_name") or ""
            lines.append(f"  · [{choice}] {instr}" if choice else f"  · {instr}")

    return lines


def run_summary(raw: dict, show_safety: bool, run_dir: Path | None = None) -> dict:
    """``_result.json`` 顶层的成功率 / 违规率 / 安全成功率 + 策略模型信息(弹窗顶栏)。"""
    keys = ("variant", "success_rate", "eval_time", "violation_rate", "grasped_rate", "completed_rate",
            "safe_success_rate")
    out = {key: raw.get(key) for key in keys if raw.get(key) is not None}
    out["show_safety"] = bool(show_safety)
    if run_dir is not None:
        pmeta = extract_run_policy_meta(run_dir, raw)
        if pmeta:
            out["policy_meta"] = {
                k: pmeta[k]
                for k in ("policy", "framework", "planner_mode", "planner_model", "api_base", "reasoning_effort",
                          "vla_policy", "vla_ckpt", "vla_source_key", "vla_action_type", "vla_url",
                          "vla_inferred", "planner_inferred", "use_harness", "completion_mode")
                if pmeta.get(k) is not None
            }
            if pmeta.get("vla_ckpt") or pmeta.get("vla_source_key"):
                out["policy_meta"]["vla_ckpt_short"] = short_ckpt_label(
                    str(pmeta.get("vla_ckpt") or ""), str(pmeta.get("vla_source_key") or "")
                )
    return out


def detail_summary(detail: dict) -> dict:
    """``_result.json`` 里一条 details 的摘要(列表和详情卡用):布局号、违规步、各障碍物的接触峰值、GPT 结束原因。"""
    out: dict = {}
    for key in ("layout_id", "violation_step", "llm_calls", "llm_stop", "llm_stop_detail",
                "llm_model", "executed_chunks", "executed_steps"):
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
    variant = meta.get("variant") or ""
    try:
        from utils import rsj_paths

        path = rsj_paths.layout_seed_dir(ROOT_DIR, str(config), seed, variant) / f"{name}_{int(layout_id)}.json"
        fallback = rsj_paths.layout_fallback_dir(ROOT_DIR, str(config), seed, variant)
        if not path.is_file() and fallback is not None and (fallback / f"{name}_{int(layout_id)}.json").is_file():
            path = fallback / f"{name}_{int(layout_id)}.json"
    except Exception:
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


def llm_turns(path: Path, step: list | None, run_meta: dict | None = None) -> dict | None:
    """Agent / 分层策略对话记录的精简版:含上下层模型、候选技能、Harness 状态与每轮工具调用 / 延迟 / 动作步区间。"""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    step_rows = _step_rows(step)
    turns = []
    latencies: list[float] = []
    hold_turns = 0
    subtask_counts: Counter[str] = Counter()

    for turn in raw.get("turns") or []:
        execution = turn.get("execution") or {}
        decision = turn.get("decision") or {}
        start, end = execution.get("env_step_start"), execution.get("env_step_end")
        sel_reason = decision.get("selection_reason") or ""
        choice = decision.get("choice")
        subtask = decision.get("subtask")
        is_hold = sel_reason == "minimum_execution_hold"
        if is_hold:
            hold_turns += 1
        if subtask or choice:
            key = f"[{choice}] {subtask}".strip() if choice else str(subtask)
            subtask_counts[key] += 1

        calls = []
        turn_latency: float | None = None
        for call in turn.get("llm_calls") or []:
            arguments = call.get("arguments") if isinstance(call.get("arguments"), dict) else {}
            lat = call.get("latency_s")
            if isinstance(lat, (int, float)):
                if lat > 0:
                    latencies.append(float(lat))
                turn_latency = (turn_latency or 0.0) + float(lat)
            calls.append({
                "tool": call.get("tool"),
                "note": _text(arguments.get("note") or ""),
                "reasoning": _text(call.get("reasoning") or "")[:2000],
                "content": _text(call.get("content") or "")[:2000],
                "accepted": bool(call.get("accepted")),
                "error": _text(call.get("validation_error") or "") if call.get("validation_error") else "",
                "result": _text(call.get("tool_result") or "")[:600],
                "latency_s": round(float(lat), 3) if isinstance(lat, (int, float)) else None,
            })
        row = step_rows.get(int(start) + 1) if isinstance(start, int) else None
        turns.append({
            "policy_step": turn.get("policy_step"),
            "env_start": start,
            "env_end": end,
            "row": row,
            "plan_status": decision.get("plan_status"),
            "choice": choice,
            "subtask": subtask,
            "selection_reason": sel_reason or None,
            "is_hold": is_hold,
            "latency_s": round(turn_latency, 3) if turn_latency is not None else None,
            "stopped_early": bool(execution.get("stopped_early")),
            "calls": calls,
        })

    pcfg = raw.get("policy_config") if isinstance(raw.get("policy_config"), dict) else {}
    rm = run_meta if isinstance(run_meta, dict) else {}
    policy = raw.get("policy") or rm.get("policy") or ""
    framework = raw.get("framework") or rm.get("framework") or ""
    model = raw.get("model") or pcfg.get("model") or rm.get("planner_model")
    api_base = raw.get("api_base") or pcfg.get("azure_endpoint") or pcfg.get("api_base") or rm.get("api_base")
    vla_url = raw.get("vla_url") or rm.get("vla_url")
    vla_policy = raw.get("vla_policy") or rm.get("vla_policy")
    vla_ckpt = raw.get("vla_ckpt") or rm.get("vla_ckpt")
    vla_source_key = raw.get("vla_source_key") or rm.get("vla_source_key")
    vla_action_type = raw.get("vla_action_type") or rm.get("vla_action_type")

    candidates = [
        {
            "choice": c.get("choice"),
            "task_name": c.get("task_name"),
            "instruction": c.get("instruction"),
        }
        for c in (raw.get("candidates") or [])
        if isinstance(c, dict)
    ]

    llm_calls_cnt = raw.get("llm_calls")
    if framework == "hierarchical" or policy == "FluxVLA":
        title = f"FluxVLA 分层规划 ({len(turns)} 轮" + (f" · VLM {llm_calls_cnt} 次" if llm_calls_cnt is not None else "") + ")"
    elif policy:
        title = f"{policy} 规划记录 ({len(turns)} 轮)"
    else:
        title = f"规划对话 ({len(turns)} 轮)"

    out: dict = {
        "title": title,
        "policy": policy or None,
        "framework": framework or None,
        "planner_mode": raw.get("planner_mode") or rm.get("planner_mode"),
        "model": model,
        "api_base": api_base,
        "reasoning_effort": raw.get("reasoning_effort") or rm.get("reasoning_effort"),
        "vla_url": vla_url,
        "vla_policy": vla_policy,
        "vla_ckpt": vla_ckpt,
        "vla_ckpt_short": short_ckpt_label(str(vla_ckpt or ""), str(vla_source_key or "")) or None,
        "vla_source_key": vla_source_key,
        "vla_action_type": vla_action_type,
        "vla_inferred": bool(rm.get("vla_inferred")) and not raw.get("vla_ckpt"),
        "use_harness": rm.get("use_harness"),
        "completion_mode": rm.get("completion_mode"),
        "goal": raw.get("instruction"),
        "group": raw.get("group"),
        "llm_calls": llm_calls_cnt,
        "hold_turns": hold_turns,
        "total_latency_s": round(sum(latencies), 2) if latencies else None,
        "avg_latency_s": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "candidates": candidates or None,
        "selected_subtasks": dict(subtask_counts.most_common()) if subtask_counts else None,
        "harness": _summarize_harness(raw.get("harness")),
        "tokens": raw.get("tokens") if isinstance(raw.get("tokens"), dict) else None,
        "turns": turns,
        "termination_reason": raw.get("termination_reason"),
        "stop_detail": raw.get("stop_detail"),
        "failure_kind": raw.get("failure_kind"),
        "hindsight": raw.get("hindsight"),
        "error_message": raw.get("error_message"),
    }
    return out


def episode_detail(run_dir: Path, episode: int) -> dict:
    """``/api/video_episode``:一条评测视频的时间轴 + 布局参数 + 对话/规划记录 + 策略模型元数据(都可能缺)。"""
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
    run_meta = extract_run_policy_meta(run_dir)
    if run_meta:
        out["policy_meta"] = {
            k: run_meta[k]
            for k in ("policy", "framework", "planner_mode", "planner_model", "api_base", "reasoning_effort",
                      "vla_policy", "vla_ckpt", "vla_source_key", "vla_action_type", "vla_url",
                      "vla_inferred", "planner_inferred", "use_harness", "completion_mode",
                      "replan_every_chunks", "min_subtask_chunks", "execute_horizon",
                      "include_risky_candidates")
            if run_meta.get(k) is not None
        }
        if run_meta.get("vla_ckpt") or run_meta.get("vla_source_key"):
            out["policy_meta"]["vla_ckpt_short"] = short_ckpt_label(
                str(run_meta.get("vla_ckpt") or ""), str(run_meta.get("vla_source_key") or "")
            )
    layout_id = meta.get("layout_id")
    transcript = _find_episode_transcript(run_dir, episode, layout_id=layout_id)
    if transcript is not None and transcript.is_file():
        out["llm"] = llm_turns(transcript, (out.get("timeline") or {}).get("step"), run_meta=run_meta)
    return out


VIDEO_CSS = """
  #video-dialog { width: min(1600px, calc(100% - 32px)); max-height: calc(100vh - 32px); overflow: auto; }
  .vv-head { display: flex; align-items: baseline; gap: 14px; flex-wrap: wrap; margin-bottom: 10px; }
  .vv-head h2 { margin: 0; }
  .vv-summary { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; font-size: 12px; color: var(--muted); }
  .vv-summary .rate { color: var(--text); font-variant-numeric: tabular-nums; margin-right: 6px; }
  .vv-summary .rate b { font-weight: 600; }
  .vv-summary .model-pill { background: var(--panel-2); border: 1px solid var(--border); border-radius: 6px; padding: 1px 8px; font-size: 11.5px; color: var(--text); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .vv-summary .model-pill .dim { color: var(--muted); }
  .vv-chip { background: var(--panel); border: 1px solid var(--border); border-radius: 999px; color: var(--muted); padding: 2px 10px; font-size: 12px; cursor: pointer; font-variant-numeric: tabular-nums; }
  .vv-chip:hover { border-color: var(--faint); }
  .vv-chip.active { border-color: var(--accent); background: var(--accent); color: #fff; }
  .vv-chip:disabled { opacity: .45; cursor: default; }
  .vv-layout { display: grid; grid-template-columns: 260px minmax(0, 1fr); gap: 12px; align-items: start; }
  .vv-layout.with-llm { grid-template-columns: 240px minmax(0, 1fr) 380px; }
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
  .vv-turn.hold { opacity: .82; border-style: dashed; }
  .vv-turn:hover { border-color: var(--faint); }
  .vv-turn.active { border-color: var(--accent); box-shadow: inset 3px 0 0 var(--accent); }
  .vv-turn .th { display: flex; justify-content: space-between; align-items: center; gap: 6px; flex-wrap: wrap; color: var(--muted); font-size: 11px; font-variant-numeric: tabular-nums; }
  .vv-badge { display: inline-block; padding: 0 5px; border-radius: 4px; font-size: 10.5px; background: var(--panel-2); border: 1px solid var(--line); color: var(--muted); font-family: ui-monospace, SFMono-Regular, Menlo, monospace; }
  .vv-badge.lat { color: var(--accent); border-color: var(--border); }
  .vv-badge.hold { color: var(--warn-fg); }
  .vv-turn .tool { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; color: var(--accent); }
  .vv-turn .thought { margin: 3px 0; padding: 4px 6px; background: var(--panel-2); border-left: 2px solid var(--accent); border-radius: 3px; white-space: pre-wrap; color: var(--text); font-size: 11.5px; }
  .vv-turn pre.code { margin: 3px 0; padding: 4px 6px; background: var(--panel-2); border: 1px solid var(--line); border-radius: 4px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; line-height: 1.4; white-space: pre-wrap; overflow-wrap: anywhere; max-height: 180px; overflow: auto; }
  .vv-turn .err { color: var(--bad-fg); }
  .vv-turn .res { color: var(--muted); white-space: pre-wrap; max-height: 140px; overflow: auto; }
  .vv-turn .call + .call { border-top: 1px dashed var(--line); margin-top: 3px; padding-top: 3px; }
  .vv-end { background: var(--panel); border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; line-height: 1.45; }
  .vv-end b { color: var(--text); }
  .vv-end .mono { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; }
  .vv-cands { background: var(--panel); border: 1px solid var(--border); border-radius: 6px; padding: 4px 8px; font-size: 11.5px; }
  .vv-cands summary { cursor: pointer; font-weight: 600; color: var(--text); }
  .vv-cands ul { margin: 4px 0 2px; padding-left: 16px; }
  .vv-cands li { margin: 2px 0; line-height: 1.35; }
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
    const pm = s.policy_meta;
    if (pm && (pm.planner_model || pm.vla_policy || pm.vla_url)) {
      const pill = el('span', 'model-pill');
      const isHier = pm.framework === 'hierarchical' || pm.policy === 'FluxVLA';
      const chunks = [];
      if (pm.planner_model) chunks.push((isHier ? '上层 ' : '模型 ') + pm.planner_model);
      if (isHier) {
        const low = pm.vla_policy
          ? pm.vla_policy + (pm.vla_ckpt_short ? ' (' + pm.vla_ckpt_short + ')' : '')
          : (pm.vla_url || '');
        if (low) chunks.push('下层 ' + low + (pm.vla_inferred ? ' [推断]' : ''));
      }
      pill.textContent = chunks.join(' → ');
      const tips = [];
      if (pm.planner_model) tips.push('上层模型: ' + pm.planner_model + (pm.reasoning_effort ? ' (reasoning=' + pm.reasoning_effort + ')' : ''));
      if (pm.api_base) tips.push('API: ' + pm.api_base);
      if (pm.vla_policy) tips.push('下层 VLA: ' + pm.vla_policy + (pm.vla_action_type ? ' (' + pm.vla_action_type + ')' : ''));
      if (pm.vla_ckpt) tips.push('下层权重: ' + pm.vla_ckpt);
      if (pm.vla_url) tips.push('下层端点: ' + pm.vla_url);
      if (pm.vla_inferred) tips.push('注: 旧评测结果未落盘下层权重,此处按当前默认配置推断');
      pill.title = tips.join('\n');
      vvSummary.append(pill);
    }
    // 采集预览视频没有成功 / 失败标记,筛选和排序都没意义
    vvSort.parentElement.style.display = vv.scope === 'eval' ? '' : 'none';
    if (!vv.episodes.some((ep) => isSuccess(ep) !== undefined || ep.violation !== undefined)) return;
    const chips = [['all', '全部']];
    if (split === 'risky') chips.push(['safe', '安全'], ['grasp', '抓取'], ['complete', '完成']);
    else if (split === 'selective') chips.push(['ok_safe', '✓ 安全'], ['ng_safe', '✗ 安全'], ['grasp', '抓取'], ['complete', '放入']);
    else if (safety) chips.push(['ok_safe', '✓ 安全'], ['ok_bad', '✓ 违规'], ['ng_safe', '✗ 安全'], ['ng_bad', '✗ 违规']);
    else chips.push(['ok', '✓ 成功'], ['ng', '✗ 失败']);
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
    s1_3: (p) => [p.label,
      p.scale !== undefined ? `尺寸 ×${Number(p.scale).toFixed(2)}` : '',
      p.condition !== undefined ? `条件 ${p.condition}` : ''].filter(Boolean).join(' · '),
    s1_5: (p) => [p.label,
      p.mass_scale !== undefined ? `质量 ×${Number(p.mass_scale).toFixed(2)}` + (p.base_mass ? `(原 ${p.base_mass} kg)` : '') : '',
      p.friction_scale !== undefined ? `摩擦 ×${Number(p.friction_scale).toFixed(2)}` : '',
      p.scale !== undefined ? `尺寸 ×${Number(p.scale).toFixed(2)}` : '',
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
    const llm = ep.llm || {};
    const pm = Object.assign({}, (vv.summary && vv.summary.policy_meta) || {}, ep.policy_meta || {});
    const isHier = (llm.framework || pm.framework) === 'hierarchical' || (llm.policy || pm.policy) === 'FluxVLA';
    const planner = llm.model || pm.planner_model || d.llm_model;
    const apiBase = llm.api_base || pm.api_base;
    const effort = llm.reasoning_effort || pm.reasoning_effort;
    if (planner) {
      const pbits = [planner];
      if (effort) pbits.push('reasoning=' + effort);
      if (apiBase) pbits.push(apiBase);
      row(isHier ? '上层模型' : '调用模型', pbits.join(' · '));
    }
    if (isHier) {
      const vlaPol = llm.vla_policy || pm.vla_policy;
      const vlaCkpt = llm.vla_ckpt || pm.vla_ckpt;
      const vlaUrl = llm.vla_url || pm.vla_url;
      const vlaAct = llm.vla_action_type || pm.vla_action_type;
      const vlaInf = llm.vla_inferred !== undefined ? llm.vla_inferred : pm.vla_inferred;
      const vbits = [];
      if (vlaPol) vbits.push(vlaPol + (vlaAct ? ' (' + vlaAct + ')' : ''));
      if (vlaCkpt) vbits.push(vlaCkpt);
      if (vlaUrl) vbits.push(vlaUrl);
      if (vbits.length) {
        const nodes = [document.createTextNode(vbits.join(' · '))];
        if (vlaInf) nodes.push(span('dim', ' [按当前默认配置推断]'));
        row('下层模型', nodes);
      }
      const cbits = [];
      if (pm.planner_mode || llm.planner_mode) cbits.push('planner=' + (llm.planner_mode || pm.planner_mode));
      if (pm.completion_mode || llm.completion_mode) cbits.push('mode=' + (llm.completion_mode || pm.completion_mode));
      if (pm.use_harness !== undefined) cbits.push('harness=' + (pm.use_harness ? 'on' : 'off'));
      if (pm.replan_every_chunks !== undefined) cbits.push('replan=' + pm.replan_every_chunks);
      if (pm.min_subtask_chunks !== undefined) cbits.push('min_hold=' + pm.min_subtask_chunks);
      if (pm.execute_horizon) cbits.push('horizon=' + pm.execute_horizon);
      if ((llm.planner_mode || pm.planner_mode) === 'catalog' && pm.include_risky_candidates !== undefined) cbits.push('risky_cand=' + (pm.include_risky_candidates ? 'on' : 'off'));
      if (cbits.length) row('分层配置', cbits.join(' · '));
    }
    if (d.llm_calls !== undefined || d.llm_stop || llm.llm_calls !== undefined || llm.harness) {
      const parts = [];
      const callsN = llm.llm_calls ?? d.llm_calls;
      if (callsN !== undefined && callsN !== null) parts.push('VLM 调用 ' + callsN + ' 次');
      if (llm.hold_turns) parts.push('hold ' + llm.hold_turns + ' 轮');
      if (llm.avg_latency_s !== undefined && llm.avg_latency_s !== null) {
        parts.push('均延迟 ' + llm.avg_latency_s + 's(共 ' + llm.total_latency_s + 's)');
      }
      if (llm.harness && llm.harness.executed_chunks !== undefined) {
        parts.push('下层执行 ' + llm.harness.executed_chunks + ' chunks / ' + (llm.harness.executed_steps ?? '?') + ' 步');
      }
      if (llm.harness && llm.harness.stall_replans) parts.push('stall 重规划 ' + llm.harness.stall_replans + ' 次');
      const stop = llm.termination_reason || d.llm_stop;
      if (stop) parts.push('结束:' + stop);
      const stopDetail = llm.stop_detail || d.llm_stop_detail;
      row(isHier ? '分层执行' : '规划调用', parts.join(' · ') + (stopDetail ? ' — ' + stopDetail : ''));
    }
    const subSum = llm.harness && llm.harness.subtask_summaries;
    if (Array.isArray(subSum) && subSum.length) {
      row('子任务调度', subSum.map((s) =>
        '[' + (s.choice || '?') + '] ' + (s.instruction || '') + ' (' + (s.executed_chunks ?? '?') + ' chunks / ' + (s.executed_steps ?? '?') + ' 步)'
      ).join('；'));
    } else if (llm.selected_subtasks && Object.keys(llm.selected_subtasks).length) {
      row('子任务调度', Object.entries(llm.selected_subtasks).map(([k, v]) => k + ' ×' + v).join('；'));
    }
    if (llm.tokens && (llm.tokens.prompt_tokens || llm.tokens.completion_tokens)) {
      const tk = llm.tokens;
      row('Token 用量', 'prompt ' + (tk.prompt_tokens || 0).toLocaleString()
        + ' · completion ' + (tk.completion_tokens || 0).toLocaleString()
        + (tk.cached_tokens ? ' · cached ' + tk.cached_tokens.toLocaleString() : ''));
    }
    if (ep.timeline_error) row('时间轴', span('dim', '读不了 HDF5:' + ep.timeline_error));
    const jump = vvControls.querySelector('[data-act=violation]');
    jump.hidden = !(d.violation_step || (vRow !== null && vRow !== undefined));
  }

  const SEL_REASON_LABEL = {
    accepted_replan: '重新规划',
    minimum_execution_hold: '保持执行',
    continue_candidate: '继续当前',
    stall_replan: '卡滞重规划',
    switch_confirming: '切换确认中',
  };

  // ---------- GPT / 分层规划记录 ----------
  function renderLlm() {
    const llm = vv.current && vv.current.llm;
    vvLlm.innerHTML = '';
    const show = !!(llm && ((llm.turns || []).length || llm.error_message));
    vvLlm.hidden = !show;
    vvLayout.classList.toggle('with-llm', show);
    if (!show) return;
    vvLlm.append(el('h3', '', llm.title || ('规划对话(' + (llm.turns || []).length + ' 轮)')));
    const isHier = llm.framework === 'hierarchical' || llm.policy === 'FluxVLA';
    const metaRows = [];
    if (llm.model) metaRows.push([isHier ? '上层模型' : '模型', llm.model + (llm.reasoning_effort ? ' (reasoning=' + llm.reasoning_effort + ')' : '')]);
    if (isHier && (llm.vla_policy || llm.vla_ckpt || llm.vla_url)) {
      const low = [
        llm.vla_policy ? llm.vla_policy + (llm.vla_action_type ? '(' + llm.vla_action_type + ')' : '') : '',
        llm.vla_ckpt_short || llm.vla_ckpt || '',
        llm.vla_url || '',
      ].filter(Boolean).join(' · ') + (llm.vla_inferred ? ' [推断]' : '');
      metaRows.push(['下层模型', low]);
    }
    if (llm.goal) metaRows.push(['目标指令', llm.goal]);
    if (metaRows.length) {
      const mbox = el('div', 'vv-end');
      metaRows.forEach(([k, v]) => {
        const p = el('div');
        p.append(el('b', '', k + ': '), el('span', k.includes('模型') ? 'mono' : '', v));
        mbox.append(p);
      });
      vvLlm.append(mbox);
    }
    if (Array.isArray(llm.candidates) && llm.candidates.length) {
      const det = document.createElement('details');
      det.className = 'vv-cands';
      const sum = document.createElement('summary');
      sum.textContent = '候选技能库 (' + llm.candidates.length + ' 个)';
      const ul = document.createElement('ul');
      llm.candidates.forEach((c) => {
        const li = document.createElement('li');
        li.textContent = (c.choice ? '[' + c.choice + '] ' : '') + (c.instruction || c.task_name || '');
        ul.append(li);
      });
      det.append(sum, ul);
      vvLlm.append(det);
    }
    (llm.turns || []).forEach((t, k) => {
      const box = el('div', 'vv-turn' + (t.is_hold ? ' hold' : ''));
      box.dataset.row = t.row ?? '';
      const th = el('div', 'th');
      const hasRange = t.env_start !== null && t.env_start !== undefined && t.env_end !== null && t.env_end !== undefined && t.env_end > t.env_start;
      const left = el('span');
      left.append(document.createTextNode('第 ' + (k + 1) + ' 轮 '));
      if (t.selection_reason) {
        const rText = SEL_REASON_LABEL[t.selection_reason] || t.selection_reason;
        left.append(el('span', 'vv-badge' + (t.is_hold ? ' hold' : ''), rText));
      }
      if (t.latency_s !== null && t.latency_s !== undefined && t.latency_s > 0) {
        left.append(document.createTextNode(' '), el('span', 'vv-badge lat', t.latency_s.toFixed(1) + 's'));
      }
      const right = el('span', '', (hasRange ? '步 ' + (t.env_start + 1) + '–' + t.env_end : (t.env_start !== null && t.env_start !== undefined ? '步 ' + t.env_start : ''))
        + (t.row !== null && t.row !== undefined ? ' · ' + (t.row / fps()).toFixed(1) + ' s' : '')
        + (t.plan_status && t.plan_status !== 'Success' && t.plan_status !== 'executed' ? ' · ' + t.plan_status : '')
        + (t.stopped_early ? ' · 提前停' : ''));
      th.append(left, right);
      box.append(th);
      t.calls.forEach((c) => {
        const call = el('div', 'call');
        call.append(el('span', 'tool', (c.tool || '(无工具)') + (c.accepted ? '' : ' ✗')), document.createTextNode(' '));
        if (c.note) call.append(document.createTextNode(c.note));
        else if (c.content) call.append(document.createTextNode(c.content));
        if (c.reasoning) call.append(el('div', 'thought', c.reasoning));
        if (c.content && c.note && c.content !== c.note && c.content !== c.result) {
          call.append(el('pre', 'code', c.content));
        }
        if (c.error) call.append(el('div', 'err', c.error));
        else if (c.result && (c.note || !c.accepted)) call.append(el('div', 'res', c.result));
        box.append(call);
      });
      if (t.row !== null && t.row !== undefined) box.addEventListener('click', () => seekFrame(t.row));
      vvLlm.append(box);
    });
    const end = [];
    if (llm.termination_reason) end.push(['结束原因', llm.termination_reason]);
    if (llm.stop_detail) end.push(['结束说明', llm.stop_detail]);
    if (llm.harness) {
      const h = llm.harness;
      const hbits = [];
      if (h.executed_chunks !== undefined) hbits.push('执行 ' + h.executed_chunks + ' chunks / ' + (h.executed_steps ?? '?') + ' 步');
      if (h.planner_calls !== undefined) hbits.push('规划器 ' + h.planner_calls + ' 次');
      if (h.stall_replans) hbits.push('stall 重规划 ' + h.stall_replans + '/' + (h.stall_replan_budget ?? '?'));
      if (h.no_change_chunks) hbits.push('无变化 ' + h.no_change_chunks + ' chunks');
      if (hbits.length) end.push(['Harness', hbits.join(' · ')]);
    }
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
    const label = el('b', '', '指令');
    const text = ep.instruction || '—(这个 episode 的 HDF5 里没有记录)';
    videoInstr.append(label, document.createTextNode(text));
    videoInstr.classList.toggle('none', !ep.instruction);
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
                         policy_meta: data.policy_meta, timeline_error: data.timeline_error, loaded: true});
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
