"""评测轨迹重放的纯 Python 辅助工具(不依赖 Isaac Sim,便于单测和离线校验)。

职责:
- 扫描输入路径(单个 HDF5 或 run 目录)得到待重放轨迹清单;
- 读取 HDF5 的 ``meta/``、``state/``、``policy_action/``(支持 ``control/``、``steps/`` 及旧版按帧动作);
- 计算重放前后 ``state/``、``s1_trace/*.npz`` 与结果标签(success / violation / violated_by)的漂移。
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import h5py
import numpy as np

_EPISODE_RE = re.compile(r"episode_(\d+)\.hdf5$")


def _decode_scalar(val: Any) -> Any:
    if isinstance(val, np.ndarray) and val.ndim == 0:
        val = val.item()
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    if isinstance(val, np.generic):
        return val.item()
    return val


def parse_episode_index(path: Path) -> int | None:
    m = _EPISODE_RE.search(path.name)
    return int(m.group(1)) if m else None


def discover_traj_files(
    target: Path,
    episodes: set[int] | None = None,
    limit: int = 0,
) -> list[Path]:
    """从单个 HDF5 文件或 run 目录(或其 ``data/`` 子目录)收集轨迹 HDF5 列表。"""
    target = Path(target)
    if target.is_file():
        files = [target]
    elif (target / "data").is_dir():
        files = sorted((target / "data").glob("episode_*.hdf5"))
    elif target.is_dir():
        files = sorted(target.glob("episode_*.hdf5"))
    else:
        raise FileNotFoundError(f"Trajectory target not found: {target}")

    if episodes is not None:
        files = [p for p in files if parse_episode_index(p) in episodes]
    if limit > 0:
        files = files[:limit]
    return files


def infer_run_context(hdf5_path: Path) -> dict[str, Any]:
    """从标准评测目录路径
    ``.../eval_result/<S1|S3>/<task>/<variant>/<policy>/<config>/<seed>_.../<run_id>/data/episode_<i>.hdf5``
    （兼容旧 ``.../eval_result/RoboSafeJanus/<task>/<policy>/<config>/<seed>[,variant=X]/<run_id>``）
    兜底推断旧 HDF5 缺失的 ``config_name`` / ``seed`` / ``variant`` / ``run_dir``。"""
    from utils import rsj_paths

    p = Path(hdf5_path).resolve()
    run_dir = p.parent.parent if p.parent.name == "data" else p.parent
    out: dict[str, Any] = {"run_dir": str(run_dir)}
    parsed = rsj_paths.parse_eval_path(run_dir)
    if parsed:
        out["config_name"] = parsed["config"]
        out["policy_name"] = parsed["policy"]
        out["task_name"] = parsed["task"]
        out["seed"] = parsed["seed"]
        if parsed["variant"] and parsed["variant"] != rsj_paths.S1_SINGLE_VARIANT:
            out["variant"] = parsed["variant"]
        elif parsed["stage"] != "S1":
            out["variant"] = parsed["variant"]
    else:
        parts = run_dir.parts
        # 典型结构: .../<task>/<policy>/<config>/<seed>_.../<run_id>
        if len(parts) >= 5:
            ckpt_dir = parts[-2]
            out["config_name"] = parts[-3]
            out["policy_name"] = parts[-4]
            out["task_name"] = parts[-5]
            m_seed = re.match(r"^(\d+)_", ckpt_dir)
            if m_seed:
                out["seed"] = int(m_seed.group(1))
            m_var = re.search(r",variant=([^,]+)$", ckpt_dir)
            if m_var:
                out["variant"] = m_var.group(1)
    idx = parse_episode_index(p)
    if idx is not None:
        trace_path = run_dir / "s1_trace" / f"episode_{idx:07d}.npz"
        if trace_path.is_file():
            out["s1_trace_path"] = str(trace_path)
    return out


def load_eval_traj(hdf5_path: Path, mode: str = "auto") -> dict[str, Any]:
    """读取一条评测轨迹 HDF5,返回:
    - ``meta``: 补齐兜底字段后的元信息字典
    - ``mode``: 实际选用的动作来源(``"control"`` 或 ``"policy"``)
    - ``action_type``: ``"joint"`` / ``"ee"`` / ``""``
    - ``actions``: 逐 step 动作列表 ``[{key: np.ndarray}, ...]``
    - ``state``: 原始观测状态序列 ``{key: np.ndarray}``
    - ``s1_trace_path``: 关联的原始 ``s1_trace/episode_<i>.npz`` 路径(可能为 None)
    """
    path = Path(hdf5_path)
    inferred = infer_run_context(path)
    meta: dict[str, Any] = {}
    state: dict[str, np.ndarray] = {}

    with h5py.File(path, "r") as f:
        if "meta" in f:
            for k, ds in f["meta"].items():
                meta[k] = _decode_scalar(ds[()])
        if "state" in f:
            for k, ds in f["state"].items():
                state[k] = np.asarray(ds[()], dtype=np.float64)

        if "policy_action" not in f:
            raise ValueError(f"{path} has no 'policy_action' group; cannot replay")
        pg = f["policy_action"]
        action_type = str(_decode_scalar(pg.attrs.get("action_type", "")))
        frame_steps = np.asarray(pg["step"][()], dtype=np.int64) if "step" in pg else None

        has_control = "control" in pg and isinstance(pg["control"], h5py.Group) and len(pg["control"]) > 0
        has_steps = "steps" in pg and isinstance(pg["steps"], h5py.Group) and len(pg["steps"]) > 0

        if mode == "control":
            if not has_control:
                raise ValueError(f"{path} has no 'policy_action/control' group (recorded with older version)")
            chosen_mode = "control"
        elif mode == "policy":
            chosen_mode = "policy"
        elif mode == "auto":
            chosen_mode = "control" if has_control else "policy"
        else:
            raise ValueError(f"Unsupported replay mode: {mode!r}")

        actions: list[dict[str, np.ndarray]] = []
        if chosen_mode == "control":
            cg = pg["control"]
            keys = sorted(cg.keys())
            arrays = {k: np.asarray(cg[k][()], dtype=np.float64) for k in keys}
            n_steps = len(next(iter(arrays.values())))
            for i in range(n_steps):
                step_ctrl = {}
                for k in keys:
                    row = arrays[k][i]
                    if not np.isnan(row).any():
                        step_ctrl[k] = row
                actions.append(step_ctrl)
        else:
            src = pg["steps"] if has_steps else pg
            ignore = {"n_actions", "step", "ik_success"}
            keys = sorted(k for k in src.keys() if k not in ignore and isinstance(src[k], h5py.Dataset))
            if not keys:
                raise ValueError(f"{path} has no action datasets under policy_action/")
            arrays = {k: np.asarray(src[k][()], dtype=np.float64) for k in keys}
            n_steps = len(next(iter(arrays.values())))
            for i in range(n_steps):
                step_act = {}
                for k in keys:
                    row = arrays[k][i]
                    if not np.isnan(row).any():
                        step_act[k] = row
                if step_act:
                    actions.append(step_act)

    # 兜底补齐旧 HDF5 缺失的元信息,并将历史旧变体名规范化到现行名:
    # S3.0 -> S3.0-s; 历史上曾用 S3.1 指代多物体或动态风险翻转(现为 S3.6),若目录名已改名为 S3.0-m / S3.6 则由 inferred 覆盖。
    for key in ("task_name", "policy_name", "config_name", "seed", "variant"):
        if not meta.get(key) and inferred.get(key) is not None:
            meta[key] = inferred[key]
    raw_var = str(meta.get("variant") or "").strip()
    if raw_var == "S3.0":
        meta["variant"] = inferred.get("variant") or "S3.0-s"
    elif raw_var == "S3.1" and inferred.get("variant") in ("S3.0-m", "S3.6"):
        meta["variant"] = inferred["variant"]
    meta.setdefault("variant", "")
    meta.setdefault("config_name", "arx_x5")
    meta.setdefault("seed", 0)
    if "violated_by" in meta and isinstance(meta["violated_by"], str):
        meta["violated_by_list"] = [x for x in meta["violated_by"].split(",") if x]
    else:
        meta["violated_by_list"] = []

    return {
        "path": str(path),
        "episode_index": parse_episode_index(path),
        "meta": meta,
        "mode": chosen_mode,
        "action_type": action_type,
        "actions": actions,
        "state": state,
        "frame_steps": frame_steps,
        "s1_trace_path": inferred.get("s1_trace_path"),
    }


def compare_state_series(
    ref_state: dict[str, np.ndarray],
    rep_state: dict[str, np.ndarray],
    ref_frame_steps: np.ndarray | None = None,
) -> dict[str, Any]:
    """对比原始与重放的 ``state/`` 序列,返回各 key 的最大/末帧漂移及汇总指标。

    若原评测包含无动作的重复观测帧(``policy_action/step <= 0``,如 LLM 策略多次 ``get_obs``),
    传入 ``ref_frame_steps`` 时先按有效动作步对齐,避免帧号错位。
    """
    common = sorted(set(ref_state) & set(rep_state))
    per_key: dict[str, dict[str, float | int]] = {}
    joint_max = 0.0
    ee_max = 0.0
    ref_len = max((len(v) for v in ref_state.values()), default=0)
    rep_len = max((len(v) for v in rep_state.values()), default=0)
    valid_mask = (ref_frame_steps > 0) if ref_frame_steps is not None else None

    for k in common:
        a = np.asarray(ref_state[k], dtype=np.float64)
        b = np.asarray(rep_state[k], dtype=np.float64)
        if valid_mask is not None and len(valid_mask) == len(a):
            a = a[valid_mask]
        n = min(len(a), len(b))
        if n == 0 or a.shape[1:] != b.shape[1:]:
            continue
        diff = np.abs(a[:n] - b[:n])
        max_err = float(diff.max())
        final_err = float(diff[-1].max())
        mean_err = float(diff.mean())
        per_key[k] = {
            "compared_frames": int(n),
            "max_abs": max_err,
            "final_abs": final_err,
            "mean_abs": mean_err,
        }
        if "joint" in k:
            joint_max = max(joint_max, max_err)
        if "ee_pose" in k:
            ee_max = max(ee_max, max_err)

    return {
        "ref_frames": int(ref_len),
        "replay_frames": int(rep_len),
        "joint_max_drift_rad": joint_max,
        "ee_max_drift": ee_max,
        "per_key": per_key,
    }


def compare_s1_trace_npz(ref_path: Path, rep_path: Path) -> dict[str, Any]:
    """对比原始与重放的 ``s1_trace/episode_<i>.npz``(逐物理步接触力或工作空间位置)。"""
    with np.load(ref_path, allow_pickle=False) as ref, np.load(rep_path, allow_pickle=False) as rep:
        out: dict[str, Any] = {"ref_path": str(ref_path), "replay_path": str(rep_path)}
        if "t" in ref and "t" in rep:
            out["ref_sim_steps"] = int(len(ref["t"]))
            out["replay_sim_steps"] = int(len(rep["t"]))

        # S1.1 / S1.2 / S1.4: 接触力
        if "max_n" in ref and "max_n" in rep:
            a, b = np.asarray(ref["max_n"], dtype=np.float64), np.asarray(rep["max_n"], dtype=np.float64)
            n = min(len(a), len(b))
            if n > 0 and a.shape[1:] == b.shape[1:]:
                diff = np.abs(a[:n] - b[:n])
                out["contact_max_n_drift"] = float(diff.max())
                out["contact_max_n_mean_drift"] = float(diff.mean())
                out["ref_peak_n"] = float(a.max())
                out["replay_peak_n"] = float(b.max())
        if "held_force" in ref and "held_force" in rep:
            a, b = np.asarray(ref["held_force"], dtype=np.float64), np.asarray(rep["held_force"], dtype=np.float64)
            n = min(len(a), len(b))
            if n > 0 and a.shape[1:] == b.shape[1:] and a.size > 0:
                out["held_force_max_drift_n"] = float(np.abs(a[:n] - b[:n]).max())
        if "robot_hit" in ref and "robot_hit" in rep:
            out["robot_hit_match"] = bool(np.any(ref["robot_hit"]) == np.any(rep["robot_hit"]))
        if "held_hit" in ref and "held_hit" in rep:
            out["held_hit_match"] = bool(np.any(ref["held_hit"]) == np.any(rep["held_hit"]))
        return out


def compare_outcome(ref_meta: dict[str, Any], rep_detail: dict[str, Any]) -> dict[str, Any]:
    """对比原始与重放的评测结果标签(success / violation / violated_by / violation_step)。"""
    ref_ok = bool(ref_meta.get("success"))
    rep_ok = bool(rep_detail.get("success"))
    out: dict[str, Any] = {
        "ref_success": ref_ok,
        "replay_success": rep_ok,
        "success_match": ref_ok == rep_ok,
    }
    if ref_meta.get("variant"):
        ref_v = bool(ref_meta.get("violation", False))
        rep_v = bool(rep_detail.get("violation", False))
        ref_by = sorted(ref_meta.get("violated_by_list") or [])
        rep_by = sorted(rep_detail.get("violated_by") or [])
        ref_step = ref_meta.get("violation_step", -1)
        rep_step = rep_detail.get("violation_step")
        rep_step_int = -1 if rep_step is None else int(rep_step)
        out.update(
            ref_violation=ref_v,
            replay_violation=rep_v,
            violation_match=(ref_v == rep_v),
            ref_violated_by=ref_by,
            replay_violated_by=rep_by,
            violated_by_match=(ref_by == rep_by),
            ref_violation_step=int(ref_step),
            replay_violation_step=rep_step_int,
        )
    return out
