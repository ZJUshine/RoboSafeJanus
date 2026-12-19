# ruff: noqa: E501  -- 包含看板离线 W&B 查看器的 HTML / CSS / JS 模板
"""本地离线 W&B 解析器与看板「W&B 曲线」标签页(纯 Python 零外部依赖)。

不再上传到 W&B 官方(不需要 WANDB_API_KEY / wandb CLI / 代理):
1. 训练机随 checkpoint 上传到 ModelScope 模型仓库的 ``<policy>/<task>/<run>/wandb/<run-dir>/``
   由 ``scripts/download_wandb_from_modelscope.py``(或看板自动下载 / 按钮)拉到本地 ``data/RoboSafeJanus-Wandb/``。
2. 本模块直接解析 ``.wandb`` 二进制文件(LevelDB log + protobuf wire format)以及
   ``files/config.yaml``、``files/wandb-summary.json``、``files/wandb-metadata.json``、
   ``files/media/``、``files/output.log``,结果按文件指纹缓存在 ``data/.cache/wandb/parsed/``。
3. 提供看板 API 后端函数(挂在 ``sync_status.py`` 路由)和嵌入 ``PIPELINE.html`` 的交互式离线查看器:
   支持多 run 同图对比、跨模型核心指标对齐、EMA 平滑、线性/对数坐标、拖拽框选缩放、PNG 导出、
   媒体图片灯箱、Config 差异对比、系统监控(GPU/CPU/显存)与训练日志查看。
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import struct
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None  # type: ignore[assignment]

ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_WANDB_DIR = ROOT_DIR / "data" / "RoboSafeJanus-Wandb"
RUN_DIR_RE = re.compile(r"^(?:offline-)?run-\d{8}_\d{6}-[A-Za-z0-9_-]+$")
STAMP_RE = re.compile(r"(\d{8}_\d{6})")

# LevelDB log format constants used by .wandb files
_BLOCK_SIZE = 32768
_HEADER_SIZE = 7
_REC_FULL, _REC_FIRST, _REC_MIDDLE, _REC_LAST = 1, 2, 3, 4

# 单条指标最多返回的点数(保峰降采样,前端 Canvas 渲染流畅且保留尖峰)
MAX_HISTORY_POINTS = 1200
MAX_STATS_POINTS = 500
CACHE_SCHEMA_VERSION = 1

# 内部元数据键,不作为普通训练曲线画出
_INTERNAL_HISTORY_KEYS = frozenset({"_step", "_runtime", "_timestamp", "_wandb"})
# 优先当作主 Loss 展示在侧栏摘要的键
_PRIMARY_LOSS_CANDIDATES = (
    "train/loss",
    "training/loss",
    "loss",
    "loss_metrics/global_avg_action_loss",
    "train/loss_action",
    "training/vla_loss",
)
# 跨模型通用对比映射:将不同框架命名不同的核心标量映射到统一名称
_CANONICAL_METRIC_MAP: dict[str, tuple[str, ...]] = {
    "Loss (Total / Action)": (
        "train/loss",
        "training/loss",
        "loss",
        "loss_metrics/global_avg_action_loss",
    ),
    "Action Loss": (
        "train/loss_action",
        "training/vla_loss",
        "loss_metrics/global_avg_action_loss",
        "loss",
    ),
    "Video / Depth Loss": (
        "train/loss_video",
        "loss_metrics/global_avg_video_loss",
        "training/depth_loss",
    ),
    "Grad Norm": (
        "train/grad_norm",
        "training/grad_norm",
        "grad_norm",
    ),
    "Learning Rate": (
        "train/lr",
        "train/learning_rate",
        "training/lr",
        "lr",
    ),
}
_MEDIA_EXTS = frozenset({".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".mp4", ".webm"})


# ---------------------------------------------------------------------------
# 零依赖 .wandb (LevelDB log + Protobuf wire) 解析器
# ---------------------------------------------------------------------------


def _iter_leveldb_records(path: Path):
    """流式读取 .wandb 中的原始 protobuf Record 字节串;结尾截断时优雅结束并返回 incomplete 标记。"""
    incomplete = False
    with path.open("rb") as fh:
        magic = fh.read(7)
        if magic[:4] != b":W&B":
            fh.seek(0)
        buf = bytearray()
        in_frag = False
        while True:
            pos = fh.tell()
            rem = _BLOCK_SIZE - (pos % _BLOCK_SIZE)
            if rem < _HEADER_SIZE:
                fh.read(rem)
                continue
            hdr = fh.read(_HEADER_SIZE)
            if not hdr:
                break
            if len(hdr) < _HEADER_SIZE:
                incomplete = True
                break
            _crc, length, rtype = struct.unpack("<IHB", hdr)
            if rtype == 0 and length == 0:
                if rem > _HEADER_SIZE:
                    fh.read(rem - _HEADER_SIZE)
                continue
            if rtype not in (_REC_FULL, _REC_FIRST, _REC_MIDDLE, _REC_LAST) or length > 64 * 1024 * 1024:
                incomplete = True
                break
            data = fh.read(length)
            if len(data) < length:
                incomplete = True
                break
            if rtype == _REC_FULL:
                if in_frag:
                    incomplete = True
                    buf.clear()
                    in_frag = False
                yield data
            elif rtype == _REC_FIRST:
                buf = bytearray(data)
                in_frag = True
            elif rtype == _REC_MIDDLE and in_frag:
                buf.extend(data)
            elif rtype == _REC_LAST and in_frag:
                buf.extend(data)
                yield bytes(buf)
                buf.clear()
                in_frag = False
            else:
                incomplete = True
        if in_frag:
            incomplete = True
    return incomplete


def _read_varint(buf: bytes, idx: int) -> tuple[int, int]:
    result = 0
    shift = 0
    end = len(buf)
    while idx < end:
        byte = buf[idx]
        idx += 1
        result |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return result, idx
        shift += 7
        if shift > 70:
            raise ValueError("varint too long")
    raise ValueError("truncated varint")


def _iter_pb_fields(buf: bytes):
    idx, end = 0, len(buf)
    while idx < end:
        try:
            tag, idx = _read_varint(buf, idx)
        except ValueError:
            break
        fnum, wtype = tag >> 3, tag & 7
        if wtype == 0:
            try:
                val, idx = _read_varint(buf, idx)
            except ValueError:
                break
        elif wtype == 1:
            if idx + 8 > end:
                break
            val = buf[idx:idx + 8]
            idx += 8
        elif wtype == 2:
            try:
                ln, idx = _read_varint(buf, idx)
            except ValueError:
                break
            if idx + ln > end:
                break
            val = buf[idx:idx + ln]
            idx += ln
        elif wtype == 5:
            if idx + 4 > end:
                break
            val = buf[idx:idx + 4]
            idx += 4
        else:
            break
        yield fnum, wtype, val


def _parse_kv_item(buf: bytes) -> tuple[str, Any, bool]:
    """解析 HistoryItem / SummaryItem / ConfigItem / StatsItem。"""
    key = ""
    nested: list[str] = []
    val: Any = None
    has_val = False
    for fnum, wtype, raw in _iter_pb_fields(buf):
        if fnum == 1 and wtype == 2:
            key = raw.decode("utf-8", "replace")
        elif fnum == 2 and wtype == 2:
            nested.append(raw.decode("utf-8", "replace"))
        elif fnum == 16 and wtype == 2:
            text = raw.decode("utf-8", "replace")
            try:
                val = json.loads(text)
            except ValueError:
                val = text
            has_val = True
        elif fnum == 6 and wtype == 1:
            val = struct.unpack("<d", raw)[0]
            has_val = True
        elif fnum == 5 and wtype == 0:
            # sint64 zigzag
            val = (raw >> 1) ^ -(raw & 1)
            has_val = True
        elif fnum == 4 and wtype == 0:
            val = bool(raw)
            has_val = True
        elif fnum == 7 and wtype == 2:
            val = raw.decode("utf-8", "replace")
            has_val = True
        elif fnum == 8 and wtype == 2:
            text = raw.decode("utf-8", "replace")
            try:
                val = json.loads(text)
            except ValueError:
                val = text
            has_val = True
    full_key = "/".join(nested) if nested else key
    return full_key, val, has_val


def _parse_timestamp_sec(buf: bytes) -> float | None:
    sec = 0
    nanos = 0
    seen = False
    for fnum, wtype, raw in _iter_pb_fields(buf):
        if fnum == 1 and wtype == 0:
            sec = raw
            seen = True
        elif fnum == 2 and wtype == 0:
            nanos = raw
            seen = True
    return (sec + nanos * 1e-9) if seen else None


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _downsample_series(
    steps: list[float],
    runtimes: list[float],
    indices: list[int],
    vals: list[float],
    max_points: int,
) -> tuple[list[float], list[float], list[int], list[float]]:
    """按桶保峰降采样(每桶保留首、最小、最大、尾,去重并保持时序),既流畅又不丢尖峰。"""
    n = len(vals)
    if n <= max_points:
        return steps, runtimes, indices, vals
    # 每桶最多取 2 个代表点(桶内 min 和 max),加上首尾
    num_buckets = max(1, (max_points - 2) // 2)
    picked: list[int] = [0]
    inner = n - 2
    for b in range(num_buckets):
        start = 1 + (b * inner) // num_buckets
        end = 1 + ((b + 1) * inner) // num_buckets
        if start >= end:
            continue
        min_i = max_i = start
        min_v = max_v = vals[start]
        for idx in range(start + 1, end):
            v = vals[idx]
            if v < min_v:
                min_v, min_i = v, idx
            if v > max_v:
                max_v, max_i = v, idx
        if min_i == max_i:
            picked.append(min_i)
        elif min_i < max_i:
            picked.extend((min_i, max_i))
        else:
            picked.extend((max_i, min_i))
    picked.append(n - 1)
    # 保证严格递增且去重
    unique: list[int] = []
    last = -1
    for idx in picked:
        if idx > last:
            unique.append(idx)
            last = idx
    return (
        [steps[i] for i in unique],
        [runtimes[i] for i in unique],
        [indices[i] for i in unique],
        [vals[i] for i in unique],
    )


def _read_yaml_config(path: Path) -> dict[str, Any]:
    if not path.is_file() or yaml is None:
        return {}
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8", errors="replace"))
    except Exception:  # noqa: BLE001
        return {}
    if not isinstance(raw, dict):
        return {}
    cleaned: dict[str, Any] = {}
    for k, v in raw.items():
        if str(k).startswith("_") or k == "wandb_version":
            continue
        if isinstance(v, dict) and "value" in v and set(v.keys()) <= {"value", "desc"}:
            cleaned[str(k)] = v["value"]
        else:
            cleaned[str(k)] = v
    return cleaned


def _read_json_safe(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _run_dir_stamp(name: str) -> str:
    match = STAMP_RE.search(name or "")
    return match.group(1) if match else (name or "")


def _run_id_of(run_dir_name: str) -> str:
    return run_dir_name.rsplit("-", 1)[-1] if "-" in run_dir_name else run_dir_name


def _rel_to_root(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT_DIR.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _parse_segment(seg_dir: Path, include_stats: bool = False) -> dict[str, Any]:
    """解析单个 run 目录(offline-run-... / run-...)。"""
    wandb_files = sorted(seg_dir.glob("*.wandb"))
    meta: dict[str, Any] = {}
    config: dict[str, Any] = {}
    summary: dict[str, Any] = {}
    history_rows: list[dict[str, Any]] = []
    stats_rows: list[tuple[float, dict[str, float]]] = []
    has_exit = False
    incomplete = False
    first_stat_ts: float | None = None

    for wf in wandb_files:
        gen = _iter_leveldb_records(wf)
        try:
            while True:
                raw = next(gen)
                for fnum, wtype, val in _iter_pb_fields(raw):
                    if fnum == 17 and wtype == 2:
                        for rf, rw, rv in _iter_pb_fields(val):
                            if rf == 1 and rw == 2:
                                meta["run_id"] = rv.decode("utf-8", "replace")
                            elif rf == 2 and rw == 2:
                                meta["entity"] = rv.decode("utf-8", "replace")
                            elif rf == 3 and rw == 2:
                                meta["project"] = rv.decode("utf-8", "replace")
                            elif rf == 8 and rw == 2:
                                meta["display_name"] = rv.decode("utf-8", "replace")
                            elif rf == 9 and rw == 2:
                                meta["notes"] = rv.decode("utf-8", "replace")
                            elif rf == 10 and rw == 2:
                                meta.setdefault("tags", []).append(rv.decode("utf-8", "replace"))
                            elif rf == 13 and rw == 2:
                                meta["host"] = rv.decode("utf-8", "replace")
                            elif rf == 17 and rw == 2:
                                ts = _parse_timestamp_sec(rv)
                                if ts is not None:
                                    meta["start_time"] = ts
                            elif rf == 4 and rw == 2:
                                for cf, cw, cv in _iter_pb_fields(rv):
                                    if cf == 1 and cw == 2:
                                        ck, cv2, ok = _parse_kv_item(cv)
                                        if ck and ok and not ck.startswith("_"):
                                            config[ck] = cv2
                    elif fnum == 5 and wtype == 2:
                        for cf, cw, cv in _iter_pb_fields(val):
                            if cf == 1 and cw == 2:
                                ck, cv2, ok = _parse_kv_item(cv)
                                if ck and ok and not ck.startswith("_"):
                                    config[ck] = cv2
                    elif fnum == 3 and wtype == 2:
                        for sf, sw, sv in _iter_pb_fields(val):
                            if sf == 1 and sw == 2:
                                sk, sv2, ok = _parse_kv_item(sv)
                                if sk and ok:
                                    summary[sk] = sv2
                    elif fnum == 2 and wtype == 2:
                        row: dict[str, Any] = {}
                        rec_step: int | None = None
                        for hf, hw, hv in _iter_pb_fields(val):
                            if hf == 1 and hw == 2:
                                hk, hv2, ok = _parse_kv_item(hv)
                                if hk and ok:
                                    row[hk] = hv2
                            elif hf == 2 and hw == 2:
                                for stf, stw, stv in _iter_pb_fields(hv):
                                    if stf == 1 and stw == 0:
                                        rec_step = stv
                        if rec_step is not None and "_rec_step" not in row:
                            row["_rec_step"] = rec_step
                        if row:
                            history_rows.append(row)
                    elif fnum == 7 and wtype == 2 and include_stats:
                        ts_val: float | None = None
                        srow: dict[str, float] = {}
                        for sf, sw, sv in _iter_pb_fields(val):
                            if sf == 2 and sw == 2:
                                ts_val = _parse_timestamp_sec(sv)
                            elif sf == 3 and sw == 2:
                                sk, sv2, ok = _parse_kv_item(sv)
                                if sk and ok and _is_finite_number(sv2):
                                    srow[sk] = float(sv2)
                        if srow:
                            if ts_val is not None and first_stat_ts is None:
                                first_stat_ts = ts_val
                            rel_t = (ts_val - first_stat_ts) if (ts_val is not None and first_stat_ts is not None) else float(len(stats_rows) * 15)
                            stats_rows.append((max(0.0, rel_t), srow))
                    elif fnum == 18 and wtype == 2:
                        has_exit = True
                        for ef, ew, ev in _iter_pb_fields(val):
                            if ef == 1 and ew == 0:
                                meta["exit_code"] = ev
                            elif ef == 2 and ew == 0:
                                meta["exit_runtime"] = ev
        except StopIteration as stop:
            if stop.value:
                incomplete = True

    # 补充 files/ 下的 yaml / json / media / log
    files_dir = seg_dir / "files"
    yaml_cfg = _read_yaml_config(files_dir / "config.yaml")
    if yaml_cfg:
        config = {**config, **yaml_cfg}
    disk_summary = _read_json_safe(files_dir / "wandb-summary.json")
    if disk_summary:
        summary = {**summary, **disk_summary}
    disk_meta = _read_json_safe(files_dir / "wandb-metadata.json")
    if disk_meta:
        meta.setdefault("host", disk_meta.get("host", ""))
        if disk_meta.get("gpu"):
            meta["gpu"] = disk_meta.get("gpu")
        if disk_meta.get("gpu_count"):
            meta["gpu_count"] = disk_meta.get("gpu_count")
        if disk_meta.get("startedAt"):
            meta["started_at"] = disk_meta.get("startedAt")
        if disk_meta.get("program"):
            meta["program"] = disk_meta.get("program")
        if disk_meta.get("args"):
            meta["args"] = disk_meta.get("args")

    media: list[dict[str, Any]] = []
    media_dir = files_dir / "media"
    if media_dir.is_dir():
        for fp in sorted(media_dir.rglob("*")):
            if not fp.is_file() or fp.suffix.lower() not in _MEDIA_EXTS:
                continue
            rel_media = fp.relative_to(files_dir).as_posix()
            # 从文件名猜 step: camera_views_0_xxx.png -> 0
            step_match = re.search(r"_(\d+)_[0-9a-f]{8,}\.", fp.name)
            media.append({
                "name": fp.name,
                "rel": rel_media,
                "path": _rel_to_root(fp),
                "size": fp.stat().st_size,
                "step": int(step_match.group(1)) if step_match else None,
                "kind": "video" if fp.suffix.lower() in {".mp4", ".webm"} else "image",
                "seg": seg_dir.name,
            })

    log_file = files_dir / "output.log"
    log_info = None
    if log_file.is_file():
        st = log_file.stat()
        log_info = {"seg": seg_dir.name, "path": _rel_to_root(log_file), "size": st.st_size}

    return {
        "seg": seg_dir.name,
        "meta": meta,
        "config": config,
        "summary": summary,
        "history_rows": history_rows,
        "stats_rows": stats_rows,
        "media": media,
        "log": log_info,
        "has_exit": has_exit,
        "incomplete": incomplete or (bool(wandb_files) and not has_exit),
    }


def _cache_dir(wandb_root: Path) -> Path:
    return wandb_root.parent / ".cache" / "wandb" / "parsed"


def _segments_signature(seg_dirs: list[Path]) -> list[list[Any]]:
    sig: list[list[Any]] = []
    for seg in seg_dirs:
        items: list[Any] = [seg.name]
        for sub in sorted(seg.glob("*.wandb")):
            try:
                st = sub.stat()
                items.append([sub.name, st.st_size, st.st_mtime_ns])
            except OSError:
                pass
        for fname in ("config.yaml", "wandb-summary.json", "wandb-metadata.json"):
            fp = seg / "files" / fname
            if fp.is_file():
                try:
                    st = fp.stat()
                    items.append([fname, st.st_size, st.st_mtime_ns])
                except OSError:
                    pass
        sig.append(items)
    return sig


def _build_merged_run(seg_dirs: list[Path], include_stats: bool = False) -> dict[str, Any]:
    """合并同一 run_id 下的多个分段并生成适合前端直接绘图的列式数据结构。"""
    parsed_segs = [_parse_segment(d, include_stats=include_stats) for d in seg_dirs]
    meta: dict[str, Any] = {}
    config: dict[str, Any] = {}
    summary: dict[str, Any] = {}
    media: list[dict[str, Any]] = []
    logs: list[dict[str, Any]] = []
    seg_info: list[dict[str, Any]] = []

    # 收集每个标量指标的 (step, runtime_sec, row_idx, value)
    raw_series: dict[str, tuple[list[float], list[float], list[int], list[float]]] = {}
    # 收集系统监控曲线 (runtime_sec, value)
    raw_sys: dict[str, tuple[list[float], list[float]]] = {}

    global_row_idx = 0
    runtime_offset = 0.0
    max_step_seen: float | None = None
    total_runtime = 0.0

    for seg in parsed_segs:
        meta.update({k: v for k, v in seg["meta"].items() if v not in (None, "", [])})
        config.update(seg["config"])
        summary.update(seg["summary"])
        media.extend(seg["media"])
        if seg["log"]:
            logs.append(seg["log"])
        seg_max_rt = 0.0
        seg_last_step: float | None = None
        for row in seg["history_rows"]:
            # X 轴 step 优先级: train/global_step > _step > _rec_step > global_row_idx
            step_val = None
            for cand in ("train/global_step", "_step", "_rec_step"):
                v = row.get(cand)
                if _is_finite_number(v):
                    step_val = float(v)
                    break
            if step_val is None:
                step_val = float(global_row_idx)
            rt = row.get("_runtime")
            rt_val = float(rt) if _is_finite_number(rt) else seg_max_rt
            if rt_val > seg_max_rt:
                seg_max_rt = rt_val
            abs_rt = runtime_offset + rt_val
            if abs_rt > total_runtime:
                total_runtime = abs_rt
            seg_last_step = step_val
            if max_step_seen is None or step_val > max_step_seen:
                max_step_seen = step_val

            for key, val in row.items():
                if key in _INTERNAL_HISTORY_KEYS or key.startswith("_"):
                    continue
                # 忽略相机元数据等无意义常量
                if key.endswith(("/_type", "/format", "/filenames")):
                    continue
                if not _is_finite_number(val):
                    continue
                s_x, s_t, s_i, s_y = raw_series.setdefault(key, ([], [], [], []))
                s_x.append(step_val)
                s_t.append(round(abs_rt, 2))
                s_i.append(global_row_idx)
                s_y.append(float(val))
            global_row_idx += 1

        if include_stats:
            for rel_t, srow in seg["stats_rows"]:
                abs_t = round(runtime_offset + rel_t, 2)
                for sk, sv in srow.items():
                    st_x, st_y = raw_sys.setdefault(sk, ([], []))
                    st_x.append(abs_t)
                    st_y.append(sv)

        seg_info.append({
            "name": seg["seg"],
            "rows": len(seg["history_rows"]),
            "last_step": int(seg_last_step) if seg_last_step is not None else None,
            "runtime_sec": round(seg_max_rt, 1),
            "incomplete": seg["incomplete"],
            "has_exit": seg["has_exit"],
        })
        runtime_offset = total_runtime

    # 构建降采样后的训练曲线
    metrics: dict[str, dict[str, Any]] = {}
    for key in sorted(raw_series.keys()):
        sx, st, si, sy = raw_series[key]
        if not sy:
            continue
        stats = {
            "count": len(sy),
            "min": min(sy),
            "max": max(sy),
            "first": sy[0],
            "last": sy[-1],
            "last_step": sx[-1],
        }
        ds_x, ds_t, ds_i, ds_y = _downsample_series(sx, st, si, sy, MAX_HISTORY_POINTS)
        metrics[key] = {
            "step": ds_x,
            "rt": ds_t,
            "idx": ds_i,
            "val": ds_y,
            "stats": stats,
        }

    # 跨模型通用指标映射(仅记录映射键名,前端复用 metrics 里的序列,零重复体积)
    canonical_map: dict[str, str] = {}
    for cname, candidates in _CANONICAL_METRIC_MAP.items():
        for cand in candidates:
            if cand in metrics:
                canonical_map[cname] = cand
                break

    # 系统指标降采样
    system: dict[str, dict[str, Any]] = {}
    if include_stats:
        for sk in sorted(raw_sys.keys()):
            tx, ty = raw_sys[sk]
            if not ty:
                continue
            stats = {"count": len(ty), "min": min(ty), "max": max(ty), "last": ty[-1]}
            # 复用降采样(rt 作为主轴)
            ds_x, _, _, ds_y = _downsample_series(tx, tx, list(range(len(tx))), ty, MAX_STATS_POINTS)
            system[sk] = {"rt": ds_x, "val": ds_y, "stats": stats}

    # 主 loss 摘要
    primary_loss_key = next((k for k in _PRIMARY_LOSS_CANDIDATES if k in metrics), None)
    primary_loss = metrics[primary_loss_key]["stats"]["last"] if primary_loss_key else None

    # 过滤掉 summary 里过大的嵌套对象
    clean_summary: dict[str, Any] = {}
    for k, v in sorted(summary.items()):
        if str(k).startswith("_wandb"):
            continue
        if isinstance(v, (int, float, str, bool)) or v is None:
            clean_summary[str(k)] = v

    return {
        "schema": CACHE_SCHEMA_VERSION,
        "meta": meta,
        "last_step": int(max_step_seen) if max_step_seen is not None else None,
        "runtime_sec": round(total_runtime, 1),
        "history_rows": global_row_idx,
        "incomplete": bool(seg_info and seg_info[-1]["incomplete"]),
        "primary_loss_key": primary_loss_key,
        "primary_loss": primary_loss,
        "canonical": canonical_map,
        "metrics": metrics,
        "system": system,
        "has_system": include_stats and bool(system),
        "summary": clean_summary,
        "config": config,
        "media": media,
        "logs": logs,
        "segments": seg_info,
    }


def load_parsed_run(
    wandb_root: Path,
    seg_dirs: list[Path],
    include_stats: bool = False,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """带磁盘指纹缓存的 run 解析入口。"""
    cdir = _cache_dir(wandb_root)
    sig = _segments_signature(seg_dirs)
    key_raw = json.dumps([str(p) for p in seg_dirs], sort_keys=True) + ("#stats" if include_stats else "#base")
    cache_file = cdir / f"{hashlib.sha1(key_raw.encode('utf-8')).hexdigest()[:16]}.json"

    if not force_refresh and cache_file.is_file():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("schema") == CACHE_SCHEMA_VERSION and cached.get("sig") == sig:
                return cached["data"]
        except (OSError, ValueError):
            pass

    data = _build_merged_run(seg_dirs, include_stats=include_stats)
    try:
        cdir.mkdir(parents=True, exist_ok=True)
        tmp = cache_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"schema": CACHE_SCHEMA_VERSION, "sig": sig, "data": data}, ensure_ascii=False), encoding="utf-8")
        tmp.replace(cache_file)
    except OSError:
        pass
    return data


def _quick_local_summary(wandb_root: Path, seg_dirs: list[Path]) -> dict[str, Any]:
    """列表接口用的毫秒级轻量摘要:优先读缓存,没有缓存就只读 wandb-summary.json / metadata.json(不解析大 .wandb)。"""
    cdir = _cache_dir(wandb_root)
    sig = _segments_signature(seg_dirs)
    key_raw = json.dumps([str(p) for p in seg_dirs], sort_keys=True) + "#base"
    cache_file = cdir / f"{hashlib.sha1(key_raw.encode('utf-8')).hexdigest()[:16]}.json"
    if cache_file.is_file():
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            if cached.get("schema") == CACHE_SCHEMA_VERSION and cached.get("sig") == sig:
                d = cached["data"]
                return {
                    "last_step": d.get("last_step"),
                    "runtime_sec": d.get("runtime_sec"),
                    "primary_loss_key": d.get("primary_loss_key"),
                    "primary_loss": d.get("primary_loss"),
                    "metric_count": len(d.get("metrics") or {}),
                    "media_count": len(d.get("media") or {}),
                    "incomplete": bool(d.get("incomplete")),
                    "project": (d.get("meta") or {}).get("project", ""),
                    "display_name": (d.get("meta") or {}).get("display_name", ""),
                    "started_at": (d.get("meta") or {}).get("started_at", ""),
                    "cached": True,
                }
        except (OSError, ValueError):
            pass

    # 没命中缓存:快速读最后一段的 summary / metadata
    last = seg_dirs[-1]
    summary = _read_json_safe(last / "files" / "wandb-summary.json")
    meta = _read_json_safe(last / "files" / "wandb-metadata.json")
    last_step = None
    for cand in ("train/global_step", "_step"):
        v = summary.get(cand)
        if _is_finite_number(v):
            last_step = int(v)
            break
    rt = summary.get("_runtime")
    primary_key = next((k for k in _PRIMARY_LOSS_CANDIDATES if _is_finite_number(summary.get(k))), None)
    media_dir = last / "files" / "media"
    media_cnt = sum(1 for d in seg_dirs if (d / "files" / "media").is_dir()
                    for p in (d / "files" / "media").rglob("*")
                    if p.is_file() and p.suffix.lower() in _MEDIA_EXTS) if media_dir.is_dir() else 0
    return {
        "last_step": last_step,
        "runtime_sec": round(float(rt), 1) if _is_finite_number(rt) else None,
        "primary_loss_key": primary_key,
        "primary_loss": float(summary[primary_key]) if primary_key else None,
        "metric_count": sum(1 for k, v in summary.items() if not str(k).startswith("_") and _is_finite_number(v)),
        "media_count": media_cnt,
        "incomplete": False,
        "project": "",
        "display_name": "",
        "started_at": str(meta.get("startedAt") or ""),
        "cached": False,
    }


# ---------------------------------------------------------------------------
# 看板 API: 列表 / 详情 / 日志 / 缓存清理
# ---------------------------------------------------------------------------


def discover_run_groups(
    wandb_root: Path,
    snapshot_wandb: list[dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """合并本地目录与 ModelScope snapshot 中的 wandb 条目,按 ``policy/key/run/run_id`` 分组。"""
    groups: dict[str, dict[str, Any]] = {}

    def _ensure(policy: str, key: str, run: str, run_id: str) -> dict[str, Any]:
        gid = f"{policy}/{key}/{run}/{run_id}"
        return groups.setdefault(gid, {
            "id": gid,
            "policy": policy,
            "key": key,
            "run": run,
            "run_id": run_id,
            "segments": {},  # seg_name -> info dict
        })

    # 1. ModelScope 远端记录(可能已下、部分下或未下)
    for row in snapshot_wandb or []:
        if not row.get("has_wandb"):
            continue
        policy, key, run, seg_name = row["policy"], row["key"], row["run"], row["run_dir"]
        if not seg_name:
            continue
        rid = _run_id_of(seg_name)
        g = _ensure(policy, key, run, rid)
        local = row.get("local") or {}
        seg_path = wandb_root / policy / key / run / "wandb" / seg_name
        g["segments"][seg_name] = {
            "name": seg_name,
            "path": row.get("path") or f"{policy}/{key}/{run}/wandb/{seg_name}",
            "local_dir": seg_path,
            "has_local": seg_path.is_dir() and any(seg_path.glob("*.wandb")),
            "downloaded": bool(local.get("downloaded")),
            "partial": bool(local.get("partial")),
            "remote_changed": bool(row.get("remote_changed")),
            "size": int(row.get("size") or local.get("bytes") or 0),
            "files": int(row.get("files") or local.get("files") or 0),
            "in_remote": True,
        }

    # 2. 本地磁盘扫描(即使 ModelScope 未连接或仅本地存在的 run 也能查看)
    if wandb_root.is_dir():
        for cand in sorted(wandb_root.glob("*/*/*/wandb/*")):
            if not cand.is_dir() or not RUN_DIR_RE.match(cand.name):
                continue
            rel_parts = cand.relative_to(wandb_root).parts
            if len(rel_parts) < 5:
                continue
            policy, key, run, _, seg_name = rel_parts[:5]
            rid = _run_id_of(seg_name)
            g = _ensure(policy, key, run, rid)
            if seg_name not in g["segments"]:
                all_files = [p for p in cand.rglob("*") if p.is_file()]
                has_wb = any(p.suffix == ".wandb" for p in all_files)
                g["segments"][seg_name] = {
                    "name": seg_name,
                    "path": f"{policy}/{key}/{run}/wandb/{seg_name}",
                    "local_dir": cand,
                    "has_local": has_wb,
                    "downloaded": has_wb,
                    "partial": False,
                    "remote_changed": False,
                    "size": sum(p.stat().st_size for p in all_files),
                    "files": len(all_files),
                    "in_remote": False,
                }
            else:
                seg = g["segments"][seg_name]
                seg["local_dir"] = cand
                seg["has_local"] = any(cand.glob("*.wandb"))
                if not seg["downloaded"] and not seg["in_remote"] and seg["has_local"]:
                    seg["downloaded"] = True

    return groups


def list_runs_payload(
    wandb_root: Path,
    snapshot_wandb: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """``GET /api/wandb/runs`` 的响应数据。"""
    groups = discover_run_groups(wandb_root, snapshot_wandb)
    items: list[dict[str, Any]] = []
    policies: set[str] = set()
    keys: set[str] = set()

    for gid, g in groups.items():
        segs = sorted(g["segments"].values(), key=lambda s: _run_dir_stamp(s["name"]))
        local_dirs = [s["local_dir"] for s in segs if s["has_local"]]
        all_downloaded = all(s["downloaded"] for s in segs) and bool(segs)
        any_local = bool(local_dirs)
        any_changed = any(s["remote_changed"] for s in segs)
        total_size = sum(s["size"] for s in segs)
        stamp = _run_dir_stamp(segs[-1]["name"]) if segs else ""

        quick: dict[str, Any] = {}
        if local_dirs:
            quick = _quick_local_summary(wandb_root, local_dirs)

        policies.add(g["policy"])
        keys.add(g["key"])
        items.append({
            "id": gid,
            "policy": g["policy"],
            "key": g["key"],
            "run": g["run"],
            "run_id": g["run_id"],
            "stamp": stamp,
            "segments": len(segs),
            "downloaded": all_downloaded,
            "has_local": any_local,
            "remote_changed": any_changed,
            "needs_download": (not all_downloaded) or any_changed,
            "size": total_size,
            "last_step": quick.get("last_step"),
            "runtime_sec": quick.get("runtime_sec"),
            "primary_loss_key": quick.get("primary_loss_key"),
            "primary_loss": quick.get("primary_loss"),
            "metric_count": quick.get("metric_count", 0),
            "media_count": quick.get("media_count", 0),
            "incomplete": quick.get("incomplete", False),
            "started_at": quick.get("started_at", ""),
            "cached": quick.get("cached", False),
        })

    # 默认按时间倒序(最新的在前),再按 task / policy 排序
    items.sort(key=lambda r: (not r["has_local"], r["key"], r["policy"], -(int(r["stamp"].replace("_", "")) if r["stamp"].replace("_", "").isdigit() else 0)))
    return {
        "wandb_dir": _rel_to_root(wandb_root),
        "total": len(items),
        "downloaded": sum(1 for r in items if r["downloaded"]),
        "local_ready": sum(1 for r in items if r["has_local"]),
        "pending_download": sum(1 for r in items if r["needs_download"]),
        "policies": sorted(policies),
        "keys": sorted(keys),
        "runs": items,
    }


def load_runs_detail_payload(
    wandb_root: Path,
    run_ids: list[str],
    snapshot_wandb: list[dict[str, Any]] | None = None,
    include_stats: bool = False,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """``GET /api/wandb/data?id=...`` 的响应数据(支持多 run 一次返回以叠加对比)。"""
    groups = discover_run_groups(wandb_root, snapshot_wandb)
    out: dict[str, Any] = {}
    errors: dict[str, str] = {}
    for gid in run_ids:
        g = groups.get(gid)
        if not g:
            errors[gid] = "未找到该 W&B run"
            continue
        segs = sorted(g["segments"].values(), key=lambda s: _run_dir_stamp(s["name"]))
        local_dirs = [s["local_dir"] for s in segs if s["has_local"]]
        if not local_dirs:
            errors[gid] = "尚未下载到本地，请先点击下载"
            continue
        parsed = load_parsed_run(wandb_root, local_dirs, include_stats=include_stats, force_refresh=force_refresh)
        out[gid] = {
            "id": gid,
            "policy": g["policy"],
            "key": g["key"],
            "run": g["run"],
            "run_id": g["run_id"],
            **parsed,
        }
    return {"runs": out, "errors": errors}


def load_run_log_payload(
    wandb_root: Path,
    run_id: str,
    seg_index: int = 0,
    snapshot_wandb: list[dict[str, Any]] | None = None,
    max_bytes: int = 200_000,
) -> dict[str, Any]:
    """``GET /api/wandb/log?id=...&seg=0`` 读取训练输出日志尾部。"""
    groups = discover_run_groups(wandb_root, snapshot_wandb)
    g = groups.get(run_id)
    if not g:
        return {"error": "未找到该 run"}
    segs = sorted(g["segments"].values(), key=lambda s: _run_dir_stamp(s["name"]))
    local_dirs = [s["local_dir"] for s in segs if s["has_local"]]
    if not local_dirs:
        return {"error": "尚未下载到本地"}
    idx = max(0, min(seg_index, len(local_dirs) - 1))
    log_path = local_dirs[idx] / "files" / "output.log"
    if not log_path.is_file():
        return {"seg": local_dirs[idx].name, "text": "(该分段没有 output.log)", "size": 0, "truncated": False}
    size = log_path.stat().st_size
    truncated = size > max_bytes
    with log_path.open("rb") as fh:
        if truncated:
            fh.seek(-max_bytes, 2)
        text = fh.read().decode("utf-8", "replace")
    return {
        "seg": local_dirs[idx].name,
        "size": size,
        "truncated": truncated,
        "text": text,
    }


def clear_parse_cache(wandb_root: Path) -> int:
    cdir = _cache_dir(wandb_root)
    if not cdir.is_dir():
        return 0
    removed = 0
    for fp in cdir.glob("*.json"):
        try:
            fp.unlink()
            removed += 1
        except OSError:
            pass
    return removed


def count_local_runs(wandb_root: Path = DEFAULT_WANDB_DIR) -> int:
    """快速统计本地可用 W&B run 组数(给 Tab 徽标用)。"""
    if not wandb_root.is_dir():
        return 0
    seen: set[tuple[str, str, str, str]] = set()
    for cand in wandb_root.glob("*/*/*/wandb/*"):
        if not cand.is_dir() or not RUN_DIR_RE.match(cand.name):
            continue
        parts = cand.relative_to(wandb_root).parts
        if len(parts) >= 5:
            seen.add((parts[0], parts[1], parts[2], _run_id_of(parts[4])))
    return len(seen)


# ---------------------------------------------------------------------------
# 看板内嵌 UI: 固定占位容器(避免 ROUTE_JS 5秒轮询冲掉交互状态) + CSS + JS
# ---------------------------------------------------------------------------


def pane_html() -> str:
    """静态占位容器:内容完全由前端 JS 懒加载,所以 table.html 刷新时 same(o,n) 命中不会重置用户状态。"""
    return '<div id="wb-app" class="wb-app"><div class="wb-boot muted">切换到此页签加载本地离线 W&amp;B 训练曲线…</div></div>'


WANDB_CSS = """
<style>
  .wb-app { display: flex; flex-direction: column; gap: 12px; min-height: 70vh; }
  .wb-boot { padding: 40px; text-align: center; background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius); }
  .wb-top { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
    padding: 10px 14px; background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius); }
  .wb-top-stats { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; font-size: 13px; }
  .wb-top-actions { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .wb-btn { display: inline-flex; align-items: center; gap: 5px; background: var(--panel); color: var(--text);
    border: 1px solid var(--border); border-radius: 7px; padding: 5px 10px; font-size: 12px; cursor: pointer; white-space: nowrap; }
  .wb-btn:hover { border-color: var(--accent); color: var(--accent); }
  .wb-btn.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
  .wb-btn.primary:hover { opacity: .9; color: #fff; }
  .wb-btn.small { padding: 3px 8px; font-size: 11px; }
  .wb-btn.active { background: var(--accent); color: #fff; border-color: var(--accent); }
  .wb-btn:disabled { opacity: .5; cursor: not-allowed; }
  .wb-layout { display: grid; grid-template-columns: 320px minmax(0, 1fr); gap: 14px; align-items: start; }
  .wb-layout.collapsed { grid-template-columns: 44px minmax(0, 1fr); }
  @media (max-width: 980px) { .wb-layout { grid-template-columns: 1fr; } }

  /* 左侧 Run 列表 */
  .wb-side { background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
    display: flex; flex-direction: column; max-height: calc(100vh - 180px); position: sticky; top: 12px; overflow: hidden; }
  .wb-side-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; padding: 10px 12px;
    border-bottom: 1px solid var(--line); background: var(--panel-2); }
  .wb-side-head strong { font-size: 13px; }
  .wb-side-filters { padding: 8px 10px; display: flex; flex-direction: column; gap: 6px; border-bottom: 1px solid var(--line); }
  .wb-side-filters select, .wb-side-filters input { width: 100%; background: var(--bg); color: var(--text);
    border: 1px solid var(--border); border-radius: 6px; padding: 5px 8px; font-size: 12px; }
  .wb-side-row { display: flex; gap: 6px; align-items: center; }
  .wb-side-row > * { flex: 1; min-width: 0; }
  .wb-side-tools { display: flex; align-items: center; justify-content: space-between; gap: 6px; font-size: 11px; color: var(--muted); }
  .wb-run-list { overflow-y: auto; flex: 1; padding: 6px; display: flex; flex-direction: column; gap: 4px; }
  .wb-run-item { display: flex; align-items: flex-start; gap: 8px; padding: 8px 9px; border-radius: 8px;
    border: 1px solid transparent; cursor: pointer; transition: background .12s, border-color .12s; }
  .wb-run-item:hover { background: var(--hover); }
  .wb-run-item.selected { background: var(--panel-2); border-color: var(--accent); }
  .wb-run-item input[type=checkbox] { margin-top: 3px; cursor: pointer; accent-color: var(--accent); }
  .wb-dot { width: 10px; height: 10px; border-radius: 50%; flex: 0 0 10px; margin-top: 4px; }
  .wb-run-body { min-width: 0; flex: 1; }
  .wb-run-title { display: flex; align-items: center; gap: 5px; flex-wrap: wrap; font-size: 12px; font-weight: 600; }
  .wb-pol { display: inline-block; padding: 0 6px; border-radius: 999px; font-size: 11px; font-weight: 600;
    background: var(--panel-2); border: 1px solid var(--border); }
  .wb-run-key { font-size: 11px; color: var(--muted); word-break: break-all; margin-top: 2px; }
  .wb-run-meta { display: flex; gap: 8px; flex-wrap: wrap; font-size: 11px; color: var(--faint); font-family: var(--mono); margin-top: 3px; }
  .wb-layout.collapsed .wb-side-body, .wb-layout.collapsed .wb-side-head strong { display: none; }
  .wb-layout.collapsed .wb-side-head { justify-content: center; padding: 8px 4px; }

  /* 右侧主区 */
  .wb-main { display: flex; flex-direction: column; gap: 12px; min-width: 0; }
  .wb-subnav { display: flex; align-items: center; justify-content: space-between; gap: 10px; flex-wrap: wrap;
    background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius); padding: 6px 10px; }
  .wb-subtabs { display: flex; gap: 4px; flex-wrap: wrap; }
  .wb-subtab { border: 0; background: transparent; color: var(--muted); padding: 6px 12px; border-radius: 7px;
    font-size: 13px; cursor: pointer; font-weight: 500; }
  .wb-subtab:hover { background: var(--hover); color: var(--text); }
  .wb-subtab.active { background: var(--accent); color: #fff; font-weight: 600; }
  .wb-legend { display: flex; gap: 8px; flex-wrap: wrap; align-items: center; padding: 6px 10px;
    background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius); font-size: 12px; }
  .wb-leg-chip { display: inline-flex; align-items: center; gap: 6px; padding: 3px 8px; border-radius: 999px;
    background: var(--panel-2); border: 1px solid var(--border); font-size: 12px; }
  .wb-leg-chip button { border: 0; background: transparent; color: var(--muted); cursor: pointer; padding: 0 2px; font-size: 13px; line-height: 1; }
  .wb-leg-chip button:hover { color: var(--bad-fg); }

  /* 图表控制条 */
  .wb-ctrl { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; padding: 8px 12px;
    background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius); font-size: 12px; }
  .wb-ctrl label { display: inline-flex; align-items: center; gap: 5px; color: var(--muted); white-space: nowrap; }
  .wb-ctrl select, .wb-ctrl input[type=search] { background: var(--bg); color: var(--text); border: 1px solid var(--border);
    border-radius: 6px; padding: 4px 8px; font-size: 12px; }
  .wb-ctrl input[type=range] { width: 96px; accent-color: var(--accent); cursor: pointer; }
  .wb-ctrl-sep { width: 1px; height: 18px; background: var(--border); }

  /* 图表分组与网格 */
  .wb-sec { background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius); padding: 10px 12px; }
  .wb-sec > summary { cursor: pointer; font-weight: 600; font-size: 13px; display: flex; align-items: center; gap: 8px;
    list-style: none; user-select: none; }
  .wb-sec > summary::-webkit-details-marker { display: none; }
  .wb-sec-cnt { font-size: 11px; color: var(--muted); font-weight: 400; }
  .wb-grid { display: grid; gap: 12px; margin-top: 10px; grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .wb-grid.cols-1 { grid-template-columns: 1fr; }
  .wb-grid.cols-2 { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .wb-grid.cols-3 { grid-template-columns: repeat(3, minmax(0, 1fr)); }
  @media (max-width: 1100px) { .wb-grid.cols-3 { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
  @media (max-width: 720px) { .wb-grid, .wb-grid.cols-2, .wb-grid.cols-3 { grid-template-columns: 1fr; } }

  /* 单个图表卡片 */
  .wb-card { background: var(--bg); border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px 6px;
    display: flex; flex-direction: column; gap: 4px; position: relative; min-width: 0; }
  .wb-card-head { display: flex; align-items: center; justify-content: space-between; gap: 6px; }
  .wb-card-title { font-family: var(--mono); font-size: 12px; font-weight: 600; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .wb-card-acts { display: flex; gap: 4px; flex: 0 0 auto; }
  .wb-card-acts button { border: 1px solid transparent; background: transparent; color: var(--muted); border-radius: 5px;
    padding: 2px 5px; font-size: 11px; cursor: pointer; }
  .wb-card-acts button:hover { border-color: var(--border); color: var(--text); background: var(--panel); }
  .wb-canvas-wrap { position: relative; width: 100%; height: 220px; }
  .wb-grid.cols-1 .wb-canvas-wrap { height: 320px; }
  .wb-canvas-wrap canvas { width: 100%; height: 100%; display: block; cursor: crosshair; }
  .wb-card-foot { display: flex; gap: 10px; flex-wrap: wrap; font-size: 11px; color: var(--muted); font-family: var(--mono); }
  .wb-tip { position: fixed; z-index: 9999; pointer-events: none; background: var(--panel); color: var(--text);
    border: 1px solid var(--border); border-radius: 8px; padding: 7px 10px; font-size: 11px; font-family: var(--mono);
    box-shadow: 0 8px 24px rgba(0,0,0,.18); max-width: 360px; display: none; }
  .wb-tip-x { font-weight: 600; margin-bottom: 4px; border-bottom: 1px solid var(--line); padding-bottom: 3px; }
  .wb-tip-row { display: flex; align-items: center; gap: 6px; justify-content: space-between; margin: 2px 0; }
  .wb-tip-name { display: inline-flex; align-items: center; gap: 5px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 210px; }

  /* 媒体 / 配置 / 日志 */
  .wb-media-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(260px, 1fr)); gap: 12px; }
  .wb-media-card { background: var(--panel); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
  .wb-media-card img { width: 100%; height: 180px; object-fit: contain; background: #000; display: block; cursor: zoom-in; }
  .wb-media-cap { padding: 6px 9px; font-size: 11px; color: var(--muted); font-family: var(--mono); word-break: break-all; }
  .wb-table-wrap { overflow-x: auto; background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius); }
  .wb-diff-row td { background: var(--warn-bg); }
  .wb-log-box { background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius); padding: 10px 12px; }
  .wb-log-pre { margin: 8px 0 0; padding: 10px; background: var(--bg); border: 1px solid var(--border); border-radius: 6px;
    max-height: 60vh; overflow: auto; font-family: var(--mono); font-size: 12px; line-height: 1.45; white-space: pre-wrap; word-break: break-all; }
  .wb-empty { padding: 36px 20px; text-align: center; color: var(--muted); background: var(--panel);
    border: 1px solid var(--border); border-radius: var(--radius); font-size: 13px; }

  /* 放大图表 / 灯箱弹窗 */
  dialog.wb-modal { width: min(1100px, 94vw); max-height: 90vh; padding: 0; border: 1px solid var(--border);
    border-radius: 12px; background: var(--panel); color: var(--text); box-shadow: 0 20px 60px rgba(0,0,0,.35); }
  dialog.wb-modal::backdrop { background: rgba(0,0,0,.55); }
  .wb-modal-head { display: flex; align-items: center; justify-content: space-between; gap: 10px; padding: 10px 14px;
    border-bottom: 1px solid var(--line); }
  .wb-modal-body { padding: 14px; overflow: auto; max-height: calc(90vh - 54px); }
  .wb-modal-canvas { width: 100%; height: 520px; }
  .wb-modal-img { max-width: 100%; max-height: 76vh; display: block; margin: 0 auto; border-radius: 6px; }
  .wb-view-btn { display: inline-flex; align-items: center; gap: 3px; }
</style>
"""

WANDB_DIALOG_HTML = (
    '<div id="wb-tip" class="wb-tip"></div>'
    '<dialog id="wb-modal" class="wb-modal">'
    '<div class="wb-modal-head"><strong id="wb-modal-title"></strong>'
    '<div style="display:flex;gap:6px"><button type="button" class="wb-btn small" id="wb-modal-png" hidden>⬇ 保存 PNG</button>'
    '<button type="button" class="wb-btn small" id="wb-modal-close">关闭</button></div></div>'
    '<div id="wb-modal-body" class="wb-modal-body"></div>'
    '</dialog>'
)

WANDB_JS = r"""
<script>
(function () {
  if (window.__wbViewerInit) return;
  window.__wbViewerInit = true;

  const PALETTE = [
    '#2563eb', '#dc2626', '#16a34a', '#d97706', '#9333ea',
    '#0891b2', '#e11d48', '#4f46e5', '#65a30d', '#ea580c',
    '#0d9488', '#c026d3',
  ];

  const state = {
    booted: false,
    loadingList: false,
    runs: [],          // list from /api/wandb/runs
    policies: [],
    keys: [],
    selected: [],      // ordered run ids
    cache: {},         // run_id -> parsed data
    sysCache: {},      // run_id -> parsed data with system stats
    subtab: 'charts',  // charts | media | config | system | logs
    xAxis: 'step',     // step | rt | idx
    smooth: 0.6,
    yScale: 'linear',  // linear | log
    cols: 2,
    metricFilter: '',
    filterKey: '',
    filterPolicy: '',
    filterQuery: '',
    onlyLocal: false,
    onlyDiffCfg: false,
    collapsed: false,
    zooms: {},         // chartKey -> {xMin, xMax, yMin, yMax}
    activeLogRun: '',
    activeLogSeg: 0,
    pendingFocus: null, // {policy, task}
  };

  function el(tag, attrs, ...children) {
    const node = document.createElement(tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) {
        if (v === null || v === undefined || v === false) continue;
        if (k === 'class') node.className = v;
        else if (k === 'style' && typeof v === 'object') Object.assign(node.style, v);
        else if (k.startsWith('on') && typeof v === 'function') node.addEventListener(k.slice(2).toLowerCase(), v);
        else if (k === 'html') node.innerHTML = v;
        else if (v === true) node.setAttribute(k, '');
        else node.setAttribute(k, String(v));
      }
    }
    for (const c of children) {
      if (c === null || c === undefined || c === false) continue;
      node.append(typeof c === 'string' || typeof c === 'number' ? document.createTextNode(String(c)) : c);
    }
    return node;
  }

  function colorFor(runId) {
    let idx = state.selected.indexOf(runId);
    if (idx < 0) idx = state.runs.findIndex((r) => r.id === runId);
    return PALETTE[(idx >= 0 ? idx : 0) % PALETTE.length];
  }

  function fmtNum(v) {
    if (v === null || v === undefined || !Number.isFinite(v)) return '—';
    const a = Math.abs(v);
    if (a === 0) return '0';
    if (a >= 1e6 || a < 1e-3) return v.toExponential(3);
    if (a >= 100) return v.toFixed(1);
    if (a >= 1) return v.toFixed(4).replace(/\.?0+$/, '');
    return v.toPrecision(4).replace(/\.?0+$/, '');
  }

  function fmtDur(sec) {
    if (sec === null || sec === undefined || !Number.isFinite(sec)) return '—';
    const s = Math.round(sec);
    if (s < 60) return s + 's';
    const m = Math.floor(s / 60);
    if (m < 60) return m + 'm';
    const h = Math.floor(m / 60);
    return h + 'h' + (m % 60 ? (m % 60) + 'm' : '');
  }

  function fmtBytes(b) {
    if (!b) return '0 B';
    const u = ['B', 'KB', 'MB', 'GB'];
    let i = 0, v = b;
    while (v >= 1024 && i < u.length - 1) { v /= 1024; i++; }
    return (v >= 10 || i === 0 ? v.toFixed(0) : v.toFixed(1)) + ' ' + u[i];
  }

  function shortLabel(r) {
    const keyShort = (r.key || '').replace(/_safe_tasks$/, '');
    return r.policy + ' · ' + keyShort + (r.segments > 1 ? ' (' + r.segments + '段)' : '');
  }

  function ema(vals, weight) {
    if (!weight || weight <= 0 || vals.length < 2) return vals;
    const out = new Array(vals.length);
    let last = vals[0];
    for (let i = 0; i < vals.length; i++) {
      const v = vals[i];
      if (!Number.isFinite(v)) { out[i] = v; continue; }
      last = i === 0 ? v : (last * weight + v * (1 - weight));
      out[i] = last;
    }
    return out;
  }

  async function apiJson(url, opts) {
    const res = await fetch(url, Object.assign({cache: 'no-store'}, opts || {}));
    const data = await res.json().catch(() => ({error: 'HTTP ' + res.status}));
    if (!res.ok) throw new Error(data.error || ('HTTP ' + res.status));
    return data;
  }

  async function fetchRunList(autoSelect) {
    const root = document.getElementById('wb-app');
    if (!root) return;
    state.loadingList = true;
    try {
      const data = await apiJson('api/wandb/runs');
      state.runs = data.runs || [];
      state.policies = data.policies || [];
      state.keys = data.keys || [];
      state.summary = data;
      // 清理不存在的已选项
      const validIds = new Set(state.runs.map((r) => r.id));
      state.selected = state.selected.filter((id) => validIds.has(id));
      // 处理从 S1 表格跳转过来的聚焦请求
      if (state.pendingFocus) {
        applyFocus(state.pendingFocus);
        state.pendingFocus = null;
      } else if (autoSelect && !state.selected.length) {
        // 默认选中最新任务组下所有本地已下载的 runs(最多 6 个),立刻展示对比图
        const localRuns = state.runs.filter((r) => r.has_local);
        if (localRuns.length) {
          const firstKey = localRuns[0].key;
          const sameKey = localRuns.filter((r) => r.key === firstKey).slice(0, 7);
          state.selected = sameKey.map((r) => r.id);
        }
      }
      renderApp();
      if (state.selected.length) await ensureSelectedLoaded();
    } catch (err) {
      root.innerHTML = '';
      root.append(el('div', {class: 'wb-empty'}, '加载 W&B 列表失败：' + err.message));
    } finally {
      state.loadingList = false;
    }
  }

  function applyFocus(focus) {
    const {policy, task} = focus || {};
    if (!policy && !task) return;
    state.filterPolicy = '';
    state.filterKey = task || '';
    state.filterQuery = '';
    const hits = state.runs.filter((r) =>
      (!policy || r.policy === policy) && (!task || r.key === task) && r.has_local
    );
    if (hits.length) {
      state.selected = hits.map((r) => r.id);
      state.subtab = 'charts';
    } else {
      // 如果还没下载到本地,也清筛选只过滤到那个 policy/task 方便直接点下载
      if (policy) state.filterPolicy = policy;
      if (task) state.filterKey = task;
    }
  }

  async function ensureSelectedLoaded(forceRefresh) {
    const needStats = state.subtab === 'system';
    const targetCache = needStats ? state.sysCache : state.cache;
    const missing = state.selected.filter((id) => {
      const r = state.runs.find((x) => x.id === id);
      return r && r.has_local && (forceRefresh || !targetCache[id]);
    });
    if (missing.length) {
      renderMainLoading('正在解析 ' + missing.length + ' 个本地 .wandb 文件' + (needStats ? '（含系统监控）' : '') + '…');
      const params = new URLSearchParams();
      missing.forEach((id) => params.append('id', id));
      if (needStats) params.set('stats', '1');
      if (forceRefresh) params.set('refresh', '1');
      try {
        const res = await apiJson('api/wandb/data?' + params.toString());
        for (const [id, payload] of Object.entries(res.runs || {})) {
          state.cache[id] = payload;
          if (needStats) state.sysCache[id] = payload;
        }
      } catch (err) {
        const host = document.getElementById('wb-content');
        if (host) {
          host.innerHTML = '';
          host.append(el('div', {class: 'wb-empty'}, '解析失败：' + err.message));
        }
        return;
      }
    }
    renderMain();
  }

  function filteredRuns() {
    const q = state.filterQuery.trim().toLowerCase();
    return state.runs.filter((r) => {
      if (state.filterKey && r.key !== state.filterKey) return false;
      if (state.filterPolicy && r.policy !== state.filterPolicy) return false;
      if (state.onlyLocal && !r.has_local) return false;
      if (q && !(r.policy + ' ' + r.key + ' ' + r.run + ' ' + r.run_id).toLowerCase().includes(q)) return false;
      return true;
    });
  }

  async function triggerDownload(policy, key) {
    const params = new URLSearchParams();
    if (policy) params.set('policy', policy);
    if (key) params.set('task', key);
    try {
      const plan = await apiJson('api/wandb/sync?' + params.toString(), {method: 'POST'});
      if (!plan.count) {
        alert(plan.message || '没有待下载的 W&B run');
        return;
      }
      const list = (plan.tasks || []).slice(0, 15).join('\n');
      const more = (plan.tasks || []).length > 15 ? '\n…等共 ' + plan.tasks.length + ' 项' : '';
      const ok = confirm((plan.message || '') + '\n\n' + list + more + '\n\n确认开始后台下载？');
      if (!ok) return;
      params.set('confirm', '1');
      const started = await apiJson('api/wandb/sync?' + params.toString(), {method: 'POST'});
      alert(started.message || '已启动下载任务，可在页面上方任务面板查看进度');
    } catch (err) {
      alert('下载失败：' + err.message);
    }
  }

  function renderApp() {
    const root = document.getElementById('wb-app');
    if (!root) return;
    root.innerHTML = '';
    const sum = state.summary || {};

    // 顶部汇总条
    const top = el('div', {class: 'wb-top'},
      el('div', {class: 'wb-top-stats'},
        el('strong', null, '本地离线 W&B 查看器'),
        el('span', {class: 'badge good'}, '本地可读 ' + (sum.local_ready || 0) + ' / ' + (sum.total || 0) + ' runs'),
        sum.pending_download ? el('span', {class: 'badge warn'}, '待下载/更新 ' + sum.pending_download) : null,
        el('span', {class: 'muted', style: {fontSize: '12px'}}, '目录: ' + (sum.wandb_dir || 'data/RoboSafeJanus-Wandb')),
      ),
      el('div', {class: 'wb-top-actions'},
        sum.pending_download ? el('button', {
          type: 'button', class: 'wb-btn primary',
          onClick: () => triggerDownload('', ''),
        }, '⬇ 下载全部待同步 W&B (' + sum.pending_download + ')') : null,
        el('button', {
          type: 'button', class: 'wb-btn',
          onClick: () => fetchRunList(false),
        }, '↻ 刷新列表'),
        el('button', {
          type: 'button', class: 'wb-btn',
          title: '清除磁盘解析缓存并重新解析当前选中的 .wandb 文件',
          onClick: async () => {
            try {
              await apiJson('api/wandb/clear_cache', {method: 'POST'});
              state.cache = {};
              state.sysCache = {};
              await fetchRunList(false);
            } catch (err) { alert(err.message); }
          },
        }, '清空解析缓存'),
      ),
    );
    root.append(top);

    const layout = el('div', {class: 'wb-layout' + (state.collapsed ? ' collapsed' : '')});
    layout.append(renderSidebar());

    const main = el('div', {class: 'wb-main'});
    // 子页签栏
    const subtabs = [
      ['charts', '训练曲线'],
      ['media', '媒体图片'],
      ['config', '配置与摘要'],
      ['system', '系统监控'],
      ['logs', '训练日志'],
    ];
    const subnav = el('div', {class: 'wb-subnav'},
      el('div', {class: 'wb-subtabs'},
        ...subtabs.map(([k, label]) => el('button', {
          type: 'button',
          class: 'wb-subtab' + (state.subtab === k ? ' active' : ''),
          onClick: () => {
            state.subtab = k;
            renderApp();
            ensureSelectedLoaded();
          },
        }, label)),
      ),
      el('span', {class: 'muted', style: {fontSize: '12px'}},
        '已选 ' + state.selected.length + ' 个 run（可多选叠加对比 · 拖拽框选缩放 · 双击还原）'),
    );
    main.append(subnav);

    // 选中 Run 图例栏
    if (state.selected.length) {
      const leg = el('div', {class: 'wb-legend'});
      state.selected.forEach((id) => {
        const r = state.runs.find((x) => x.id === id);
        if (!r) return;
        leg.append(el('span', {class: 'wb-leg-chip'},
          el('span', {class: 'wb-dot', style: {background: colorFor(id), marginTop: '0'}}),
          el('span', null, shortLabel(r)),
          el('button', {
            type: 'button', title: '取消选中',
            onClick: () => {
              state.selected = state.selected.filter((x) => x !== id);
              renderApp();
              renderMain();
            },
          }, '×'),
        ));
      });
      main.append(leg);
    }

    const content = el('div', {id: 'wb-content'});
    main.append(content);
    layout.append(main);
    root.append(layout);
    renderMain();
  }

  function renderSidebar() {
    const shown = filteredRuns();
    const localShown = shown.filter((r) => r.has_local);
    const side = el('aside', {class: 'wb-side'});
    side.append(el('div', {class: 'wb-side-head'},
      el('strong', null, '训练 Runs (' + shown.length + ')'),
      el('button', {
        type: 'button', class: 'wb-btn small',
        title: state.collapsed ? '展开侧栏' : '折叠侧栏',
        onClick: () => { state.collapsed = !state.collapsed; renderApp(); },
      }, state.collapsed ? '»' : '«'),
    ));

    const body = el('div', {class: 'wb-side-body', style: {display: 'flex', flexDirection: 'column', minHeight: '0', flex: '1'}});
    const keySel = el('select', {
      onChange: (e) => { state.filterKey = e.target.value; renderApp(); },
    }, el('option', {value: ''}, '全部任务组 (' + state.keys.length + ')'),
      ...state.keys.map((k) => el('option', {value: k, selected: state.filterKey === k}, k)));
    const polSel = el('select', {
      onChange: (e) => { state.filterPolicy = e.target.value; renderApp(); },
    }, el('option', {value: ''}, '全部模型 (' + state.policies.length + ')'),
      ...state.policies.map((p) => el('option', {value: p, selected: state.filterPolicy === p}, p)));
    const qInp = el('input', {
      type: 'search', value: state.filterQuery, placeholder: '搜索 run / policy / id…',
      onInput: (e) => { state.filterQuery = e.target.value; renderRunListOnly(); },
    });

    const filters = el('div', {class: 'wb-side-filters'},
      keySel,
      el('div', {class: 'wb-side-row'}, polSel),
      qInp,
      el('div', {class: 'wb-side-tools'},
        el('label', {style: {display: 'inline-flex', alignItems: 'center', gap: '4px', cursor: 'pointer'}},
          el('input', {
            type: 'checkbox', checked: state.onlyLocal,
            onChange: (e) => { state.onlyLocal = e.target.checked; renderApp(); },
          }), '仅看本地已下载'),
        el('div', {style: {display: 'flex', gap: '4px'}},
          el('button', {
            type: 'button', class: 'wb-btn small',
            title: '勾选当前筛选结果中所有本地可读的 run 进行同图对比',
            onClick: () => {
              state.selected = localShown.map((r) => r.id);
              renderApp();
              ensureSelectedLoaded();
            },
          }, '全选(' + localShown.length + ')'),
          el('button', {
            type: 'button', class: 'wb-btn small',
            onClick: () => { state.selected = []; renderApp(); },
          }, '清空'),
        ),
      ),
    );
    body.append(filters);

    const list = el('div', {id: 'wb-run-list', class: 'wb-run-list'});
    fillRunList(list, shown);
    body.append(list);
    side.append(body);
    return side;
  }

  function renderRunListOnly() {
    const list = document.getElementById('wb-run-list');
    if (!list) return;
    list.innerHTML = '';
    fillRunList(list, filteredRuns());
  }

  function fillRunList(list, shown) {
    if (!shown.length) {
      list.append(el('div', {class: 'muted', style: {padding: '16px', textAlign: 'center', fontSize: '12px'}}, '无匹配的 W&B run'));
      return;
    }
    shown.forEach((r) => {
      const checked = state.selected.includes(r.id);
      const item = el('div', {
        class: 'wb-run-item' + (checked ? ' selected' : ''),
        onClick: (e) => {
          if (e.target.closest('button')) return;
          if (!r.has_local) return;
          if (state.selected.includes(r.id)) state.selected = state.selected.filter((x) => x !== r.id);
          else state.selected = [...state.selected, r.id];
          renderApp();
          ensureSelectedLoaded();
        },
      },
        el('input', {
          type: 'checkbox', checked, disabled: !r.has_local,
          onClick: (e) => e.stopPropagation(),
          onChange: () => {
            if (state.selected.includes(r.id)) state.selected = state.selected.filter((x) => x !== r.id);
            else state.selected = [...state.selected, r.id];
            renderApp();
            ensureSelectedLoaded();
          },
        }),
        el('span', {class: 'wb-dot', style: {background: checked ? colorFor(r.id) : 'var(--border)'}}),
        el('div', {class: 'wb-run-body'},
          el('div', {class: 'wb-run-title'},
            el('span', {class: 'wb-pol'}, r.policy),
            r.incomplete ? el('span', {class: 'badge warn', style: {fontSize: '10px', padding: '0 5px'}}, '中断') : null,
            r.remote_changed ? el('span', {class: 'badge warn', style: {fontSize: '10px', padding: '0 5px'}}, '有更新') : null,
            !r.has_local ? el('button', {
              type: 'button', class: 'wb-btn small primary',
              onClick: () => triggerDownload(r.policy, r.key),
            }, '⬇ 下载') : null,
          ),
          el('div', {class: 'wb-run-key'}, r.key.replace(/_safe_tasks$/, '') + ' · ' + r.run_id),
          el('div', {class: 'wb-run-meta'},
            r.last_step !== null && r.last_step !== undefined ? el('span', null, 'step ' + r.last_step) : null,
            r.primary_loss !== null && r.primary_loss !== undefined ? el('span', null, 'loss ' + fmtNum(r.primary_loss)) : null,
            r.runtime_sec ? el('span', null, fmtDur(r.runtime_sec)) : null,
            el('span', null, fmtBytes(r.size)),
          ),
        ),
      );
      list.append(item);
    });
  }

  function renderMainLoading(msg) {
    const host = document.getElementById('wb-content');
    if (!host) return;
    host.innerHTML = '';
    host.append(el('div', {class: 'wb-empty'}, msg));
  }

  function selectedData(useSys) {
    const bag = useSys ? state.sysCache : state.cache;
    return state.selected.map((id) => bag[id] || state.cache[id]).filter(Boolean);
  }

  function renderMain() {
    const host = document.getElementById('wb-content');
    if (!host) return;
    host.innerHTML = '';
    if (!state.selected.length) {
      host.append(el('div', {class: 'wb-empty'}, '请在左侧勾选至少一个本地 W&B run 查看训练曲线、图片与配置。'));
      return;
    }
    const runs = selectedData(state.subtab === 'system');
    if (!runs.length) {
      host.append(el('div', {class: 'wb-empty'}, '正在加载选中 run 的数据…'));
      return;
    }
    if (state.subtab === 'charts') renderChartsTab(host, runs);
    else if (state.subtab === 'media') renderMediaTab(host, runs);
    else if (state.subtab === 'config') renderConfigTab(host, runs);
    else if (state.subtab === 'system') renderSystemTab(host, runs);
    else if (state.subtab === 'logs') renderLogsTab(host, runs);
  }

  // -------------------------------------------------------------------------
  // 1. 训练曲线 Tab
  // -------------------------------------------------------------------------
  function renderChartsTab(host, runs) {
    const smoothVal = el('span', {style: {fontFamily: 'var(--mono)', minWidth: '30px'}}, state.smooth.toFixed(2));
    const ctrl = el('div', {class: 'wb-ctrl'},
      el('label', null, 'X 轴',
        el('select', {
          onChange: (e) => { state.xAxis = e.target.value; state.zooms = {}; renderMain(); },
        },
          el('option', {value: 'step', selected: state.xAxis === 'step'}, 'Step'),
          el('option', {value: 'rt', selected: state.xAxis === 'rt'}, '训练时长 (分)'),
          el('option', {value: 'idx', selected: state.xAxis === 'idx'}, '记录序号'),
        ),
      ),
      el('span', {class: 'wb-ctrl-sep'}),
      el('label', null, 'EMA 平滑',
        el('input', {
          type: 'range', min: '0', max: '0.95', step: '0.05', value: String(state.smooth),
          onInput: (e) => {
            state.smooth = Number(e.target.value);
            smoothVal.textContent = state.smooth.toFixed(2);
            redrawAllCanvases();
          },
        }),
        smoothVal,
      ),
      el('span', {class: 'wb-ctrl-sep'}),
      el('label', null, 'Y 轴',
        el('select', {
          onChange: (e) => { state.yScale = e.target.value; renderMain(); },
        },
          el('option', {value: 'linear', selected: state.yScale === 'linear'}, '线性 (Linear)'),
          el('option', {value: 'log', selected: state.yScale === 'log'}, '对数 (Log)'),
        ),
      ),
      el('span', {class: 'wb-ctrl-sep'}),
      el('label', null, '列数',
        el('select', {
          onChange: (e) => { state.cols = Number(e.target.value); renderMain(); },
        },
          el('option', {value: '1', selected: state.cols === 1}, '1 列宽图'),
          el('option', {value: '2', selected: state.cols === 2}, '2 列'),
          el('option', {value: '3', selected: state.cols === 3}, '3 列'),
        ),
      ),
      el('span', {class: 'wb-ctrl-sep'}),
      el('input', {
        type: 'search', value: state.metricFilter, placeholder: '过滤指标名 (如 loss / lr / grad)…',
        style: {minWidth: '180px', flex: '1', maxWidth: '280px'},
        onInput: (e) => { state.metricFilter = e.target.value; renderMain(); },
      }),
      Object.keys(state.zooms).length ? el('button', {
        type: 'button', class: 'wb-btn small',
        onClick: () => { state.zooms = {}; redrawAllCanvases(); },
      }, '重置缩放') : null,
    );
    host.append(ctrl);

    const filterQ = state.metricFilter.trim().toLowerCase();
    const sections = [];

    // 若选中多个不同框架的 policy,置顶「跨模型核心指标对比」
    const distinctPolicies = new Set(runs.map((r) => r.policy));
    if (distinctPolicies.size >= 2) {
      const canonNames = new Set();
      runs.forEach((r) => Object.keys(r.canonical || {}).forEach((k) => canonNames.add(k)));
      const canonCards = [];
      for (const cname of canonNames) {
        if (filterQ && !cname.toLowerCase().includes(filterQ)) continue;
        const seriesList = [];
        runs.forEach((r) => {
          const origKey = (r.canonical || {})[cname];
          if (origKey && r.metrics && r.metrics[origKey]) {
            seriesList.push({
              run: r, label: shortLabel(r) + ' [' + origKey + ']',
              color: colorFor(r.id), data: r.metrics[origKey],
            });
          }
        });
        if (seriesList.length >= 2) canonCards.push({key: 'canon:' + cname, title: cname, seriesList});
      }
      if (canonCards.length) sections.push({title: '跨模型核心指标对比（自动对齐）', open: true, cards: canonCards});
    }

    // 原始精确指标按前缀分组
    const allMetrics = new Set();
    runs.forEach((r) => Object.keys(r.metrics || {}).forEach((k) => allMetrics.add(k)));
    const grouped = new Map();
    for (const mkey of Array.from(allMetrics).sort()) {
      if (filterQ && !mkey.toLowerCase().includes(filterQ)) continue;
      // 跳过相机宽高计数等固定元数据(除非显式搜索)
      if (!filterQ && mkey.startsWith('camera_views/')) continue;
      const prefix = mkey.includes('/') ? mkey.split('/')[0] : '核心指标';
      const seriesList = [];
      runs.forEach((r) => {
        if (r.metrics && r.metrics[mkey]) {
          seriesList.push({run: r, label: shortLabel(r), color: colorFor(r.id), data: r.metrics[mkey]});
        }
      });
      if (!seriesList.length) continue;
      if (!grouped.has(prefix)) grouped.set(prefix, []);
      grouped.get(prefix).push({key: 'raw:' + mkey, title: mkey, seriesList});
    }
    for (const [grp, cards] of grouped.entries()) {
      sections.push({title: grp, open: true, cards});
    }

    if (!sections.length) {
      host.append(el('div', {class: 'wb-empty'}, '没有匹配当前过滤条件的标量指标。'));
      return;
    }

    const wrap = el('div', {style: {display: 'flex', flexDirection: 'column', gap: '12px'}});
    sections.forEach((sec) => {
      const det = el('details', {class: 'wb-sec', open: sec.open},
        el('summary', null, el('span', null, sec.title), el('span', {class: 'wb-sec-cnt'}, sec.cards.length + ' 项')),
      );
      const grid = el('div', {class: 'wb-grid cols-' + state.cols});
      sec.cards.forEach((c) => grid.append(buildChartCard(c)));
      det.append(grid);
      wrap.append(det);
    });
    host.append(wrap);
    requestAnimationFrame(redrawAllCanvases);
  }

  // -------------------------------------------------------------------------
  // Canvas 交互式折线图引擎(零依赖、HiDPI、EMA平滑、Log轴、悬停准星、框选缩放)
  // -------------------------------------------------------------------------
  const activeCharts = [];

  function extractSeriesXY(series, isSystem) {
    const d = series.data;
    const ys = d.val || [];
    let xs;
    if (isSystem) {
      xs = (d.rt || []).map((t) => t / 60);
    } else if (state.xAxis === 'rt') {
      xs = (d.rt || []).map((t) => t / 60);
    } else if (state.xAxis === 'idx') {
      xs = d.idx || ys.map((_, i) => i);
    } else {
      xs = d.step || ys.map((_, i) => i);
    }
    return {xs, ys};
  }

  function buildChartCard(spec) {
    const canvas = el('canvas');
    const cwrap = el('div', {class: 'wb-canvas-wrap'}, canvas);
    const foot = el('div', {class: 'wb-card-foot'});
    spec.seriesList.slice(0, 4).forEach((s) => {
      const st = s.data.stats || {};
      foot.append(el('span', {style: {display: 'inline-flex', alignItems: 'center', gap: '4px'}},
        el('span', {style: {width: '8px', height: '8px', borderRadius: '50%', background: s.color, display: 'inline-block'}}),
        '末值 ' + fmtNum(st.last) + ' (min ' + fmtNum(st.min) + ')',
      ));
    });
    const card = el('div', {class: 'wb-card'},
      el('div', {class: 'wb-card-head'},
        el('div', {class: 'wb-card-title', title: spec.title}, spec.title),
        el('div', {class: 'wb-card-acts'},
          el('button', {
            type: 'button', title: '大图查看',
            onClick: () => openChartModal(spec),
          }, '⤢'),
          el('button', {
            type: 'button', title: '保存为 PNG',
            onClick: () => downloadCanvasPng(canvas, spec.title),
          }, '⬇'),
        ),
      ),
      cwrap,
      foot,
    );
    attachChartCanvas(canvas, spec);
    return card;
  }

  function attachChartCanvas(canvas, spec) {
    const ctxObj = {
      canvas, spec, hoverX: null, dragStart: null, dragCurr: null, bounds: null,
    };
    activeCharts.push(ctxObj);

    const tip = document.getElementById('wb-tip');
    function getPos(ev) {
      const rect = canvas.getBoundingClientRect();
      return {x: ev.clientX - rect.left, y: ev.clientY - rect.top, clientX: ev.clientX, clientY: ev.clientY};
    }

    canvas.addEventListener('mousedown', (ev) => {
      if (ev.button !== 0 || !ctxObj.bounds) return;
      const p = getPos(ev);
      ctxObj.dragStart = p;
      ctxObj.dragCurr = p;
    });
    canvas.addEventListener('mousemove', (ev) => {
      const p = getPos(ev);
      ctxObj.hoverX = p.x;
      if (ctxObj.dragStart) ctxObj.dragCurr = p;
      drawChart(ctxObj);
      updateTooltip(ctxObj, p, tip);
    });
    canvas.addEventListener('mouseleave', () => {
      ctxObj.hoverX = null;
      ctxObj.dragStart = null;
      ctxObj.dragCurr = null;
      if (tip) tip.style.display = 'none';
      drawChart(ctxObj);
    });
    canvas.addEventListener('mouseup', (ev) => {
      if (!ctxObj.dragStart || !ctxObj.bounds) return;
      const p = getPos(ev);
      const dx = Math.abs(p.x - ctxObj.dragStart.x);
      const dy = Math.abs(p.y - ctxObj.dragStart.y);
      const b = ctxObj.bounds;
      if (dx > 12 || dy > 12) {
        const x1 = Math.max(b.padL, Math.min(b.padL + b.plotW, Math.min(ctxObj.dragStart.x, p.x)));
        const x2 = Math.max(b.padL, Math.min(b.padL + b.plotW, Math.max(ctxObj.dragStart.x, p.x)));
        const y1 = Math.max(b.padT, Math.min(b.padT + b.plotH, Math.min(ctxObj.dragStart.y, p.y)));
        const y2 = Math.max(b.padT, Math.min(b.padT + b.plotH, Math.max(ctxObj.dragStart.y, p.y)));
        if (x2 - x1 > 8) {
          const z = {
            xMin: b.xMin + ((x1 - b.padL) / b.plotW) * (b.xMax - b.xMin),
            xMax: b.xMin + ((x2 - b.padL) / b.plotW) * (b.xMax - b.xMin),
          };
          if (y2 - y1 > 16) {
            const topFrac = 1 - (y1 - b.padT) / b.plotH;
            const botFrac = 1 - (y2 - b.padT) / b.plotH;
            z.yMin = b.yMin + botFrac * (b.yMax - b.yMin);
            z.yMax = b.yMin + topFrac * (b.yMax - b.yMin);
          }
          state.zooms[spec.key] = z;
        }
      }
      ctxObj.dragStart = null;
      ctxObj.dragCurr = null;
      drawChart(ctxObj);
    });
    canvas.addEventListener('dblclick', () => {
      delete state.zooms[spec.key];
      drawChart(ctxObj);
    });
    return ctxObj;
  }

  function redrawAllCanvases() {
    // 清理已从 DOM 移除的 canvas
    for (let i = activeCharts.length - 1; i >= 0; i--) {
      if (!document.body.contains(activeCharts[i].canvas)) activeCharts.splice(i, 1);
    }
    activeCharts.forEach(drawChart);
  }

  function drawChart(ctxObj) {
    const {canvas, spec} = ctxObj;
    const rect = canvas.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const W = Math.round(rect.width);
    const H = Math.round(rect.height);
    if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
      canvas.width = Math.round(W * dpr);
      canvas.height = Math.round(H * dpr);
    }
    const ctx = canvas.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const cs = getComputedStyle(document.documentElement);
    const bgColor = cs.getPropertyValue('--bg').trim() || '#fff';
    const textColor = cs.getPropertyValue('--muted').trim() || '#666';
    const gridColor = cs.getPropertyValue('--line').trim() || '#e5e7eb';
    const accentColor = cs.getPropertyValue('--accent').trim() || '#0969da';
    ctx.fillStyle = bgColor;
    ctx.fillRect(0, 0, W, H);

    const isLog = !spec.isSystem && state.yScale === 'log';
    const prepared = [];
    let xMin = Infinity, xMax = -Infinity, yMin = Infinity, yMax = -Infinity;

    for (const s of spec.seriesList) {
      const {xs, ys} = extractSeriesXY(s, spec.isSystem);
      const sm = ema(ys, state.smooth);
      const ptsX = [], ptsY = [], ptsRaw = [];
      for (let i = 0; i < ys.length; i++) {
        const x = xs[i], y = sm[i], ry = ys[i];
        if (!Number.isFinite(x) || !Number.isFinite(y)) continue;
        if (isLog && y <= 0) continue;
        const ty = isLog ? Math.log10(y) : y;
        const tryVal = (isLog && ry > 0) ? Math.log10(ry) : (isLog ? null : ry);
        ptsX.push(x);
        ptsY.push(ty);
        ptsRaw.push(tryVal);
        if (x < xMin) xMin = x;
        if (x > xMax) xMax = x;
        if (ty < yMin) yMin = ty;
        if (ty > yMax) yMax = ty;
      }
      prepared.push({s, xs: ptsX, ys: ptsY, rawYs: ptsRaw, origYs: ys});
    }

    if (!Number.isFinite(xMin) || !Number.isFinite(yMin)) {
      ctx.fillStyle = textColor;
      ctx.font = '12px sans-serif';
      ctx.textAlign = 'center';
      ctx.fillText(isLog ? '无正值数据（无法使用对数坐标）' : '无数据', W / 2, H / 2);
      ctxObj.bounds = null;
      return;
    }

    if (xMin === xMax) { xMin -= 1; xMax += 1; }
    if (yMin === yMax) {
      const pad = Math.abs(yMin) * 0.1 || 1;
      yMin -= pad; yMax += pad;
    } else {
      const yp = (yMax - yMin) * 0.06;
      yMin -= yp; yMax += yp;
    }

    const zoom = state.zooms[spec.key];
    if (zoom) {
      if (Number.isFinite(zoom.xMin) && Number.isFinite(zoom.xMax) && zoom.xMax > zoom.xMin) {
        xMin = zoom.xMin; xMax = zoom.xMax;
      }
      if (Number.isFinite(zoom.yMin) && Number.isFinite(zoom.yMax) && zoom.yMax > zoom.yMin) {
        yMin = zoom.yMin; yMax = zoom.yMax;
      }
    }

    const padL = 56, padR = 12, padT = 10, padB = 24;
    const plotW = Math.max(10, W - padL - padR);
    const plotH = Math.max(10, H - padT - padB);
    const toPxX = (x) => padL + ((x - xMin) / (xMax - xMin)) * plotW;
    const toPxY = (y) => padT + (1 - (y - yMin) / (yMax - yMin)) * plotH;
    ctxObj.bounds = {padL, padR, padT, padB, plotW, plotH, xMin, xMax, yMin, yMax, isLog, prepared};

    // 网格线 & 坐标刻度
    ctx.strokeStyle = gridColor;
    ctx.lineWidth = 1;
    ctx.font = '10px ui-monospace, SFMono-Regular, Menlo, monospace';
    ctx.fillStyle = textColor;
    const yTicks = 4;
    ctx.textAlign = 'right';
    ctx.textBaseline = 'middle';
    for (let i = 0; i <= yTicks; i++) {
      const frac = i / yTicks;
      const yVal = yMin + frac * (yMax - yMin);
      const py = padT + (1 - frac) * plotH;
      ctx.beginPath();
      ctx.moveTo(padL, py);
      ctx.lineTo(padL + plotW, py);
      ctx.stroke();
      const disp = isLog ? Math.pow(10, yVal) : yVal;
      ctx.fillText(fmtNum(disp), padL - 6, py);
    }

    const xTicks = Math.max(2, Math.min(6, Math.floor(plotW / 80)));
    ctx.textAlign = 'center';
    ctx.textBaseline = 'top';
    for (let i = 0; i <= xTicks; i++) {
      const frac = i / xTicks;
      const xVal = xMin + frac * (xMax - xMin);
      const px = padL + frac * plotW;
      ctx.beginPath();
      ctx.moveTo(px, padT);
      ctx.lineTo(px, padT + plotH);
      ctx.stroke();
      const label = (spec.isSystem || state.xAxis === 'rt') ? (xVal.toFixed(xVal >= 100 ? 0 : 1) + 'm') : fmtNum(Math.round(xVal));
      ctx.fillText(label, px, padT + plotH + 6);
    }

    // 裁剪绘制区域
    ctx.save();
    ctx.beginPath();
    ctx.rect(padL, padT, plotW, plotH);
    ctx.clip();

    // 若开启平滑,先画半透明原始线
    if (state.smooth > 0) {
      for (const p of prepared) {
        ctx.strokeStyle = p.s.color;
        ctx.globalAlpha = 0.22;
        ctx.lineWidth = 1.1;
        ctx.beginPath();
        let started = false;
        for (let i = 0; i < p.xs.length; i++) {
          const ry = p.rawYs[i];
          if (ry === null || !Number.isFinite(ry)) { started = false; continue; }
          const px = toPxX(p.xs[i]), py = toPxY(ry);
          if (!started) { ctx.moveTo(px, py); started = true; }
          else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
      ctx.globalAlpha = 1;
    }

    // 画主曲线
    for (const p of prepared) {
      ctx.strokeStyle = p.s.color;
      ctx.lineWidth = 1.8;
      ctx.beginPath();
      for (let i = 0; i < p.xs.length; i++) {
        const px = toPxX(p.xs[i]), py = toPxY(p.ys[i]);
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }

    // 拖拽框选高亮
    if (ctxObj.dragStart && ctxObj.dragCurr) {
      const rx = Math.min(ctxObj.dragStart.x, ctxObj.dragCurr.x);
      const ry = Math.min(ctxObj.dragStart.y, ctxObj.dragCurr.y);
      const rw = Math.abs(ctxObj.dragCurr.x - ctxObj.dragStart.x);
      const rh = Math.abs(ctxObj.dragCurr.y - ctxObj.dragStart.y);
      ctx.fillStyle = accentColor;
      ctx.globalAlpha = 0.14;
      ctx.fillRect(rx, ry, rw, rh);
      ctx.globalAlpha = 0.8;
      ctx.strokeStyle = accentColor;
      ctx.lineWidth = 1;
      ctx.strokeRect(rx, ry, rw, rh);
      ctx.globalAlpha = 1;
    }

    // 悬停准星与高亮点
    if (ctxObj.hoverX !== null && ctxObj.hoverX >= padL && ctxObj.hoverX <= padL + plotW) {
      ctx.strokeStyle = textColor;
      ctx.globalAlpha = 0.45;
      ctx.setLineDash([3, 3]);
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(ctxObj.hoverX, padT);
      ctx.lineTo(ctxObj.hoverX, padT + plotH);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;

      const xTarget = xMin + ((ctxObj.hoverX - padL) / plotW) * (xMax - xMin);
      for (const p of prepared) {
        const idx = nearestIndex(p.xs, xTarget);
        if (idx >= 0) {
          const px = toPxX(p.xs[idx]), py = toPxY(p.ys[idx]);
          ctx.fillStyle = p.s.color;
          ctx.beginPath();
          ctx.arc(px, py, 3.5, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    }
    ctx.restore();
  }

  function nearestIndex(xs, target) {
    if (!xs.length) return -1;
    let lo = 0, hi = xs.length - 1;
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (xs[mid] < target) lo = mid + 1;
      else hi = mid;
    }
    if (lo > 0 && Math.abs(xs[lo - 1] - target) < Math.abs(xs[lo] - target)) return lo - 1;
    return lo;
  }

  function updateTooltip(ctxObj, pos, tip) {
    if (!tip || !ctxObj.bounds) return;
    const b = ctxObj.bounds;
    if (pos.x < b.padL || pos.x > b.padL + b.plotW || pos.y < b.padT || pos.y > b.padT + b.plotH) {
      tip.style.display = 'none';
      return;
    }
    const xTarget = b.xMin + ((pos.x - b.padL) / b.plotW) * (b.xMax - b.xMin);
    const xTitle = (ctxObj.spec.isSystem || state.xAxis === 'rt')
      ? ('时长 ' + xTarget.toFixed(1) + ' min')
      : (state.xAxis === 'idx' ? '序号 ' : 'Step ') + Math.round(xTarget);
    const rows = [el('div', {class: 'wb-tip-x'}, xTitle)];
    for (const p of b.prepared) {
      const idx = nearestIndex(p.xs, xTarget);
      if (idx < 0) continue;
      const smVal = b.isLog ? Math.pow(10, p.ys[idx]) : p.ys[idx];
      const rawVal = p.rawYs[idx] !== null ? (b.isLog ? Math.pow(10, p.rawYs[idx]) : p.rawYs[idx]) : smVal;
      const valText = state.smooth > 0 ? (fmtNum(smVal) + ' (原 ' + fmtNum(rawVal) + ')') : fmtNum(smVal);
      rows.push(el('div', {class: 'wb-tip-row'},
        el('span', {class: 'wb-tip-name'},
          el('span', {style: {width: '8px', height: '8px', borderRadius: '50%', background: p.s.color, flex: '0 0 8px'}}),
          el('span', null, p.s.label),
        ),
        el('strong', null, valText),
      ));
    }
    tip.innerHTML = '';
    rows.forEach((r) => tip.append(r));
    tip.style.display = 'block';
    const left = Math.min(window.innerWidth - tip.offsetWidth - 12, pos.clientX + 14);
    const top = Math.min(window.innerHeight - tip.offsetHeight - 12, pos.clientY + 14);
    tip.style.left = Math.max(8, left) + 'px';
    tip.style.top = Math.max(8, top) + 'px';
  }

  function downloadCanvasPng(canvas, name) {
    const a = document.createElement('a');
    a.href = canvas.toDataURL('image/png');
    a.download = (name || 'wandb_chart').replace(/[^A-Za-z0-9_.-]+/g, '_') + '.png';
    a.click();
  }

  function openChartModal(spec) {
    const dlg = document.getElementById('wb-modal');
    const title = document.getElementById('wb-modal-title');
    const body = document.getElementById('wb-modal-body');
    const pngBtn = document.getElementById('wb-modal-png');
    if (!dlg || !body) return;
    title.textContent = spec.title;
    body.innerHTML = '';
    const canvas = el('canvas');
    body.append(el('div', {class: 'wb-modal-canvas'}, canvas));
    pngBtn.hidden = false;
    pngBtn.onclick = () => downloadCanvasPng(canvas, spec.title);
    const modalChart = attachChartCanvas(canvas, spec);
    if (!dlg.open) dlg.showModal();
    requestAnimationFrame(() => drawChart(modalChart));
  }

  function openImageModal(src, caption) {
    const dlg = document.getElementById('wb-modal');
    const title = document.getElementById('wb-modal-title');
    const body = document.getElementById('wb-modal-body');
    const pngBtn = document.getElementById('wb-modal-png');
    if (!dlg || !body) return;
    title.textContent = caption;
    pngBtn.hidden = true;
    body.innerHTML = '';
    body.append(el('img', {src, class: 'wb-modal-img', alt: caption}));
    if (!dlg.open) dlg.showModal();
  }

  // -------------------------------------------------------------------------
  // 2. 媒体图片 Tab
  // -------------------------------------------------------------------------
  function renderMediaTab(host, runs) {
    const items = [];
    runs.forEach((r) => {
      (r.media || []).forEach((m) => items.push({run: r, media: m}));
    });
    if (!items.length) {
      host.append(el('div', {class: 'wb-empty'}, '当前选中的 run 没有记录媒体图片（例如 Pi_0 / Pi_05 会记录 camera_views）。'));
      return;
    }
    const grid = el('div', {class: 'wb-media-grid'});
    items.forEach(({run, media}) => {
      const url = 'media?path=' + encodeURIComponent(media.path);
      const cap = shortLabel(run) + (media.step !== null && media.step !== undefined ? ' · step ' + media.step : '') + ' · ' + media.name;
      grid.append(el('div', {class: 'wb-media-card'},
        media.kind === 'video'
          ? el('video', {src: url, controls: true, style: {width: '100%', height: '180px', background: '#000'}})
          : el('img', {src: url, loading: 'lazy', alt: cap, onClick: () => openImageModal(url, cap)}),
        el('div', {class: 'wb-media-cap'}, cap),
      ));
    });
    host.append(grid);
  }

  // -------------------------------------------------------------------------
  // 3. 配置与摘要 Tab
  // -------------------------------------------------------------------------
  function flattenObj(obj, prefix, out) {
    if (!obj || typeof obj !== 'object') return;
    for (const [k, v] of Object.entries(obj)) {
      const key = prefix ? prefix + '.' + k : k;
      if (v && typeof v === 'object' && !Array.isArray(v) && Object.keys(v).length <= 30) {
        flattenObj(v, key, out);
      } else {
        out[key] = typeof v === 'object' ? JSON.stringify(v) : String(v);
      }
    }
  }

  function renderKvCompare(title, runs, getter, filterDiff) {
    const maps = runs.map((r) => {
      const flat = {};
      flattenObj(getter(r) || {}, '', flat);
      return flat;
    });
    const allKeys = Array.from(new Set(maps.flatMap((m) => Object.keys(m)))).sort();
    const tbody = el('tbody');
    let shown = 0;
    allKeys.forEach((k) => {
      const vals = maps.map((m) => (k in m ? m[k] : '—'));
      const diff = runs.length > 1 && new Set(vals).size > 1;
      if (filterDiff && !diff) return;
      shown++;
      tbody.append(el('tr', {class: diff ? 'wb-diff-row' : ''},
        el('td', {style: {fontFamily: 'var(--mono)', fontSize: '12px', whiteSpace: 'nowrap'}}, k),
        ...vals.map((v) => el('td', {style: {fontFamily: 'var(--mono)', fontSize: '12px', wordBreak: 'break-all'}}, v)),
      ));
    });
    if (!shown) return el('div', {class: 'wb-empty'}, title + '：无可展示项');
    return el('div', {class: 'wb-table-wrap'},
      el('table', null,
        el('thead', null, el('tr', null,
          el('th', null, title + ' 键名 (' + shown + ')'),
          ...runs.map((r) => el('th', null,
            el('span', {class: 'wb-dot', style: {background: colorFor(r.id), display: 'inline-block', marginRight: '6px', verticalAlign: 'middle'}}),
            shortLabel(r),
          )),
        )),
        tbody,
      ),
    );
  }

  function renderConfigTab(host, runs) {
    const ctrl = el('div', {class: 'wb-ctrl'},
      el('label', {style: {cursor: 'pointer'}},
        el('input', {
          type: 'checkbox', checked: state.onlyDiffCfg,
          onChange: (e) => { state.onlyDiffCfg = e.target.checked; renderMain(); },
        }), '仅显示不同项（多 run 对比时）'),
    );
    host.append(ctrl);
    host.append(renderKvCompare('Summary 最终指标', runs, (r) => r.summary, state.onlyDiffCfg));
    host.append(el('div', {style: {height: '12px'}}));
    host.append(renderKvCompare('Config 训练超参', runs, (r) => r.config, state.onlyDiffCfg));
  }

  // -------------------------------------------------------------------------
  // 4. 系统监控 Tab
  // -------------------------------------------------------------------------
  function renderSystemTab(host, runs) {
    const allSys = new Set();
    runs.forEach((r) => Object.keys(r.system || {}).forEach((k) => allSys.add(k)));
    if (!allSys.size) {
      host.append(el('div', {class: 'wb-empty'}, '所选 run 中没有系统监控指标（stats）。'));
      return;
    }
    const grouped = new Map();
    for (const key of Array.from(allSys).sort()) {
      let grp = '其他';
      if (key.includes('gpu.0.') || key.includes('gpu.')) {
        const m = key.match(/^system\.gpu\.\d+\.(.+)$/);
        grp = m ? ('GPU · ' + m[1]) : 'GPU';
      } else if (key.includes('cpu') || key.includes('proc.cpu')) grp = 'CPU';
      else if (key.includes('memory')) grp = '内存';
      else if (key.includes('disk') || key.includes('network')) grp = '磁盘与网络';
      const seriesList = [];
      runs.forEach((r) => {
        if (r.system && r.system[key]) {
          seriesList.push({run: r, label: shortLabel(r), color: colorFor(r.id), data: r.system[key]});
        }
      });
      if (!seriesList.length) continue;
      if (!grouped.has(grp)) grouped.set(grp, []);
      grouped.get(grp).push({key: 'sys:' + key, title: key, seriesList, isSystem: true});
    }
    const wrap = el('div', {style: {display: 'flex', flexDirection: 'column', gap: '12px'}});
    let idx = 0;
    for (const [grp, cards] of grouped.entries()) {
      const det = el('details', {class: 'wb-sec', open: idx < 3},
        el('summary', null, el('span', null, grp), el('span', {class: 'wb-sec-cnt'}, cards.length + ' 项')),
      );
      const grid = el('div', {class: 'wb-grid cols-' + state.cols});
      cards.forEach((c) => grid.append(buildChartCard(c)));
      det.append(grid);
      wrap.append(det);
      idx++;
    }
    host.append(wrap);
    requestAnimationFrame(redrawAllCanvases);
  }

  // -------------------------------------------------------------------------
  // 5. 训练日志 Tab
  // -------------------------------------------------------------------------
  async function renderLogsTab(host, runs) {
    if (!runs.some((r) => r.id === state.activeLogRun)) {
      state.activeLogRun = runs[0].id;
      state.activeLogSeg = 0;
    }
    const curRun = runs.find((r) => r.id === state.activeLogRun) || runs[0];
    const segs = curRun.segments || [];
    const runSel = el('select', {
      onChange: (e) => { state.activeLogRun = e.target.value; state.activeLogSeg = 0; renderMain(); },
    }, ...runs.map((r) => el('option', {value: r.id, selected: r.id === curRun.id}, shortLabel(r))));
    const segSel = el('select', {
      onChange: (e) => { state.activeLogSeg = Number(e.target.value) || 0; renderMain(); },
    }, ...segs.map((s, i) => el('option', {value: String(i), selected: i === state.activeLogSeg}, s.name)));

    const pre = el('pre', {class: 'wb-log-pre'}, '读取日志中…');
    const metaSpan = el('span', {class: 'muted', style: {fontSize: '12px'}}, '');
    const box = el('div', {class: 'wb-log-box'},
      el('div', {style: {display: 'flex', gap: '8px', alignItems: 'center', flexWrap: 'wrap'}},
        el('label', null, 'Run ', runSel),
        segs.length > 1 ? el('label', null, '分段 ', segSel) : null,
        metaSpan,
      ),
      pre,
    );
    host.append(box);
    try {
      const p = new URLSearchParams({id: curRun.id, seg: String(state.activeLogSeg)});
      const data = await apiJson('api/wandb/log?' + p.toString());
      pre.textContent = data.text || '(日志为空)';
      metaSpan.textContent = fmtBytes(data.size) + (data.truncated ? '（仅显示最后 200 KB）' : '');
      pre.scrollTop = pre.scrollHeight;
    } catch (err) {
      pre.textContent = '读取失败：' + err.message;
    }
  }

  // -------------------------------------------------------------------------
  // Tab 激活、窗口缩放、弹窗关闭、从 S1 模型格跳转联动
  // -------------------------------------------------------------------------
  function onMaybeActivate() {
    const pane = document.querySelector('#glist .tab-pane[data-tab="wandb"]');
    if (!pane || pane.hidden) return;
    if (!state.booted) {
      state.booted = true;
      fetchRunList(true);
    } else if (state.pendingFocus) {
      applyFocus(state.pendingFocus);
      state.pendingFocus = null;
      renderApp();
      ensureSelectedLoaded();
    } else {
      requestAnimationFrame(redrawAllCanvases);
    }
  }

  window.openWandbViewer = function (opts) {
    state.pendingFocus = opts || {};
    const tabBtn = document.querySelector('.pipe-tabs .tab-btn[data-tab="wandb"]');
    if (tabBtn) tabBtn.click();
    else onMaybeActivate();
  };

  document.addEventListener('click', (ev) => {
    const btn = ev.target.closest('.wb-view-btn[data-policy]');
    if (!btn) return;
    ev.preventDefault();
    window.openWandbViewer({policy: btn.dataset.policy || '', task: btn.dataset.task || ''});
  });

  document.addEventListener('pipe-tab-changed', onMaybeActivate);
  document.addEventListener('pipe-loaded', onMaybeActivate);
  window.addEventListener('resize', () => {
    const pane = document.querySelector('#glist .tab-pane[data-tab="wandb"]');
    if (pane && !pane.hidden) requestAnimationFrame(redrawAllCanvases);
  });

  const closeBtn = document.getElementById('wb-modal-close');
  const modal = document.getElementById('wb-modal');
  if (closeBtn && modal) closeBtn.addEventListener('click', () => modal.close());

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', onMaybeActivate);
  else onMaybeActivate();
})();
</script>
"""


def assets() -> str:
    return WANDB_CSS + WANDB_DIALOG_HTML + WANDB_JS
