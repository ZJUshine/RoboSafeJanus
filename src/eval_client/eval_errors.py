"""评测中的非 PhysX 异常:分类、记录、暂停。

2026-12-15 起这类异常**一律不写进 ``_result.json``**(以前写成 ``success=False, score=0``,算进成功率,
续评又把这些布局当成评完了,服务修好也补不回来)。结果分四类:

=========================  ==========  ============================================
类型                        计入成功率  处理
=========================  ==========  ============================================
任务成功 / 任务失败          是          照常写 ``_result.json``
PhysX / 布局不稳定           否          照旧(放弃 / 不稳定,``abandoned_layout_ids``)
服务 / 通信 / 资源异常        否          ``SERVICE``:停下评测,exit 98,修好后续评补上这批布局
归不了类的程序异常            否          ``UNKNOWN``:停下评测,exit 97,等人工检查
=========================  ==========  ============================================

异常记在结果目录的 ``_eval_errors.json``(看板读它显示「⚠ 服务异常,等待恢复」),
这一批的布局不进 ``_result.json``,续评清单里也不算完成,续评会重新评。
"""

from __future__ import annotations

from datetime import datetime
import json
import os
from pathlib import Path
import re

SERVICE = "service"
UNKNOWN = "unknown"
EXIT_SERVICE = 98
EXIT_UNKNOWN = 97
SIDECAR = "_eval_errors.json"

KIND_TEXT = {SERVICE: "服务异常,等待恢复", UNKNOWN: "程序异常,待人工检查"}

# 归为「服务 / 通信 / 资源」的异常类名(不 import 对应模块,按名字认:XPolicyLab / websockets 不一定装了)
_SERVICE_CLASS_NAMES = {
    "WsError",  # 策略服务端报错 / 超时(XPolicyLab client_server.ws)
    "WebSocketException",  # websockets 连接异常的基类
    "ServerRestartedError",
    "InfrastructureFailure",  # GPT_6_Astra / Mibot_RUA 的云端基础设施失败(BaseException)
    "OutOfMemoryError",  # torch.cuda.OutOfMemoryError
}
# 消息里出现这些就算资源 / 通信问题(不分大小写)
_SERVICE_PATTERNS = re.compile(
    r"out of memory|cublas|blas support|cudnn|cuda error|cuda out|nccl|resource allocation failed"
    r"|timed? ?out|timeout|connection (?:refused|reset|closed|aborted)|broken pipe"
    r"|http (?:429|5\d\d)|rate limit|server error|internal server error|service unavailable|bad gateway",
    re.IGNORECASE,
)
# 环境 / 代码问题:等也等不好,要人看
_UNKNOWN_TYPES = (ImportError, FileNotFoundError, PermissionError, NotADirectoryError, IsADirectoryError)


def classify(exc: BaseException) -> str:
    """``SERVICE``(服务 / 通信 / 资源,修好服务后续评)或 ``UNKNOWN``(人工检查)。"""
    if isinstance(exc, _UNKNOWN_TYPES):
        return UNKNOWN
    if isinstance(exc, (ConnectionError, TimeoutError, OSError)):
        return SERVICE
    if any(cls.__name__ in _SERVICE_CLASS_NAMES for cls in type(exc).__mro__):
        return SERVICE
    return classify_message(f"{type(exc).__name__}: {exc}")


def classify_message(text: str) -> str:
    """只有异常文本时(旧结果里的 ``error`` 字段)的分类,规则同 ``classify``。"""
    name = text.split(":", 1)[0].strip()
    if name in _SERVICE_CLASS_NAMES or _SERVICE_PATTERNS.search(text):
        return SERVICE
    return UNKNOWN


def signature(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"[:500]


def load(run_dir: str | os.PathLike) -> dict:
    """``{"events": [...], "paused": {...} | None}``;文件不在 / 读坏都当空。"""
    try:
        data = json.loads((Path(run_dir) / SIDECAR).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"events": [], "paused": None}
    if not isinstance(data, dict):
        return {"events": [], "paused": None}
    data.setdefault("events", [])
    data.setdefault("paused", None)
    return data


def _save(run_dir: str | os.PathLike, data: dict) -> None:
    path = Path(run_dir) / SIDECAR
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def record(run_dir: str | os.PathLike, kind: str, exc: BaseException, layout_ids) -> dict:
    """追加一次异常(这一批的布局都没进结果),并把运行标成暂停。返回这条记录。"""
    data = load(run_dir)
    event = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "kind": kind,
        "error": signature(exc),
        "layout_ids": sorted(int(s) for s in layout_ids),
    }
    data["events"].append(event)
    data["paused"] = event
    _save(run_dir, data)
    return event


def clear_paused(run_dir: str | os.PathLike) -> None:
    """续评后又有一批正常写进结果:清掉暂停标记(历史事件保留)。"""
    path = Path(run_dir) / SIDECAR
    if not path.exists():
        return
    data = load(run_dir)
    if data.get("paused"):
        data["paused"] = None
        _save(run_dir, data)


def summarize(run_dir: str | os.PathLike, details) -> dict:
    """看板用:``legacy`` 旧版写成失败的异常记录数(``details`` 里带 ``error`` 的)、
    ``pending`` 异常未补评的布局数、``paused`` 暂停中的那次异常(或 None)、``events`` 异常次数。"""
    values = details.values() if isinstance(details, dict) else (details or [])
    legacy = [d for d in values if isinstance(d, dict) and d.get("error")]
    committed = {int(d["layout_id"]) for d in values if isinstance(d, dict) and "layout_id" in d}
    data = load(run_dir)
    pending = set()
    for event in data["events"]:
        pending.update(int(s) for s in event.get("layout_ids") or [])
    pending -= committed
    return {
        "legacy": len(legacy),
        "legacy_service": sum(classify_message(str(d["error"])) == SERVICE for d in legacy),
        "pending": len(pending),
        "paused": data.get("paused"),
        "events": len(data["events"]),
    }
