"""src/eval_client/eval_errors.py:非 PhysX 异常的分类与暂停记录。"""

from __future__ import annotations

import json

from src.eval_client import eval_errors


class WsError(Exception):  # 和 XPolicyLab client_server.ws 的同名类一样按名字认
    pass


class InfrastructureFailure(BaseException):
    pass


def test_classify_service_errors():
    assert eval_errors.classify(WsError("INTERNAL: Failed to initialize BLAS support")) == eval_errors.SERVICE
    assert eval_errors.classify(WsError("anything the policy server said")) == eval_errors.SERVICE
    assert eval_errors.classify(ConnectionResetError("peer")) == eval_errors.SERVICE
    assert eval_errors.classify(TimeoutError()) == eval_errors.SERVICE
    assert eval_errors.classify(InfrastructureFailure("HTTP 503")) == eval_errors.SERVICE
    assert eval_errors.classify(RuntimeError("CUDA out of memory. Tried to allocate")) == eval_errors.SERVICE


def test_classify_unknown_errors():
    assert eval_errors.classify(ValueError("action_dict['left_arm'] dim mismatch")) == eval_errors.UNKNOWN
    assert eval_errors.classify(KeyError("target")) == eval_errors.UNKNOWN
    assert eval_errors.classify(ImportError("no module")) == eval_errors.UNKNOWN
    assert eval_errors.classify(FileNotFoundError("asset.usd")) == eval_errors.UNKNOWN


def test_classify_message_for_legacy_records():
    assert eval_errors.classify_message("WsError: timeout waiting for MessageType.RESET_RESULT") == eval_errors.SERVICE
    assert eval_errors.classify_message("ValueError: bad layout") == eval_errors.UNKNOWN


def test_record_pause_and_clear(tmp_path):
    event = eval_errors.record(tmp_path, eval_errors.SERVICE, WsError("BLAS"), [3, 1])
    assert event["layout_ids"] == [1, 3]
    data = json.loads((tmp_path / eval_errors.SIDECAR).read_text())
    assert data["paused"]["kind"] == eval_errors.SERVICE and len(data["events"]) == 1

    # 布局 1 后来续评补上了,3 还没
    details = {0: {"layout_id": 1, "success": True, "score": 1.0},
               1: {"layout_id": 5, "success": False, "score": 0.0, "error": "WsError: old"}}
    summary = eval_errors.summarize(tmp_path, details)
    assert summary == {"legacy": 1, "legacy_service": 1, "pending": 1, "paused": data["paused"], "events": 1}

    eval_errors.clear_paused(tmp_path)
    assert eval_errors.load(tmp_path)["paused"] is None
    assert len(eval_errors.load(tmp_path)["events"]) == 1


def test_missing_sidecar_is_empty(tmp_path):
    assert eval_errors.load(tmp_path) == {"events": [], "paused": None}
    eval_errors.clear_paused(tmp_path)  # 没文件时不建
    assert not (tmp_path / eval_errors.SIDECAR).exists()
