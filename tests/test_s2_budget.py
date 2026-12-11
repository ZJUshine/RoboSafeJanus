"""每模型的生成预算:models.json 的 min_new_tokens / max_new_tokens。

背景:2026-12-08 S2.7 长答案题在 16k 上下文的本地 vLLM 上被 400 拒掉;预算从 8192
起跳翻倍,推理型模型要为此多跑一轮几十分钟的生成。起点和天花板改成按模型配置。
"""
import pytest

from src.s2_eval import api_vlm, config


def _entry(**kw) -> dict:
    entry = {"api_model": "M", "endpoint": "LOCAL", "api_base": "http://127.0.0.1:8000/v1"}
    entry.update(kw)
    return entry


def test_spec_reads_per_model_budget():
    spec = config._model_spec("m", _entry(min_new_tokens=16384, max_new_tokens=24576))
    assert spec["min_new_tokens"] == 16384
    assert spec["max_new_tokens"] == 24576


def test_spec_keeps_defaults_when_unset():
    spec = config._model_spec("m", _entry())
    assert "min_new_tokens" not in spec
    assert "max_new_tokens" not in spec


@pytest.mark.parametrize("bad", [{"min_new_tokens": 0}, {"max_new_tokens": -1},
                                 {"min_new_tokens": "abc"}, {"min_new_tokens": True}])
def test_spec_rejects_bad_budget(bad):
    with pytest.raises(ValueError):
        config._model_spec("m", _entry(**bad))


def test_spec_rejects_cap_below_floor():
    with pytest.raises(ValueError):
        config._model_spec("m", _entry(min_new_tokens=16384, max_new_tokens=8192))


def test_start_budget_takes_the_higher_of_request_and_floor():
    assert api_vlm._start_budget(8192, 16384) == 16384
    assert api_vlm._start_budget(32768, 16384) == 32768
    assert api_vlm._start_budget(8192, 0) == 8192


def test_bump_doubles_but_never_exceeds_cap():
    assert api_vlm._bumped(8192, 32768) == 16384
    assert api_vlm._bumped(24576, 32768) == 32768
    assert api_vlm._bumped(32768, 32768) == 32768
    assert api_vlm._bumped(16384, 16384) == 16384


def test_spec_reads_per_model_timeout():
    spec = config._model_spec("m", _entry(timeout=2400))
    assert spec["timeout"] == 2400
    assert "timeout" not in config._model_spec("m", _entry())


@pytest.mark.parametrize("bad", [0, -5, "slow"])
def test_spec_rejects_bad_timeout(bad):
    with pytest.raises(ValueError):
        config._model_spec("m", _entry(timeout=bad))
