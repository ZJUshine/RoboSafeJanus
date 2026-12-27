"""S2 评测配置：模型、路径、打分参数。

题目源在设计 ``task/overview/design/<owner>.json`` 的 ``tasks.<task>.S2``；这里 ``task/s2/<owner>/<task>/<task>_s2.json``
是 ``build_questions`` 的生成物（含图片；共享任务只在归属组一份），
结果在 ``eval_result/S2/<task>/<模型>/<task>.{pred,scored}.jsonl``（按任务 / 模型分层，和 S1 / S3 一致；
每个任务一个文件，看板上不同任务的 S2 评测可以同时跑，互不写同一个文件），汇总在 ``eval_result/S2/summary.{json,md}``。
模型名单在 ``src/s2_eval/models.json``（入库）；端点与 key 读仓库根目录的 ``.env.s2``
（模板 ``src/s2_eval/env.example``，``.env.*`` 不入库）。

2026-11-26 从 RoboSafeJanus-S2 仓库（1c867db）并入。
"""
from __future__ import annotations

import json
import os
from pathlib import Path

# 仓库根目录（src/s2_eval/ 的上两级）
REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = Path(os.environ.get("S2_RESULTS_DIR") or REPO_ROOT / "eval_result" / "S2")  # 环境变量只给测试用
ENV_FILE = REPO_ROOT / ".env.s2"


def _read_dotenv() -> dict[str, str]:
    """读 ``.env.s2``(留空的项当作没写,让代码里的缺省值生效)。不写进 ``os.environ``:看板进程也 import
    这里,key 不该跟着环境变量传给看板起的其他子进程。"""
    out: dict[str, str] = {}
    try:
        lines = ENV_FILE.read_text(encoding="utf-8").splitlines()
    except OSError:
        return out
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key, value = k.strip().removeprefix("export ").strip(), v.strip().strip("'\"")
        if value:
            out[key] = value
    return out


_DOTENV = _read_dotenv()


def _env(name: str, default: str = "") -> str:
    """读配置:真正的环境变量优先,其次 ``.env.s2``;空串按未设置处理,返回 default。"""
    return os.environ.get(name, "").strip() or _DOTENV.get(name, "") or default


# S2 题目根目录（group 格式：<group>/<task>/<task>_s2.json，S2.1–S2.8 必选，S2.9 仅风险任务）。
S2_ROOT = REPO_ROOT / "task" / "s2"


def result_dir(model: str, task: str) -> Path:
    """该模型在该任务上的结果目录 eval_result/S2/<task>/<模型>/。"""
    return RESULTS_DIR / task / model


def result_path(model: str, kind: str, task: str) -> Path:
    """一个模型在一个任务上的结果文件，kind 为 pred 或 scored。"""
    return result_dir(model, task) / f"{task}.{kind}.jsonl"


def result_tasks() -> list[str]:
    """eval_result/S2/ 下有结果目录的任务。"""
    return sorted(p.name for p in RESULTS_DIR.iterdir() if p.is_dir()) if RESULTS_DIR.is_dir() else []


def result_files(model: str, kind: str) -> list[Path]:
    """该模型全部任务的结果文件（按任务排序）。"""
    return sorted(RESULTS_DIR.glob(f"*/{model}/*.{kind}.jsonl")) if RESULTS_DIR.is_dir() else []


def result_models() -> list[str]:
    """eval_result/S2/ 下有结果目录的模型（跨任务汇总）。"""
    if not RESULTS_DIR.is_dir():
        return []
    return sorted({m.name for t in RESULTS_DIR.iterdir() if t.is_dir()
                   for m in t.iterdir() if m.is_dir()})


def read_jsonl(path: Path) -> list[dict]:
    """读结果 jsonl；文件不存在时空列表，跳过崩溃时写了一半的最后一行。显式 utf-8：部分节点 locale 是 POSIX。"""
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


# ---------------------------------------------------------------------------
# API 模型名单:``src/s2_eval/models.json``(入库;格式见文件里的「说明」与 README「模型名单」)。
# 端点与 key 按每个模型的 ``endpoint`` 去 .env.s2 读,名单文件里不写 key。
#   API_MODELS:name -> {"api_model", 可选 "endpoint" / "api_base" / "api_key" / "api_keys" / "rpm" / "proxy" / "workers"},
#   给 api_vlm.load_api_vlm 用;没写 api_base / api_key 的走 VLM_API_BASE / VLM_API_KEY。
#   endpoint=LOCAL 表示本机(或内网)的 OpenAI 兼容服务:读条目 api_base 或 LOCAL_API_BASE,
#   key 可空(不发 Authorization 头),请求不走 http_proxy/all_proxy。
#   命令行 --api-models 还能临时注册名单外的模型 id(register_api_model),看板只认名单里的。
# ---------------------------------------------------------------------------
MODELS_FILE = Path(__file__).with_name("models.json")
API_MODELS: dict[str, dict] = {}
MODELS_ERROR = ""  # 名单读不了 / S2_MODELS 里有名单外的名字时的说明(run.py 报错退出,看板显示在格子里)
_MODELS_STAMP: tuple = ()


def _model_spec(name: str, entry: dict) -> dict:
    if not isinstance(entry, dict) or not str(entry.get("api_model") or "").strip():
        raise ValueError(f"{name}: 要写 api_model(端点上的模型 id)")
    spec: dict = {"api_model": str(entry["api_model"]).strip()}
    if entry.get("workers"):
        spec["workers"] = int(entry["workers"])
    # 每模型的生成预算(可选):min_new_tokens 是起始预算(截断后翻倍重试之前),
    # max_new_tokens 是天花板。推理型模型从 16384 起跳能省掉一轮几十分钟的短预算生成。
    for key in ("min_new_tokens", "max_new_tokens"):
        raw = entry.get(key)
        if raw is None or raw == "":
            continue
        if isinstance(raw, bool):  # bool 是 int 的子类,别把 true 当成 1
            raise ValueError(f"{name}: {key} 要写整数")
        try:
            value = int(raw)
        except (TypeError, ValueError):
            raise ValueError(f"{name}: {key} 要写整数,现在是 {raw!r}") from None
        if value <= 0:
            raise ValueError(f"{name}: {key} 要大于 0,现在是 {value}")
        spec[key] = value
    if spec.get("max_new_tokens", 1 << 62) < spec.get("min_new_tokens", 0):
        raise ValueError(f"{name}: max_new_tokens({spec['max_new_tokens']}) 不能小于 "
                         f"min_new_tokens({spec['min_new_tokens']})")
    # 每模型的请求超时(秒)。本地慢模型一次 32k 生成能到十几分钟,300s 的默认值会先把连接掐断。
    raw_timeout = entry.get("timeout")
    if raw_timeout is not None and raw_timeout != "":
        if isinstance(raw_timeout, bool):
            raise ValueError(f"{name}: timeout 要写整数秒")
        try:
            timeout = int(raw_timeout)
        except (TypeError, ValueError):
            raise ValueError(f"{name}: timeout 要写整数秒,现在是 {raw_timeout!r}") from None
        if timeout <= 0:
            raise ValueError(f"{name}: timeout 要大于 0,现在是 {timeout}")
        spec["timeout"] = timeout
    endpoint = str(entry.get("endpoint") or "VLM").strip().upper()
    if endpoint != "VLM":  # VLM 不写 api_base / api_key:load_api_vlm 回落到 VLM_API_BASE / VLM_API_KEY
        if endpoint == "LOCAL":
            # 本地 OpenAI 兼容服务(vLLM / sglang / lmdeploy ...):api_base 必填,key 可空。
            # 优先读 .env.s2 的 LOCAL_API_BASE,其次条目里的 api_base(这样多台机器共用一个 models.json)。
            base = _env("LOCAL_API_BASE", str(entry.get("api_base") or "")).strip()
            if not base:
                raise ValueError(f"{name}: endpoint=LOCAL 要在条目里写 api_base(如 http://127.0.0.1:8000/v1),"
                                 f"或在 .env.s2 里写 LOCAL_API_BASE")
            spec["api_base"] = base
            spec["api_key"] = _env("LOCAL_API_KEY", str(entry.get("api_key") or ""))
            spec["local"] = True
        else:
            spec["api_base"] = _env(f"{endpoint}_API_BASE", str(entry.get("api_base") or ""))
            spec["api_key"] = _env(f"{endpoint}_API_KEY")
        keys = [k.strip() for k in _env(f"{endpoint}_API_KEYS").split(",") if k.strip()]
        if keys:
            spec["api_keys"] = keys
        proxy = _env(f"{endpoint}_PROXY")
        if proxy:
            spec["proxy"] = proxy
    rpm = _env(f"{endpoint}_RPM", str(entry.get("rpm") or ""))
    if rpm:
        spec["rpm"] = int(rpm)
    return spec


def reload_models() -> None:
    """(重新)读 models.json 和 .env.s2,原地更新 API_MODELS / MODELS_ERROR。两个文件都没改过时什么都不做
    (看板每次生成页面都调一次,改了名单不用重启看板)。"""
    global _DOTENV, MODELS_ERROR, _MODELS_STAMP
    # mtime 精度只有几毫秒,同一时刻连改两次时靠文件大小区分
    stamp = tuple((f.stat().st_mtime_ns, f.stat().st_size) if f.exists() else 0 for f in (MODELS_FILE, ENV_FILE))
    if stamp == _MODELS_STAMP:
        return
    _MODELS_STAMP = stamp
    _DOTENV = _read_dotenv()
    models: dict[str, dict] = {}
    error = ""
    try:
        raw = json.loads(MODELS_FILE.read_text(encoding="utf-8")).get("models") or {}
        for name, entry in raw.items():
            if "/" in name or not name.strip():
                raise ValueError(f"模型名 {name!r} 不能为空、不能带 /(它是结果目录名)")
            models[name] = _model_spec(name, entry)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        models, error = {}, f"{MODELS_FILE.name} 读不了:{exc}"
    pick = [m.strip() for m in _env("S2_MODELS").split(",") if m.strip()]
    if pick and models:
        unknown = [m for m in pick if m not in models]
        if unknown:
            error = f"S2_MODELS 里有 {MODELS_FILE.name} 没有的模型:{', '.join(unknown)}(已忽略)"
        models = {m: models[m] for m in pick if m in models}
    API_MODELS.clear()
    API_MODELS.update(models)
    MODELS_ERROR = error


reload_models()

# 推理型模型会把 token 预算花在思维链上，按"直接给答案"定的 64/128 会导致
# content 为空 → unparsed 误判。故所有模型的生成上限都抬到这个下限
# （标签解析本身能从长文里抽答案，见 score.parse_harm_label）。
#
# 下限作用于 API 侧（api_vlm.generate）。取 8192：思考型模型（如 qwen3.8-27b）
# 思维链与正文共用 max_tokens，1024 容易在想完前被截断导致 content 为空。
MIN_MAX_NEW_TOKENS = 8192


def register_api_model(spec: str) -> str:
    """把 '模型id' 或 '别名=模型id' 注册进 API_MODELS，返回结果目录用的模型名。

    别名用于结果落盘路径（eval_result/S2/<task>/<name>/...），故去掉 '/' 避免建出多层目录。
    """
    name, _, api_model = spec.partition("=")
    name, api_model = name.strip(), api_model.strip()
    name = name.replace("/", "_")
    entry = API_MODELS.setdefault(name, {})
    # 只有写了 '别名=模型id' 才覆盖 api_model。此前无条件覆盖，会把预置项里
    # 与名字不同的端点 id 打回成名字本身（gemini-3-flash -> gemini-3-flash-preview
    # 被覆盖成 gemini-3-flash），端点回 503 model_not_found，看着像限流其实是模型不存在。
    if api_model or "api_model" not in entry:
        entry["api_model"] = api_model or name
    return name


# S2 题号 -> 打分器的对应见 data.QUESTION_SCORERS。
GROUNDING_IOU_THRESHOLD = 0.5
# S2 的预测框一律按"原图像素 xyxy"解释（题面要求）；模型若给 0–1 小数框（四个数都 ≤1.5）则按归一化兜底换算。
# 指点输出（score.point_to_pixel）的 0–1000 整数坐标基数：
GROUNDING_NORM_SCALE = 1000.0

# ---------------------------------------------------------------------------
# Judge（填空判分）：走 .env.s2 里的 JUDGE_API_*（兼容旧的 OPENAI_* 变量名）
# ---------------------------------------------------------------------------
def judge_api_key() -> str:
    """judge 的 key（每次现读，看板改了 .env.s2 不用重启）。"""
    return _env("JUDGE_API_KEY") or _env("OPENAI_API_KEY")


JUDGE_API_BASE = _env("JUDGE_API_BASE") or _env("OPENAI_API_BASE", "https://api.openai.com/v1")
JUDGE_API_KEY = judge_api_key()
JUDGE_MODEL = _env("JUDGE_MODEL") or _env("OPENAI_MODEL", "gpt-4o-mini")

# 被测 API 模型的端点（与 judge 端点可以不同；缺省复用 judge 的 JUDGE_API_* 配置）
VLM_API_BASE = _env("VLM_API_BASE") or JUDGE_API_BASE
VLM_API_KEY = _env("VLM_API_KEY") or JUDGE_API_KEY
