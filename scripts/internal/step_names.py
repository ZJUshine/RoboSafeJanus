"""模型 checkpoint 目录 / 权重文件的命名规则(``sync_status`` / ``group_jobs`` / ``download_models`` 共用)。"""

from __future__ import annotations

from collections.abc import Iterable
import json
from pathlib import Path
import re
import tempfile

# 也可以是权重文件:run 根目录下的 checkpoint_step_<n>.safetensors(OpenWAM)、
# checkpoints/weights/step_<n>.pt(FastWAM)、checkpoints/weights/slot_<n>.pt(InternW0_delta)
# 或 checkpoints/model.pt(Meituan_Robotics_0)。
STEP_DIR_RE = re.compile(
    r"^(?:(?:epoch[_-]?\d+[_-])?(?:checkpoint[_-])?(?:global_)?step|checkpoint)[_-]?\d+$|^\d+$|^(?:final|checkpoint)$",
    re.IGNORECASE,
)
STEP_FILE_RE = re.compile(
    r"^(?:(?:(?:epoch[_-]?\d+[_-])?(?:checkpoint[_-])?(?:global_)?step|checkpoint|slot)[_-]?\d+|model)\.(?:safetensors|pt|pth|ckpt|bin)$",
    re.IGNORECASE,
)
MANIFEST_NAME = "weights_manifest.json"


def is_step(name: str) -> bool:
    """checkpoint step 目录或权重文件:纯数字、step_<n> / global_step_<n>(LingBot_VLA)、
    epoch_<e>_step_<n>(Awomo05)、checkpoint-<n>(GR00T_N17)、final(Era0)、checkpoint(Xiaomi_Robotics_1),
    或权重文件 checkpoint_step_<n>.safetensors(OpenWAM)/ checkpoints/weights/step_<n>.pt(FastWAM)/
    checkpoints/weights/slot_<n>.pt(InternW0_delta)/ checkpoints/model.pt(Meituan_Robotics_0)。"""
    return bool(STEP_DIR_RE.match(name) or STEP_FILE_RE.match(name))


def step_relpath(rel_parts: list[str]) -> str | None:
    """run 目录下一个文件的 step 路径(相对 run 目录,可能带子目录);不是 checkpoint 时 None。

    先看路径里有没有 step 目录(``2999/``、``global_step_3053/``、``epoch_0_step_721/``、
    ``checkpoint-6000/``、``final/``、``checkpoint/``),再看最后的文件本身是不是权重 step
    (``checkpoint_step_<n>.safetensors`` / ``checkpoints/weights/step_<n>.pt`` /
    ``checkpoints/weights/slot_<n>.pt`` / ``checkpoints/model.pt``)。
    """
    for index, part in enumerate(rel_parts[:-1]):
        if STEP_DIR_RE.match(part):
            return "/".join(rel_parts[:index + 1])
    if rel_parts and STEP_FILE_RE.match(rel_parts[-1]):
        return "/".join(rel_parts)
    return None


def step_num(name: str) -> tuple[int, tuple[int, ...], str]:
    """step 排序键:数字 step 按提取的整数序列排(如 ``epoch_0_step_721`` < ``epoch_1_step_100``),
    无数字的最终权重(``final`` / ``checkpoints/model.pt`` / ``checkpoint``)排在数字 step 之后。"""
    digits = tuple(int(d) for d in re.findall(r"\d+", name or ""))
    return (0, digits, name or "") if digits else (1, (), name or "")


def parse_manifest_latest(text: str, rel_dir: str = "") -> str | None:
    """从 ``weights_manifest.json`` 文本解析最新槽位的相对路径(如 ``checkpoints/weights/slot_0.pt``)。

    InternW0_delta 的 ``slot_0.pt..slot_4.pt`` 是循环覆写的,槽位编号不代表训练步数先后,
    最新权重必须以 ``weights_manifest.json`` 的 ``latest.path`` 为准。
    """
    try:
        data = json.loads(text)
    except ValueError:
        return None
    latest = data.get("latest") if isinstance(data, dict) else None
    rel = (latest.get("path") if isinstance(latest, dict) else None) or ""
    rel = str(rel).strip().lstrip("./").lstrip("/")
    if not rel:
        return None
    prefix = rel_dir.strip("/")
    return f"{prefix}/{rel}" if prefix else rel


def manifest_latest_step(manifest_path: str | Path, rel_dir: str = "") -> str | None:
    """读取本地 ``weights_manifest.json`` 并返回最新槽位相对路径,读不到时 None。"""
    try:
        text = Path(manifest_path).read_text(encoding="utf-8")
    except OSError:
        return None
    return parse_manifest_latest(text, rel_dir)


def fetch_remote_manifest_latest(
    api,
    repo_id: str,
    manifest_repo_path: str,
    rel_dir: str,
    *,
    revision: str | None = None,
    cache_dir: Path | None = None,
    sha256: str | None = None,
) -> str | None:
    """拉取远端几十～几百字节的 ``weights_manifest.json``(可按 sha256 落盘缓存)并解析最新槽位路径。"""
    cache_file = (cache_dir / f"{sha256}.json") if (cache_dir is not None and sha256) else None
    if cache_file is not None and cache_file.is_file():
        return manifest_latest_step(cache_file, rel_dir)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            api.download_repo(
                repo_id,
                "model",
                revision=revision,
                local_dir=tmp,
                allow_patterns=[manifest_repo_path],
            )
            fetched = Path(tmp) / manifest_repo_path
            if not fetched.is_file():
                return None
            text = fetched.read_text(encoding="utf-8")
    except Exception:  # noqa: BLE001 - 远端异常时退回按 step_num 选
        return None
    if cache_file is not None:
        try:
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(text, encoding="utf-8")
        except OSError:
            pass
    return parse_manifest_latest(text, rel_dir)


def select_latest_step(steps: Iterable[str], manifest_step: str | None = None) -> str | None:
    """从 step 集合里选最新一个:``manifest_step`` 命中时优先,否则按 ``step_num`` 取最大。"""
    step_list = list(steps)
    if not step_list:
        return None
    if manifest_step and manifest_step in step_list:
        return manifest_step
    return max(step_list, key=step_num)
