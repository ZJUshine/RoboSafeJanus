"""模型 checkpoint 目录 / 权重文件的命名规则(``sync_status`` / ``group_jobs`` 共用)。"""

from __future__ import annotations

import re

# 也可以是权重文件:run 根目录下的 checkpoint_step_<n>.safetensors(OpenWAM)、
# checkpoints/weights/step_<n>.pt(FastWAM)或 checkpoints/model.pt(Meituan_Robotics_0)。
# 和 scripts/download_models_from_modelscope.py 保持一致。
STEP_DIR_RE = re.compile(
    r"^(?:(?:epoch[_-]?\d+[_-])?(?:checkpoint[_-])?(?:global_)?step|checkpoint)[_-]?\d+$|^\d+$|^(?:final|checkpoint)$",
    re.IGNORECASE,
)
STEP_FILE_RE = re.compile(
    r"^(?:(?:(?:epoch[_-]?\d+[_-])?(?:checkpoint[_-])?(?:global_)?step|checkpoint)[_-]?\d+|model)\.(?:safetensors|pt|pth|ckpt|bin)$",
    re.IGNORECASE,
)


def is_step(name: str) -> bool:
    """checkpoint step 目录或权重文件:纯数字、step_<n> / global_step_<n>(LingBot_VLA)、
    epoch_<e>_step_<n>(Awomo05)、checkpoint-<n>(GR00T_N17)、final(Era0)、checkpoint(Xiaomi_Robotics_1),
    或权重文件 checkpoint_step_<n>.safetensors(OpenWAM)/ checkpoints/weights/step_<n>.pt(FastWAM)/
    checkpoints/model.pt(Meituan_Robotics_0)。"""
    return bool(STEP_DIR_RE.match(name) or STEP_FILE_RE.match(name))


def step_relpath(rel_parts: list[str]) -> str | None:
    """run 目录下一个文件的 step 路径(相对 run 目录,可能带子目录);不是 checkpoint 时 None。

    先看路径里有没有 step 目录(``2999/``、``global_step_3053/``、``epoch_0_step_721/``、
    ``checkpoint-6000/``、``final/``、``checkpoint/``),再看最后的文件本身是不是权重 step
    (``checkpoint_step_<n>.safetensors`` / ``checkpoints/weights/step_<n>.pt`` / ``checkpoints/model.pt``)。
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
