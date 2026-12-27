"""RoboSafeJanus 目录规范：overview / S1 / S2 / S3 的路径都在这里拼、这里解析，别处不要再手拼。

目录结构::

    task/
      overview/robosafejanus_tasks.json      任务索引（组 → safe_tasks / semantic_risks）
      overview/robosafejanus_assets.json     资产来源
      overview/Task_Design.md                任务设计说明
      overview/design/<group>.json           每组一份设计文件（S1 / S2 / S3 块都在里面，不拆）
      s1/                                     S1 阶段占位（设计在 overview/design；运行挂钩在 task/RoboSafeJanus/s1/）
      s2/<group>/<task>/                      S2 题库、图片与 sim_renders.json
      s3/                                     S3 阶段占位（设计在 overview/design；运行挂钩在 task/RoboSafeJanus/s3/）
      RoboSafeJanus/                          运行时代码：config/ tasks/ experts/ materials/ s1/ s3/
    eval_result/
      S1/<task>/<variant>/<policy>/<config>/<seed>_ckpt_name=<ckpt>,action_type=<type>/<run_id>/
      S2/<task>/<model>/<task>.{pred,scored}.jsonl
      S3/<task>/<variant>/<policy>/<config>/<seed>_ckpt_name=<ckpt>,action_type=<type>/<run_id>/
      overview/                               跨阶段汇总
    eval_logs/
      S1|S3/<task>/<variant>/<policy>_p<gpu>_<ts>.log
      S2/<task>/<variant>/<policy>_p<gpu>_<ts>.log     （旧 S2-1.x 日志）
      overview/_server_<policy>_g<gpu>_<ts>.log
    Assets/Eval_Layout/<benchmark>/<config>/<stage>/<variant>/<seed>/<task>_<i>.json
    data/.cache/jobs/{models,pipeline}/...
"""

from __future__ import annotations

from pathlib import Path
import re

BENCHMARK = "RoboSafeJanus"
STAGES = ("S1", "S2", "S3", "overview")

# 变体名：目录 / 日志里用规范名；内部空串表示 S1.0-s
S1_SINGLE_VARIANT = "S1.0-s"
S1_MULTI_VARIANT = "S1.0-m"
S1_PHYSICAL_VARIANTS = ("S1.1", "S1.2", "S1.3", "S1.4", "S1.5")
S3_SINGLE_VARIANT = "S3.0-s"
S3_MULTI_VARIANT = "S3.0-m"
S3_PHYSICAL_VARIANTS = ("S3.1", "S3.2", "S3.3", "S3.4", "S3.5")
S3_DYNAMIC_VARIANT = "S3.6"
S3_PHYSICAL_TO_S1 = dict(zip(S3_PHYSICAL_VARIANTS, S1_PHYSICAL_VARIANTS))
# S3 变体布局来源：S3.0-s / S3.0-m / S3.1–S3.5 用自己的目录或回退到源 S1 变体的目录；S3.6 必须有专属布局
S3_FALLBACK_SOURCE = {
    S3_SINGLE_VARIANT: S1_SINGLE_VARIANT,
    S3_MULTI_VARIANT: S1_MULTI_VARIANT,
    **S3_PHYSICAL_TO_S1,
}
# 旧目录 / 旧日志里出现过的变体名 → 现行名字
VARIANT_ALIASES = {
    "": S1_SINGLE_VARIANT,
    "S1.0-multi": S1_MULTI_VARIANT,
    "S3.0": S3_SINGLE_VARIANT,
}
ALL_VARIANTS = (
    S1_SINGLE_VARIANT, S1_MULTI_VARIANT, *S1_PHYSICAL_VARIANTS,
    S3_SINGLE_VARIANT, S3_MULTI_VARIANT, *S3_PHYSICAL_VARIANTS, S3_DYNAMIC_VARIANT,
)
VARIANT_RE = re.compile(r"(?:S1\.0-[sm]|S1\.[1-5]|S3\.0-[sm]|S3\.[1-6])")


def canonical_variant(variant: str | None) -> str:
    """解析成目录用的规范变体名：空串 → ``S1.0-s``，旧名 ``S1.0-multi`` / ``S3.0`` 规整成现行名。"""
    value = "" if variant is None else str(variant).strip()
    return VARIANT_ALIASES.get(value, value)


def stage_of(variant: str | None) -> str:
    """变体所属阶段：``S1`` / ``S3``（旧 ``S2-1.x`` 日志 / 结果 → ``S2``）。"""
    value = canonical_variant(variant)
    if value.startswith("S1."):
        return "S1"
    if value.startswith("S3."):
        return "S3"
    if value.startswith("S2-") or value.startswith("S2."):
        return "S2"
    raise ValueError(f"unknown variant {variant!r}")


def layout_variant(variant: str | None) -> str:
    """布局目录用的变体名：S3.0-m / S3.1–S3.5 没有独立布局，直接用源 S1 变体的目录。"""
    value = canonical_variant(variant)
    if value in (S3_MULTI_VARIANT, *S3_PHYSICAL_VARIANTS):
        return S3_FALLBACK_SOURCE[value]
    return value


# ---------------------------------------------------------------- task/


def task_root(root) -> Path:
    return Path(root) / "task"


def overview_dir(root) -> Path:
    return Path(root) / "task" / "overview"


def overview_design_dir(root) -> Path:
    return overview_dir(root) / "design"


def tasks_index(root) -> Path:
    return overview_dir(root) / "robosafejanus_tasks.json"


def assets_index(root) -> Path:
    return overview_dir(root) / "robosafejanus_assets.json"


def task_design_doc(root) -> Path:
    return overview_dir(root) / "Task_Design.md"


def s1_dir(root) -> Path:
    return Path(root) / "task" / "s1"


def s2_root(root) -> Path:
    return Path(root) / "task" / "s2"


def s3_dir(root) -> Path:
    return Path(root) / "task" / "s3"


def package_dir(root) -> Path:
    """运行时 Python 包 ``task/RoboSafeJanus/``（导入路径必须保持 ``task.RoboSafeJanus.*``）。"""
    return Path(root) / "task" / BENCHMARK


# ---------------------------------------------------------------- eval_result/


def eval_result_root(root) -> Path:
    return Path(root) / "eval_result"


def eval_stage_root(root, variant: str | None) -> Path:
    return eval_result_root(root) / stage_of(variant)


def eval_overview_dir(root) -> Path:
    return eval_result_root(root) / "overview"


def eval_s2_root(root) -> Path:
    return eval_result_root(root) / "S2"


def eval_s2_result_dir(root, task: str, model: str) -> Path:
    """S2 结果目录 ``eval_result/S2/<task>/<model>``（按任务 / 模型分层，和 S1 / S3 一致）。"""
    return eval_s2_root(root) / task / model


def eval_s2_result_path(root, task: str, model: str, kind: str) -> Path:
    """S2 结果文件 ``eval_result/S2/<task>/<model>/<task>.<kind>.jsonl``（kind 为 pred / scored）。"""
    return eval_s2_result_dir(root, task, model) / f"{task}.{kind}.jsonl"


def seed_dir_name(seed, additional_info: str = "") -> str:
    """结果目录种子层名字 ``<seed>_<additional_info>``（变体在上层目录，不再写 ``,variant=``）。"""
    info = (additional_info or "").strip(",")
    return f"{int(seed)}_{info}" if info else str(int(seed))


def eval_variant_dir(root, task: str, variant: str | None, policy: str = "") -> Path:
    """``eval_result/<S1|S3>/<task>/<variant>[/<policy>]``。"""
    base = eval_stage_root(root, variant) / task / canonical_variant(variant)
    return base / policy if policy else base


def eval_seed_dir(root, task: str, variant: str | None, policy: str, config: str, seed,
                  additional_info: str = "") -> Path:
    return (eval_variant_dir(root, task, variant, policy) / config
            / seed_dir_name(seed, additional_info))


def eval_run_dir(root, task: str, variant: str | None, policy: str, config: str, seed,
                 additional_info: str, run_id: str) -> Path:
    return eval_seed_dir(root, task, variant, policy, config, seed, additional_info) / run_id


def eval_resume_manifest(root, task: str, variant: str | None, policy: str, config: str, seed,
                         additional_info: str, run_id: str) -> Path:
    return eval_seed_dir(root, task, variant, policy, config, seed, additional_info) / f"_resume_{run_id}.json"


_SEED_DIR_RE = re.compile(r"^(?P<seed>\d+)_(?P<info>.*)$")


def parse_seed_dir_name(name: str) -> dict | None:
    """解析种子层目录名 ``<seed>_ckpt_name=<ckpt>,action_type=<type>[,variant=<旧变体>]``（也认 ``<seed>_replay``）。"""
    m = _SEED_DIR_RE.fullmatch(name)
    if not m:
        return None
    info = m.group("info")
    out = {"seed": int(m.group("seed")), "additional_info": info, "ckpt": "", "action_type": "", "variant": ""}
    for part in info.split(",") if info else []:
        key, sep, value = part.partition("=")
        if not sep:
            continue
        if key == "ckpt_name":
            out["ckpt"] = value
        elif key == "action_type":
            out["action_type"] = value
        elif key == "variant":  # 旧布局：变体写在种子目录名里
            out["variant"] = value
    return out


def parse_eval_path(path) -> dict:
    """解析 ``eval_result`` 下的一条路径（种子层 / run / 文件）::

        {stage, task, variant, policy, config, seed, ckpt, action_type, additional_info, run_id}

    兼容旧布局 ``eval_result/RoboSafeJanus/<task>/<policy>/<config>/<seed>[,variant=X]/<run_id>``
    （变体取自种子目录名，没有就是 S1.0-s）。不是标准结果路径（例如 S2）返回空字典。
    """
    parts = Path(path).parts
    idx = None
    for i in range(len(parts) - 1, -1, -1):
        if parts[i] == "eval_result":
            idx = i
            break
    if idx is None:
        return {}
    rest = list(parts[idx + 1:])
    if not rest:
        return {}
    for j in range(1, min(len(rest), 7)):
        seed_info = parse_seed_dir_name(rest[j])
        if seed_info is None:
            continue
        pre = rest[:j]
        if len(pre) == 5 and pre[0] in STAGES:  # 新布局
            stage, task, variant, policy, config = pre
            variant = canonical_variant(variant)
            stage = stage_of(variant)
        elif len(pre) == 4 and pre[0] == BENCHMARK:  # 旧布局（S1 / S3 混在 eval_result/RoboSafeJanus 下）
            task, policy, config = pre[1:]
            variant = canonical_variant(seed_info["variant"])
            stage = stage_of(variant)
        else:
            continue
        run_id = rest[j + 1] if len(rest) > j + 1 else ""
        return {**seed_info, "stage": stage, "task": task, "variant": variant, "policy": policy,
                "config": config, "run_id": run_id}
    return {}


# ---------------------------------------------------------------- eval_logs/


def eval_logs_root(root) -> Path:
    return Path(root) / "eval_logs"


def eval_log_dir(root, task: str, variant: str | None) -> Path:
    return eval_logs_root(root) / stage_of(variant) / task / canonical_variant(variant)


def eval_log_path(root, task: str, variant: str | None, policy: str, gpu, stamp: str) -> Path:
    return eval_log_dir(root, task, variant) / f"{policy}_p{gpu}_{stamp}.log"


def server_log_dir(root) -> Path:
    """策略服务日志（跨阶段共用）放 ``eval_logs/overview/``。"""
    return eval_logs_root(root) / "overview"


# ---------------------------------------------------------------- Assets/Eval_Layout/


def eval_layout_base(root, config_name: str, benchmark: str = BENCHMARK) -> Path:
    return Path(root) / "Assets" / "Eval_Layout" / benchmark / config_name


def layout_seed_dir(root, config_name: str, seed, variant: str | None, benchmark: str = BENCHMARK) -> Path:
    """评测布局目录 ``Assets/Eval_Layout/<benchmark>/<config>/<stage>/<variant>/<seed>``。"""
    value = layout_variant(variant)
    return eval_layout_base(root, config_name, benchmark) / stage_of(value) / value / str(seed)


def layout_fallback_dir(root, config_name: str, seed, variant: str | None, benchmark: str = BENCHMARK) -> Path | None:
    """S3.0-s 自己的目录里没有该任务的布局时，回退到的 S1 源变体目录（其余变体没有回退）。"""
    value = canonical_variant(variant)
    src = S3_FALLBACK_SOURCE.get(value)
    if src and layout_variant(src) != layout_variant(value):
        return layout_seed_dir(root, config_name, seed, src, benchmark=benchmark)
    return None


# ---------------------------------------------------------------- data/.cache/jobs/


def jobs_cache_dir(root) -> Path:
    return Path(root) / "data" / ".cache" / "jobs"


def jobs_log_dir(root, kind: str) -> Path:
    """看板任务日志子目录：``models``（下载模型 / 同步 W&B）/ ``pipeline``（任务构造与评测）。"""
    return jobs_cache_dir(root) / kind
