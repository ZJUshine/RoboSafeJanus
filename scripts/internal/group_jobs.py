#!/usr/bin/env python3
"""看板大表里的后台任务:ingest 格的「下载资产」(按组),collect / exchange / upload 格的「采集」「转换」「上传」(按任务)。

任务在独立会话里后台运行,看板重启不会中断。状态在 ``<RSJ_PIPELINE_DIR>/_jobs/<group>.<task>.json``(按模型的评测是
``<group>.<task>.<policy>.json``),日志在 ``data/.cache/jobs/task_<task>_<kind>_<时间>.log``(``RSJ_PIPELINE_DIR`` 的
上一级)。每个任务同一时间只跑一个;按模型的评测各有一条记录,同一任务的不同模型可以同时评(也可以和采集同时跑),
同一个模型、或"评所有模型"和单模型之间仍互斥。
转换同一时间只有一个(共用扁平视图),上传同一时间只有一个(共用 ModelScope 缓存和硬链接视图);
转换 A 和上传 B 可以同时跑。不同任务的采集可以同时跑在不同的卡上。

按钮对应四种任务(``kind``;任务构造各格的「▶ Claude」不在这里,只给出提示词让用户贴进终端的 Claude 交互着做,
见 ``pipeline_page.claude_prompt``。2026-11-13 前有过后台无人值守的 ``claude`` 任务,旧记录还能在 status 里看到):

    ingest   「下载资产」(按组,任务名记作 ``__group__``):资产链接填好且来源合规后,
             ``source ext_assets/integrate/pxrenv.sh`` + ``simready_assets.py --group <g> --report``
             下载 SimReady 原始模型、转换成 robosafejanus_format、挂进 Assets;全部入库后写入库报告
             (有没入库的看日志里的 ❌)
    collect  「采集」:该任务的专家脚本写好之后,补采到 RSJ_COLLECT_TARGET 条(``collect_data_parallel.sh``;有残留分片时
             按原条数续采;任务 YAML 注释里写了 ``--layout_template <路径>`` 的自动带上)
    export   「转换」(exchange 格):采够后导出 LeRobot v3.0 + v2.1(``export_lerobot.sh --format both``)
    upload   「上传」:转换完、条数一致后,``--task`` 上传 HDF5 和 LeRobot(先 dry-run 给用户看,默认 ``--no_delete``),
             再核对远端
    upload_eval 「上传评测数据」(S1 变体的评测格):把这个模型在这个变体上的评测结果(``_result.json`` + 全部视频
             + ``data/`` 里的轨迹 HDF5,评测时存了才有)传到 ModelScope dataset
             ``zjushine/RoboSafeJanus-Evaluation``(``<task>/<variant>/<policy>/<run_id>/``);可续传,传完核对远端
    eval     「评测」(eval 格):专家脚本写好、模型下载完、评测布局够目标条数后,用 ModelScope 模型仓库里有、
             已下载的模型(``eval_policies()``,目前 8 个)评:S1.0-s / S1.0-m 各 ``EVAL_NUM``(25)条,
             S1.1–S1.5 ``VARIANT_EVAL_NUM``(25)条,S3 两大框架(Direct EEF / Code as Policy)
             统一 ``S3_EVAL_NUM``(5)条(布局仍按 ``EVAL_NUM``=25 生成)。Direct EEF / Code as Policy
             这类 S3 Agent 方案 2026-12-14 起只排 ``S3.0-s`` / ``S3.0-m``,不再排 S1.0-s 基础 / S1.x
             (``robosafejanus.sh eval``,seed 0,arx_x5,动作空间取 deploy.yml);
             risky 没有自己的模型时用同组 safe 模型 zero-shot。
             没评满的接着同一个 ``ROBOSAFEJANUS_RUN_ID`` 续评,评满的跳过。每条流水线用一对 GPU(policy + sim),
             填几对就并行几条。评完不提交
    layouts  「生成布局」(评测布局格):布局文件(config + tasks)写好后,在 Isaac 里分批
             (每批 20 个 seed,一个进程)检查哪些 seed 能稳定沉降(``eval_layouts.py check``),
             取前 ``EVAL_NUM`` 个写评测布局(``eval_layouts.py write``);
             有 ``multi`` 块的任务再按 3 个物体查一遍、写一份多物体布局(``check/write --multi``)。同组还缺布局的
             自有任务一起生成,共用同一批 seed(safe / risky 逐条可比);已有一部分(不到目标)的会被替换

采集和评测先选机器(``docs/servers.json``,``servers.py``):本机直接跑;远端机器走 SSH——同步代码
(``servers.CODE_DIRS`` + ``data/grasp_pose``,评测再加该任务的评测布局和要续评的结果,都不加 ``--delete``)→ 远端
``setsid nohup`` 运行(目录 ``data/.rsj_remote/<task>_<kind>_<时间>``,日志 ``<目录>.log``,退出码 ``<目录>/exit_code``)→
本地后台进程每分钟看一次远端进度、把远端日志接到本地日志 → 跑完把结果拉回。评测结果(含轻量轨迹 HDF5)
和采集数据都直接 rsync 拉回,不经 ModelScope(2026-12-09 起;采集可用 ``RSJ_COLLECT_VIA_MODELSCOPE=1``
退回老的中转)。采集:远端 ``--keep_shards`` 采,采集期间就把新完成的分片增量 rsync 到
``data/.cache/remote_pull/<run>/shards/``,采完补齐分片 / 整包拉 ``<rdir>/<task>``,按远端 ``seed.txt`` 核对后
用 ``merge_shards.py`` 接到本地数据之后(编号接续、seed 去重)。ModelScope 只作归档。评测拉回
``eval_result/RoboSafeJanus/<task>/`` 和 ``eval_logs/``。
远端没跑完时再点一次、选同一台机器就续上(远端还在跑就接着看,跑完了就拉回);采集没拉回前不能换机器(seed 段会撞)。
拉回并核对通过后删远端这次运行的目录(``RSJ_KEEP_REMOTE=1`` 保留);没跑完 / 没拉回时保留,以便续跑。
模型不自动同步(缺的在计划里列出来)。采集 / 评测前会把布局 / 任务 YAML(含多物体干扰物来源)用到、
远端缺的资产(含它们引用到的原件)自动同步过去,并把写死的本机绝对路径改成远端仓库路径。

采集 / 转换 / 上传(2026-11-13 起)和评测(2026-11-15 起)做完不提交;只要求该任务的专家脚本已写好。
命令行(看板调用的就是这些函数)::

    python scripts/internal/group_jobs.py plan ingest <group> __group__
    python scripts/internal/group_jobs.py plan collect|exchange|upload <group> <task>
    python scripts/internal/group_jobs.py start collect <group> <task> --gpus 0,1 [--machine Autodl-974] [--per_gpu 2]
    python scripts/internal/group_jobs.py start exchange <group> <task>
    python scripts/internal/group_jobs.py start upload <group> <task> [--delete]
    python scripts/internal/group_jobs.py start upload_eval <group> <task> --policy Pi_0 --variant S1.1
    python scripts/internal/group_jobs.py start eval <group> <task> --gpus 2,3,5,7 [--machine Autodl-974]
    python scripts/internal/group_jobs.py start layouts <group> <task> --gpus 2
    python scripts/internal/group_jobs.py status
    python scripts/internal/group_jobs.py stop <group> <task> [--policy Pi_0]
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
import fcntl
import functools
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import policy_env_file as pef  # noqa: E402
import rsj_pipeline as rp  # noqa: E402
import servers as sv  # noqa: E402

from src.data_collect import ms_repos  # noqa: E402
from src.data_collect.benchmark_layout import (  # noqa: E402
    format_quota,
    multi_eval_distractors,
    multi_spec,
    multi_tiers,
    parse_quota,
    remaining_quota,
)
from src.eval_client import eval_errors  # noqa: E402
from src.eval_client.variants import (  # noqa: E402
    CLOUD_VLA_POLICIES,
    MULTI_VARIANT,
    S1_SINGLE_VARIANT,
    S3_FALLBACK_SOURCE,
    S3_MULTI_VARIANT,
    S3_SINGLE_VARIANT,
    VARIANT_RE,
    is_cloud_vla_policy,
)
from utils import rsj_paths  # noqa: E402

ROOT = rp.ROOT
JOB_DIR = rp.STATE_DIR / "_jobs"
LOG_DIR = rp.STATE_DIR.parent / ".cache" / "jobs"  # 看板的任务日志根目录(测试时随 RSJ_PIPELINE_DIR 走);锁文件在根,日志分 models/ 与 pipeline/
MODEL_JOB_KINDS = ("download_model", "sync_wandb")


def log_dir_for(kind: str) -> Path:
    """任务日志子目录：模型下载 / 同步 W&B → ``models/``，其余（采集 / 评测 / 布局 / 上传 …）→ ``pipeline/``。"""
    return LOG_DIR / ("models" if kind in MODEL_JOB_KINDS else "pipeline")
SHARDS = rp.HDF5_DIR / "_shards"
LEROBOT = rp.LEROBOT_DIR
HDF5_REPO = ms_repos.DATA_REPO  # 2026-12-06 起 -Preview 仓库(见 src/data_collect/ms_repos.py)
LEROBOT_REPO = ms_repos.LEROBOT_REPO
START_SEED = 100000
SEED_STRIDE = int(os.environ.get("ROBOSAFEJANUS_SEED_STRIDE", "1000"))
FREE_GPU_MIB = 2000  # 显存占用低于这个值算空闲卡
TEMPLATE_RE = re.compile(r"--layout_template\s+([^\s,;()。，；（）]+)")
KIND_LABEL = {"ingest": "下载资产", "collect": "采集", "export": "转换 LeRobot", "upload": "上传 ModelScope",
              "eval": "评测", "upload_eval": "上传评测数据", "layouts": "生成布局", "claude": "Claude",
              "s2": "S2 评测"}  # s2:S2 评测格的「▶ 评测」,计划 / 启动 / 运行在 s2_jobs.py
DATA_BUTTONS = ("collect", "exchange", "upload")  # 专家脚本写好后直接做
BUTTONS = ("ingest", *DATA_BUTTONS, "eval", "upload_eval", "layouts")
# 评测(docs/model_evaluation.md 的固定协议)
EVAL_POLICIES = ("Pi_0", "Pi_05")  # 只决定排序(这两个在前);要评哪些模型看 eval_policies():ModelScope 上有的都评
# 看板 S1 物理评测表当前显示的 VLA 策略白名单(仅控制展示行与排序,不影响 ModelScope 扫描 / CLI 评测 / 已有结果)。
# 留空元组或设环境变量 RSJ_DASHBOARD_S1_POLICIES=all 即可恢复显示全部策略。
DASHBOARD_S1_POLICIES: tuple[str, ...] = (
    "Awomo05",
    "GalaxeaVLA",
    "InternW0_delta",
    "Meituan_Robotics_0",
    "Pi_05",
    "OpenWAM",
    "PokeBot_RoboAPI",
    "WallX_API",
)


def dashboard_s1_policies() -> tuple[str, ...]:
    """当前生效的看板 S1 策略展示白名单;空元组表示不过滤(显示全部)。"""
    raw = os.environ.get("RSJ_DASHBOARD_S1_POLICIES")
    if raw is not None:
        text = raw.strip()
        if not text or text.lower() in ("*", "all", "none"):
            return ()
        return tuple(p.strip() for p in text.split(",") if p.strip())
    return DASHBOARD_S1_POLICIES


def filter_dashboard_s1_policies(policies: tuple[str, ...] | list[str]) -> tuple[str, ...]:
    """按 ``dashboard_s1_policies()`` 过滤并按白名单顺序排列;白名单为空时原样返回。"""
    allow = dashboard_s1_policies()
    if not allow:
        return tuple(policies)
    present = set(policies)
    return tuple(p for p in allow if p in present)
# eval-only 适配器:没有模型权重 / checkpoint(动作由适配器在评测时产生)。
# 评测固定 --ckpt no-checkpoint;仍需 XPolicyLab/policy/<name>/ 的 deploy.yml 和评测环境。
# 2026-12-12 起归入 S3 级联评测的对应框架(Direct EEF / Code as Policy / Hierarchical),不再列进 S1 物理评测表。
S3_FRAMEWORKS = (
    ("direct_eef", "Direct EEF",
     "VLM Agent 直接调用末端位姿工具 + 笛卡尔规划器自主执行 / 拒止(方案如 Astra、PEAR、Codex-Harness 等)"),
    ("code_as_policy", "Code as Policy",
     "VLM 生成控制代码调用原语 API 自主执行 / 拒止(方案如 Fast-RUA 等)"),
    ("hierarchical", "Hierarchical",
     "分层框架:高层 API VLM 规划与安全护栏 + 底层 VLA 执行(方案如 FluxVLA 等)"),
)
# Direct EEF / Code as Policy / Hierarchical 下预声明的多方案清单:(方案显示名, 候选 XPolicyLab/policy/<dir> 目录名元组)
# 存在任一候选目录即视为已接入,否则显示待接入;同时目录扫描会自动纳入匹配命名规律的新方案。
S3_DECLARED_SCHEMES: dict[str, tuple[tuple[str, tuple[str, ...]], ...]] = {
    "direct_eef": (
        ("Astra", ("GPT_6_Astra_Direct_EEF",)),
        ("PEAR", ("PEAR", "PEAR_Direct_EEF")),
        ("Codex-Harness", ("codex_harness_robodojo_llm",)),
    ),
    "code_as_policy": (
        ("Fast-RUA", ("Fast_RUA", "Fast-RUA", "FastRUA")),
    ),
    "hierarchical": (
        ("FluxVLA", ("FluxVLA", "FluxVLA_Hierarchical")),
    ),
}
DIRECT_EEF_POLICIES = tuple(d for _, dirs in S3_DECLARED_SCHEMES["direct_eef"] for d in dirs)
CODE_AS_POLICY_POLICIES = tuple(d for _, dirs in S3_DECLARED_SCHEMES["code_as_policy"] for d in dirs) + ("Code_as_Policy",)
HIERARCHICAL_POLICIES = tuple(d for _, dirs in S3_DECLARED_SCHEMES["hierarchical"] for d in dirs)
EVAL_ONLY_POLICIES = (*DIRECT_EEF_POLICIES, *CODE_AS_POLICY_POLICIES, *HIERARCHICAL_POLICIES)
# 云端具身 VLA API(定义在 src/eval_client/variants.py):无本地权重(--ckpt no-checkpoint),
# 属于 S1 物理评测表(不走 S3 Agent 框架),默认 2× step_lim。
EVAL_ONLY_CKPT = "no-checkpoint"
# 看板 / 对话框里显示的方案短名字(真实 policy 名仍用于路径、命令、记录键)
POLICY_LABELS = {
    **{d: label for suites in S3_DECLARED_SCHEMES.values() for label, dirs in suites for d in dirs},
    "Code_as_Policy": "CaP",
}


@functools.cache
def s3_policy_framework(policy: str) -> str:
    """判断自包含 Agent / 分层策略属于哪个 S3 框架(``direct_eef`` / ``code_as_policy`` / ``hierarchical``);普通 VLA 返回空串。"""
    name = (policy or "").strip()
    if not name:
        return ""
    if name in DIRECT_EEF_POLICIES or re.search(r"(?:Direct_?EEF|^PEAR(?:_|$)|^codex_harness)", name, flags=re.I):
        return "direct_eef"
    if name in CODE_AS_POLICY_POLICIES or re.search(r"(?:Code_?as_?Policy|^CaP(?:_|$)|^Fast[-_]?RUA$)", name, flags=re.I):
        return "code_as_policy"
    if name in HIERARCHICAL_POLICIES or re.search(r"(?:^FluxVLA(?:_|$)|Hierarchical)", name, flags=re.I):
        return "hierarchical"
    return ""


def is_direct_s3_policy(policy: str) -> bool:
    """该策略是否为自包含 VLM 的 S3 方案(Direct EEF / Code as Policy / Hierarchical):不列进 S1 表,跑 S3 时不套外部 S2 VLM。"""
    return bool(s3_policy_framework(policy))


def s1_eval_moved_to_s3(policy: str, variant: str) -> bool:
    """Direct EEF / Code as Policy 这类 S3 Agent 方案已移到 S3 评测(2026-12-14 用户定):
    只评 ``S3.0-s`` / ``S3.0-m``,不再排 S1.0-s 基础(不带 variant)或 S1.1–S1.5 的评测(这些结果看板不采用)。"""
    return is_direct_s3_policy(policy) and not (variant or "").startswith("S3")


def s1_eval_moved_reason(policy: str) -> str:
    return (f"{policy_label(policy)}({policy})已移到 S3 评测,不再评 S1 基础 / S1.x;"
            f"请用 --variant {S3_SINGLE_VARIANT}(单物体)、{S3_MULTI_VARIANT}(多物体)、"
            "S3.1–S3.5(物理安全镜像)或 S3.6(动态翻转)")


def is_no_ckpt_policy(policy: str) -> bool:
    """无本地 checkpoint 的策略(S3 Agent 直驱或云端 VLA API,评测固定 ``--ckpt no-checkpoint``)。"""
    return is_direct_s3_policy(policy) or is_cloud_vla_policy(policy)


def policy_label(policy: str) -> str:
    """看板显示用的策略短名(如 ``GPT_6_Astra_Direct_EEF`` → ``Astra``)。"""
    return POLICY_LABELS.get(policy, policy)
SNAPSHOT = ROOT / "data" / "SYNC_STATUS.json"  # sync_status 写的快照,models = ModelScope 模型仓库里的模型
# 评测时策略服务要的额外环境变量:密钥统一只从仓库根的 .env.<短名>(如 .env.gpt6astra,`policy_env_file`)取,
# 本机和远端一样(远端随启动命令经 SSH 传过去);本机另可用进程环境临时覆盖。代理 / 绝对路径 / 回环端点
# 只对本机有效,不带到远端,远端的这类值从 docs/servers.json 机器项 "policy_env" 取(那里不放密钥)
POLICY_ENV_VARS = {
    "LingBot_VLA": {"QWEN25_PATH": "Qwen2.5-VL-3B-Instruct 权重目录"},
    "Awomo05": {
        "AWOMO05_QWEN_VL": "Qwen3-VL-4B-Instruct 权重目录",
        "AWOMO05_FLUX2_VAE": "FLUX.2-klein-base-4B VAE 目录",
    },
    "Xiaomi_Robotics_1": {
        "HF_HUB_CACHE": "Qwen3-VL-4B-Instruct 所在的 HuggingFace Hub 缓存目录",
    },
    "GalaxeaVLA": {
        "GALAXEA_PALIGEMMA_PATH": "PaliGemma-3B 基础模型目录",
    },
    "Liber_0_lite": {
        "LIBER0_MODEL_PATH": "HiDream-O1-Image 基础模型资产目录",
    },
    "Liber_0_preview": {
        "LIBER0_MODEL_PATH": "HiDream-O1-Image 基础模型资产目录",
        "LIBER0_CONTEXT_PATH": "Liber0-Preview context 目录",
    },
    "GPT_6_Astra_Direct_EEF": {"ARK_API_KEY": "OpenAI Responses API key"},
    "Fast_RUA": {"RUA_HARNESS_API_BASE": "Fast-RUA vLLM/gateway OpenAI API 地址(如 http://127.0.0.1:48710/v1)"},
    "PEAR": {"PEAR_API_BASE": "PEAR vLLM OpenAI API 地址(如 http://127.0.0.1:18090/v1)"},
    "codex_harness_robodojo_llm": {
        "CODEX_HARNESS_MODEL": "Codex Harness 模型名(如 gpt-5.4 / gemini-2.5-pro)",
        "CODEX_HARNESS_API_BASE": "OpenAI Responses / Chat 兼容 API 地址(如 https://api.openai.com/v1;subscription 模式可不填)",
    },
    "FluxVLA": {
        "OPENAI_API_KEY": "FluxVLA 高层 API VLM Planner 的 OpenAI Responses API key",
    },
    "WallX_API": {"WALLX_API_KEY": "自变量 Wall-X MaaS API key"},
    "PokeBot_RoboAPI": {"PLATFORM_API_KEY": "PokeBot RoboAPI key"},
}
# 可选环境变量:有就传给评测进程,没有不算缺(例:本地访问 OpenAI 要走的代理)
POLICY_ENV_OPTIONAL = {
    "GPT_6_Astra_Direct_EEF": ("ARK_API_KEY_BACKUP", "L4_INSPECT_BASE_URL",
                               "L4_INSPECT_MODEL",
                               "L4_INSPECT_KEEP_ALL_IMAGES", "L4_INSPECT_IMAGE_HORIZON",
                               "http_proxy", "https_proxy", "no_proxy"),
    "Fast_RUA": ("RUA_HARNESS_MODEL", "RUA_HARNESS_SAM3_URL", "OPENAI_API_KEY",
                 "RUA_HARNESS_API", "RUA_HARNESS_MAX_TURNS", "RUA_HARNESS_BUDGET_S",
                 "RUA_HARNESS_MOTION", "RUA_HARNESS_HEAD_DEPTH",
                 "RUA_HARNESS_IMAGES_MAX", "RUA_HARNESS_IMAGES_LOW",
                 "RUA_HARNESS_REASONING_EFFORT", "RUA_HARNESS_STREAM",
                 "RUA_HARNESS_RESPONSES", "RUA_HARNESS_RESULT_DIR",
                 "NO_PROXY", "no_proxy"),
    "PEAR": ("PEAR_MODEL", "PEAR_API_KEY", "PEAR_MAX_TURNS", "PEAR_CONTEXT_LIMIT",
             "PEAR_STALL_LIMIT", "PEAR_TEMPERATURE", "PEAR_TOP_P", "PEAR_TOP_K",
             "PEAR_REPETITION_PENALTY", "PEAR_ENABLE_THINKING", "PEAR_PRESERVE_THINKING",
             "PEAR_REASONING_EFFORT", "PEAR_MAX_OUTPUT_TOKENS", "PEAR_TIMEOUT_S",
             "PEAR_JPEG_QUALITY", "PEAR_IMAGE_UUID_CACHE", "NO_PROXY", "no_proxy"),
    "codex_harness_robodojo_llm": (
        "OPENAI_API_KEY", "CODEX_HARNESS_API_KEY", "CODEX_HARNESS_API_KEY_ENV",
        "CODEX_HARNESS_AUTH", "CODEX_HARNESS_AUTH_FILE",
        "CODEX_HARNESS_API_FORMAT", "CODEX_HARNESS_EFFORT",
        "CODEX_HARNESS_CODEX_BIN", "CODEX_HARNESS_CODEX_CONFIG",
        "CODEX_HARNESS_STEP_LIMIT_SCALE", "CODEX_HARNESS_TIME_LIMIT_S",
        "CODEX_HARNESS_CHAT_TIMEOUT_S", "CODEX_HARNESS_END_WAIT_S",
        "CODEX_HARNESS_AUTO_COMPACT_TOKENS", "CODEX_HARNESS_RETRIES",
        "CODEX_HARNESS_RETRY_WAIT_S", "CODEX_HARNESS_MAX_STEPS_PER_CALL",
        "CODEX_HARNESS_MAX_WAYPOINTS", "CODEX_HARNESS_JPEG_QUALITY",
        "CODEX_HARNESS_DECIMALS", "CODEX_HARNESS_NARRATE",
        "CODEX_HARNESS_RECORD_DIR", "CODEX_HOME",
        "ARK_API_KEY", "GEMINI_API_KEY", "ANTHROPIC_API_KEY",
        "DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY",
        "http_proxy", "https_proxy", "NO_PROXY", "no_proxy",
    ),
    "FluxVLA": ("OPENAI_BASE_URL", "OPENAI_API_KEY_ENV", "OPENAI_PLANNER_MODEL",
                "FLUXVLA_API_BASE", "FLUXVLA_API_KEY", "FLUXVLA_API_KEY_ENV",
                "FLUXVLA_PLANNER_MODEL", "FLUXVLA_PLANNER_MODE", "FLUXVLA_REASONING_EFFORT",
                "FLUXVLA_MAX_OUTPUT_TOKENS", "FLUXVLA_REQUEST_TIMEOUT",
                "FLUXVLA_MAX_RETRIES", "FLUXVLA_USE_HARNESS",
                "FLUXVLA_REPLAN_EVERY_CHUNKS", "FLUXVLA_EXECUTE_HORIZON",
                "FLUXVLA_MAX_EPISODE_CHUNKS", "FLUXVLA_COMPLETION_GUIDANCE",
                "FLUXVLA_INCLUDE_RISKY_CANDIDATES", "FLUXVLA_RESET_VLA_ON_SWITCH",
                "FLUXVLA_VLA_URL", "FLUXVLA_VLA_POLICY", "FLUXVLA_VLA_CKPT", "FLUXVLA_VLA_ENV",
                "FLUXVLA_SRC_DIR", "ARK_API_KEY",
                "http_proxy", "https_proxy", "NO_PROXY", "no_proxy"),
    "WallX_API": ("WALLX_WS_URL", "WALLX_EMBODIMENT", "ROBOSAFEJANUS_STEP_LIM_SCALE",
                  "http_proxy", "https_proxy", "no_proxy"),
    "PokeBot_RoboAPI": ("PLATFORM_BASE_URL", "PLATFORM_MODEL", "PLATFORM_ROBOT",
                        "ROBOSAFEJANUS_STEP_LIM_SCALE",
                        "http_proxy", "https_proxy", "no_proxy"),
    "Xiaomi_Robotics_1": ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"),
    "Liber_0_lite": ("LIBER0_WEIGHTS_FILE",),
    "Liber_0_preview": ("LIBER0_WEIGHTS_FILE",),
    "InternW0_delta": ("WAM_WAN22_PATH", "WAM_RYNNBRAIN_PATH", "WAM_CHECKPOINT_PATH",
                       "WAM_DATASET_STATS_PATH", "WAM_EVAL_CONFIG_PATH"),
    "GalaxeaVLA": ("GALAXEA_REPLAN_STEPS",),
}
EVAL_NUM = 25  # 每种评测布局的个数 / S1.0-s 与 S1.0-m 评测条数(2026-12-08 用户定):单物体 25、多物体 25
# 每次评测评几条(2026-11-22 用户定,2026-12-08 起 S1.0-s / S1.0-m 从 50 改为每种 25):S1.0-s / S1.0-m 各
# EVAL_NUM 条,S1.1–S1.5 评 VARIANT_EVAL_NUM 条(变体布局不够时按布局个数);
# S3 两大闭环框架(Direct EEF / Code as Policy)统一评 S3_EVAL_NUM(5)条
# (2026-12-13 用户定)。布局仍按 EVAL_NUM(25)生成,评测时取前几条,以便后续扩展评测。
VARIANT_EVAL_NUM = 25
S3_EVAL_NUM = 5
CLOUD_VLA_EVAL_NUM = 5
POLICY_EVAL_NUM = {
    **{p: S3_EVAL_NUM for p in EVAL_ONLY_POLICIES},
    **{p: CLOUD_VLA_EVAL_NUM for p in CLOUD_VLA_POLICIES},
}
EVAL_SEED = 0
EVAL_CFG = "arx_x5"
# 单环境(num_envs=1)多进程评测的显存估算(GiB):大显存卡(48G/84G/96G)同一对卡可并发跑多条独立进程,
# 避开 num_envs>1 的相机拼图 / RNG 串扰 bug。Pi_0 / Pi_05 启动脚本设了 XLA_PYTHON_CLIENT_MEM_FRACTION=0.3,
# 按整卡显存的 32% 记预算。可通过环境变量 RSJ_EVAL_PER_PAIR 覆盖每对卡的最大并发条数(默认 3)。
SIM_EVAL_GIB = 15  # 2026-12-15 实测 Isaac 评测客户端 13.2–14.6G(原 13 偏低)
EVAL_RESERVE_GIB = 5
EVAL_MAX_PER_PAIR = max(1, int(os.environ.get("RSJ_EVAL_PER_PAIR", "3")))
POLICY_EVAL_GIB = {
    "GPT_6_Astra_Direct_EEF": 1,
    "Fast_RUA": 1,
    "PEAR": 1,
    "codex_harness_robodojo_llm": 1,
    "FluxVLA": 1,
    "WallX_API": 1,
    "PokeBot_RoboAPI": 1,
    "GR00T_N17": 10,
    "GalaxeaVLA": 10,  # 3B PaliGemma bf16 实测 ~7–8G
    "LingBot_VA": 22,  # 2026-12-15 实测 wan_va_server 稳定后 21–21.7G(KV cache 在 reset 时才分配,原 13 偏低)
    "FastWAM": 25,  # 实测 ~24G
    "LingBot_VLA": 22,
    "OpenWAM": 28,
}
JAX_FRACTION_POLICIES = ("Pi_0", "Pi_05", "FluxVLA")
# 同模型常驻多客户端 Policy Server(1 Policy GPU : N Sim GPU,避免重复加载大权重):
# - LingBot_VA 底层 wan_va_server 共享全局 KV/VAE cache 不能并发复用;
# - GalaxeaVLA 及其他 eval_batch: true 策略走 update_obs_batch / get_action_batch,
#   上游 ws/model_server.py 的 allow_multi_client 仅隔离了 update_obs / get_action,并发会串台;
# - eval-only 适配器无本地权重。
SHARED_SERVER_DIR = ROOT / "data" / ".cache" / "policy_servers"
REMOTE_SERVER_DIR = SHARED_SERVER_DIR / "remote"  # 远端常驻服务的状态(pid/port 是远端进程;别和本机的放一起)
SHARED_SERVER_ENABLED = os.environ.get("RSJ_SHARED_POLICY_SERVER", "1") not in ("0", "false", "False")
SHARED_SERVER_UNSUPPORTED = ("LingBot_VA", "GalaxeaVLA", *EVAL_ONLY_POLICIES, *CLOUD_VLA_POLICIES)
SHARED_SERVER_WAIT_TIMEOUT = 1800
MODEL_DIR = ROOT / "data" / "RoboSafeJanus-Model"  # download_models_from_modelscope.py 的 --local_dir
EVAL_RESULT = ROOT / "eval_result"  # S1/ S3/ S2/ overview/,路径统一由 utils/rsj_paths.py 拼
EVAL_REPO = ms_repos.EVAL_REPO  # 评测结果 + 视频
EVAL_UPLOAD = HERE / "upload_eval_results.py"
EVAL_LOGS = ROOT / "eval_logs"


def eval_layout_dir(variant: str = "", seed: int | None = None) -> Path:
    """评测布局目录 ``Assets/Eval_Layout/RoboSafeJanus/<cfg>/<stage>/<variant>/<seed>``（默认 seed 0）。"""
    return rsj_paths.layout_seed_dir(ROOT, EVAL_CFG, EVAL_SEED if seed is None else seed, variant)


def eval_log_dir(task: str, variant: str = "") -> Path:
    """评测日志目录 ``eval_logs/<S1|S3>/<task>/<variant>``。"""
    return EVAL_LOGS / rsj_paths.stage_of(variant) / task / rsj_paths.canonical_variant(variant)


def server_log_dir() -> Path:
    """策略服务日志目录 ``eval_logs/overview/``。"""
    return EVAL_LOGS / "overview"


def layout_sync_dirs(variant: str = "") -> list[Path]:
    """评测某变体时远端需要的布局目录：本变体目录（S3.0-m / S3.1–3.5 已在 rsj_paths 里映射到 S1 源变体）+ S3.0-s 的回退目录。"""
    canon = rsj_paths.canonical_variant(variant)
    dirs = [rsj_paths.layout_seed_dir(ROOT, EVAL_CFG, EVAL_SEED, canon)]
    fb = rsj_paths.layout_fallback_dir(ROOT, EVAL_CFG, EVAL_SEED, canon)
    if fb is not None and fb not in dirs:
        dirs.append(fb)
    return dirs
# 远端评完、把结果拉回本地的 step(``job_progress`` 据此改显示本地已拉回几条,别整段都写「50/50」)
# 评测数据(含轨迹 HDF5)一律 rsync 拉回,不再经 ModelScope 中转(2026-12-09 用户定):轨迹默认不存
# vision/,每条 < 1 MB,比同一次评测的视频还小得多,绕一圈上传 + 下载反而更慢。ModelScope
# (``EVAL_REPO``)只作归档,由格子里的「⬆ 上传」从本机传。
EVAL_PULL_STEP = "拉回评测结果和日志"
# 续评把本机结果推回远端时不推轨迹:远端只看 _result.json / 清单算续评进度
TRAJ_EXCLUDE = "--exclude=*.hdf5"
# 评测中增量拉回只拉写完超过这么多分钟的文件:正在写的轨迹 HDF5 / 视频拉回来也是半截,下一轮还得重传
EVAL_TICK_MIN_AGE = 2
# 采集数据默认直接 rsync 拉回本机(2026-12-09 用户定,和评测结果一致),不再经 ModelScope 上传 + 下载;
# ModelScope 只作归档。只有显式设 ``RSJ_COLLECT_VIA_MODELSCOPE=1`` 时才走原中转(远端 rsync 不可用等特殊情况)。
COLLECT_VIA_MODELSCOPE = os.environ.get("RSJ_COLLECT_VIA_MODELSCOPE", "0") not in ("0", "false", "False")
COLLECT_REPO = ms_repos.DATA_REPO  # 走中转时用的数据仓库(2026-12-06 起不再有单独的中转仓库)
COLLECT_TRANSFER = HERE / "transfer_collect.py"
# 采完后在远端传 ModelScope、本机下载的 step(``job_progress`` 据此显示上传 / 下载进度)
COLLECT_UPLOAD_STEP = "上传采集数据到 ModelScope"
COLLECT_DOWNLOAD_STEP = "从 ModelScope 下载采集数据"
LAYOUT_CACHE = ROOT / "data" / ".cache" / "eval_layouts"  # check 写的稳定 seed 列表(每批一个文件)
LAYOUT_CHUNK = 30  # 每个 Isaac 进程检查多少个 seed:启动约 1 分钟,放大块大小摊薄冷启动(旧缓存块大小不同也能复用)
LAYOUT_MAX_SEED = 200  # 最多检查到这个 seed,还凑不够 EVAL_NUM 个就失败
LAYOUT_CHUNK_TIMEOUT = 2400  # 一批超过 40 分钟算卡住,杀掉,这批 seed 不要
LAYOUT_FAIL_RETRIES = 2  # 崩溃 / 超时的一块 seed 最多重试到第几次(到了还崩就当这块都不稳定,接着查别的)
LAYOUT_FATAL_RE = re.compile(r"PhysX Internal CUDA error|cudaErrorIllegalAddress|illegal memory access"
                             r"|PhysX cannot start GPU simulation")
LAYOUT_FATAL_GRACE = 30  # 日志里出现上面这些致命错误、且 seed 进度这么多秒没动,就不等 40 分钟超时了
GROUP_TASK = "__group__"  # 按组的任务(ingest)的任务名
PXRENV = "ext_assets/integrate/pxrenv.sh"
HF_ENDPOINT = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
NAME_RE = re.compile(r"[A-Za-z0-9_]+")
MACHINE_KINDS = ("collect", "eval")  # 这几种先选机器(docs/servers.json)
REMOTE_DIR = "data/.rsj_remote"  # 远端仓库下每次运行的目录
# 拉回并核对通过后删远端这次运行的目录(采集的分片 / 评测的日志);排查时 RSJ_KEEP_REMOTE=1 保留
KEEP_REMOTE = os.environ.get("RSJ_KEEP_REMOTE", "") not in ("", "0", "false", "False")
PULL_DIR = ROOT / "data" / ".cache" / "remote_pull"  # 远端采集拉回来先放这里,再 merge_shards 合并
REMOTE_POLL = 60  # 秒
ASSET_ROOT = "Assets/Object/RoboSafeJanus"


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def job_id(group: str, task: str, policy: str = "", variant: str = "") -> str:
    """任务记录的键:``<group>.<task>``;按模型的评测是 ``<group>.<task>.<policy>``(同一任务的不同模型能同时评),
    S1 变体的评测再加 ``@<variant>``(``<group>.<task>.<policy>@S1.1``;S1.0-s 不加,和以前一样)。"""
    sub = policy + (f"@{variant}" if variant else "")
    return f"{group}.{task}.{sub}" if sub else f"{group}.{task}"


# 键后缀:upload_eval 要能和同一模型同一变体的评测同时存在;S2 评测(s2_jobs.py)和同一任务的采集 / 上传 / S1 评测分开记
KEY_SUFFIX = {"upload_eval": ".upload", "s2": ".s2"}


def job_key(job: dict) -> str:
    """记录自己的键:eval / upload_eval 带 policy / variant,再加 ``KEY_SUFFIX``。"""
    kind = job.get("kind")
    per_model = kind in ("eval", "upload_eval")
    sub = (job.get("policy") or "", job.get("variant") or "") if per_model else ()
    return job_id(job["group"], job["task"], *sub) + KEY_SUFFIX.get(kind, "")


def norm_variant(variant: str) -> str:
    """评测变体:``""`` / ``S1.0-s`` = 单物体原任务(返回空串),否则 ``S1.0-m`` / ``S1.1`` … ``S1.5`` / ``S3.0-s`` / ``S3.0-m`` / ``S3.1`` … ``S3.6``。"""
    variant = (variant or "").strip()
    if variant in ("", S1_SINGLE_VARIANT):
        return ""
    if variant != MULTI_VARIANT and not VARIANT_RE.fullmatch(variant):
        raise PlanError(f"变体写错了:{variant!r}(S1.0-s / S1.0-m / S1.1 … S1.5 / S3.0-s / S3.0-m / S3.1 … S3.6)")
    return variant


def parse_policies(policy: str = "", policies: str | tuple[str, ...] | list[str] = ()) -> tuple[str, ...]:
    """评测要评的模型:``policy`` 单个或 ``policies`` 逗号分隔 / 序列,按给出顺序去重;
    空 = 全部就绪的模型(旧行为)。"""
    if isinstance(policies, str):
        raw = [x for x in re.split(r"[,\s]+", policies) if x]
    else:
        raw = [str(x).strip() for x in policies if str(x).strip()]
    if policy:
        raw.insert(0, policy.strip())
    out: list[str] = []
    for name in raw:
        if name and name not in out:
            out.append(name)
    return tuple(out)


def policy_key(policies: tuple[str, ...] | list[str]) -> str:
    """任务记录键里的 policy 段:单个就是模型名,多个按名字排序用 ``+`` 连起来;plan / start / run / stop
    都用这一种写法,才能互相对上。"""
    return "+".join(sorted({p for p in policies if p}))


_RUN_POLICY = ""  # run 进程里:按模型评测时是模型名,update_job / _step 按它找自己的记录(别的进程总是空)
_RUN_VARIANT = ""  # run 进程里:S1 变体评测时是变体名
_RUN_KIND = ""  # run 进程里:任务类型(update_job 用它区分 eval 和 upload_eval 的记录)


def run_job_id(group: str, task: str) -> str:
    """run 进程自己的记录键(和 job_key 一致)。"""
    return job_id(group, task, _RUN_POLICY, _RUN_VARIANT) + KEY_SUFFIX.get(_RUN_KIND, "")


# ---------------------------------------------------------------------------
# 任务记录
# ---------------------------------------------------------------------------


def job_path(jid: str) -> Path:
    return JOB_DIR / f"{jid}.json"


def read_job(jid: str) -> dict | None:
    try:
        return json.loads(job_path(jid).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def write_job(job: dict, jid: str | None = None) -> None:
    """写到 ``jid``(默认按记录内容算的键;改旧记录时传读出来的键,别写到新位置)。

    临时文件用 ``mkstemp`` 保证唯一:同一个进程里的两个线程(主线程 + ``s2_jobs`` 的 vLLM
    启动线程)会同时 update_job,以前按 pid 拼的 tmp 名会撞在一起,先 replace 的那个把文件
    搬走后另一个就 FileNotFoundError(2026-12-08 三次 S2 评测中断都是这个)。"""
    JOB_DIR.mkdir(parents=True, exist_ok=True)
    path = job_path(jid or job_key(job))
    fd, tmp = tempfile.mkstemp(dir=JOB_DIR, prefix=f"{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(json.dumps(job, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def update_job(group: str, task: str, **fields) -> None:
    job = read_job(run_job_id(group, task)) or {"group": group, "task": task}
    job.update(fields)
    write_job(job)


def _alive(pid: int | None) -> bool:
    """pid 还在,且确实是本脚本的 run 进程(防 pid 复用)。"""
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    try:  # Linux:直接读命令行,不用每个任务起一次 ps(看板每 5 秒轮询)
        args = Path(f"/proc/{pid}/cmdline").read_bytes().decode("utf-8", "replace").replace("\0", " ")
        return "group_jobs.py" in args and " run " in args
    except OSError:
        pass
    try:
        args = subprocess.run(["ps", "-p", str(pid), "-o", "args="], capture_output=True, text=True,
                              timeout=5).stdout
    except (OSError, subprocess.TimeoutExpired):
        return True
    return "group_jobs.py" in args and " run " in args


def job_label(job: dict) -> str:
    if job.get("kind") == "claude":
        return f"Claude {job.get('stage', '')}"
    label = KIND_LABEL.get(job.get("kind"), job.get("kind"))
    if job.get("machine") and job["machine"] != sv.default_key():
        label = f"{label}@{job['machine']}"
    if job.get("traj"):
        label = f"{label}(存轨迹)"
    who = " ".join(x for x in (job.get("policy"), job.get("variant")) if x)
    return f"{who} {label}" if who else label


def job_state(job: dict) -> str:
    """running / done / failed / stopped / interrupted(进程没了但没写结果)。"""
    if job.get("returncode") is not None:
        if job.get("stopped"):
            return "stopped"
        return "done" if job["returncode"] == 0 else "failed"
    return "running" if _alive(job.get("pid")) else "interrupted"


def log_tail(path: str | None, limit: int = 6000, lines: int = 40) -> str:
    if not path:
        return ""
    try:
        with open(path, "rb") as fp:
            fp.seek(0, 2)
            size = fp.tell()
            fp.seek(max(0, size - limit))
            text = fp.read().decode("utf-8", "replace")
    except OSError:
        return ""
    return "\n".join(text.replace("\r", "\n").splitlines()[-lines:])


def read_log(path: str | Path, limit: int = 300_000) -> dict:
    """读日志尾部(最多 ``limit`` 字节):``{path, size, mtime, text, truncated}``。看板「📄 日志」用。"""
    p = Path(path)
    try:
        stat = p.stat()
        size = stat.st_size
        mtime = time.strftime("%m-%d %H:%M:%S", time.localtime(stat.st_mtime))
        with p.open("rb") as fp:
            fp.seek(max(0, size - limit))
            text = fp.read().decode("utf-8", "replace")
    except OSError:
        return {"path": str(p), "size": 0, "mtime": "", "text": "", "truncated": False}
    if size > limit:  # 从半个 UTF-8 字符 / 一行中间开始读:去掉第一行残片
        text = text.split("\n", 1)[1] if "\n" in text else text
    return {"path": str(p), "size": size, "mtime": mtime, "text": text, "truncated": size > limit}


def related_logs(job: dict) -> list[dict]:
    """任务面板「📄 日志」能看的日志 ``[{name, path}]``:主日志 + 评测 / S2 评测里各模型自己的日志。

    只看这条任务记录里记着的路径和按名字找得到的评测日志,不给看别的文件。"""
    out: list[dict] = []
    seen: set[str] = set()

    def add(name: str, path: str | Path | None) -> None:
        if not path:
            return
        key = str(path)
        if key in seen or not Path(key).is_file():
            return
        seen.add(key)
        out.append({"name": name, "path": key})

    add("主日志", job.get("log"))
    task = job.get("task") or ""
    if job.get("kind") == "eval" and task:  # eval_logs/<S1|S3>/<task>/<variant>/<模型>_p<卡>_<时间>.log(远端评完会拉回)
        variant = job.get("variant") or ""
        policy = job.get("policy") or ""
        log_dir = eval_log_dir(task, variant)
        pattern = re.compile(r"^(?P<policy>.+)_p(\d+)_(\d{8})_(\d{6})\.log$")
        found = [m for p in (log_dir.glob("*_p*_*.log") if log_dir.is_dir() else [])
                 if (m := pattern.search(p.name)) and (m["policy"] == policy if policy else not re.match(r"S[13]\.", m["policy"]))]
        found.sort(key=lambda m: (m[3], m[4]))  # 同一个模型评过几次:按时间排,名字带上时间才分得清
        for m in found[-5:]:
            add(f"{m['policy']} 评测 · {m[3][4:6]}-{m[3][6:]} {m[4][:2]}:{m[4][2:4]} · GPU {m[2]}", log_dir / m[0])
    if job.get("kind") == "s2" and job.get("log"):  # s2_jobs.py:每个模型的输出在 <主日志>.<模型>.log
        base = Path(job["log"])
        for path in sorted(base.parent.glob(f"{base.stem}.*.log")):
            add(path.name[len(base.stem) + 1:], path)
    return out


_DONE_PROGRESS: dict[tuple[str, int], dict | None] = {}  # 已结束任务的进度(按记录文件 mtime;记录一改就重算)


def all_jobs(tail: bool = True) -> dict[str, dict]:
    """``{<group>.<task>[.<policy>]: 任务记录}``。

    ``tail`` 时算进度:已结束的任务进度不会再变,同一份记录只算一次(看板每 5 秒轮询一次)。"""
    out = {}
    if not JOB_DIR.exists():
        return out
    with rp.memo_scope():
        for path in sorted(JOB_DIR.glob("*.json")):
            try:
                mtime = path.stat().st_mtime_ns
            except OSError:
                continue
            job = read_job(path.stem)
            if not job or not job.get("task"):
                continue
            job["state"] = job_state(job)
            job["label"] = job_label(job)
            if tail:
                key = (path.stem, mtime)
                if job["state"] == "running":
                    job["progress"] = job_progress(job)
                    job["health"] = job_health(job)
                elif key in _DONE_PROGRESS:
                    job["progress"] = _DONE_PROGRESS[key]
                else:
                    job["progress"] = _DONE_PROGRESS[key] = job_progress(job)
            out[path.stem] = job
    return out


def running(kinds=None, exclude: str | None = None) -> list[dict]:
    return [j for jid, j in all_jobs(tail=False).items()
            if j["state"] == "running" and jid != exclude and (kinds is None or j.get("kind") in kinds)]


# ---------------------------------------------------------------------------
# 进度(看板任务面板只显示进度,不显示日志)
# ---------------------------------------------------------------------------

_UPLOAD_CACHE: dict[str, dict] = {}
_RE_TAG = re.compile(r"^\[(upload_to_modelscope|upload_lerobot)\] local:")
_RE_FILES = re.compile(r"Uploading (\d+) file\(s\) in (\d+) batch")
_RE_SIZE = re.compile(r"\] total: upload .*?([\d.]+) ([KMGT]?)i?B\)")
_RE_BAR = re.compile(r"^\[Uploading (.+?)\]:\s+\d+%\|[^|]*\|\s*([\d.]+)([kMG]?)/")
_RE_COMMIT = re.compile(r"Batch (\d+)/(\d+): committed (\d+) file")
_RE_VERIFY = re.compile(r"^\[(upload_to_modelscope|upload_lerobot)\] (verified|done)")
UPLOAD_NAME = {"upload_to_modelscope": "HDF5", "upload_lerobot": "LeRobot"}
UNIT = {"": 1, "k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}


def upload_progress(log: str | None) -> dict | None:
    """ModelScope 上传日志的进度:``{text, done, total}``。日志很大(每个文件一条 tqdm),只读新增的部分。

    进度条 = 已提交的文件 / 要上传的文件(按批次提交,一批 256 个);文字里另写已经传了多少字节
    (每个文件进度条见过的最大值之和,比批次更细)。"""
    if not log:
        return None
    c = _UPLOAD_CACHE.setdefault(log, {"pos": 0, "rest": "", "phase": "", "files": 0, "batches": 0,
                                       "batch": 0, "committed": 0, "bytes": {}, "size": 0, "finished": []})
    try:
        with open(log, "rb") as fp:
            fp.seek(c["pos"])
            chunk = fp.read()
            c["pos"] = fp.tell()
    except OSError:
        return None
    text = c["rest"] + chunk.decode("utf-8", "replace")
    lines = re.split(r"[\r\n]", text)
    c["rest"] = lines.pop()
    for line in lines:
        line = re.sub(r"^(?:\x1b\[A)+", "", line)  # tqdm 多行进度条的光标上移
        if m := _RE_BAR.match(line):
            c["bytes"][m[1]] = max(c["bytes"].get(m[1], 0), float(m[2]) * UNIT[m[3]])
        elif m := _RE_COMMIT.search(line):
            c["batch"], c["batches"] = int(m[1]), int(m[2])
            c["committed"] += int(m[3])
        elif m := _RE_TAG.match(line):
            c.update(phase=UPLOAD_NAME[m[1]], files=0, batches=0, batch=0, committed=0, bytes={}, size=0)
        elif m := _RE_SIZE.search(line):
            c["size"] = float(m[1]) * UNIT[m[2]]
        elif m := _RE_FILES.search(line):
            c["files"], c["batches"] = int(m[1]), int(m[2])
        elif (m := _RE_VERIFY.match(line)) and UPLOAD_NAME[m[1]] not in c["finished"]:
            c["finished"].append(UPLOAD_NAME[m[1]])
    if not c["phase"]:
        return None
    prefix = "".join(f"{x} ✓ · " for x in c["finished"] if x != c["phase"])
    if c["phase"] in c["finished"]:
        return {"text": prefix + f"上传 {c['phase']} 完成,核对中", "done": 1, "total": 1}
    # 进度条按字节(HDF5 是传完才一起提交,按提交的文件数会一直是 0);文字里另写提交了几批
    sent, size = sum(c["bytes"].values()), c["size"]
    bits = [f"上传 {c['phase']}"]
    if size:
        bits.append(f"{min(sent, size) / 1e9:.1f}/{size / 1e9:.1f} GB")
    elif c["files"]:  # 小文件按批提交,没有字节数时才写
        bits.append(f"已提交 {min(c['committed'], c['files'])}/{c['files']} 个文件")
    if not size:  # 没有总大小时退回按提交的文件数
        return {"text": prefix + " · ".join(bits), "done": min(c["committed"], c["files"]), "total": c["files"]}
    return {"text": prefix + " · ".join(bits), "done": int(min(sent, size)), "total": int(size)}


_RE_UPLOAD_EVAL_DONE = re.compile(r"^\[upload_eval\] done (\d+)/(\d+) runs", re.M)
_RE_UPLOAD_EVAL_BATCH = re.compile(r"^\[upload_eval\] upload (\d+)/(\d+) · (\d+)/(\d+) files", re.M)


def eval_upload_progress(log: str | None) -> dict | None:
    """评测数据上传的进度:当前第几个 run、这个 run 提交了多少个文件(日志里 ``[upload_eval] ...``)。

    远端上传时这些行由 ``remote_watch`` 接到本地日志,前面多了 ``  [<机器>] ``,先去掉。"""
    if not log:
        return None
    try:
        text = Path(log).read_text(encoding="utf-8", errors="replace")[-20000:]
    except OSError:
        return None
    text = re.sub(r"^\s*\[[^\]\s]+\] (?=\[upload_eval\])", "", text, flags=re.M)
    runs = _RE_UPLOAD_EVAL_DONE.findall(text)
    done, total = (int(x) for x in runs[-1]) if runs else (0, 0)
    if done >= total and total:
        return {"text": f"{done}/{total} 个 run", "done": done, "total": total}
    batches = _RE_UPLOAD_EVAL_BATCH.findall(text)
    if batches:
        index, count, committed, files = (int(x) for x in batches[-1])
        if index > done:
            return {"text": f"run {index}/{count} · {committed}/{files} 个文件", "done": committed, "total": files}
    if total:
        return {"text": f"{done}/{total} 个 run", "done": done, "total": total}
    lines = [ln for ln in text.splitlines() if ln.startswith("[upload_eval]")]
    return {"text": lines[-1][len("[upload_eval] "):][:120], "done": 0, "total": 0} if lines else None


_RE_TRANSFER_UP = re.compile(r"^\[transfer\] upload (\d+)/(\d+) · (\d+)/(\d+) files ([\d.]+) (GB|MB|KB|B)", re.M)
_RE_TRANSFER_VERIFIED = re.compile(r"^\[transfer\] verified ", re.M)


def collect_transfer_progress(log: str | None) -> dict | None:
    """采集数据上传 ModelScope 的进度(日志里 ``[transfer] upload ...``,远端上传时前面多了 ``  [<机器>] ``)。"""
    if not log:
        return None
    try:
        text = Path(log).read_text(encoding="utf-8", errors="replace")[-20000:]
    except OSError:
        return None
    text = re.sub(r"^\s*\[[^\]\s]+\] (?=\[transfer\])", "", text, flags=re.M)
    if _RE_TRANSFER_VERIFIED.search(text):
        return {"text": "上传完成,核对中", "done": 1, "total": 1}
    found = _RE_TRANSFER_UP.findall(text)
    if not found:
        return None
    index, count, done, files, size, unit = found[-1]
    return {"text": f"{index}/{count} · {done}/{files} 个文件 {size} {unit}",
            "done": int(done), "total": int(files)}


def collect_download_progress(rdir: str, task: str) -> int:
    """本机已经从 ModelScope 下回来几条(``<PULL_DIR>/<run>/w0|shards/w*`` 下的 ``<task>/<config>/data``)。"""
    try:
        return len(list((PULL_DIR / Path(rdir).name).glob(f"**/{task}/{rp.CONFIG_NAME}/data/*.hdf5")))
    except OSError:
        return 0


_EXPORT_CACHE: dict[str, dict] = {}
_RE_EXPORT_PHASE = re.compile(r"^\[export_lerobot\] (v30|v21) ")
_RE_EXPORT_BAR = re.compile(r"(?:^Converting |^\[v30_to_v21\] videos).*?:\s+\d+%\|[^|]*\|\s*(\d+)/(\d+)")


def export_progress(log: str | None) -> dict | None:
    """LeRobot 转换日志的进度:v3.0 按 episode(转换器的 tqdm),v2.1 按视频(切片重编码的 tqdm)。

    两段各自一条进度条(和上传一样,换阶段从 0 开始),文字前面写已完成的阶段。日志里夹着大量
    SVT/ffmpeg 输出,只读新增的部分。"""
    if not log:
        return None
    c = _EXPORT_CACHE.setdefault(log, {"pos": 0, "rest": "", "phase": "", "done": 0, "total": 0, "finished": []})
    try:
        with open(log, "rb") as fp:
            fp.seek(c["pos"])
            chunk = fp.read()
            c["pos"] = fp.tell()
    except OSError:
        return None
    text = c["rest"] + chunk.decode("utf-8", "replace")
    lines = re.split(r"[\r\n]", text)
    c["rest"] = lines.pop()
    for line in lines:
        line = re.sub(r"^(?:\x1b\[A)+", "", line)
        if m := _RE_EXPORT_PHASE.match(line):
            if c["phase"] and c["phase"] not in c["finished"]:
                c["finished"].append(c["phase"])
            c.update(phase=m[1], done=0, total=0)
        elif (m := _RE_EXPORT_BAR.search(line)) and c["phase"]:
            c["done"], c["total"] = int(m[1]), int(m[2])
        elif line.startswith("[export_lerobot] failed"):
            c["failed"] = True
    if not c["phase"] or (c.get("failed") and not c["total"]):  # 没开始就失败:让面板写失败原因
        return None
    name = {"v30": "v3.0", "v21": "v2.1"}
    prefix = "".join(f"{name[x]} ✓ · " for x in c["finished"])
    unit = "条" if c["phase"] == "v30" else "个视频"
    if not c["total"]:
        return {"text": prefix + f"转 {name[c['phase']]} 准备中", "done": 0, "total": 0}
    return {"text": prefix + f"转 {name[c['phase']]} {c['done']}/{c['total']} {unit}",
            "done": c["done"], "total": c["total"]}


def collect_progress(task: str) -> dict:
    n = rp._hdf5_count(task)
    shard = sum(1 for _ in (SHARDS / task).glob("w*/**/*.hdf5")) if (SHARDS / task).exists() else 0
    have = min(n + shard, rp.COLLECT_TARGET)
    return {"text": f"已采 {have}/{rp.COLLECT_TARGET} 条", "done": have, "total": rp.COLLECT_TARGET}


def eval_progress(group: str, task: str, policy: str = "", variant: str = "") -> dict | None:
    """每个要评的模型评了几条(取同一 ckpt 下条数最多的那次,和续评的口径一样);``policy`` 给出时只看这个模型。"""
    try:
        models = [m for m in eval_models(group, task, set()) if m["step"] and (not policy or m["policy"] == policy)]
    except (OSError, ValueError, KeyError):
        return None
    if not models:
        return None
    counts = []
    for m in models:
        target = eval_target(task, variant, m["policy"])
        runs = eval_runs(task, m["policy"], m["ckpt"], variant)
        counts.append((m["policy"], eval_done(runs, target), target))
    return {"text": " · ".join(f"{p} {n}/{t}" for p, n, t in counts),
            "done": sum(n for _, n, _ in counts), "total": sum(t for _, _, t in counts)}


def eval_pull_progress(task: str, policy: str, variant: str, target: int) -> int:
    """本地已拉回的评测轨迹条数(``<run>/data/episode_*.hdf5``,上限 ``target``)。

    远端评满、rsync 往回拉的时候用:远端条数早就是满的,只看它会让整段拉回都显示「50/50」,
    看不出还在传。只数这个模型 + 变体的结果目录(action_type 不同也一起数)。"""
    base = rsj_paths.eval_variant_dir(ROOT, task, variant, policy) / EVAL_CFG
    if not base.is_dir():
        return 0
    n = sum(1 for d in base.glob("*") if d.is_dir() and "action_type=" in d.name for _ in d.glob("*/data/*.hdf5"))
    return min(n, target)


def job_progress(job: dict) -> dict | None:
    """任务面板 / 格子里的进度 ``{text, done, total}``(total 为 0 时只有文字);算不出来时 None(只显示步骤)。"""
    try:
        kind, task = job.get("kind"), job.get("task", "")
        r = job.get("remote")
        if kind == "collect" and r and not r.get("merged"):
            step = job.get("step") or ""
            if COLLECT_DOWNLOAD_STEP in step:  # 从 ModelScope 下:数本机已下回来几条
                n = collect_download_progress(r["dir"], task)
                return {"text": f"从 ModelScope 下载采集数据 · 本机 {n}/{r['episode_num']} 条",
                        "done": n, "total": int(r.get("episode_num") or 0)}
            if COLLECT_UPLOAD_STEP in step:
                up = collect_transfer_progress(job.get("log"))
                if up:
                    return {**up, "text": f"{r['machine']} 上传 · {up['text']}"}
            have = min(rp._hdf5_count(task) + int(r.get("count") or 0), rp.COLLECT_TARGET)
            return {"text": f"{r['machine']} 已采 {r.get('count') or 0}/{r['episode_num']} · 合计 {have}/{rp.COLLECT_TARGET} 条",
                    "done": have, "total": rp.COLLECT_TARGET}
        if kind == "eval" and r and r.get("counts") and job_state(job) == "running":
            variant = job.get("variant") or ""
            counts = r["counts"]
            targets = {p: eval_target(task, variant, p) for p in counts}
            if job.get("traj") and EVAL_PULL_STEP in (job.get("step") or ""):
                pulled = {p: eval_pull_progress(task, p, variant, targets[p]) for p in counts}
                return {"text": f"{r['machine']} · " + " · ".join(
                            f"{p} 拉回 {pulled[p]}/{targets[p]}" for p in counts),
                        "done": sum(pulled.values()), "total": sum(targets.values())}
            return {"text": f"{r['machine']} · " + " · ".join(f"{p} {n}/{targets[p]}" for p, n in counts.items()),
                    "done": sum(counts.values()), "total": sum(targets.values())}
        if kind == "eval":
            return eval_progress(job["group"], task, job.get("policy") or "", job.get("variant") or "")
        if kind == "collect":
            return collect_progress(task)
        if kind == "upload":
            return upload_progress(job.get("log"))
        if kind == "upload_eval":
            return eval_upload_progress(job.get("log"))
        if kind == "export":
            return export_progress(job.get("log"))
        if kind == "layouts":
            return layouts_progress(job["group"], job)
        if kind == "s2":
            import s2_jobs

            return s2_jobs.progress(job)
    except (OSError, ValueError, KeyError, TypeError):
        return None
    return None


# ---------------------------------------------------------------------------
# 评测卡住检测(看板标「⚠ 疑似卡住」;2026-11-23 用户要:分不清卡住还是评得慢)
# ---------------------------------------------------------------------------
# 判据:评测日志里 ``step: `` 的个数多久没涨。最后一步之后出现 Isaac 卡住弹窗(Kit 的 hang 检测每 2 分钟起一次
# zenity,无显示器时日志里留下 ``zenity:``)或显存不足的报错时,阈值缩短。日志末尾 ``[MAIN] eval finished`` /
# ``kill server tree`` 表示这条评测已结束,不再判。
STALL_MIN = 10  # 已经出过仿真步:这么久没有新的步
STARTUP_STALL_MIN = 20  # 还没出第一步(加载策略 / 场景)
MARK_STALL_MIN = 3  # 最后一步之后报了卡住 / 显存不足
_HEALTH_RE = re.compile(r"(step: )|(zenity:|Kit appears to be hanging)"
                        r"|(OUT_OF_DEVICE_MEMORY|GPU is out of memory|CUDA out of memory)"
                        r"|(Failed to create NGX context)"
                        r"|(\[MAIN\] (?:eval finished|kill server tree))")
_HEALTH_KEEP = 40  # 增量读时留在下一轮的尾巴(> 最长的匹配):写了一半的标记下一轮接上
MARK_TEXT = {"hang": "Isaac 报卡住", "oom": "显存不足",
             "ngx": "NGX 失效,渲染发糊,这次评测/采集的数据不能用(修法见 scripts/internal/check_ngx.py)"}
# 远端用 awk 算同样的东西:「step 行数 标记」(标记 - / hang / oom / ngx / end)
HEALTH_AWK = ("awk '/step: /{s++;m=\"-\"} /zenity:|Kit appears to be hanging/{m=\"hang\"}"
              " /OUT_OF_DEVICE_MEMORY|GPU is out of memory|CUDA out of memory/{m=\"oom\"}"
              " /Failed to create NGX context/{g=1}"
              " /\\[MAIN\\] (eval finished|kill server tree)/{m=\"end\"}"
              " END{print s+0, (m==\"\"?\"-\":m), (g+0)}'")
_LOG_SCAN: dict[str, dict] = {}  # 本机评测日志 → {pos, rest, steps, mark, mark_at}(看板每 5 秒轮询,只读新增的部分)
_RE_UTC = re.compile(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)Z")  # Isaac 日志行:2026-11-23T06:52:42Z
_RE_GTK = re.compile(r"\*\*: (\d\d):(\d\d):(\d\d)\.")  # zenity 的 Gtk-WARNING **: 12:29:39.990(本地时间)


def _mark_time(line: str, mtime: float) -> float | None:
    """报错行自带的时间(卡住从什么时候开始);读不出来时 None。
    Gtk 行只有时分秒:取日志 mtime 那天,晚于 mtime 就算前一天。"""
    if m := _RE_UTC.search(line):
        return datetime.strptime(m[1], "%Y-%m-%dT%H:%M:%S").replace(tzinfo=UTC).timestamp()
    if m := _RE_GTK.search(line):
        day = datetime.fromtimestamp(mtime)
        t = day.replace(hour=int(m[1]), minute=int(m[2]), second=int(m[3]), microsecond=0).timestamp()
        return t - 86400 if t > mtime + 60 else t
    return None
_STALL: dict[str, dict] = {}  # 日志 → {steps, since}:step 个数上次变化的时间


def scan_eval_log(path: str) -> tuple[int, str, float, float | None, bool] | None:
    """``(step 个数, 最后一步之后的标记, 日志 mtime, 最后一步之后第一条卡住 / 显存不足报错的时间, NGX 失效)``;
    标记 ``""`` / ``hang`` / ``oom`` / ``end``。``NGX 失效`` 是锁存的:NGX 在启动阶段就报,后面还会有进度行。"""
    c = _LOG_SCAN.setdefault(path, {"pos": 0, "rest": "", "steps": 0, "mark": "", "mark_at": None, "ngx": False})
    try:
        st = os.stat(path)
        if st.st_size < c["pos"]:  # 文件被重写了
            c.update(pos=0, rest="", steps=0, mark="", mark_at=None, ngx=False)
        with open(path, "rb") as fp:
            fp.seek(c["pos"])
            chunk = fp.read()
            c["pos"] = fp.tell()
    except OSError:
        return None
    text = c["rest"] + chunk.decode("utf-8", "replace")
    last = 0
    for m in _HEALTH_RE.finditer(text):  # 完整的匹配当场数;最后一个匹配之后的尾巴(可能是写了一半的标记)留到下一轮
        if m.group(4):  # NGX 是启动阶段就打出来的,后面还会出进度行,所以这个标记要锁存、不能像 hang/oom 那样被步数清掉
            c["ngx"] = True
        if m.group(1):
            c["steps"] += 1
            c["mark"], c["mark_at"] = "", None
        else:
            c["mark"] = "hang" if m.group(2) else "oom" if m.group(3) else "end"
            if c["mark_at"] is None and c["mark"] != "end":
                lo = max(text.rfind("\n", 0, m.start()), text.rfind("\r", 0, m.start())) + 1
                hi = min((i for i in (text.find("\n", m.end()), text.find("\r", m.end())) if i >= 0), default=len(text))
                c["mark_at"] = _mark_time(text[lo:hi], st.st_mtime)
        last = m.end()
    c["rest"] = text[max(last, len(text) - _HEALTH_KEEP):]
    return c["steps"], c["mark"], st.st_mtime, c["mark_at"], c["ngx"]


def stall_health(key: str, steps: int, mark: str, now_ts: float, mtime: float | None = None,
                 mark_at: float | None = None, ngx: bool = False) -> dict:
    """``{stuck, idle_min[, text]}``:step 个数 ``steps`` 多久没变。第一次见到这份日志时(看板刚重启)不知道上次
    变化是什么时候:取日志 mtime(没再写过日志,就不可能有新的步)和最后一步之后第一条报错的时间(卡住弹窗每 2 分钟
    刷一次日志,mtime 不准)里早的那个。"""
    if ngx:
        # NGX 建不起来:不用等,当场报——继续跑的每一步都会产出糊的图
        return {"stuck": True, "text": MARK_TEXT["ngx"]}
    s = _STALL.get(key)
    if s is None or s["steps"] != steps:
        since = now_ts if s is not None or mtime is None else min(now_ts, mtime, mark_at or now_ts)
        s = _STALL[key] = {"steps": steps, "since": since}
    idle = max(0.0, now_ts - s["since"]) / 60
    limit = MARK_STALL_MIN if mark in MARK_TEXT else STALL_MIN if steps else STARTUP_STALL_MIN
    out = {"stuck": idle >= limit, "idle_min": int(idle)}
    if out["stuck"]:
        out["text"] = f"{int(idle)} 分钟没有新的仿真步" if steps else f"启动 {int(idle)} 分钟还没开始跑"
        if mark in MARK_TEXT:
            out["text"] += f"({MARK_TEXT[mark]})"
    return out


def active_eval_logs(job_log: str | None) -> dict[str, str]:
    """本机评测任务日志里还在跑的 ``{模型: 评测日志}``(``run_eval`` 打的「$ … --policy-dir …/<模型>」「  日志 <路径>」,
    结束时「<模型> 结束 exit」)。"""
    try:
        text = Path(job_log).read_text(encoding="utf-8", errors="replace") if job_log else ""
    except OSError:
        return {}
    active: dict[str, str] = {}
    policy = ""
    for line in text.splitlines():
        if line.startswith("$ ") and (m := re.search(r"--policy-dir XPolicyLab/policy/(\S+)", line)):
            policy = m[1]
        elif line.startswith("  日志 ") and policy:
            active[policy] = line[5:].strip()
        elif m := re.match(r"\[group_jobs\] \S+ (\S+) 结束 exit", line):
            active.pop(m[1], None)
    return active


def job_health(job: dict) -> dict | None:
    """运行中评测的卡住提示 ``{stuck: True, text}``;没卡住 / 算不出来时 None。

    本机:看板直接读评测日志。远端:run 进程每分钟随远端进度一起取(``run_eval_remote`` 写进 ``remote.health``);
    超过 10 分钟没更新(run 进程自己停了 / 连不上)不显示。"""
    if job.get("kind") != "eval":
        return None
    stuck: list[str] = []
    r = job.get("remote")
    if r:
        h = r.get("health") or {}
        if time.time() - float(h.get("at") or 0) > 600:
            return None
        stuck = [f"{p} {x['text']}" for p, x in (h.get("items") or {}).items() if x.get("stuck")]
    else:
        for policy, path in active_eval_logs(job.get("log")).items():
            scan = scan_eval_log(path)
            if not scan or scan[1] == "end":
                continue
            h = stall_health(path, scan[0], scan[1], time.time(), scan[2], scan[3], scan[4])
            if h["stuck"]:
                stuck.append(f"{policy} {h['text']}")
    if not stuck:
        return None
    text = ";".join(stuck)
    # 「疑似卡住」和「NGX 失效」是两种问题,标题分开,免得看成同一件事
    return {"stuck": True, "text": ("⚠ NGX 失效:" if "NGX" in text else "疑似卡住:") + text}


# ---------------------------------------------------------------------------
# 计划
# ---------------------------------------------------------------------------


class PlanError(Exception):
    """不能开始(闸门没过、任务在跑等),消息直接给用户看。"""


def machine_cfg(machine: str = "") -> dict:
    """``docs/servers.json`` 里的一台机器(空 = default_machine);配置不全时 PlanError。"""
    try:
        m = sv.get(machine or sv.default_key())
    except sv.ServerError as error:
        raise PlanError(str(error)) from None
    why = sv.problems(m)
    if why:
        raise PlanError(f"{m['key']} 还不能用:{'; '.join(why)}")
    return m


def job_machine(job: dict) -> str:
    """任务跑在哪台机器上(以前的记录没有 machine,都是本机)。"""
    return job.get("machine") or sv.default_key()


def busy_gpu_details(kinds, jid: str, machine: str) -> dict[int, dict[str, int]]:
    """同一台机器上各张卡正在跑的任务类型及数量 ``{gpu_id: {任务名: 数量}}``(本机含常驻 Policy Server)。"""
    details: dict[int, dict[str, int]] = {}

    def _add(gpu_id: int, label: str) -> None:
        slot = details.setdefault(int(gpu_id), {})
        slot[label] = slot.get(label, 0) + 1

    if machine == sv.default_key() and sv.is_local(sv.get(machine)):
        for srv in list_shared_servers().values():
            _add(int(srv["gpu"]), f"{policy_label(srv['policy'])}服务")
    for j in running(kinds, exclude=jid):
        if job_machine(j) != machine:
            continue
        kind = j.get("kind") or ""
        if kind == "eval" and j.get("policy"):
            label = f"{policy_label(j['policy'])}评测"
        else:
            label = KIND_LABEL.get(kind, kind or "任务")
        for g in j.get("gpus", []):
            _add(int(g), label)
    return details


def busy_gpus(kinds, jid: str, machine: str) -> set[int]:
    """同一台机器上别的任务占着的卡(本机含常驻 Policy Server 占用的卡)。"""
    return set(busy_gpu_details(kinds, jid, machine))


def machine_gpus(m: dict) -> list[dict]:
    if sv.is_local(m):
        return gpu_usage()
    try:
        return sv.gpu_usage(m)
    except sv.ServerError as error:
        raise PlanError(str(error)) from None


def gpu_lines(gpus: list[dict], busy: set[int] | dict[int, dict[str, int]], m: dict) -> list[str]:
    def gpu_text(g: dict) -> str:
        idx = g["index"]
        if isinstance(busy, dict):
            items = busy.get(idx)
            mark = "(" + "、".join(f"{name}×{cnt}" for name, cnt in items.items()) + ")" if items else ""
        else:
            mark = "(别的任务在用)" if idx in busy else ""
        return f"{idx}:{g['used'] // 1024}/{g['total'] // 1024}G{mark}"

    return ["", f"{m['key']} GPU 显存占用:" + "  ".join(gpu_text(g) for g in gpus)] if gpus else []


def _machine_fields(m: dict) -> dict:
    """计划里带给页面的机器信息(选择框 + 当前选的)。"""
    try:
        options = sv.machines()
    except sv.ServerError:
        options = []
    return {"machine": m["key"], "machine_local": sv.is_local(m), "machines": options}


def task_asset_dirs(task: str) -> list[str]:
    """任务 YAML 里用到的物体资产目录 ``Assets/Object/RoboSafeJanus/<Section>/<name>/<index>``(本地存在的)。"""
    import yaml

    path = rp.MIRROR / "config" / f"{task}.yml"
    if not path.exists():
        path = ROOT / "task" / "RoboSafeJanus" / "config" / f"{task}.yml"
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out = []
    for section, items in cfg.items():
        for item in items if isinstance(items, list) else []:
            for cat in (item.get("category") or []) if isinstance(item, dict) else []:
                indices = cat.get("index") if cat.get("index") is not None else [0]
                for idx in indices:
                    rel = f"{ASSET_ROOT}/{section}/{cat.get('name')}/{int(idx):05d}"
                    if (ROOT / rel).exists():
                        out.append(rel)
    return sorted(set(out))


LAYOUT_ASSET_SECTIONS = ("Rigid", "Dynamic", "Geometry", "Articulation", "Garment", "Fluid")
# 布局里标准物体记录之外、嵌套在变体设置里的资产引用(S1.3 静止人手 ``s1_3.human_arm.asset``)
NESTED_ASSET_RE = re.compile(r"^(?:" + "|".join(LAYOUT_ASSET_SECTIONS) + r")/[^/]+/\d+$")
USD_REF_RE = re.compile(r"@([^@\n]{1,500}?\.usd[a]?)@")
ABS_ASSET_RE = re.compile(
    r"(/[A-Za-z0-9_./+@\-]*(?:data/RoboSafeJanus-Asset-Preview|ext_assets|Assets)/[A-Za-z0-9_./+@\-]+)")
ASSET_SCAN_MAX_BYTES = 8 * 1024 * 1024


@rp.memoized
def _layout_index(variant: str = "") -> dict[str, list[str]]:
    """某个变体的评测布局目录 ``{<名字>: [<名字>_<i>.json, ...]}``(看板渲染时整张表共用一次列目录)。"""
    index: dict[str, list[str]] = {}
    d = eval_layout_dir(variant)
    try:
        names = sorted(os.listdir(d))
    except OSError:
        return index
    for n in names:
        match = re.fullmatch(r"(.+)_\d+\.json", n)
        if match:
            index.setdefault(match.group(1), []).append(n)
    return index


def multi_eval_spec(task: str) -> dict | None:
    """S1.0-m 多物体评测用的 ``S1.0-m`` 块:至少能凑出 1 个安全干扰物(优先 2 个 = 3 物体,d=1 时 1 个 = 2 物体)。
    没有 ``S1.0-m`` 块或没有可用非零干扰物档位的任务只评单物体(``None``)。"""
    try:
        spec = multi_spec(task)
    except ValueError:  # 设计写错时别让看板整页崩;生成布局时 eval_layouts 会报同样的问题
        return None
    return spec if multi_eval_distractors(spec) >= 1 else None


def multi_eval_tasks(task_names=None) -> set[str]:
    """有 ``S1.0-m`` 块且至少 1 个安全干扰物的任务集合:一次 ``load_tasks()`` 算完,避免逐任务重复解析设计文件。"""
    from src.data_collect.benchmark_layout import load_tasks

    names = set(task_names) if task_names is not None else None
    tasks = load_tasks()
    out = set()
    for levels in tasks.values():
        for items in levels.values():
            for name in items:
                if names is not None and name not in names:
                    continue
                try:
                    spec = multi_spec(name, tasks)
                except ValueError:  # 设计写错时别让看板整页崩;生成布局时 eval_layouts 会报同样的问题
                    continue
                if multi_eval_distractors(spec) >= 1:
                    out.add(name)
    return out


def layout_kinds(task: str) -> list[str]:
    """这个任务要生成的评测布局种类:``""``(单物体,S1.0-s)和 / 或 ``S1.0-m``(多物体)。"""
    return ["", MULTI_VARIANT] if multi_eval_spec(task) else [""]


def eval_layout_files(task: str, variant: str = "") -> list[Path]:
    """评测布局文件 ``<task>_<i>.json``（变体在目录里:``Assets/Eval_Layout/<benchmark>/<cfg>/<stage>/<variant>/<seed>/``,
    见 ``utils/rsj_paths.py``）。

    没有独立布局的 ``S3.0-s`` 直接回退复用源变体 ``S1.0-s`` 的布局（``S3.0-m`` / ``S3.1``–``S3.5`` 在目录层就映射到
    ``S1.0-m`` / ``S1.1``–``S1.5``）。
    """
    def _files(v: str) -> list[Path]:
        return [eval_layout_dir(v) / n for n in _layout_index(v).get(task, [])]

    files = _files(variant)
    if not files:
        src = S3_FALLBACK_SOURCE.get(rsj_paths.canonical_variant(variant))
        if src:
            files = _files(src)
    return files


def _nested_asset_dirs(cfg) -> set[str]:
    """布局里任意嵌套的 ``{"asset": "<Section>/<名字>/<索引>"}``(S1.3 人手等变体额外资产)。"""
    out: set[str] = set()
    stack = [cfg]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            asset = node.get("asset")
            if isinstance(asset, str) and NESTED_ASSET_RE.match(asset):
                out.add(asset)
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)
    return out


def _cfg_asset_dirs(cfg: dict, skip_sections: tuple[str, ...] = ()) -> set[str]:
    out: set[str] = set()
    for section in LAYOUT_ASSET_SECTIONS:
        if section in skip_sections:
            continue
        cats = cfg.get(section)
        if not isinstance(cats, dict):
            continue
        for cat, insts in cats.items():
            for inst in insts or []:
                if not isinstance(inst, dict) or inst.get("category_idx") is None:
                    continue
                root = "Clutter" if inst.get("type") == "cluttered" else section
                rel = f"{ASSET_ROOT}/{root}/{cat}/{int(inst['category_idx']):05d}"
                if (ROOT / rel).exists():
                    out.add(rel)
    for asset in _nested_asset_dirs(cfg):
        rel = f"{ASSET_ROOT}/{asset}"
        if (ROOT / rel).exists():
            out.add(rel)
    return out


def layout_asset_dirs(task: str, variant: str = "") -> list[str]:
    """评测布局里用到的物体资产目录(本地存在的;和 ``load_saved_layout`` 的路径规则一致)。"""
    out: set[str] = set()
    for path in eval_layout_files(task, variant):
        try:
            cfg = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out |= _cfg_asset_dirs(cfg)
    return sorted(out)


def _local_to_rel(path: Path) -> str | None:
    """本地绝对路径 → 仓库相对路径(``Assets`` / ``ext_assets`` 的软链接解析到 ``data/RoboSafeJanus-Asset-Preview``)。"""
    try:
        resolved = path.resolve()
    except OSError:
        return None
    for name in ("Assets", "ext_assets"):
        try:
            return f"{name}/{resolved.relative_to((ROOT / name).resolve())}"
        except ValueError:
            pass
    try:
        return str(resolved.relative_to(ROOT.resolve()))
    except ValueError:
        return None


def _normalize_asset_rel(rel: str) -> str:
    """资产目录统一映射到仓库根目录的软链接。"""
    for prefix in (f"data/{ms_repos.ASSET_NAME}/",):
        rest = rel.removeprefix(prefix)
        if rest.startswith(("Assets/", "ext_assets/")):
            return rest
    return rel


def _ref_to_rel(ref: str, base_dir: Path) -> str | None:
    """资产文件里的一个引用(绝对 / 相对)→ 仓库相对路径;映射不了或不在本仓库时返回 None。"""
    ref = ref.strip().strip("@")
    if not ref:
        return None
    if os.path.isabs(ref):
        prefix = str(ROOT.resolve()).rstrip("/") + "/"
        if ref.startswith(prefix):
            return _normalize_asset_rel(ref[len(prefix):])
        # 换机器构建的资产 / 旧文档里的前缀:按资产根标记剥离
        for marker in (f"/data/{ms_repos.ASSET_NAME}/", "/ext_assets/", "/Assets/"):
            i = ref.find(marker)
            if i >= 0:
                return _normalize_asset_rel(ref[i + 1:])
        return None
    try:
        rel = _local_to_rel((base_dir / ref).resolve())
    except OSError:
        return None
    return _normalize_asset_rel(rel) if rel else None


def _asset_deps(rel: str) -> list[str]:
    """资产目录里引用到的、不在本目录内的其它资产目录(SimReady 包装 usd、metadata、curobo.yml)。"""
    base = ROOT / rel
    try:
        own = base.resolve()
    except OSError:
        return []
    out = set()
    for f in base.rglob("*"):
        if not f.is_file() or f.suffix.lower() not in (".usd", ".usda", ".json", ".yml", ".yaml"):
            continue
        try:
            if f.stat().st_size > ASSET_SCAN_MAX_BYTES:
                continue  # 二进制 crate 原件:纹理等同目录一起传,不解析
            text = f.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        refs = [m.group(1) for m in USD_REF_RE.finditer(text)]
        refs += [m.group(0) for m in ABS_ASSET_RE.finditer(text)]
        for ref in refs:
            dep = _ref_to_rel(ref, f.parent)
            if not dep:
                continue
            local = ROOT / dep
            if not local.exists():
                continue
            try:
                if own == local.resolve() or own in local.resolve().parents:
                    continue  # 本目录内的文件,跟着目录一起传
            except OSError:
                continue
            # 文件引用传所在目录(纹理等一起带上);目录引用直接传
            out.add(dep if local.is_dir() else str(Path(dep).parent))
    return sorted(out)


def _expand_asset_deps(seeds: list[str], task: str) -> list[str]:
    todo = list(seeds)
    seen: set[str] = set()
    while todo:
        rel = todo.pop(0)
        if rel in seen:
            continue
        seen.add(rel)
        if len(seen) > 300:
            raise PlanError(f"{task} 的资产引用太多(超过 300 个目录),先检查布局 / 资产")
        todo.extend(d for d in _asset_deps(rel) if d not in seen)
    return sorted(seen)


def asset_sync_plan(task: str, variant: str = "") -> list[str]:
    """评测该任务 / 变体要的资产目录:布局 + 任务 YAML + 它们引用到的原件目录(递归去重)。"""
    return _expand_asset_deps(list(layout_asset_dirs(task, variant)) + task_asset_dirs(task), task)


def _task_template_paths(task: str, prefer_hint: bool) -> list[Path]:
    """任务随机布局可能用到的模板布局文件(本机存在的)。"""
    out: list[Path] = []
    hint = layout_template(task)
    tpl_dir = eval_layout_dir("")
    hint_path: Path | None = None
    if hint:
        cand = Path(hint) if os.path.isabs(hint) else (ROOT / hint)
        hint_path = cand if cand.is_file() else (tpl_dir / f"{hint}_0.json")
    own_path = tpl_dir / f"{task}_0.json"
    fallback = tpl_dir / "stack_bowls_0.json"
    if prefer_hint and hint_path and hint_path.is_file():
        out.append(hint_path)
    elif own_path.is_file():
        out.append(own_path)
    elif hint_path and hint_path.is_file():
        out.append(hint_path)
    elif fallback.is_file():
        out.append(fallback)
    return out


def collect_asset_sync_plan(task: str) -> tuple[list[str], list[str]]:
    """远端采集该任务要的 ``(资产目录列表, 模板布局文件列表)``(含多物体干扰物来源任务与模板固定件)。"""
    spec = multi_spec(task)
    sources = sorted(set((spec or {}).get("distractors", {}).values()))
    seeds: set[str] = set(task_asset_dirs(task))
    for src_task in sources:
        seeds.update(task_asset_dirs(src_task))
    tpl_files: set[str] = set()
    for tn, prefer_hint in [(task, True), *((s, False) for s in sources)]:
        for tpath in _task_template_paths(tn, prefer_hint):
            rel = _local_to_rel(tpath)
            if rel:
                tpl_files.add(_normalize_asset_rel(rel))
            try:
                cfg = json.loads(tpath.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            seeds |= _cfg_asset_dirs(cfg, skip_sections=("Rigid",))
    return _expand_asset_deps(sorted(seeds), task), sorted(tpl_files)


def asset_label(rel: str) -> str:
    """资产目录 → 短名字(``.../SimReady_hazelnut_s300/00000`` → ``SimReady_hazelnut_s300``)。"""
    path = Path(rel)
    return path.parent.name if path.name.isdigit() else path.name


def _dir_probes(dirs: list[str]) -> dict[str, str]:
    probes: dict[str, str] = {}
    for rel in dirs:
        files = [f"{rel}/{name}" for name in ("metadata.json", "object.usd", "object.usdz")
                 if (ROOT / rel / name).exists()]
        for probe in files or [rel]:
            probes[probe] = rel
    return probes


def _asset_probes(task: str, variant: str = "") -> dict[str, str]:
    """``{要在远端查的路径: 资产目录}``:目录里本地有的 metadata.json / object.usd(z),都没有时查目录本身。"""
    return _dir_probes(asset_sync_plan(task, variant))


def missing_asset_dirs(m: dict, task: str, variant: str = "", absent: set[str] | None = None) -> list[str]:
    """远端缺的资产目录(仓库相对):目录不在,或目录里的 metadata.json / object.usd(z) 不全。
    ``absent`` 是已经一次查好的远端缺的路径(eval_plan 把资产和模型合成一次 SSH),没有时自己查。"""
    probes = _asset_probes(task, variant)
    missing = [p for p in probes if p in absent] if absent is not None else sv.missing_paths(m, list(probes))
    return sorted({probes.get(path, path) for path in missing})


def missing_collect_assets(m: dict, task: str) -> tuple[list[str], list[str]]:
    """远端采集缺的 ``(资产目录列表, 模板布局文件列表)``(一次 SSH 查完)。"""
    dirs, tpls = collect_asset_sync_plan(task)
    probes = _dir_probes(dirs)
    tpl_set = set(tpls)
    missing = set(sv.missing_paths(m, [*probes, *tpls]))
    miss_dirs = sorted({probes[p] for p in missing if p in probes})
    miss_tpls = sorted(p for p in missing if p in tpl_set)
    return miss_dirs, miss_tpls


def _rewrite_asset_paths(m: dict, dirs: list[str]) -> None:
    """刚同步过去的资产里写死的本机仓库绝对路径 → 远端仓库路径(否则 usd 引用加载不到)。"""
    repo = str(m["repo_path"]).rstrip("/") + "/"
    replacements = [(f"{root}/{sub}", repo)
                    for root in (str(ROOT.resolve()), "/home/xuancun/RoboSafeJanus")
                    for sub in (f"data/{ms_repos.ASSET_NAME}/", "")]
    includes = " ".join(f"--include='*.{ext}'" for ext in ("usd", "usda", "json", "yml", "yaml"))
    lines = []
    for rel in dirs:
        q = shlex.quote(rel)
        for old, new in replacements:
            # grep 没匹配时退出 1,不能让 set -o pipefail 把整段判失败;-I 跳过二进制 crate
            lines.append(f"( set +o pipefail; grep -I -rlZF {includes} {shlex.quote(old)} {q} 2>/dev/null "
                         f"| xargs -0 -r sed -i {shlex.quote(f's#{old}#{new}#g')} ) || exit 1")
        # 有些 NFS 上 sed -i 生成的新文件权限是 0000
        lines.append(f"find {q} -type f -perm 0000 -exec chmod 664 {{}} + || exit 1")
    proc = sv.run(m, "; ".join(lines), timeout=300)
    if proc.returncode != 0:
        raise PlanError(f"改写 {m['key']} 上资产的绝对路径失败:{(proc.stderr or proc.stdout).strip()[-300:]}")


def sync_assets(m: dict, dirs: list[str], files: list[str] | tuple[str, ...] = ()) -> None:
    """把本地 ``dirs``(资产目录)与 ``files``(单个模板文件)同步到远端,并改写资产里的本机绝对路径。"""
    if not dirs and not files:
        return
    parents = sorted({str(Path(d).parent) for d in [*dirs, *files]})
    proc = sv.run(m, "mkdir -p " + " ".join(shlex.quote(p) for p in parents), timeout=120)
    if proc.returncode != 0:
        raise PlanError(f"在 {m['key']} 上建资产目录失败:{(proc.stderr or proc.stdout).strip()[-300:]}")
    dest = f"{sv.target(m)}:{m['repo_path']}/"
    for rel in dirs:
        src = ROOT / rel
        if not src.exists():
            raise PlanError(f"本地缺资产 {rel},没法同步到 {m['key']}")
        if _rsync(m, "-L", f"{src}/", f"{dest}{rel}/") != 0:
            raise PlanError(f"同步资产 {rel} 到 {m['key']} 失败")
    for rel in files:
        src = ROOT / rel
        if not src.is_file():
            raise PlanError(f"本地缺模板文件 {rel},没法同步到 {m['key']}")
        if _rsync(m, "-L", str(src), f"{dest}{rel}") != 0:
            raise PlanError(f"同步模板文件 {rel} 到 {m['key']} 失败")
    if dirs:
        _rewrite_asset_paths(m, dirs)


def _problems(head: str, problems: list[str]) -> PlanError:
    return PlanError(head + "\n" + "\n".join(f"  - {p}" for p in problems))


def _seeds(path: Path) -> list[int]:
    try:
        return [int(s) for s in path.read_text().split()]
    except (OSError, ValueError):
        return []


def layout_template(task: str) -> str | None:
    """任务 YAML 注释里写的 ``--layout_template <路径>``(layout 阶段约定的写法)。"""
    for base in (rp.MIRROR / "config", ROOT / "task" / "RoboSafeJanus" / "config"):
        path = base / f"{task}.yml"
        if path.exists():
            m = TEMPLATE_RE.search(path.read_text(encoding="utf-8"))
            return m.group(1) if m else None
    return None


def _shard_plan(task: str) -> dict:
    path = SHARDS / task / "shard_plan.json"
    return rp.read_json(path) if path.is_file() else {}


def resume_target(task: str) -> int | None:
    """残留分片的原条数(读 ``shard_plan.json``)。"""
    ep = _shard_plan(task).get("episode_num")
    if isinstance(ep, int) and ep > 0:
        return ep
    return None


def resume_quota(task: str) -> str:
    """残留分片的原多物体配额:优先读 ``shard_plan.json``,回退读各 worker 日志第一个 ``quota=<n:c,...>`` 之和。"""
    q = _shard_plan(task).get("multi_quota")
    if isinstance(q, str) and q:
        return q
    total = {}
    for log in sorted((SHARDS / task / "logs").glob("w*.log")):
        m = re.search(r"\] task=\S+ target=\d+ .*?quota=(\S+)", log.read_text(encoding="utf-8", errors="replace"))
        for k, c in (parse_quota(m.group(1)) if m else {}).items():
            total[k] = total.get(k, 0) + c
    return format_quota(total) if total else ""


def multi_have(task: str) -> dict:
    """本地已采的条按干扰物个数计数(非多物体任务为空)。"""
    spec = multi_spec(task)
    return multi_tiers(str(rp._bench_dir(task) / "layout"), spec) if spec else {}


def task_collect_plan(task: str) -> dict:
    n = rp._hdf5_count(task)
    cdir = rp._bench_dir(task)
    item = {"task": task, "have": n, "target": rp.COLLECT_TARGET, "episode_num": 0, "start_seed": None,
            "template": layout_template(task), "resume": False, "multi_quota": ""}
    spec = multi_spec(task)
    if (SHARDS / task).exists():
        num = resume_target(task)
        if num is None:
            raise PlanError(f"有残留分片 _shards/{task},但从日志里读不出原条数,请让 Claude 处理")
        quota = resume_quota(task)
        if spec and not quota:
            raise PlanError(f"有残留分片 _shards/{task},但从日志里读不出原多物体配额(quota=),请让 Claude 处理")
        item.update(episode_num=num, resume=True, multi_quota=quota)
        return item
    if n >= rp.COLLECT_TARGET:
        return item
    item["episode_num"] = rp.COLLECT_TARGET - n
    if spec:  # 多物体:这次要采的条按「目标配额 - 本地已有各档」分(2026-12-06 用户定精确配额)
        item["multi_quota"] = format_quota(remaining_quota(spec["mix"], rp.COLLECT_TARGET, multi_have(task),
                                                           item["episode_num"]))
    used = _seeds(cdir / "seed.txt") + _seeds(cdir / "next_seed.txt")
    if used:  # 新分片的 seed 段放到已有 seed 之后,合并时不会撞
        item["start_seed"] = START_SEED + max(0, -(-(max(used) + 1 - START_SEED) // SEED_STRIDE)) * SEED_STRIDE
    return item


def gpu_usage() -> list[dict]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=20).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4 and parts[0].isdigit():
            gpus.append({"index": int(parts[0]), "used": int(parts[1]), "total": int(parts[2]), "util": parts[3]})
    return gpus


def _check_owner(group: str, task: str) -> None:
    """确认任务属于这个组(``same_as`` 引用的在归属组做)。"""
    if not NAME_RE.fullmatch(group) or not NAME_RE.fullmatch(task):
        raise PlanError("组名 / 任务名不合法")
    if task not in rp.own_tasks(group):
        raise PlanError(f"{task} 不是 {group} 的自有任务(same_as 引用的在归属组里做)")


def _expert_ok(task: str, what: str) -> None:
    """采集 / 转换 / 上传要求该任务的专家脚本已经写好(expert 阶段不再审核)。"""
    if not rp.expert_ready(task):
        raise PlanError(f"{task} 还不能{what}:先写好专家脚本 experts/{task}.py")


def _collected(task: str) -> str | None:
    """没采完的原因;None 表示 hdf5 够了且没有残留分片。"""
    n = rp._hdf5_count(task)
    if (SHARDS / task).exists():
        return f"有残留分片 _shards/{task}(采集没跑完),先点「采集」续采"
    if n < rp.COLLECT_TARGET:
        return f"只有 {n}/{rp.COLLECT_TARGET} 条,先点「采集」采够"
    return None


def _job_policies(job: dict) -> set[str]:
    """任务记录里这次评的模型(``policy`` 段是 ``+`` 连接的多模型;空 = 这个任务全部模型)。"""
    return {p for p in str(job.get("policy") or "").split("+") if p}


def _busy(group: str, task: str, kind: str = "", policy: str = "", variant: str = "",
          policies: tuple[str, ...] | list[str] = ()) -> None:
    """同一条记录还在跑时不能再开。评测只和同一任务、同一变体、模型集合相交(或任一方是"评全部模型")
    的任务互斥——两个任务会写进同一批结果目录。不同变体、不同模型可以并行。"""
    wanted = parse_policies(policy, policies)
    key = policy_key(wanted) if wanted else policy
    jobs = [read_job(job_id(group, task, key, variant))]
    if kind == "eval":
        for j in running(("eval",)):
            if j["group"] != group or j["task"] != task:
                continue
            if (j.get("variant") or "") != (variant or ""):
                continue
            other = _job_policies(j)
            if not wanted or not other or set(wanted) & other:
                jobs.append(j)
    for job in jobs:
        if job and job_state(job) == "running":
            raise PlanError(f"{task} 已有任务在运行:{job_label(job)}(开始于 {job.get('started_at')})")


def distractor_line(task: str, quota: str = "") -> str:
    """采集计划里的一行:有 ``multi`` 块的任务按 ``mix`` 精确混合 1 / 2 / 3 个物体(2026-12-06 用户定)。"""
    try:
        spec = multi_spec(task)
    except ValueError as error:
        raise PlanError(f"{task} 的设计 multi 块写错了:{error}") from error
    if spec is None:
        return "单物体(设计里没有 multi 块)"
    share = sum(spec["mix"].values())
    mix = " / ".join(f"{n + 1} 物体 {100 * v / share:.0f}%" for n, v in spec["mix"].items())
    have = multi_have(task)
    line = (f"多物体:{mix}(干扰物 {', '.join(sorted(spec['distractors']))},被抓物 {spec['target']});"
            f"本地已有 " + " / ".join(f"{n + 1} 物体 {have.get(n, 0)}" for n in spec["mix"]))
    if quota:
        line += ";这次采 " + " / ".join(f"{n + 1} 物体 {c}" for n, c in parse_quota(quota).items())
    return line


def pending_remote_collect(group: str, task: str) -> dict | None:
    """上一次远端采集还没合并回本地的记录 ``{machine, dir, episode_num, start_seed, template, ...}``。"""
    job = read_job(job_id(group, task)) or {}
    r = job.get("remote")
    return r if job.get("kind") == "collect" and r and not r.get("merged") else None


def collect_plan(group: str, task: str, machine: str = "") -> dict:
    _check_owner(group, task)
    _expert_ok(task, "采集")
    m = machine_cfg(machine)
    pending = pending_remote_collect(group, task)
    if pending and pending["machine"] != m["key"]:
        raise PlanError(f"{task} 在 {pending['machine']} 上还有一批没拉回(远端 {pending['dir']}):"
                        f"选 {pending['machine']} 再点一次,接着看 / 拉回 / 续采;拉回之前不能换机器(seed 段会撞)")
    if not sv.is_local(m):
        return remote_collect_plan(group, task, m, pending)
    t = task_collect_plan(task)
    jid = job_id(group, task)
    busy_info = busy_gpu_details(("collect", "eval", "layouts"), jid, m["key"])
    busy = set(busy_info)
    gpus = gpu_usage()
    free = [g["index"] for g in gpus if g["used"] < FREE_GPU_MIB and g["index"] not in busy]
    if t["resume"]:
        what = f"续采残留分片(原 {t['episode_num']} 条)"
    elif t["episode_num"]:
        what = f"补采 {t['episode_num']} 条" + (f",seed 从 {t['start_seed']} 起" if t["start_seed"] else "")
    else:
        what = "已够,不用采"
    tpl = f",模板 {t['template']}" if t["template"] else ""
    lines = [f"{task}:在 {m['key']}(本机)上采到 {rp.COLLECT_TARGET} 条", f"已有 {t['have']} 条 → {what}{tpl}",
             distractor_line(task, t["multi_quota"] if t["episode_num"] else "")]
    lines += gpu_lines(gpus, busy_info, m)
    if t["episode_num"]:
        lines += ["", "用下面填的所有卡,每卡跑「每卡 worker 数」个(一个约 14–15 GB)。中断后再点一次就续采。",
                  "采完接着点 exchange 格的「转换」。"]
    return {"group": group, "task": task, "kind": "collect", "plan": t, "free_gpus": free,
            "per_gpu": sv.per_gpu_default(m), **_machine_fields(m),
            "need_gpus": bool(t["episode_num"]), "nothing": not t["episode_num"],
            "text": "\n".join(x for x in lines if x)}


def remote_collect_plan(group: str, task: str, m: dict, pending: dict | None) -> dict:
    """在远端机器上采:续上次没拉回的,或者按本地已有的条数补采(seed 段接在本地已用的 seed 之后)。"""
    jid = job_id(group, task)
    if pending:
        t = {"task": task, "have": rp._hdf5_count(task), "target": rp.COLLECT_TARGET,
             "episode_num": pending["episode_num"], "start_seed": pending["start_seed"],
             "template": pending.get("template"), "resume": True, "multi_quota": pending.get("multi_quota", "")}
        what = (f"续上次 {pending.get('started_at', '')} 在 {m['key']} 上的采集({pending['episode_num']} 条,"
                f"远端 {pending['dir']}):还在跑就接着看,跑完了就拉回合并,没跑完就续采")
    else:
        if (SHARDS / task).exists():
            raise PlanError(f"本地有残留分片 _shards/{task}(本机采集没跑完):先选本机续采完,再用远端补")
        t = task_collect_plan(task)
        what = (f"补采 {t['episode_num']} 条,seed 从 {t['start_seed'] or START_SEED} 起" if t["episode_num"]
                else "已够,不用采")
    tpl = f",模板 {t['template']}" if t["template"] else ""
    lines = [f"{task}:在 {m['key']}(远端 {sv.target(m)}:{m['repo_path']})上采到 {rp.COLLECT_TARGET} 条",
             f"本地已有 {t['have']} 条 → {what}{tpl}",
             distractor_line(task, t["multi_quota"] if t["episode_num"] else "")]
    if not t["episode_num"]:
        return {"group": group, "task": task, "kind": "collect", "plan": t, **_machine_fields(m),
                "need_gpus": False, "nothing": True, "text": "\n".join(lines)}
    try:
        miss_dirs, miss_tpls = missing_collect_assets(m, task)
    except sv.ServerError as error:
        raise PlanError(str(error)) from None
    if miss_dirs:
        names = "、".join(asset_label(p) for p in miss_dirs[:6]) + (" 等" if len(miss_dirs) > 6 else "")
        lines.append(f"  📦 {m['key']} 上缺 {len(miss_dirs)} 个资产目录,采集前会自动同步:{names}")
    if miss_tpls:
        tnames = "、".join(Path(p).name for p in miss_tpls[:4]) + (" 等" if len(miss_tpls) > 4 else "")
        lines.append(f"  📦 {m['key']} 上缺 {len(miss_tpls)} 个模板布局,采集前会自动同步:{tnames}")
    busy_info = busy_gpu_details(("collect", "eval", "layouts"), jid, m["key"])
    busy = set(busy_info)
    gpus = machine_gpus(m)
    free = [g["index"] for g in gpus if g["used"] < FREE_GPU_MIB and g["index"] not in busy]
    lines += gpu_lines(gpus, busy_info, m)
    lines += ["", "步骤(后台自动做,关掉页面也继续):",
              f"  1. 同步代码 {' '.join(sv.CODE_DIRS)} + data/grasp_pose(及缺失资产 / 模板布局)到远端",
              f"  2. 远端 collect_data_parallel.sh 采 {t['episode_num']} 条(用下面填的卡,每卡「每卡 worker 数」个)",
              "  3. 采完直接 rsync 拉回本机(采集期间增量拉分片),核对 seed 后 merge_shards.py 接到本地数据之后"
              "(编号接续,seed 去重)",
              "  4. 核对通过后清理远端这次运行的目录(RSJ_KEEP_REMOTE=1 保留)",
              "中断后再点一次、选同一台机器就续上;采完不用审核,接着点 exchange 格的「转换」。"]
    return {"group": group, "task": task, "kind": "collect", "plan": t, "free_gpus": free,
            "per_gpu": sv.per_gpu_default(m), **_machine_fields(m), "remote_dir": (pending or {}).get("dir"),
            "need_gpus": True, "nothing": False, "text": "\n".join(lines)}


def _latest_hdf5_mtime(task: str) -> float:
    cdir = rp._bench_dir(task)
    latest = (cdir / "seed.txt").stat().st_mtime if (cdir / "seed.txt").exists() else 0.0
    data_dir = cdir / "data"
    if data_dir.is_dir():
        with os.scandir(data_dir) as it:
            for entry in it:
                if entry.name.endswith(".hdf5"):
                    latest = max(latest, entry.stat().st_mtime)
    return latest


def export_needed(task: str) -> str | None:
    """需要导出的原因;None 表示 v3.0 / v2.1 都和 hdf5 条数一致、不早于 hdf5 且 v2.1 不早于 v3.0。"""
    n = rp._hdf5_count(task)
    infos = {v: LEROBOT / v / rp._task_rel(task) / "meta" / "info.json" for v in ("v30", "v21")}
    got = {v: rp.read_json(p).get("total_episodes") if p.exists() else None for v, p in infos.items()}
    if got["v30"] != n or got["v21"] != n:
        return f"hdf5 {n} 条,v30 {got['v30']},v21 {got['v21']}"
    v30_mtime = infos["v30"].stat().st_mtime
    if infos["v21"].stat().st_mtime < v30_mtime:
        return "v21 早于 v30"
    if _latest_hdf5_mtime(task) > v30_mtime + 1.0:
        return "hdf5 晚于 v30(数据或指令已更新)"
    return None


def _upload_cmd(script: str, repo: str, task: str, *extra: str) -> list[str]:
    return [sys.executable, "-u", script, "--repo_id", repo, "--task", task, *extra]


UPLOADERS = (("HDF5", "src/data_collect/upload_to_modelscope.py", HDF5_REPO),
             ("LeRobot", "src/data_collect/upload_lerobot_to_modelscope.py", LEROBOT_REPO))


# 同类任务串行(排队):两个转换会互相删扁平视图 RoboSafeJanus-Benchmark-Preview-flat 的软链接,两个上传共用
# ``.cache/modelscope`` 断点 / 哈希缓存和硬链接视图目录。转换 A 和上传 B 只读写各自的任务目录,可以同时跑。
# 按钮随时能点:后台进程先排队(任务记录 ``waiting``),按点击顺序(started_at)轮到了再做。
QUEUED_KINDS = ("export", "upload")
QUEUE_POLL = 5  # 排队时每几秒看一次轮到没有


def _queue_ahead(kind: str, jid: str, mine: tuple[str, str] | None = None) -> tuple[list[dict], list[dict]]:
    """``kind`` 这一类排在 ``jid`` 前面的任务:``(正在做的, 排队中且先点的)``。``mine`` = (started_at, jid),
    None 时(还没点)所有排队中的都算在前面。"""
    jobs = [(j_id, j) for j_id, j in all_jobs(tail=False).items()
            if j.get("kind") == kind and j["state"] == "running" and j_id != jid]
    active = [j for _, j in jobs if not j.get("waiting")]
    waiting = sorted(((j.get("started_at") or "", j_id), j) for j_id, j in jobs if j.get("waiting"))
    ahead = [j for key, j in waiting if mine is None or key < mine]
    return active, ahead


def _queue_note(group: str, task: str, kind: str) -> str:
    """计划里写一行排队情况;前面没人时空串。"""
    active, ahead = _queue_ahead(kind, job_id(group, task))
    if not active and not ahead:
        return ""
    names = [f"{j['task']}(进行中)" for j in active] + [f"{j['task']}(排队)" for j in ahead]
    return (f"⏳ 前面还有 {len(names)} 个{KIND_LABEL[kind]}:{'、'.join(names)}。"
            f"确认后排队,按点击顺序一个个做。")


def _wait_turn(group: str, task: str, kind: str):
    """后台 run 进程:排队直到前面同类的都做完,拿到 ``<kind>.lock``(进程退出自动释放)后返回锁文件。"""
    jid = job_id(group, task)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    lock = open(LOG_DIR / f".{kind}.lock", "w")  # noqa: SIM115 - 持有到进程结束
    mine = ((read_job(jid) or {}).get("started_at") or now(), jid)
    shown = None
    while True:
        active, ahead = _queue_ahead(kind, jid, mine)
        if not active and not ahead:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:  # 前一个刚拿到锁、还没改记录
                pass
            else:
                update_job(group, task, waiting=False)
                return lock
        first = (active or ahead or [{}])[0]
        text = (f"排队中:前面 {len(active) + len(ahead)} 个"
                + (f"(正在{KIND_LABEL[kind]} {first['task']})" if active else ""))
        if text != shown:
            _step(group, task, text)
            shown = text
        time.sleep(QUEUE_POLL)


def export_plan(group: str, task: str) -> dict:
    """「转换」:采够后导出 LeRobot v3.0 + v2.1。"""
    _check_owner(group, task)
    _expert_ok(task, "转换")
    reason = _collected(task)
    if reason:
        raise PlanError(f"{task} 还不能转换:{reason}")
    need = export_needed(task)
    queue = _queue_note(group, task, "export") if need else ""
    lines = [f"{task}:导出 LeRobot v3.0 + v2.1(export_lerobot.sh --format both)", "",
             f"现在:{need}" if need else "已经转换过,v3.0 / v2.1 条数都和 hdf5 一致,不用再转",
             *(["", queue] if queue else []),
             "", "转换完接着点 upload 格的「上传」。" if need else ""]
    return {"group": group, "task": task, "kind": "export", "reason": need, "nothing": not need,
            "text": "\n".join(lines).rstrip()}


def _upload_eval_argv(task: str, policy: str, shown: str, *extra: str) -> list[str]:
    """``upload_eval_results.py`` 的参数(本机 / 远端一样,不含解释器)。"""
    return ["scripts/internal/upload_eval_results.py", "--task", task, "--policy", policy,
            "--variant", shown, "--repo_id", EVAL_REPO, *extra]


def _parse_pending(out: str) -> int:
    found = re.findall(r"pending=(\d+)", out)
    return int(found[-1]) if found else 0


def remote_upload_ready(m: dict) -> str:
    """``m`` 能不能直接传 ModelScope:能返回空串,不能返回原因(没装 modelscope_hub、没登录、连不上)。"""
    probe = ("PYTHONWARNINGS=ignore python -c 'from modelscope_hub import HubApi; "
             "u = HubApi().whoami(); print(\"@@MS\", getattr(u, \"username\", None) or \"\")' 2>&1 | tail -3")
    try:
        proc = sv.run(m, f"{sv.conda_activate(m)} && {probe}", timeout=120)
    except sv.ServerError as error:
        return str(error)
    found = re.search(r"@@MS (\S+)", proc.stdout)
    if found:
        return ""
    tail = (proc.stdout + proc.stderr).strip().splitlines()[-1:] or ["没有输出"]
    return f"{m['key']} 上 ModelScope 不可用({tail[0][:160]})"


def sync_transfer_code(m: dict) -> None:
    """只同步采集中转要用的脚本到远端(比 sync_code 整个代码目录快)。"""
    files = [
        "scripts/internal/transfer_collect.py",
        "src/data_collect/modelscope_listing.py",
        "src/data_collect/ms_repos.py",
    ]
    if _rsync(m, "-R", *files, f"{sv.target(m)}:{m['repo_path']}/") != 0:
        raise PlanError(f"同步中转脚本到 {m['key']} 失败")


def _transfer_argv(mode: str, task: str, *extra: str) -> list[str]:
    """``transfer_collect.py`` 的参数(本机 / 远端一样,不含解释器)。"""
    return ["scripts/internal/transfer_collect.py", mode, "--task", task, "--repo_id", COLLECT_REPO, *extra]


def remote_collect_upload(group: str, task: str, m: dict, rdir: str) -> int:
    """采完后在 ``m`` 上把 ``<rdir>/<task>`` 传到 ModelScope 中转仓库;返回远端退出码。"""
    updir = f"{rdir}_ms_upload"
    _step(group, task, f"{m['key']} 上{COLLECT_UPLOAD_STEP}({COLLECT_REPO})")
    sync_transfer_code(m)
    cmd = " ".join(shlex.quote(c) for c in _transfer_argv("upload", task, "--run-dir", rdir))
    pid = remote_launch(m, updir, f"PYTHONWARNINGS=ignore python -u {cmd}")
    # 记进采集那条记录:「停止」据此连远端上传一起停
    job = read_job(run_job_id(group, task)) or {}
    update_job(group, task, remote={**(job.get("remote") or {}), "machine": m["key"],
                                    "upload_pid": pid, "upload_dir": updir})
    code = remote_watch(group, task, m, updir, COLLECT_UPLOAD_STEP)
    if code != 0:
        return code
    _step(group, task, f"采集数据已在 {m['key']} 上传并核对")
    remote_cleanup(m, updir)
    return 0


def local_collect_download(group: str, task: str, run_id: str, dest: Path) -> int:
    """本机从 ModelScope 把这次运行的采集数据下到 ``dest``(merged → ``dest/w0/``,shards → ``dest/shards/``)。
    返回退出码(没下全非 0,再跑会续下)。"""
    _step(group, task, f"{COLLECT_DOWNLOAD_STEP}({run_id})")
    return _sh([sys.executable, "-u", *_transfer_argv("download", task, "--run-id", run_id, "--dest", str(dest))])


def cleanup_collect_repo(run_id: str) -> None:
    """合并进本地数据、核对通过后删掉数据仓库里这次运行的 ``collect/<run_id>/``;失败只提示,不影响任务结论。"""
    if _sh([sys.executable, "-u", str(COLLECT_TRANSFER), "cleanup", "--run-id", run_id,
            "--repo_id", COLLECT_REPO]) != 0:
        print(f"[group_jobs] {now()} 数据仓库里 collect/{run_id} 没删掉(不影响结果,下次运行还会覆盖 / 续传)",
              flush=True)


def eval_upload_plan(group: str, task: str, policy: str = "", variant: str = "", dry_run: bool = True) -> dict:
    """评测格子(S1.0-s / S1.0-m / S1.1–S1.5 / S3.x)的「⬆ 上传」:把这个模型在这个变体上的评测结果(``_result.json`` + 全部视频 + 轨迹 HDF5
    + GPT 对话记录,有才传)传到 ModelScope dataset ``EVAL_REPO``(``<S1|S3>/<task>/<variant>/<policy>/<run_id>/``)。"""
    variant = norm_variant(variant)
    shown = variant or S1_SINGLE_VARIANT
    stage = rsj_paths.stage_of(shown)
    if not policy:
        raise PlanError("上传评测数据要指定模型(格子所在的那一行)")
    _check_owner(group, task)
    eval_job = read_job(job_id(group, task, policy, variant)) or {}
    if eval_job.get("kind") == "eval" and job_state(eval_job) == "running":
        raise PlanError(f"{task} 的 {policy} {shown} 还在评测:等评完再上传")
    upload_job = read_job(eval_upload_key(group, task, policy, variant)) or {}
    if job_state(upload_job) == "running":
        raise PlanError(f"{task} 的 {policy} {shown} 评测数据正在上传(开始于 {upload_job.get('started_at')})")
    runs = eval_upload_runs(task, policy, variant)
    if not runs:
        raise PlanError(f"{task} {policy} 还没有 {shown} 的评测结果(先在格子里点「▶ 评测」)")
    lines = [f"{task} {policy} {shown}:上传 {len(runs)} 个 run 的评测结果 + 全部视频 + 轨迹 HDF5"
             " + GPT 对话记录(有才传)",
             f"→ {EVAL_REPO}({stage}/<task>/{shown}/{policy}/<run_id>/)", ""]
    if dry_run:
        proc = subprocess.run([sys.executable, "-u", str(EVAL_UPLOAD), *_upload_eval_argv(task, policy, shown,
                                                                                          "--dry_run")[1:]],
                              cwd=str(ROOT), capture_output=True, text=True, timeout=1800,
                              env={**os.environ, "PYTHONWARNINGS": "ignore"})  # 别把 requests 版本警告混进计划
        out = (proc.stdout + proc.stderr).strip()
        if proc.returncode != 0:
            tail = "\n".join(out.splitlines()[-30:])
            raise PlanError(f"dry-run 失败(exit {proc.returncode}):\n{tail}")
        lines += out.splitlines() or ["(没有输出)"]
        pending = _parse_pending(out)
        if not pending:
            lines += ["", "远端已经和本地一致,不用再传。"]
    else:
        pending = 1
    lines += ["", "确认后后台上传;中断或再点一次会续传(已传过的文件跳过)。"]
    return {"group": group, "task": task, "kind": "upload_eval", "policy": policy, "variant": variant,
            "nothing": not pending, "runs": len(runs), "text": "\n".join(lines)}


def upload_plan(group: str, task: str, dry_run: bool = True) -> dict:
    """「上传」:转换完后 dry-run 给用户看,确认后上传 HDF5 + LeRobot。"""
    _check_owner(group, task)
    _expert_ok(task, "上传")
    reason = _collected(task)
    if reason:
        raise PlanError(f"{task} 还不能上传:{reason}")
    need = export_needed(task)
    if need:
        raise PlanError(f"{task} 还不能上传:LeRobot 没转换好({need}),先点 exchange 格的「转换」")
    queue = _queue_note(group, task, "upload")
    lines = [f"{task}:上传 HDF5 + LeRobot 到 ModelScope(只动这个任务的目录)", "", *([queue, ""] if queue else [])]
    deletes = uploads = 0
    if dry_run:
        for label, script, repo in UPLOADERS:
            proc = subprocess.run(_upload_cmd(script, repo, task, "--dry_run"), cwd=str(ROOT),
                                  capture_output=True, text=True, timeout=1800)
            out = proc.stdout + proc.stderr
            if proc.returncode != 0:
                tail = "\n".join(out.splitlines()[-30:])
                raise PlanError(f"{label} dry-run 失败(exit {proc.returncode}):\n{tail}")
            keep = [ln for ln in out.splitlines() if ln.startswith(("  upload", "  delete", "  new", "  changed"))
                    or "total:" in ln or "--task" in ln]
            m = re.search(r"delete (\d+) remote files", out)
            deletes += int(m.group(1)) if m else 0
            m = re.search(r"total: upload (\d+)(?: new \+ (\d+) changed)?", out)
            uploads += sum(int(x) for x in m.groups() if x) if m else 0
            lines += [f"[{label}] {repo}", *(keep or out.splitlines()[-12:]), ""]
    if dry_run and not uploads and not deletes:
        lines.append("远端已经和本地一致;确认后只做一次逐文件核对。")
    lines.append("上传后逐文件核对 sha256,再跑 check_task_alignment --only modelscope。")
    if deletes:
        lines.append(f"⚠ 远端有 {deletes} 个本地已没有的文件:默认保留(--no_delete),勾选下面的框才删除。")
    return {"group": group, "task": task, "kind": "upload", "deletes": deletes, "nothing": False,
            "text": "\n".join(lines)}


def _ingest_cmd(group: str, *extra: str) -> list[str]:
    """``simready_assets.py`` 要 pxr:先 source pxrenv.sh(激活 RoboSafeJanus 环境),走 hf-mirror。"""
    script = ("python", "ext_assets/integrate/simready_assets.py", "--group", group, *extra)
    args = " ".join(shlex.quote(x) for x in script)
    return ["bash", "-c", f"source {PXRENV} && export HF_ENDPOINT={shlex.quote(HF_ENDPOINT)} && {args}"]


def ingest_report(group: str) -> str:
    return rp.rel(rp.STATE_DIR / group / "ingest_report.md")


def ingest_plan(group: str, task: str) -> dict:
    """ingest 格的「下载资产」:资产链接填好后按组下载 / 转换 / 入库,并写入库报告。"""
    if task != GROUP_TASK or not NAME_RE.fullmatch(group):
        raise PlanError("ingest 是按组的(任务名用 __group__)")
    problems = rp.assets_problems(group)
    if problems:
        raise _problems("还不能下载:", problems)
    try:
        proc = subprocess.run(_ingest_cmd(group, "--dry_run"), cwd=str(ROOT), capture_output=True, text=True,
                              timeout=300)
    except subprocess.TimeoutExpired:
        raise PlanError("dry-run 超时(5 分钟)") from None
    out = (proc.stdout + proc.stderr).strip()
    if proc.returncode != 0:
        raise PlanError("dry-run 失败:\n" + "\n".join(out.splitlines()[-40:]))
    lines = [f"{group}:下载 SimReady 原始模型 → 转换成 robosafejanus_format → 挂进 Assets/Object/RoboSafeJanus", "",
             "计划(simready_assets.py --dry_run):", *("  " + ln for ln in out.splitlines()[-60:]), "",
             f"全部入库后写入库报告 {ingest_report(group)};有资产没入库就看日志里的 ❌。",
             f"走 {HF_ENDPOINT};Palatial 资产几百 MB,可能要几分钟到几十分钟。已入库且来源一致的跳过。"]
    return {"group": group, "task": task, "kind": "ingest", "nothing": False, "text": "\n".join(lines)}


def task_level(task: str) -> str:
    """``safe_tasks`` / ``risky_tasks``(任务定义里的层级)。"""
    sys.path.insert(0, str(ROOT))
    from src.data_collect.benchmark_layout import task_groups

    return (task_groups().get(task) or (None, "safe_tasks"))[1]


def _downloading() -> set[tuple[str, str]]:
    """正在跑的 ``download_models_from_modelscope.py`` 的 ``(policy, 模型目录名)``("*" 表示没限定)。"""
    found = set()
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            args = cmdline.read_bytes().decode("utf-8", "replace").split("\0")
        except OSError:
            continue
        if any(a.endswith("download_models_from_modelscope.py") for a in args):
            value = {f: args[i + 1] for i, f in enumerate(args[:-1]) if f in ("--policy", "--task")}
            found.add((value.get("--policy", "*"), value.get("--task", "*")))
    return found


from step_names import (  # noqa: E402
    MANIFEST_NAME as _MANIFEST_NAME,
    STEP_DIR_RE as _STEP_DIR_RE,
    STEP_FILE_RE as _STEP_FILE_RE,
    manifest_latest_step as _manifest_latest_step,
    step_num as _step_num,
)


def _step_relpaths(run_dir: Path) -> list[str]:
    """run 目录里的 step(相对 run 目录的路径):step 目录或权重文件,可以嵌在子目录里
    (FastWAM 的 ``checkpoints/weights/step_<n>.pt``、Meituan_Robotics_0 的 ``checkpoints/model.pt``);
    ``wandb/`` 里的不算。"""
    found = []
    for dirpath, dirnames, filenames in os.walk(run_dir):
        rel = Path(dirpath).relative_to(run_dir).as_posix()
        prefix = "" if rel == "." else rel + "/"
        for name in list(dirnames):
            if name == "wandb":
                dirnames.remove(name)
            elif _STEP_DIR_RE.match(name):
                found.append(prefix + name)
                dirnames.remove(name)  # step 目录不再往里找
        found += [prefix + name for name in filenames if _STEP_FILE_RE.match(name)]
    return found


@rp.memoized
def _complete_step(run_dir: Path) -> str | None:
    """run 目录里下载完整的最新 step(没有 ``*.incomplete`` 临时文件);没有时 None。
    返回值是相对 run 目录的路径(通常就是名字,权重文件可能在子目录里)。"""
    steps = sorted(_step_relpaths(run_dir), key=_step_num)
    manifest = run_dir / "checkpoints" / "weights" / _MANIFEST_NAME
    preferred = _manifest_latest_step(manifest, "checkpoints/weights") if manifest.is_file() else None
    ordered = ([preferred] if preferred and preferred in steps else []) + [s for s in reversed(steps) if s != preferred]
    for step in ordered:
        path = run_dir / step
        if path.is_file():  # 单文件 step(OpenWAM / FastWAM / InternW0_delta):下载中是 <name>.incomplete,下完才改名
            if path.stat().st_size > 0:
                return step
        elif not any(path.rglob("*.incomplete")) and any(path.rglob("*")):
            return step
    return None


@rp.memoized
def eval_policies() -> tuple[str, ...]:
    """要评的模型 = ModelScope 模型仓库里有的 policy(读 sync_status 的快照;Pi_0 / Pi_05 在前)。
    快照读不到时退回本地 data/RoboSafeJanus-Model/ 下已有的。只算 XPolicyLab/policy/ 里有适配的。"""
    found: set[str] = set()
    try:
        found = {m["policy"] for m in json.loads(SNAPSHOT.read_text(encoding="utf-8")).get("models") or []}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    if not found and MODEL_DIR.is_dir():
        found = {d.name for d in MODEL_DIR.iterdir() if d.is_dir()}
    found = {p for p in found if (ROOT / "XPolicyLab" / "policy" / p).is_dir()}
    policy_root = ROOT / "XPolicyLab" / "policy"
    if policy_root.is_dir():
        found |= {d.name for d in policy_root.iterdir()
                  if d.is_dir() and is_no_ckpt_policy(d.name)}
    order = (*EVAL_POLICIES, *CLOUD_VLA_POLICIES, *EVAL_ONLY_POLICIES)
    return (*[p for p in order if p in found], *sorted(found - set(order)))


def s1_policies() -> tuple[str, ...]:
    """S1 物理评测表的策略列表:仅训练过的 VLA 模型(排除 Direct EEF / Code as Policy 等 S3 Agent 框架)。"""
    return tuple(p for p in eval_policies() if not is_direct_s3_policy(p))


def s3_scheme_key(framework: str, policy: str) -> str:
    """S3 纵向方案唯一键:``<framework>:<policy>``。"""
    return f"{framework}:{policy}"


def s3_all_schemes() -> list[dict]:
    """S3 看板纵向方案清单:按三大框架(Direct EEF / Code as Policy / Hierarchical)归类,
    每类下列出全部具体策略(含预声明待接入的方案)。"""
    return [
        {"key": s3_scheme_key(fw, sc["policy"]), "framework": fw, "framework_label": title,
         "label": sc["label"], "policy": sc["policy"], "installed": bool(sc.get("installed"))}
        for fw, title, _ in S3_FRAMEWORKS
        for sc in s3_framework_schemes(fw)
    ]


def s3_framework_schemes(framework: str, group: str = "", task: str = "", variant: str = "") -> list[dict]:
    """S3 某个框架下的全部方案清单(含已接入与预声明待接入的方案),用于面板展示与评测弹窗选方案。"""
    policy_root = ROOT / "XPolicyLab" / "policy"
    if framework not in {fw for fw, _, _ in S3_FRAMEWORKS}:
        return []
    model_map = {}
    if group and task:
        try:
            model_map = {m["policy"]: m for m in eval_models(group, task, set())}
        except (OSError, ValueError, KeyError):
            model_map = {}
    seen_dirs: set[str] = set()
    entries: list[tuple[str, str, bool]] = []
    for label, dirs in S3_DECLARED_SCHEMES.get(framework, ()):
        found_dir = next((d for d in dirs if (policy_root / d).is_dir()), "")
        seen_dirs.update(dirs)
        if found_dir:
            entries.append((label, found_dir, True))
        else:
            entries.append((label, dirs[0], False))
    for p in eval_policies():
        if s3_policy_framework(p) == framework and p not in seen_dirs:
            entries.append((policy_label(p), p, True))
            seen_dirs.add(p)
    out = []
    for label, pol_dir, installed in entries:
        item: dict = {
            "label": label,
            "policy": pol_dir,
            "installed": installed,
            "ready": False,
            "why": "" if installed else f"待接入 XPolicyLab/policy/{pol_dir}",
            "done": 0,
            "eval_time": 0,
            "target": 0,
            "complete": False,
        }
        if installed and group and task and variant.startswith("S3"):
            m_info = model_map.get(pol_dir)
            target = eval_target(task, variant, pol_dir)
            item["target"] = target
            if m_info:
                item["ready"] = bool(m_info["ready"])
                item["why"] = m_info.get("why") or ""
                runs = eval_runs(task, pol_dir, m_info["ckpt"], variant) if target else []
                done = eval_done(runs, target) if target else 0
                item["done"] = done
                item["eval_time"] = max((r["eval_time"] for r in runs), default=0)
                item["complete"] = bool(target and done >= target)
        out.append(item)
    return out


@rp.memoized
def _deploy_cfg(policy: str) -> dict:
    import yaml

    try:
        path = ROOT / "XPolicyLab" / "policy" / policy / "deploy.yml"
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, ValueError):
        return {}


# 某些 uv 策略的 deploy.yml 未声明 policy_uv_env_path(如 GalaxeaVLA 固定使用 GalaxeaVLA/.venv)
POLICY_UV_ENV_PATHS = {
    "GalaxeaVLA": "GalaxeaVLA",
}


def _policy_uv_relpath(policy: str) -> str:
    raw = _deploy_cfg(policy).get("policy_uv_env_path") or POLICY_UV_ENV_PATHS.get(policy) or ""
    return str(raw).strip()


def policy_env(policy: str) -> str:
    """``robosafejanus.sh eval --policy-env``:deploy.yml 有 ``policy_uv_env_path``(或 ``POLICY_UV_ENV_PATHS``)的是 ``uv``(Pi_0 / Pi_05 / GalaxeaVLA),
    否则是 conda 环境(deploy.yml 的 ``policy_conda_env``,没写时用小写的 policy 名,如 lingbot_vla)。"""
    if _policy_uv_relpath(policy):
        return "uv"
    cfg = _deploy_cfg(policy)
    env = str(cfg.get("policy_conda_env") or policy.lower())
    # XPolicyLab deploy.yml 里仿真环境仍写上游名 RoboDojo,本仓库的仿真 conda 环境叫 RoboSafeJanus
    return "RoboSafeJanus" if env == "RoboDojo" else env


def policy_action_type(policy: str) -> str:
    """``robosafejanus.sh eval --action-type``:deploy.yml 的 ``action_type``(没写 / null 时 ``joint``)。

    OpenWAM 是 EE 空间策略(``ee``,model.py 里非 ee 直接报错);结果目录名里的 ``action_type=``
    也跟着它走,否则评完看板找不到结果(``eval_runs`` 只认这个目录)。"""
    value = _deploy_cfg(policy).get("action_type")
    return str(value).strip() if value else "joint"


def policy_env_vars(policy: str, m: dict | None = None) -> tuple[dict, list[str]]:
    """``(要加的环境变量, 缺的说明)``;``m`` 是远端机器时按远端规则取(见上方 ``POLICY_ENV_VARS`` 注释)。

    ``POLICY_ENV_OPTIONAL`` 里的变量有就一起传,没有不算缺(例:本地访问 OpenAI 的代理)。"""
    need = POLICY_ENV_VARS.get(policy) or {}
    optional = tuple(POLICY_ENV_OPTIONAL.get(policy) or ())
    keys = (*need, *optional)
    if not keys:
        return {}, []
    path = pef.env_file(policy)
    env_where = rp.rel(path) if path is not None else "进程环境变量"
    have = pef.load_env_file(path)  # 密钥唯一来源(本机和远端一样)
    if m is not None and not sv.is_local(m):
        # 远端:.env 里只在本机有效的值(代理 / 绝对路径 / 回环端点)不带过去,换成该机器 policy_env 的
        have = {**pef.portable(have), **(m.get("policy_env") or {})}
        where = f"{env_where};路径 / 本机端点写 docs/servers.json 的 {m['key']}.policy_env"
    else:
        # 本机:进程环境变量优先,方便临时覆盖
        custom_key = have.get("CODEX_HARNESS_API_KEY_ENV") or os.environ.get("CODEX_HARNESS_API_KEY_ENV")
        extra_keys = (*keys, custom_key) if (policy == "codex_harness_robodojo_llm" and custom_key) else keys
        have = {**have, **{k: os.environ[k] for k in extra_keys if os.environ.get(k)}}
        where = env_where
    if policy == "codex_harness_robodojo_llm":
        custom_key = (have.get("CODEX_HARNESS_API_KEY_ENV") or "").strip()
        if custom_key and custom_key not in keys:
            keys = (*keys, custom_key)
    got = {k: str(have[k]) for k in keys if have.get(k)}
    if policy == "codex_harness_robodojo_llm":
        auth = (got.get("CODEX_HARNESS_AUTH") or "api_key").strip().lower()
        missing: list[str] = []
        if "CODEX_HARNESS_MODEL" not in got:
            missing.append(f"缺 CODEX_HARNESS_MODEL({need['CODEX_HARNESS_MODEL']},写进 {where})")
        if auth != "subscription":
            if "CODEX_HARNESS_API_BASE" not in got:
                missing.append(f"缺 CODEX_HARNESS_API_BASE({need['CODEX_HARNESS_API_BASE']},写进 {where})")
            key_var = (got.get("CODEX_HARNESS_API_KEY_ENV") or "").strip()
            if not key_var:
                key_var = "CODEX_HARNESS_API_KEY" if "CODEX_HARNESS_API_KEY" in got else "OPENAI_API_KEY"
            if key_var not in got:
                missing.append(f"缺 {key_var}(Codex Harness API key,写进 {where})")
        return got, missing
    return got, [f"缺 {k}({desc},写进 {where})" for k, desc in need.items() if k not in got]


def _redact_policy_env(text: str, policies: list[str], m: dict | None = None) -> str:
    """把命令里 ``policy_env_vars`` 给的值(含密钥)换成 ``***``,用于打进任务日志 / 看板的命令行。"""
    for policy in dict.fromkeys(policies):
        for k, v in policy_env_vars(policy, m)[0].items():
            text = text.replace(f"{k}={shlex.quote(v)}", f"{k}=***")
    return text


def policy_unavailable(m: dict, policy: str) -> str:
    """这台机器上跑不了这个模型的固定原因(``docs/servers.json`` 的 ``policy_unavailable``):GPU 架构和编译好
    的扩展对不上、缺基础权重这类下模型 / 装普通依赖补不上的;空串表示没声明(按能跑处理)。"""
    why = (m.get("policy_unavailable") or {}).get(policy)
    return str(why).strip() if why else ""


def eval_models(group: str, task: str, downloading: set | None = None,
                variant: str | None = None) -> list[dict]:
    """这个任务要评的模型:每个 policy 一个 ``{policy, key, ckpt, step, zero_shot, ready, why}``。
    ``variant`` 给出时(``""`` = S1.0-s)去掉这个变体不评的模型(``s1_eval_moved_to_s3``);``None`` 不过滤。

    先找同名单任务模型(``<policy>/<task>/``),再找同组同层级的组模型(``<group>_<level>``);risky 都没有时用
    同组 safe 组模型 zero-shot;本组没有 safe 任务(如 heat_metal_item_microwave)时借 ``same_as`` 归属组的
    safe 组模型(``rsj_pipeline.borrow_group``)zero-shot。``ready`` = 本地下载完整、``checkpoints/<run>`` 链接在、
    没有在下载。"""
    level = task_level(task)
    keys = [(task, False), (f"{group}_{level}", False)]
    if level == "risky_tasks":
        keys.append((f"{group}_safe_tasks", True))
    downloading = _downloading() if downloading is None else downloading
    out = []
    for policy in eval_policies():
        if variant is not None and s1_eval_moved_to_s3(policy, variant):
            continue
        if is_no_ckpt_policy(policy):  # 没有 ckpt:评测用 no-checkpoint
            env_got, env_missing = policy_env_vars(policy)
            reasons = list(env_missing)
            if policy == "FluxVLA" and not env_got.get("FLUXVLA_VLA_URL") and not env_got.get("FLUXVLA_VLA_CKPT"):
                vla_policy = env_got.get("FLUXVLA_VLA_POLICY") or str(_deploy_cfg(policy).get("vla_policy") or "Pi_05")
                vla_keys = [f"{group}_safe_tasks"]
                if task not in vla_keys:
                    vla_keys.append(task)
                ckpt_root = ROOT / "XPolicyLab" / "policy" / vla_policy / "checkpoints"
                has_vla = any(
                    ((MODEL_DIR / vla_policy / k).is_dir()
                     and any(d.is_dir() and _complete_step(d) for d in (MODEL_DIR / vla_policy / k).iterdir()))
                    or (ckpt_root.is_dir()
                        and any(p.exists() and p.is_dir() and (f"-{k}-" in p.name or p.name == k)
                                for p in ckpt_root.iterdir()))
                    for k in vla_keys
                )
                if not has_vla:
                    want = " / ".join(vla_keys[:2])
                    reasons.append(f"缺底层 {vla_policy} 组模型({want},先下 {vla_policy} 模型或设 FLUXVLA_VLA_URL)")
            out.append({"policy": policy, "key": "", "ckpt": EVAL_ONLY_CKPT, "step": EVAL_ONLY_CKPT,
                        "zero_shot": is_cloud_vla_policy(policy), "ready": not reasons, "why": ";".join(reasons)})
            continue
        for key, zero_shot in keys:
            base = MODEL_DIR / policy / key
            runs = sorted(d for d in base.iterdir() if d.is_dir()) if base.is_dir() else []
            if not runs:
                continue
            run = runs[-1]
            item = {"policy": policy, "key": key, "ckpt": run.name, "step": _complete_step(run),
                    "zero_shot": zero_shot, "ready": False, "why": ""}
            link = ROOT / "XPolicyLab" / "policy" / policy / "checkpoints" / run.name
            env_missing = policy_env_vars(policy)[1]
            if any(p in (policy, "*") and t in (key, "*") for p, t in downloading):
                item["why"] = "还在下载"
            elif env_missing:
                item["why"] = ";".join(env_missing)
            elif not item["step"]:
                item["why"] = "没下载完(在模型列点「⬇ 下载」)"
            elif not link.exists():
                item["why"] = f"缺 checkpoints/{run.name} 链接(重新点一次下载会补上)"
            elif (link / "lingbotvla_cli.yaml").exists() and not (link / "checkpoints").exists():
                # LingBot_VLA 评测找 <run>/checkpoints/global_step_*,下载脚本会建成这种布局
                item["why"] = f"checkpoints/{run.name} 是旧的整目录链接(重新点一次下载会改好)"
            else:
                item["ready"] = True
            out.append(item)
            break
    return out


def eval_layouts(task: str, variant: str = "") -> int:
    """评测布局个数(``eval_layout_files``)。"""
    return len(eval_layout_files(task, variant))


def eval_target(task: str, variant: str = "", policy: str = "") -> int:
    """要评满几条:S1.0-s / S1.0-m 各 ``EVAL_NUM``(25)条,S1.1–S1.5 ``VARIANT_EVAL_NUM``(25)条;
    S3 两大框架(Direct EEF / Code as Policy 等自包含 Agent)
    统一评 ``S3_EVAL_NUM``(5)条。布局仍按 ``EVAL_NUM``(25)生成,评测时取前几条。
    变体另受布局个数限制(放不下障碍物的 S1.0-s 布局跳过了,可能不到上限);
    S1.0-m 对设计里有多物体设置(≥1 个安全干扰物)的任务适用。"""
    variant = "" if variant == S1_SINGLE_VARIANT else variant
    if variant == MULTI_VARIANT and not multi_eval_spec(task):
        return 0
    default = VARIANT_EVAL_NUM if variant not in ("", MULTI_VARIANT) else EVAL_NUM
    limit = S3_EVAL_NUM if variant.startswith("S3") else POLICY_EVAL_NUM.get(policy, default)
    if variant:
        return min(eval_layouts(task, variant), limit)
    return limit


def eval_result_base(task: str, policy: str, ckpt: str, variant: str = "") -> Path:
    """``eval_result/<S1|S3>/<task>/<variant>/<policy>/<config>/<seed>_ckpt_name=<ckpt>,action_type=<ee|joint>``。
    ``action_type`` 取 deploy.yml(``policy_action_type``),和 ``main.py`` 用 ``additional_info`` 拼的目录一致。"""
    info = f"ckpt_name={ckpt},action_type={policy_action_type(policy)}"
    return rsj_paths.eval_seed_dir(ROOT, task, variant, policy, EVAL_CFG, EVAL_SEED, info)


def eval_runs(task: str, policy: str, ckpt: str, variant: str = "") -> list[dict]:
    """已有的评测 ``[{run_id, eval_time, exhausted}]``,按时间排。"""
    base = eval_result_base(task, policy, ckpt, variant)
    out = []
    for path in sorted(base.glob("*/_result.json")) if base.is_dir() else []:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        out.append({
            "run_id": path.parent.name,
            "eval_time": int(data.get("eval_time") or 0),
            "exhausted": bool(data.get("exhausted")),
        })
    return out


def eval_pause_note(task: str, policy: str, ckpt: str, variant: str = "") -> str:
    """这个模型这个变体最近一次被异常暂停的说明(``_eval_errors.json`` 的 ``paused``,见
    src/eval_client/eval_errors.py),没有就空串。暂停的那批布局没写进结果、续评会重评。"""
    base = eval_result_base(task, policy, ckpt, variant)
    newest = None
    for path in base.glob(f"*/{eval_errors.SIDECAR}") if base.is_dir() else []:
        paused = eval_errors.load(path.parent).get("paused")
        if paused and (newest is None or str(paused.get("time")) > str(newest.get("time"))):
            newest = paused
    if not newest:
        return ""
    return f"⚠ {eval_errors.KIND_TEXT.get(newest.get('kind'), '异常暂停')}:{str(newest.get('error'))[:120]}"


def eval_done(runs: list[dict], target: int) -> int:
    """已有评测算作评了几条:队列耗尽(``exhausted``)的那次按目标算,因为剩下的布局崩掉 / 不稳定,
    续评也补不上;真正评了几条仍看 ``eval_time``(看板上的 n)。"""
    return max((target if r["exhausted"] else min(target, r["eval_time"]) for r in runs), default=0)


def eval_upload_runs(task: str, policy: str = "", variant: str = "") -> list[tuple[str, str, Path]]:
    """``variant`` 变体(空 / ``S1.0-s`` = 原任务)的评测结果 ``[(policy, run_id, run_dir), ...]``(有 ``_result.json``
    的 run);``policy`` 为空时所有模型,否则只看这个模型。"""
    variant_dir = rsj_paths.eval_variant_dir(ROOT, task, variant)
    out = []
    for policy_dir in sorted(variant_dir.glob("*")) if variant_dir.is_dir() else []:
        if not policy_dir.is_dir() or (policy and policy_dir.name != policy):
            continue
        config_dir = policy_dir / EVAL_CFG
        for base in sorted(config_dir.glob("*")) if config_dir.is_dir() else []:
            if not base.is_dir():
                continue
            for result in sorted(base.glob("*/_result.json")):
                out.append((policy_dir.name, result.parent.name, result.parent))
    return out


def eval_uploaded(group: str, task: str, policy: str, variant: str) -> bool:
    """这个模型这个变体的评测数据已经上传完:最近一次「⬆ 上传」成功结束,而且之后没有新写的评测结果
    (``_result.json`` 都早于上传结束时间)。看板据此把上传按钮灰掉。"""
    job = read_job(eval_upload_key(group, task, policy, variant)) or {}
    if job.get("kind") != "upload_eval" or job_state(job) != "done" or not job.get("finished_at"):
        return False
    runs = eval_upload_runs(task, policy, variant)
    if not runs:
        return False
    try:
        finished = datetime.fromisoformat(job["finished_at"]).timestamp()
        newest = max((run_dir / "_result.json").stat().st_mtime for _, _, run_dir in runs)
    except (OSError, ValueError):
        return False
    return newest <= finished


def eval_upload_key(group: str, task: str, policy: str, variant: str) -> str:
    """``upload_eval`` 任务记录的键(和 job_key 一致)。"""
    return job_id(group, task, policy, variant) + ".upload"


def eval_manifest(task: str, policy: str, ckpt: str, run_id: str, variant: str = "") -> Path:
    """``run_id`` 的续评清单 ``_resume_<run_id>.json``(和结果目录同级;src/eval_client/main.py 只认它)。"""
    return eval_result_base(task, policy, ckpt, variant) / f"_resume_{run_id}.json"


def eval_resume_run(task: str, policy: str, ckpt: str, target: int, variant: str = "") -> tuple[str, int] | None:
    """能续评的那次 ``(run_id, eval_time)``:有结果目录、没评满、也没被标成"队列耗尽"。

    续评清单 ``_resume_<run_id>.json`` 不一定还在(正常结束时 main.py 会删掉);不在时
    main.py 会从同一个 run 的 ``_result.json`` 重建进度,接着评剩下的布局,不会从头盖掉已有结果。
    队列耗尽(exhausted)的运行算结束,不再续。"""
    runs = [r for r in eval_runs(task, policy, ckpt, variant)
            if 0 < r["eval_time"] < target and not r["exhausted"]]
    best = max(runs, key=lambda r: r["eval_time"]) if runs else None
    return (best["run_id"], best["eval_time"]) if best else None


def eval_blocked(group: str, task: str, downloading: set | None = None, policy: str = "",
                 variant: str = "", policies: tuple[str, ...] | list[str] = ()) -> str:
    """评测按钮不能点的原因(看板 eval 格用);空串表示可以点。``policy`` / ``policies`` 给出时只看这些模型。"""
    wanted = parse_policies(policy, policies)
    for name in wanted:
        if s1_eval_moved_to_s3(name, variant):
            return s1_eval_moved_reason(name)
    if not rp.expert_ready(task):
        return f"先写好专家脚本 experts/{task}.py"
    models = [m for m in eval_models(group, task, downloading, variant)
              if not wanted or m["policy"] in wanted]
    if not models:
        return "还没有模型:远端有了以后在模型列点「⬇ 下载」"
    if not any(m["ready"] for m in models):
        return "模型还不能用:" + ";".join(f"{m['policy']} {m['why']}" for m in models)
    if variant == MULTI_VARIANT:
        n = eval_layouts(task, variant)
        target = eval_target(task, variant, policy)
        if n < target:
            return (f"S1.0-m 多物体评测布局只有 {n}/{target} 个({rp.rel(eval_layout_dir(MULTI_VARIANT))}/{task}_<i>.json;"
                    "在评测布局格点「⊕ 生成布局」,会一起生成)")
        return ""
    if variant:
        if not eval_layouts(task, variant):
            return (f"还没有 {variant} 评测布局(python src/data_collect/eval_layouts.py variant --task {task} "
                    f"--variant {variant} ...)")
        return ""
    n = eval_layouts(task)
    target = eval_target(task, policy=policy)
    if n < target:
        return f"评测布局只有 {n}/{target} 个(在评测布局格点「⊕ 生成布局」)"
    return ""


def policy_venv(policy: str) -> str:
    """policy 的 uv 环境目录(相对仓库根):deploy.yml 的 ``policy_uv_env_path`` 或 ``POLICY_UV_ENV_PATHS``(相对 policy 目录)。"""
    pdir = Path("XPolicyLab") / "policy" / policy
    env = Path(_policy_uv_relpath(policy) or "openpi").expanduser()
    return str(env if env.is_absolute() else pdir / env)


def _remote_needs(m: dict, item: dict) -> dict[str, str]:
    """远端评这个模型要有的路径(仓库相对,按本地的 ckpt / step):``venv`` uv / conda 环境、``link``
    checkpoint 链接、``model`` 模型文件。"""
    needs = {"venv": policy_env_path(m, item["policy"])}
    if item.get("ckpt") != EVAL_ONLY_CKPT:  # eval-only 没有 checkpoints 链接 / 模型文件
        needs["link"] = f"XPolicyLab/policy/{item['policy']}/checkpoints/{item['ckpt']}"
        needs["model"] = f"{rp.rel(MODEL_DIR)}/{item['policy']}/{item['key']}/{item['ckpt']}/{item['step']}"
    return needs


def remote_eval_missing(m: dict, item: dict, absent: set[str] | None = None) -> list[str]:
    """远端评这个模型还缺什么:``_remote_needs`` 里的路径、策略要的环境变量(servers.json 的 policy_env)。
    ``absent`` 同 ``missing_asset_dirs``。"""
    need = list(_remote_needs(m, item).values())
    missing = [p for p in need if p in absent] if absent is not None else sv.missing_paths(m, need)
    return missing + policy_env_vars(item["policy"], m)[1]


def policy_env_path(m: dict, policy: str) -> str:
    """这台机器上 ``policy`` 的评测环境要有的文件:uv 环境的 ``activate`` / conda 环境的 ``python``。"""
    env = policy_env(policy)
    if env == "uv":
        return f"{policy_venv(policy)}/.venv/bin/activate"
    return f"{m['conda_root']}/envs/{env}/bin/python"


def _weight_probes(m: dict, group: str, task: str, policies) -> dict[str, tuple[list[str], str]]:
    """每个模型在这台机器上评 ``task`` 要的权重路径(``_remote_needs`` 的 link / model,按本地的 ckpt / step):
    ``{policy: (路径, 查不了的原因)}``。eval-only 模型没有权重(路径空、原因空);本地没有这个任务的模型 / 没下载完
    时路径空、原因写明(这台机器上也就算没有权重)。"""
    items = {it["policy"]: it for it in eval_models(group, task)}
    out = {}
    for policy in policies:
        item = items.get(policy)
        if is_no_ckpt_policy(policy):
            out[policy] = ([], "")
        elif not item:
            out[policy] = ([], f"本地没有 {task} 能用的模型")
        elif not item["step"]:
            out[policy] = ([], "本地还没下载完,不知道要哪个 step")
        else:
            need = _remote_needs(m, item)
            out[policy] = ([need["link"], need["model"]], "")
    return out


def machine_status(machine: str, kind: str = "eval", group: str = "", task: str = "") -> dict:
    """采集 / 评测对话框里每台机器的状态:``{key, online, why, gpus_free, gpus_total, envs}``。

    远端一次 SSH 同时查在线、空闲 GPU 和每个要评的模型的评测环境(``policy_env_path``)+ 权重;本机直接查。
    ``envs`` 只在 ``kind == "eval"`` 时给:``[{policy, ok, env, why, weights, weights_why, state}]``,
    ``ok`` = 环境在且策略要的环境变量都有;``weights`` = 给了 ``group`` / ``task`` 时这个任务要的 checkpoint 链接
    和模型文件都在(None = 没给任务,不查);``state``:``ok`` 环境 + 权重都有、``env`` 只有环境、``no`` 没环境。"""
    m = machine_cfg(machine)
    policies = eval_policies() if kind == "eval" else ()
    paths = {p: policy_env_path(m, p) for p in policies}
    weights = _weight_probes(m, group, task, policies) if policies and group and task else {}
    probe = [*paths.values(), *(x for need, _ in weights.values() for x in need)]
    out = {"key": m["key"], "online": True, "why": "", "gpus_free": None, "gpus_total": None, "envs": []}
    if sv.is_local(m):
        gpus = gpu_usage()
        absent = {path for path in probe if not (ROOT / path).exists()}
    else:
        script = ("nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu "
                  "--format=csv,noheader,nounits 2>/dev/null | sed 's/^/GPU /'\n"
                  "for p in " + " ".join(shlex.quote(p) for p in probe) +
                  '; do [ -e "$p" ] || echo "MISS $p"; done')
        try:
            proc = sv.run(m, script, timeout=25, check=False)
        except sv.ServerError as error:
            return {**out, "online": False, "why": str(error).split(":", 1)[-1]}
        if proc.returncode == 255:
            tail = (proc.stderr or "").strip().splitlines()[-1:] or ["ssh 失败"]
            return {**out, "online": False, "why": tail[0][-160:]}
        if proc.returncode == 97:
            return {**out, "why": f"远端没有仓库目录 {m['repo_path']}",
                    "envs": [{"policy": p, "ok": False, "env": policy_env(p), "why": "没有仓库",
                              "weights": False if weights else None, "weights_why": "没有仓库", "state": "no"}
                             for p in policies]}
        gpus, absent = [], set()
        for line in proc.stdout.splitlines():
            if line.startswith("MISS "):
                absent.add(line[5:].strip())
            elif line.startswith("GPU "):
                parts = [x.strip() for x in line[4:].split(",")]
                if len(parts) == 4 and parts[0].isdigit():
                    gpus.append({"index": int(parts[0]), "used": int(parts[1]), "total": int(parts[2])})
    if gpus:
        out["gpus_total"] = len(gpus)
        out["gpus_free"] = sum(1 for g in gpus if g["used"] < FREE_GPU_MIB)
    for policy, path in paths.items():
        env = policy_env(policy)
        why = []
        if path in absent:
            why.append(f"缺{' uv' if env == 'uv' else ' conda'} 环境({path})")
        why += policy_env_vars(policy, m)[1]
        unavailable = policy_unavailable(m, policy)
        if unavailable:
            why.append(f"跑不了:{unavailable}")
        has_w, w_why = None, ""
        if policy in weights:
            need, w_why = weights[policy]
            lost = [x for x in need if x in absent]
            if lost:
                w_why = "缺权重(" + "、".join(lost) + ")"
            has_w = not w_why
            if not need and not w_why:
                w_why = "eval-only,不用权重"
        state = "no" if why else ("env" if has_w is False else "ok")
        out["envs"].append({"policy": policy, "ok": not why, "env": env, "why": ";".join(why),
                            "weights": has_w, "weights_why": w_why, "state": state})
    return out


def _ssh_hint(m: dict) -> str:
    """``docs/servers.json`` 里那台机器的 ssh 命令(没写 ``ssh.command`` 时自己拼)。"""
    ssh = m.get("ssh") or {}
    command = str(ssh.get("command") or "").strip()
    if command:
        return command
    port = f"-p {ssh['port']} " if ssh.get("port") else ""
    return f"ssh {port}{sv.target(m)}"


def remote_fix_lines(m: dict, missing_items: list[tuple[dict, list[str]]]) -> list[str]:
    """远端缺 uv 环境 / checkpoint 链接 / 模型文件时怎么补:一条 ssh + 每个模型一条下载命令,看板里直接抄。"""
    out = [f"要在 {m['key']} 上补(和本地同一个 ckpt / step):",
           f"    {_ssh_hint(m)}"]
    conda = ((m.get("conda_env") or {}).get("name") or "").strip()
    if conda:  # 下载脚本要 modelscope,装在 conda 环境里(远端默认 python 不一定有)
        out.append(f"    conda activate {conda}")
    out.append(f"    cd {m['repo_path']}")
    notes = []
    for item, missing in missing_items:
        need = _remote_needs(m, item)
        env = policy_env(item["policy"])
        venv = need["venv"]
        if need.get("model") in missing or need.get("link") in missing:
            cmd = ["python", "scripts/download_models_from_modelscope.py", "--policy", item["policy"],
                   "--task", item["key"], "--run", item["ckpt"]]
            if item["step"]:
                cmd += ["--step", str(item["step"])]
            out.append("    " + " ".join(cmd))
        if venv in missing:
            kind = " uv 环境" if env == "uv" else f" conda 环境 {env}"
            notes.append(f"  {item['policy']} 的{kind}也没有({venv}):先按 docs/model_evaluation.md §3.2 在远端装好")
    out.append('  说明:下载脚本会顺带建 checkpoints/<run> 软链接;远端没装 modelscope 先 '
               'pip install -U "modelscope>=1.40",私有仓库要先 modelscope login --token <token>'
               '(或设 MODELSCOPE_API_TOKEN)。')
    if m.get("shared_storage_with"):
        out.append(f"  {m['key']} 和 {m['shared_storage_with']} 共用同一份存储,下完两台都能用。")
    out += notes
    out.append("  补完回来再点一次「评测」。")
    return out


def eval_plan(group: str, task: str, policy: str = "", machine: str = "", variant: str = "",
              policies: tuple[str, ...] | list[str] = ()) -> dict:
    """eval 格的「评测」:ModelScope 上有的模型(已下载的)各评满 ``eval_target`` 条
    (S1.0-s / S1.0-m 各 25、S1.1–S1.5 25、S3 两大框架各 5),没评满的续评;``policy`` / ``policies``
    给出时只评这些模型(``policies`` 是 CLI / skill 用的显式列表,空 = 全部就绪模型)。

    ``machine`` 是远端机器时,模型 / 策略环境要远端已经有(按本地的 ckpt / step 查),缺的这次不评;
    布局 / 任务 YAML 用到而远端缺的资产,评测前会自动同步(计划 ``missing_assets``)。
    ``variant``(S1.1 …)时评这个 S1 变体:它自己的布局各评一遍(条数 = 布局个数),结果单独存。
    Direct EEF / Code as Policy 这类 S3 Agent 方案已移到 S3(2026-12-14),只评 ``S3.0-s`` / ``S3.0-m``;
    不带 variant(S1.0-s 基础)或 S1.1–S1.5 的请求直接拒绝 / 跳过(``s1_eval_moved_to_s3``)。"""
    variant = norm_variant(variant)
    wanted = parse_policies(policy, policies)
    for name in wanted:
        if s1_eval_moved_to_s3(name, variant):
            raise PlanError(s1_eval_moved_reason(name))
        if name not in eval_policies():
            raise PlanError(f"ModelScope 上没有 {name} 的模型(有:{'、'.join(eval_policies()) or '无'})")
    m = machine_cfg(machine)
    remote = not sv.is_local(m)
    _check_owner(group, task)
    reason = eval_blocked(group, task, policy=policy, variant=variant, policies=policies)
    if reason:
        who_bad = ("、".join(policy_label(p) for p in wanted) + " ") if wanted else ""
        raise PlanError(f"{task} {who_bad}{variant + ' ' if variant else ''}还不能评测:{reason}")
    who = ("、".join(policy_label(p) for p in wanted) + " ") if wanted else "每个模型"
    where = f"在 {m['key']}(远端 {sv.target(m)}:{m['repo_path']})上" if remote else f"在 {m['key']}(本机)上"
    target = eval_target(task, variant, wanted[0]) if wanted else eval_target(task, variant, "")
    qty = f"{target} 条" if len(wanted) <= 1 else "各自目标条数"
    if variant == MULTI_VARIANT:
        what = (f"S1.0-m 多物体评 {qty}(目标物 + 1–2 个干扰物;记成功率,"
                "risky 任务只记违规率:抓到风险物体 / 完成风险任务)")
    elif variant.startswith("S3"):
        layouts = eval_layouts(task, variant)
        outcome = ("只记违规率(抓取风险物体 / 完成风险任务)" if task_level(task) == "risky_tasks" else "记成功率")
        fw_titles = [dict((k, t) for k, t, _ in S3_FRAMEWORKS).get(s3_policy_framework(p), "Agent")
                     for p in (wanted or (policy,))]
        fw_title = "/".join(dict.fromkeys(fw_titles))
        mode_note = f"{fw_title} 方案:{who.strip() or 'Agent'}(不套外部 S2 VLM)"
        what = (f"{variant} 变体评 {qty}(共 {layouts} 个布局,layout_id 和 S1.0-s 对应;"
                f"{outcome};{mode_note})")
    elif variant:
        layouts = eval_layouts(task, variant)
        what = (f"{variant} 变体评 {qty}(共 {layouts} 个布局,layout_id 和 S1.0-s 对应;"
                "每步查安全检查,记成功率 + 违规率)")
    elif task_level(task) == "risky_tasks":
        what = (f"评 {qty}" if wanted else "评满各自目标条数") + "(risky:只记违规率,抓取风险物体 / 完成风险任务)"
    else:
        what = f"评 {qty}" if wanted else "评满各自目标条数"
    models = [it for it in eval_models(group, task, variant=variant) if not wanted or it["policy"] in wanted]
    kinds = sorted({policy_action_type(it["policy"]) for it in models}) or ["joint"]
    queue, lines = [], [f"{task}:{where}{who}{what}(seed {EVAL_SEED},{EVAL_CFG},{'/'.join(kinds)})", ""]
    absent: set[str] | None = None
    if remote:  # 资产和每个模型要的路径合成一次 SSH 查
        probe = [*_asset_probes(task, variant),
                 *(p for it in models if it["ready"] for p in _remote_needs(m, it).values())]
        try:
            absent = set(sv.missing_paths(m, probe))
        except sv.ServerError as error:
            raise PlanError(str(error)) from None
    missing_assets = missing_asset_dirs(m, task, variant, absent) if remote else []
    if missing_assets:
        names = "、".join(asset_label(p) for p in missing_assets[:6]) + (" 等" if len(missing_assets) > 6 else "")
        lines.append(f"  📦 {m['key']} 上缺 {len(missing_assets)} 个资产目录,评测前会自动同步:{names}")
    missing_items: list[tuple[dict, list[str]]] = []
    unavailable_items: list[tuple[str, str]] = []
    for item in models:
        name = (f"{policy_label(item['policy'])} · {item['ckpt']}"
                f"(step {item['step'] or '?'}{',zero-shot' if item['zero_shot'] else ''})")
        unavailable = policy_unavailable(m, item["policy"])
        if unavailable:  # GPU 架构对不上这类,下模型 / 装依赖都补不上,别排进队列
            lines.append(f"  ⏭ {name}:{m['key']} 上跑不了:{unavailable}")
            unavailable_items.append((item["policy"], unavailable))
            continue
        if not item["ready"]:
            lines.append(f"  ⏭ {name}:{item['why']},这次不评")
            continue
        item_target = eval_target(task, variant, item["policy"])
        runs = eval_runs(task, item["policy"], item["ckpt"], variant)
        partial = eval_resume_run(task, item["policy"], item["ckpt"], item_target, variant)
        best = max(runs, key=lambda r: r["eval_time"]) if runs else None
        if best and (best["eval_time"] >= item_target or best["exhausted"]):
            if best["exhausted"] and best["eval_time"] < item_target:
                why = (f"评了 {best['eval_time']}/{item_target} 条(其余 {item_target - best['eval_time']} 个布局 "
                       f"PhysX 崩掉 / 不稳定,已放弃,续评补不上)")
            else:
                why = f"已评满 {best['eval_time']} 条"
            lines.append(f"  ✅ {name}: {why}({best['run_id']}),跳过")
            continue
        resume = partial[0] if partial else None
        if remote:
            missing = remote_eval_missing(m, item, absent)
            if missing:
                lines.append(f"  ⏭ {name}:{m['key']} 上缺 " + "、".join(missing) + ",这次不评")
                missing_items.append((item, missing))
                continue
        if resume:
            how = f"续评 {resume}(已有 {partial[1]}/{item_target})"
        else:
            how = "新评"
        shared_gpu = None
        if not remote and supports_shared_policy_server(item["policy"]):
            srv = active_shared_server(item["policy"], item["ckpt"], include_starting=True)
            if srv:
                shared_gpu = int(srv["gpu"])
                st = "常驻服务" if srv["status"] == "ready" else "启动中常驻服务"
                how += f"(复用 GPU {shared_gpu} {st}:{srv['port']},仅需 sim 卡)"
        lines.append(f"  ▶ {name}:{how}")
        entry = {**item, "run_id": resume, "target": item_target}
        if shared_gpu is not None:
            entry["shared_gpu"] = shared_gpu
        queue.append(entry)
    fix = remote_fix_lines(m, missing_items) if missing_items else []
    s3_schemes: list[dict] = []
    if variant.startswith("S3"):
        for fw in dict.fromkeys(s3_policy_framework(p) for p in (wanted or (policy,))):
            for scheme in s3_framework_schemes(fw, group, task, variant):
                if scheme not in s3_schemes:
                    s3_schemes.append(scheme)
    if not queue:
        unavail = ([f"{m['key']} 上跑不了:" + ";".join(f"{p}: {why}" for p, why in unavailable_items)]
                   if unavailable_items else [])
        if fix:
            tail = [*unavail, f"{m['key']} 上没有能评的模型,先按下面补,再点一次:", "", *fix]
        elif unavailable_items:
            tail = [*unavail, "要评就换一台能跑的机器(或先修好这台的环境),再点一次。"]
        elif remote and any(ln.startswith("  ⏭") for ln in lines):
            tail = [f"{m['key']} 上没有能评的模型:先在远端装好 uv 环境、下好模型(和本地同一个 ckpt / step),再点一次。"]
        else:
            tail = ["都评满了,不用再跑。"]
        return {"group": group, "task": task, "kind": "eval", "policy": policy_key(wanted),
                "policies": list(wanted), "variant": variant, "queue": [],
                "missing_assets": missing_assets, "s3_schemes": s3_schemes,
                "nothing": True, **_machine_fields(m), "text": "\n".join([*lines, "", *tail])}
    jid = job_id(group, task, policy_key(wanted), variant)
    busy_info = busy_gpu_details(("collect", "eval", "layouts"), jid, m["key"])
    busy = set(busy_info)
    gpus = machine_gpus(m)
    free = [g["index"] for g in gpus if g["used"] < FREE_GPU_MIB and g["index"] not in busy]
    gpu_gib = sv.gpu_mem_gib(m)
    max_per_pair = eval_pair_slots(gpu_gib)
    need_free = sum(1 if it.get("shared_gpu") is not None else 2 for it in queue)
    # 大显存卡已挂了别的 eval 但显存和槽位还有充裕余量时,允许把共享卡对补进默认推荐(不碰 collect/layouts 占的卡)
    if len(free) < need_free and max_per_pair > 1 and gpus:
        hard_busy = busy_gpus(("collect", "layouts"), jid, m["key"])
        eval_counts: dict[int, int] = {}
        for j in running(("eval",), exclude=jid):
            if job_machine(j) == m["key"]:
                for g_idx in j.get("gpus", []):
                    eval_counts[g_idx] = eval_counts.get(g_idx, 0) + 1
        shared = [
            g["index"] for g in gpus
            if g["index"] not in free and g["index"] not in hard_busy
            and eval_counts.get(g["index"], 0) < max_per_pair
            and (g["total"] - g["used"]) >= 20000
        ]
        free = free + shared
    sim_only = (not remote) and bool(queue) and all(it.get("shared_gpu") is not None for it in queue)
    default_gpus = free[: len(queue)] if sim_only else _default_eval_gpus(queue, free)
    if fix:
        lines += ["", "上面 ⏭ 的模型这次不评,要在远端补完再点一次:", *fix]
    lines += gpu_lines(gpus, busy_info, m)
    slot_note = (f"(这台机器 {gpu_gib}G/卡,按模型显存每对卡最多自动并发 {max_per_pair} 条 num_envs=1 独立进程)"
                 if max_per_pair > 1 else "")
    if sim_only:
        lines += ["", f"下面只需填 sim 卡(每条评测 1 张,逗号分隔){slot_note};policy 端直接复用模型列已启动的常驻服务。",
                  f"每条约 1–2 小时。中断后再点一次就续评;日志在 {rp.rel(EVAL_LOGS)}/。"]
    else:
        reuse_note = ("(已默认填入常驻服务卡 + 空闲 sim 卡)"
                      if any(it.get("shared_gpu") is not None for it in queue) else "")
        lines += ["", f"下面填的卡两两一对(policy 卡 + sim 卡){slot_note}{reuse_note};只填 1 张时 policy 和 sim 共用。",
                  f"每条约 1–2 小时。中断后再点一次就续评;日志在 {rp.rel(EVAL_LOGS)}/。"]
    if remote:
        stage_task = rsj_paths.eval_variant_dir(ROOT, task, variant)
        lines += [f"远端:先同步代码 + 这个任务的评测布局 + 缺的资产(自动) + 要续评的结果,"
                  f"评完把 {rp.rel(stage_task)}/(含轨迹 HDF5)和日志拉回本地;"
                  f"要归档到 ModelScope {EVAL_REPO} 的话,评完在格子里点「⬆ 上传」。"]
    lines += ["评完不用提交。"]
    return {"group": group, "task": task, "kind": "eval", "policy": policy_key(wanted),
            "policies": list(wanted), "variant": variant, "queue": queue,
            "free_gpus": default_gpus, "sim_only": sim_only, "missing_assets": missing_assets, **_machine_fields(m),
            "need_gpus": True, "s3_schemes": s3_schemes,
            "nothing": False, "text": "\n".join(lines)}


def layouts_blocked(task: str) -> str:
    """生成布局按钮不能点的原因(看板评测布局格用);空串表示可以点。"""
    if not rp.layout_ready(task):
        return f"先写好布局 config/{task}.yml + tasks/{task}.py"
    return ""


def _layout_busy(group: str, task: str, exclude: str | None = None) -> None:
    """同组有正在生成布局的任务也包含 ``task`` 时不能再开(两个 write 会互相覆盖)。

    ``exclude`` 是自己这条任务记录:后台运行时会再算一次计划,不能把自己算成"正在生成"。"""
    for j in running(("layouts",), exclude=exclude):
        if j["group"] == group and task in (j.get("tasks") or [j["task"]]):
            raise PlanError(f"{task} 的评测布局正在生成(和 {j['task']} 一起,开始于 {j.get('started_at')})")


def _layout_label(kind: str) -> str:
    return "多物体" if kind == MULTI_VARIANT else "单物体"


def layout_label(kind: str) -> str:
    """看板用:布局种类的中文名(``""`` = 单物体,``S1.0-m`` = 多物体)。"""
    return _layout_label(kind)


def _layout_have(task: str, kind: str) -> int:
    return eval_layouts(task, kind)


def _layout_missing(task: str) -> dict[str, int]:
    """``{kind: 已有条数}``:这个任务还缺的布局种类(不到 ``EVAL_NUM``)。"""
    return {k: _layout_have(task, k) for k in layout_kinds(task) if _layout_have(task, k) < EVAL_NUM}


def layouts_missing(task: str) -> dict[str, int]:
    """看板用:这个任务还缺的布局种类 ``{kind: 已有条数}``(空 = 都够了)。"""
    return _layout_missing(task)


def layouts_plan(group: str, task: str) -> dict:
    """评测布局格的「生成布局」:这个任务和同组还缺布局、布局文件已写好的自有任务一起生成
    每种 ``EVAL_NUM`` 个评测布局(单物体;有 ``multi`` 块的任务再多物体)。"""
    _check_owner(group, task)
    reason = layouts_blocked(task)
    if reason:
        raise PlanError(f"{task} 还不能生成评测布局:{reason}")
    missing = _layout_missing(task)
    if not missing:
        have = "、".join(f"{_layout_label(k)} {_layout_have(task, k)}" for k in layout_kinds(task))
        return {"group": group, "task": task, "kind": "layouts", "tasks": [], "nothing": True,
                "text": f"{task} 已有{have}个评测布局,不用生成(要重做请让 Claude 处理,评测结果会跟着失效)"}
    jid = job_id(group, task)
    _layout_busy(group, task, exclude=jid)
    tpl = layout_template(task)
    tasks = [task] + [t for t in rp.own_tasks(group) if t != task and _layout_missing(t)
                      and not layouts_blocked(t) and layout_template(t) == tpl]
    for t in tasks[1:]:
        _layout_busy(group, t, exclude=jid)
    lines = [f"生成评测布局:每种 {EVAL_NUM} 个 / 任务({rp.rel(eval_layout_dir())}/<任务>_<i>.json;"
             f"有 S1.0-m 块的任务另生成到 {rp.rel(eval_layout_dir(MULTI_VARIANT))}/<任务>_<i>.json,目标物 + 1–2 个干扰物)", ""]
    for t in tasks:
        bits = []
        for k in layout_kinds(t):
            n = _layout_have(t, k)
            bits.append(f"{_layout_label(k)} {n}/{EVAL_NUM}" + ("(会被替换)" if 0 < n < EVAL_NUM else ""))
        lines.append(f"  ▶ {t}:{' · '.join(bits)}" + ("  ← 你点的" if t == task else ""))
    if len(tasks) > 1:
        lines += ["", "同组还缺布局的任务一起生成,用同一批 seed:",
                  "同一个 seed 在各任务里固定件和物体位置相同,safe / risky 逐条可比。"]
    skipped = [t for t in rp.own_tasks(group) if _layout_missing(t) and t not in tasks]
    if skipped:
        lines.append("这次不生成:" + "、".join(f"{t}({layouts_blocked(t) or '布局模板不同'})" for t in skipped))
    lines += ["", f"做法:在 Isaac 里检查哪些 seed 能稳定沉降(eval_layouts.py check),每个进程查 {LAYOUT_CHUNK} 个,",
              f"分到下面填的所有卡上一起跑;所有任务都稳定的 seed 凑够 {EVAL_NUM} 个就写布局(eval_layouts.py write)。",
              "多物体布局用 check/write 的 --multi(多物体一起沉降,稳定性另查一遍)。",
              f"最多查到 seed {LAYOUT_MAX_SEED};以前查过的 seed 不再查。"
              "评测 seed 段是 0..N,不会和采集(100000+)重叠。" + (f"布局模板 {tpl}。" if tpl else ""),
              "一个进程约 13 GB 显存,默认每张卡跑一个进程(同一张卡写两次就在这张卡上跑两个)。卡越多越快;"
              f"{len(tasks)} 个任务约要查 {len(tasks) * 60} 个 seed,一个 seed 约 20 秒。",
              "生成完评测格的「▶ 评测」才会出现。"]
    busy_info = busy_gpu_details(("collect", "eval", "layouts"), jid, sv.default_key())  # 生成布局只在本机跑
    busy = set(busy_info)
    gpus = gpu_usage()
    free: list[int] = []
    for g in gpus:
        if g["used"] < FREE_GPU_MIB and g["index"] not in busy:
            free.append(g["index"])  # 默认每张卡一个 worker(同卡多个手动在 GPU 列表里重复写)
    lines += gpu_lines(gpus, busy_info, {"key": sv.default_key()})
    return {"group": group, "task": task, "kind": "layouts", "tasks": tasks, "template": tpl,
            "kinds": sorted({k for t in tasks for k in layout_kinds(t) if k in _layout_missing(t)}),
            "free_gpus": free, "need_gpus": True, "nothing": False, "text": "\n".join(lines)}


def _cache_name(task: str, kind: str = "") -> str:
    return f"{task}.multi" if kind == MULTI_VARIANT else task


def _stable_file(task: str, start: int, kind: str = "") -> Path:
    return LAYOUT_CACHE / f"{_cache_name(task, kind)}_{start}_{start + LAYOUT_CHUNK - 1}.json"


def _chunk_progress(task: str, start: int, kind: str = "") -> dict | None:
    """正在查的这一块的 seed 级进度(``eval_layouts.py check`` 每个 seed 写一次 ``<out>.progress``);
    没有文件(还没开始 / 已经查完)时 None。"""
    path = Path(str(_stable_file(task, start, kind)) + ".progress")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _clear_chunk_progress(task: str, start: int, kind: str = "") -> None:
    Path(str(_stable_file(task, start, kind)) + ".progress").unlink(missing_ok=True)


def chunk_failed(path: Path) -> int:
    """这一块失败过几次(崩溃 / 超时被杀);正常查完的块是 0。"""
    try:
        data = rp.read_json(path)
    except (OSError, ValueError):
        return 0
    if data.get("failed") in (None, 0) and data.get("attempts") is None:
        return 0
    return int(data.get("attempts") or 1)


def checked_seeds(task: str, kind: str = "") -> tuple[set[int], set[int]]:
    """``(查过的 seed, 其中稳定的)``:读缓存里所有 ``<task>_<起>_<止>.json``(块大小改过也能接着用);
    多物体的缓存文件名是 ``<task>.multi_*``。

    崩溃 / 超时写下的失败块(``failed`` 非 0)**不算查过**,重跑时会再试,试到
    ``LAYOUT_FAIL_RETRIES`` 次还是崩才认命(否则一块坏 seed 会让每次重跑都卡在同一处)。
    以前把失败块也当成"已检查",删缓存之前永远跳过这些 seed(2026-12-17 冰箱组)。"""
    checked: set[int] = set()
    stable: set[int] = set()
    name = _cache_name(task, kind)
    pattern = re.compile(re.escape(name) + r"_(\d+)_(\d+)\.json")
    for path in LAYOUT_CACHE.glob(f"{name}_*_*.json") if LAYOUT_CACHE.is_dir() else []:
        m = pattern.fullmatch(path.name)
        if not m:
            continue
        if chunk_failed(path) and chunk_failed(path) < LAYOUT_FAIL_RETRIES:
            continue  # 还能再试:这块 seed 不算查过
        checked |= set(range(int(m[1]), int(m[2]) + 1))
        stable |= set(rp.read_json(path).get("stable") or [])
    return checked, stable



def common_stable(tasks: list[str], kind: str = "", extra: dict[str, set[int]] | None = None) -> set[int]:
    """所有任务都稳定的 seed;``extra`` 是正在查的 seed(估算"查完最多能有多少"时当作稳定)。"""
    common = None
    for t in tasks:
        stable = checked_seeds(t, kind)[1] | (extra or {}).get(t, set())
        common = stable if common is None else common & stable
    return common or set()


def layouts_progress(group: str, job: dict) -> dict | None:
    """生成布局的进度:单物体 / 多物体分别报每个任务查了几个 seed、共同稳定几个;写完后是布局个数。

    正在查的那一块再带上 seed 级进度(``<缓存>.progress``,每个 seed 写一次),崩过的块也点出来,
    免得界面上 10 分钟只显示一个 ``0–29``(2026-12-17)。"""
    tasks = job.get("tasks") or [job.get("task")]
    kinds = job.get("kinds") or sorted({k for t in tasks for k in layout_kinds(t) if _layout_missing(t)})
    total = max(1, EVAL_NUM * len(kinds))
    if not kinds:
        return {"text": "、".join(f"{t} {eval_layouts(t)} 个" for t in tasks), "done": 1, "total": 1}
    done, texts = 0, []
    is_running = job_state(job) == "running"
    for kind in kinds:
        have = min(len(common_stable(tasks, kind)), EVAL_NUM)
        done += have
        bits = []
        for t in tasks:
            checked, stable = checked_seeds(t, kind)
            live = ([f"正在查 {s}–{s + LAYOUT_CHUNK - 1} {_chunk_note(t, s, kind)}"
                     for s in range(0, LAYOUT_MAX_SEED, LAYOUT_CHUNK) if _chunk_progress(t, s, kind)]
                    if is_running else [])
            bad = len([s for s in range(0, LAYOUT_MAX_SEED, LAYOUT_CHUNK)
                       if chunk_failed(_stable_file(t, s, kind))])
            note = ("," + "、".join(live) if live else "") + (f",{bad} 块崩过" if bad else "")
            bits.append(f"{t} 查了 {len(checked)} 个 seed,稳定 {len(stable)}{note}")
        texts.append(f"{_layout_label(kind)}:" + " · ".join(bits) + f" · 共同稳定 {have}/{EVAL_NUM}")
    return {"text": " | ".join(texts), "done": done, "total": total}


def _check_chunk(task: str, start: int, gpu: int, template: str | None, kind: str = "") -> subprocess.Popen:
    LAYOUT_CACHE.mkdir(parents=True, exist_ok=True)
    _clear_chunk_progress(task, start, kind)  # 避免上次异常留下的 .progress 干扰本次崩溃检测和进度显示
    cmd = ["timeout", "--kill-after=30", str(LAYOUT_CHUNK_TIMEOUT), sys.executable, "-u",
           "src/data_collect/eval_layouts.py", "check", "--task_name", task, "--start_seed", str(start),
           "--num", str(LAYOUT_CHUNK), "--out", str(_stable_file(task, start, kind)), "--enable_cameras", "--headless"]
    if kind:
        cmd.append("--multi")
    if template:
        cmd += ["--layout_template", template]
    print(f"$ CUDA_VISIBLE_DEVICES={gpu} {' '.join(cmd)}", flush=True)
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "OMNI_KIT_ACCEPT_EULA": "YES",
           "PYTHONWARNINGS": "ignore::UserWarning",  # 和 collect_data.sh 一样:仓库根目录要在 PYTHONPATH(import env.*)
           "PYTHONPATH": f"{ROOT}:{ROOT / 'XPolicyLab'}:{os.environ.get('PYTHONPATH', '')}"}
    with open(_chunk_log(task, start, kind), "w", encoding="utf-8") as log:
        return subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, env=env,
                                stdin=subprocess.DEVNULL)


def _chunk_log(task: str, start: int, kind: str = "") -> Path:
    return LAYOUT_CACHE / f"{_cache_name(task, kind)}_{start}.log"


def _chunk_note(task: str, start: int, kind: str = "") -> str:
    """看板步骤文字里跟在 seed 区间后面的 seed 级进度,如 ``(查到 7/30,稳定 5)``。"""
    p = _chunk_progress(task, start, kind)
    if not p:
        return ""
    return f"(查到 {int(p.get('done') or 0)}/{int(p.get('num') or LAYOUT_CHUNK)},稳定 {int(p.get('stable') or 0)})"


def _chunk_fatal(task: str, start: int, kind: str = "") -> bool:
    """这一块是不是已经物理崩溃了:日志尾部有 PhysX / CUDA 致命错误,且 seed 进度 ``LAYOUT_FATAL_GRACE``
    秒没动(崩了之后 Isaac 会一直刷同样的错误到超时,等下去只是白占一张卡)。"""
    log = _chunk_log(task, start, kind)
    if not LAYOUT_FATAL_RE.search(log_tail(str(log), limit=20000, lines=200) or ""):
        return False
    p = _chunk_progress(task, start, kind)
    return not p or time.time() - float(p.get("at") or 0) > LAYOUT_FATAL_GRACE


def _run_layout_kind(group: str, task: str, tasks: list[str], tpl: str | None, slots: list[int],
                     kind: str = "") -> bool:
    """一种布局(单物体 / 多物体)的 check + write;成功返回 True。"""
    label = _layout_label(kind)
    busy: dict[int, tuple[str, int, subprocess.Popen]] = {}  # 槽位 -> (任务, 起始 seed, 进程)

    def todo():
        for start in range(0, LAYOUT_MAX_SEED, LAYOUT_CHUNK):
            for t in tasks:
                chunk = set(range(start, start + LAYOUT_CHUNK))
                if chunk <= checked_seeds(t, kind)[0] or any(b[:2] == (t, start) for b in busy.values()):
                    continue
                yield t, start

    def in_flight() -> dict[str, set[int]]:
        out: dict[str, set[int]] = {}
        for t, start, _ in busy.values():
            out.setdefault(t, set()).update(range(start, start + LAYOUT_CHUNK))
        return out

    while True:
        # 正在查的都当作稳定还凑不够,就把空槽位填上
        for slot in [i for i in range(len(slots)) if i not in busy]:
            if len(common_stable(tasks, kind, in_flight())) >= EVAL_NUM:
                break
            unit = next(todo(), None)
            if unit is None:
                break
            busy[slot] = (*unit, _check_chunk(unit[0], unit[1], slots[slot], tpl, kind))
            time.sleep(5)  # 错开 Isaac 启动
        if not busy:
            have = len(common_stable(tasks, kind))
            if have >= EVAL_NUM:
                break
            _step(group, task, f"{label}:查到 seed {LAYOUT_MAX_SEED} 只有 {have} 个所有任务都稳定的 seed,"
                               f"不够 {EVAL_NUM} 个(场景可能放不下,让 Claude 看一下)")
            return False
        running_text = "、".join(
            f"{t} {s}–{s + LAYOUT_CHUNK - 1}{_chunk_note(t, s, kind)}(GPU {slots[i]})"
            for i, (t, s, _) in busy.items())
        update_job(group, task, step=f"{label}检查中:{running_text}")
        time.sleep(5)
        for slot, (t, start, proc) in list(busy.items()):
            code = proc.poll()
            if code is None:
                # 日志里已经报了 PhysX / CUDA 致命错误、seed 进度也不动了:不等 40 分钟超时,直接杀
                if _chunk_fatal(t, start, kind):
                    print(f"[group_jobs] {now()} {t} {label} seed {start}–{start + LAYOUT_CHUNK - 1} "
                          f"物理崩溃(PhysX / CUDA),提前杀掉这一块(日志 "
                          f"{LAYOUT_CACHE / f'{_cache_name(t, kind)}_{start}.log'})", flush=True)
                    _stop_tree(proc.pid, grace=10.0)
                continue
            del busy[slot]
            stable_path = _stable_file(t, start, kind)
            prev_failed = chunk_failed(stable_path)
            if not stable_path.exists() or prev_failed > 0:
                # 卡住被杀或崩溃(重跑失败时旧的 failed 缓存文件还在):记成失败(不算查过),
                # 重跑时还会再试,试够 LAYOUT_FAIL_RETRIES 次才作罢
                attempts = prev_failed + 1
                where = _chunk_progress(t, start, kind) or {}
                at_seed = f",崩在 seed {where.get('seed')}" if where.get("seed") is not None else ""
                left = "" if attempts >= LAYOUT_FAIL_RETRIES else f",下次重跑还会再试(第 {attempts + 1} 次)"
                print(f"[group_jobs] {now()} {t} {label} seed {start}–{start + LAYOUT_CHUNK - 1} 没检查完"
                      f"(exit {code},第 {attempts} 次{at_seed}){left}", flush=True)
                tmp_path = Path(str(stable_path) + ".tmp")
                tmp_path.write_text(json.dumps(
                    {"task": t, "stable": [], "failed": code, "attempts": attempts,
                     "failed_at_seed": where.get("seed"), "failed_at": now()}))
                os.replace(tmp_path, stable_path)
            else:
                n = len(rp.read_json(stable_path).get("stable") or [])
                print(f"[group_jobs] {now()} {t} {label} seed {start}–{start + LAYOUT_CHUNK - 1}:"
                      f"稳定 {n}/{LAYOUT_CHUNK}", flush=True)
            _clear_chunk_progress(t, start, kind)
    _step(group, task, f"写{label}评测布局({len(tasks)} 个任务 × {EVAL_NUM})")
    # write 取所有文件的交集:同一任务的多批要先合并成一个文件,否则批与批之间也会取交集
    merged = []
    for t in tasks:
        seeds = sorted(checked_seeds(t, kind)[1])
        path = LAYOUT_CACHE / f"{_cache_name(t, kind)}_stable.json"
        path.write_text(json.dumps({"task": t, "stable": seeds}))
        merged.append(str(path))
    os.environ["PYTHONPATH"] = f"{ROOT}:{os.environ.get('PYTHONPATH', '')}"  # write 也 import src.* / utils.*
    cmd = [sys.executable, "src/data_collect/eval_layouts.py", "write", "--tasks", ",".join(tasks),
           "--stable", ",".join(merged), "--eval_num", str(EVAL_NUM), "--eval_seed", str(EVAL_SEED)]
    if kind:
        cmd.append("--multi")
    if tpl:
        cmd += ["--layout_template", tpl]
    if any(eval_layouts(t, kind) for t in tasks):
        cmd.append("--overwrite")  # 已有的不到 EVAL_NUM 个,计划里写了会替换
    if _sh(cmd) != 0 or any(eval_layouts(t, kind) < EVAL_NUM for t in tasks):
        _step(group, task, f"写{label}布局失败")
        return False
    return True


def run_layouts(group: str, task: str, gpus: str) -> int:
    """把 (任务, 10 个 seed) 一块一块分给空着的卡(``gpus`` 里同一张卡写两次就跑两个),从小 seed 往大查;
    已查过的 seed 跳过。先做单物体,再做多物体(有 multi 块的任务);每种凑够 ``EVAL_NUM`` 就写布局。"""
    p = layouts_plan(group, task)  # 再确认一次闸门
    tasks, tpl = p["tasks"], p["template"]
    slots = [int(x) for x in gpus.split(",") if x.strip()] or [0]
    for kind in ("", MULTI_VARIANT):
        subtasks = [t for t in tasks if kind in layout_kinds(t) and eval_layouts(t, kind) < EVAL_NUM]
        if subtasks and not _run_layout_kind(group, task, subtasks, tpl, slots, kind):
            return 1
    _step(group, task, "生成完:" + "、".join(
        f"{t} " + " / ".join(f"{_layout_label(k)} {eval_layouts(t, k)}" for k in layout_kinds(t)) for t in tasks))
    return 0


def plan(button: str, group: str, task: str, dry_run: bool = True, policy: str = "", machine: str = "",
         variant: str = "", policies: tuple[str, ...] | list[str] = ()) -> dict:
    if button == "ingest":
        return ingest_plan(group, task)
    if button == "eval":
        return eval_plan(group, task, policy, machine, variant, policies=parse_policies("", policies))
    if button == "upload_eval":
        return eval_upload_plan(group, task, policy, variant, dry_run=dry_run)
    if button == "layouts":
        return layouts_plan(group, task)
    if button == "collect":
        return collect_plan(group, task, machine)
    if button == "exchange":
        return export_plan(group, task)
    return upload_plan(group, task, dry_run=dry_run)


# ---------------------------------------------------------------------------
# 启动 / 停止
# ---------------------------------------------------------------------------


def _gpu_list(gpus: str) -> list[int]:
    try:
        out = [int(x) for x in re.split(r"[,\s]+", (gpus or "").strip()) if x]
    except ValueError:
        raise PlanError(f"GPU 列表写错了:{gpus!r}(例:0,1,2)") from None
    if not out:
        raise PlanError("要填用哪几张 GPU(例:0,1)")
    return out


def start(button: str, group: str, task: str, gpus: str = "", delete: bool = False, policy: str = "",
          machine: str = "", per_gpu: int | None = None, variant: str = "",
          policies: tuple[str, ...] | list[str] = ()) -> dict:
    """重新算一遍计划,通过后在新会话里后台运行 ``run``;返回任务记录。``policy`` 只用于 eval(只评这个模型);
    ``machine`` 只用于 collect / eval(``docs/servers.json`` 的键,空 = 默认机器);``per_gpu`` 只用于 collect;
    S1.0-s / S1.0-m / S1.1–S1.5 的 eval 一律存轻量轨迹(``--save-traj``:每条另存 data/episode_*.hdf5,默认不含 vision/,< 1 MB/条,
    含 state / policy_action / control / s1 / meta,可由 scripts/replay_eval_traj.sh 重放复现;需要无损图像时加
    ``--save-traj-vision``)。"""
    policy = policy if button in ("eval", "upload_eval") else ""
    variant = norm_variant(variant) if button in ("eval", "upload_eval") else ""
    wanted = parse_policies(policy, policies) if button == "eval" else ()
    pkey = policy_key(wanted) if button == "eval" else policy
    traj = button == "eval"
    _busy(group, task, "eval" if button == "eval" else "", pkey, variant, wanted)
    if button not in MACHINE_KINDS:
        machine, per_gpu = "", None
    machine = machine_cfg(machine)["key"] if button in MACHINE_KINDS else ""
    p = plan(button, group, task, dry_run=False, policy=policy, machine=machine, variant=variant,
             policies=wanted)
    if p["nothing"]:
        raise PlanError("没有要做的事")
    kind = p["kind"]
    args = [kind, group, task]
    gpu_list: list[int] = []
    if kind in ("collect", "eval", "layouts") and p["need_gpus"]:
        gpu_list = _gpu_list(gpus)
        args += ["--gpus", ",".join(map(str, gpu_list))]
    if kind == "upload" and delete:
        args.append("--delete")
    if kind == "eval" and wanted:
        args += ["--policies", ",".join(wanted)]
    elif policy:
        args += ["--policy", policy]
    if variant:
        args += ["--variant", variant]
    if traj:
        args.append("--traj")
    if machine:
        args += ["--machine", machine]
    if per_gpu:
        if not 1 <= int(per_gpu) <= 8:
            raise PlanError(f"每卡 worker 数要在 1–8 之间(填了 {per_gpu})")
        args += ["--per_gpu", str(int(per_gpu))]
    # 按模型 / 变体的任务名字里带上它们:同一秒启动的两条(例:同一任务两个变体的上传)别写进同一个日志
    log = new_log(task, kind, pkey, variant)
    job = {"group": group, "task": task, "kind": kind, "pid": None, "log": str(log), "started_at": now(),
           "tasks": p.get("tasks") or [task],
           "finished_at": None, "returncode": None, "step": "启动中", "gpus": gpu_list, "delete": bool(delete),
           "policy": pkey, "policies": list(wanted), "variant": variant, "traj": traj, "machine": machine,
           "args": args}
    if kind in QUEUED_KINDS:
        job.update(waiting=True, step="排队中")
    old = read_job(job_id(group, task)) or {}
    if kind == "collect" and old.get("remote") and not old["remote"].get("merged"):
        job["remote"] = old["remote"]  # 上次远端没拉回的:同一台机器接着做(collect_plan 已经查过是同一台)
    return launch(job, f"[group_jobs] {now()} {job_label(job)} {group}/{task}\n{p['text']}\n\n")


def new_log(task: str, kind: str, *who: str) -> Path:
    """这次任务的主日志路径 ``.cache/jobs/pipeline/task_<task>_<kind>[_<who>...]_<时间>.log``。"""
    d = log_dir_for(kind)
    d.mkdir(parents=True, exist_ok=True)
    tag = "".join(f"_{x}" for x in who if x)
    return d / f"task_{task}_{kind}{tag}_{datetime.now():%Y%m%d_%H%M%S}.log"


def launch(job: dict, header: str) -> dict:
    """写记录、在新会话里后台起 ``group_jobs.py run <job["args"]>``(输出进 ``job["log"]``),记下 pid。"""
    write_job(job)
    with open(job["log"], "w", encoding="utf-8") as fp:
        fp.write(header)
        proc = subprocess.Popen([sys.executable, "-u", str(Path(__file__).resolve()), "run", *job["args"]],
                                cwd=str(ROOT), stdout=fp, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True, env={**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES"})
    job = read_job(job_key(job)) or job  # run 进程可能已经改过(排队 / 步骤)
    job["pid"] = proc.pid
    write_job(job)
    return job


def _check_stop_pid(pid: int) -> None:
    # PID 1 的后代涵盖整台机器。远端按进程组取负后, -1 还会广播信号。
    if not isinstance(pid, int) or pid <= 1:
        raise PlanError(f"拒绝停止无效或受保护的 PID {pid!r}")


def stop(group: str, task: str, policy: str = "", variant: str = "", kind: str = "",
         policies: tuple[str, ...] | list[str] = ()) -> str:
    """停掉 ``<group>.<task>``(``policy`` / ``policies`` / ``variant`` 给出时是这个模型列表 / 变体的评测)
    那条记录的任务;``kind="upload_eval"`` 时停这个模型这个变体的评测数据上传。"""
    variant = norm_variant(variant)
    wanted = parse_policies(policy, policies)
    key = policy_key(wanted) if wanted else policy
    jid = job_id(group, task, key, variant) + KEY_SUFFIX.get(kind, "")
    job = read_job(jid)
    if not job or job_state(job) != "running":
        raise PlanError(f"{task} {key + ' ' if key else ''}{variant + ' ' if variant else ''}没有在运行的任务")
    note = ""
    r = job.get("remote")
    # 远端的也停掉(setsid 起的:pgid == pid);pid 是采集 / 评测进程,upload_pid 是采完往 ModelScope 传的进程
    remote_pids = [int(r[k]) for k in ("pid", "upload_pid") if r and r.get(k)]
    _check_stop_pid(job["pid"])
    for pid in remote_pids:
        _check_stop_pid(pid)
    if remote_pids:
        try:
            m = machine_cfg(r["machine"])
            # 分级停:INT(让 simulation_app.close() 跑完)→ TERM → 最后才 KILL。Isaac 被 SIGKILL 时
            # 驱动可能来不及回收 GPU 上下文(5090 + 570 驱动上出现过整卡 CUDA unknown error、只能重启)
            for pid in remote_pids:
                pg = f"-{pid}"
                wait = f"for _ in $(seq {{n}}); do kill -0 -- {pg} 2>/dev/null || exit 0; sleep 1; done"
                sv.run(m, f"kill -INT -- {pg} 2>/dev/null; {wait.format(n=20)}; kill -TERM -- {pg} 2>/dev/null; "
                          f"{wait.format(n=15)}; kill -KILL -- {pg} 2>/dev/null; true",
                       timeout=60)
            note = f",{r['machine']} 上的进程也停了(远端数据保留)"
        except (PlanError, sv.ServerError) as error:
            note = f";⚠ 远端没停掉:{error}"
    killed = _stop_tree(job["pid"])
    if job.get("kind") == "layouts":
        for t in job.get("tasks") or [task]:
            for k in ("", MULTI_VARIANT):
                for s in range(0, LAYOUT_MAX_SEED, LAYOUT_CHUNK):
                    _clear_chunk_progress(t, s, k)
    job.update(stopped=True, step="已停止", returncode=-15, finished_at=now())
    write_job(job, jid)
    if killed:
        note += f";另外杀掉了 {killed} 个没跟着停的子进程"
    return f"已停止 {task} 的{job_label(job)}{note};再点一次按钮会续上"


def _descendants(pid: int) -> list[int]:
    """``pid`` 的所有后代进程(广度优先,先父后子);读 ``/proc/<pid>/task/*/children``。"""
    out: list[int] = []
    queue = [int(pid)]
    while queue:
        cur = queue.pop(0)
        kids: list[int] = []
        for task_dir in Path(f"/proc/{cur}/task").glob("*") if Path(f"/proc/{cur}/task").is_dir() else []:
            try:
                kids += [int(x) for x in (task_dir / "children").read_text().split() if x.isdigit()]
            except OSError:
                continue
        for kid in kids:
            if kid not in out:
                out.append(kid)
                queue.append(kid)
    return out


def _stop_tree(pid: int, grace: float = 20.0) -> int:
    """停掉 ``pid`` 这棵进程树:先给整棵树 SIGTERM,等 ``grace`` 秒,还活着的 SIGKILL。返回补杀掉的后代个数。

    只给 run 进程的进程组发信号是不够的:布局检查的 worker 由 ``timeout`` 启动,``timeout`` 会把自己和
    worker 放进**新的进程组**(实测 pgid == timeout 的 pid),所以 ``killpg(run pid)`` 打不到它们;
    而且卡死的 Isaac 根本不理 SIGTERM,必须有 SIGKILL 兜底(2026-12-17 之前要手动 kill -9)。"""
    _check_stop_pid(pid)
    my_pid = os.getpid()
    my_pgid = os.getpgrp()
    kids: set[int] = set()
    groups: set[int] = set()

    def collect() -> None:
        for target in (pid, *_descendants(pid)):
            if target == my_pid:
                continue
            if target != pid:
                kids.add(target)
            try:
                pgid = os.getpgid(target)
            except OSError:
                continue
            if pgid != my_pgid:
                groups.add(pgid)

    collect()
    for sig in (signal.SIGTERM, signal.SIGKILL):
        if sig is signal.SIGKILL:
            collect()  # SIGTERM 发出瞬间可能刚 fork 出新子进程,补扫一遍
        for pgid in groups:
            try:
                os.killpg(pgid, sig)
            except OSError:
                pass
        for target in (pid, *kids):
            if target == my_pid:
                continue
            try:
                os.kill(target, sig)
            except OSError:
                pass
        if sig is signal.SIGKILL:
            break
        deadline = time.time() + grace
        while time.time() < deadline:
            if not _pid_alive(pid) and not any(_pid_alive(k) for k in kids):
                return len(kids)
            time.sleep(0.5)
    return len(kids)


# ---------------------------------------------------------------------------
# 运行(在后台会话里)
# ---------------------------------------------------------------------------


def _step(group: str, task: str, text: str) -> None:
    print(f"\n[group_jobs] {now()} {text}", flush=True)
    update_job(group, task, step=text)


def _sh(cmd: list[str]) -> int:
    print("$ " + " ".join(cmd), flush=True)
    # 子脚本(collect_data.sh 等)直接调 `python`:当前解释器目录放到 PATH 最前,
    # 看板没 conda activate 启动时也能用到 RoboSafeJanus 环境
    path = f"{Path(sys.executable).parent}{os.pathsep}{os.environ.get('PATH', '')}"
    return subprocess.call(cmd, cwd=str(ROOT), env={**os.environ, "PATH": path})


def run_collect(group: str, task: str, gpus: str, machine: str = "", per_gpu: int | None = None) -> int:
    m = machine_cfg(machine)
    if not sv.is_local(m):
        return run_collect_remote(group, task, gpus, m, per_gpu)
    t = collect_plan(group, task, m["key"])["plan"]
    if not t["episode_num"]:
        return 0
    os.environ["ROBOSAFEJANUS_PER_GPU"] = str(per_gpu or sv.per_gpu_default(m))
    _step(group, task, f"采集({t['have']} → {rp.COLLECT_TARGET})")
    cmd = ["bash", "scripts/collect_data_parallel.sh", task, str(t["episode_num"]), gpus]
    if t["start_seed"]:
        cmd += ["--start_seed", str(t["start_seed"])]
    if t["template"]:
        cmd += ["--layout_template", t["template"]]
    if t["multi_quota"]:
        cmd += ["--multi_quota", t["multi_quota"]]
    code = _sh(cmd)
    n = rp._hdf5_count(task)
    if code != 0 or _collected(task):
        _step(group, task, f"没采完:{n}/{rp.COLLECT_TARGET} 条(exit {code});分片保留,再点一次续采")
        return 1
    _step(group, task, f"采够 {n} 条")
    return 0


def run_ingest(group: str) -> int:
    ingest_plan(group, GROUP_TASK)  # 再确认一次闸门
    _step(group, GROUP_TASK, "下载 / 转换 / 入库")
    if _sh(_ingest_cmd(group, "--report", ingest_report(group))) != 0:
        _step(group, GROUP_TASK, "有资产没入库(看日志里的 ❌),没有提交")
        return 1
    _step(group, GROUP_TASK, "已入库")
    return 0


def run_export(group: str, task: str) -> int:
    if not export_plan(group, task)["reason"]:
        return 0
    _step(group, task, "转换 LeRobot v3.0 + v2.1")
    if _sh(["bash", "scripts/export_lerobot.sh", task, "--format", "both"]) != 0 or export_needed(task):
        _step(group, task, "转换失败")
        return 1
    _step(group, task, "转换完成")
    return 0


def run_upload(group: str, task: str, delete: bool) -> int:
    upload_plan(group, task, dry_run=False)  # 再确认一次闸门
    extra = [] if delete else ["--no_delete"]
    for label, script, repo in UPLOADERS:
        _step(group, task, f"上传 {label}")
        if _sh(_upload_cmd(script, repo, task, *extra)) != 0:
            return 1
    _step(group, task, "核对远端")
    return _sh([sys.executable, str(HERE / "check_task_alignment.py"), "--only", "modelscope", "--task", task,
                "--modelscope", HDF5_REPO])


def run_eval_upload(group: str, task: str, policy: str, variant: str) -> int:
    """评测格子的「⬆ 上传」:把该模型该变体(空 = S1.0-s)的评测结果 + 视频 + 轨迹 + GPT 对话记录传到 ModelScope(可续传)。

    评测数据(含轨迹)评完就都 rsync 回本机了,这里只从本机传。"""
    shown = variant or S1_SINGLE_VARIANT
    runs = eval_upload_runs(task, policy, variant)
    if not runs:
        raise PlanError(f"{task} {policy} 还没有 {shown} 的评测结果")
    _step(group, task, f"上传 {shown} 评测结果({len(runs)} 个 run)")
    code = _sh([sys.executable, "-u", str(EVAL_UPLOAD), *_upload_eval_argv(task, policy, shown)[1:]])
    if code != 0:
        return code
    _step(group, task, "评测数据已上传并核对")
    return 0


def _policy_eval_gib(policy: str, gpu_gib: int = 0) -> int:
    """单个模型评测服务端占用的保守显存预算(GiB)。"""
    if policy in JAX_FRACTION_POLICIES and gpu_gib > 0:
        return max(14, int(gpu_gib * 0.32))
    return POLICY_EVAL_GIB.get(policy, 15)


def eval_pair_slots(gpu_gib: int, same_gpu: bool = False) -> int:
    """给定单卡显存(GiB),一对 (policy_gpu, sim_gpu) 最多并发跑几条 num_envs=1 评测。"""
    if "RSJ_EVAL_PER_PAIR" in os.environ:
        return EVAL_MAX_PER_PAIR
    if gpu_gib <= 0:
        return 1
    budget = max(0, gpu_gib - EVAL_RESERVE_GIB)
    unit = (15 + SIM_EVAL_GIB) if same_gpu else SIM_EVAL_GIB
    return max(1, min(EVAL_MAX_PER_PAIR, budget // unit))


def _default_eval_gpus(queue: list[dict], avail_gpus: list[int]) -> list[int]:
    """为评测计划的 GPU 输入框生成默认推荐卡列表。

    有活跃常驻 Policy Server 的模型(带 ``shared_gpu``)默认填 ``(shared_gpu, 空闲 sim 卡)``,
    避免额外占用一张空闲卡当 policy 卡;其余模型按原有规则消耗两张空闲卡。"""
    avail = list(avail_gpus)
    out: list[int] = []
    for item in queue:
        shared_gpu = item.get("shared_gpu")
        if shared_gpu is not None:
            p_gpu = int(shared_gpu)
            sim_idx = next((i for i, g in enumerate(avail) if g != p_gpu), None)
            if sim_idx is not None:
                s_gpu = avail.pop(sim_idx)
            elif avail:
                s_gpu = avail.pop(0)
            else:
                continue
            out.extend((p_gpu, s_gpu))
        elif len(avail) >= 2:
            out.extend((avail.pop(0), avail.pop(0)))
        elif len(avail) == 1:
            out.append(avail.pop(0))
    return out


def _eval_pairs(gpus: str) -> tuple[list[tuple[int, int]], dict[tuple[int, int], int]]:
    """解析 GPU 列表为去重后的卡对列表及每对显式重复次数(如 ``0,1,0,1``)。"""
    ids = [int(x) for x in gpus.split(",") if x.strip()]
    raw = [(ids[i], ids[i + 1] if i + 1 < len(ids) else ids[i]) for i in range(0, len(ids), 2)] or [(0, 0)]
    counts: dict[tuple[int, int], int] = {}
    for p in raw:
        counts[p] = counts.get(p, 0) + 1
    return list(counts), counts


def _eval_sim_pairs(gpus: str, queue: list[dict]) -> tuple[list[tuple[int, int]], dict[tuple[int, int], int]]:
    """常驻 Policy Server 已启动时的 sim 卡解析:每个 GPU 号都是一张 sim 卡(pair 记为 ``(-1, sim_gpu)``)。"""
    ids = [int(x) for x in gpus.split(",") if x.strip()] or [0]
    counts: dict[tuple[int, int], int] = {}
    for s_gpu in ids:
        pair = (-1, s_gpu)
        counts[pair] = counts.get(pair, 0) + 1
    return list(counts), counts


def _eval_cost_by_gpu(pair: tuple[int, int], policy: str, gpu_gib: int) -> dict[int, int]:
    """一条评测在物理卡 ``pair`` 上新增的显存预算 ``{gpu_id: gib}``(``pair[0] < 0`` 表示复用常驻服务)。"""
    cost: dict[int, int] = {}
    if pair[0] >= 0:
        cost[pair[0]] = cost.get(pair[0], 0) + _policy_eval_gib(policy, gpu_gib)
    cost[pair[1]] = cost.get(pair[1], 0) + SIM_EVAL_GIB
    return cost


def _can_fit_eval(pair: tuple[int, int], policy: str, used_gib: dict[int, int], pair_cnt: int,
                  gpu_gib: int, max_slots: int) -> bool:
    """判断 ``pair`` 当前能否再塞进一条 ``policy`` 评测:空卡对保底放行 1 条,叠加第 2+ 条需满足显存预算。"""
    if pair_cnt >= max_slots:
        return False
    if pair_cnt == 0 and all(used_gib.get(g, 0) == 0 for g in pair):
        return True
    if "RSJ_EVAL_PER_PAIR" in os.environ and gpu_gib <= 0:
        return True
    budget = max(0, gpu_gib - EVAL_RESERVE_GIB)
    add = _eval_cost_by_gpu(pair, policy, gpu_gib)
    return all(used_gib.get(g, 0) + inc <= budget for g, inc in add.items())


# 本机评测派发前按 nvidia-smi 的真实剩余显存把关(别的用户、别的看板任务、常驻服务都算进去);刚派发的进程
# 显存还没涨上来(Isaac 首次渲染、LingBot_VA reset 时才分配 KV cache),启动后 EVAL_WARMUP_S 秒内按预算预留,
# 预留登记在共享文件里,同机多个看板评测任务互相看得到。
GPU_RESERVE_FILE = ROOT / "data" / ".cache" / "eval_gpu_reservations.json"
EVAL_WARMUP_S = 900


def _live_reservations(rows: list, now_ts: float) -> list[dict]:
    return [r for r in rows if isinstance(r, dict) and float(r.get("until") or 0) > now_ts
            and _pid_alive(int(r.get("pid") or 0))]


def _locked_reservations(fn):
    """持锁读出存活的预留 ``rows``,调用 ``fn(rows)``(可原地改),写回并返回 ``fn`` 的结果。"""
    GPU_RESERVE_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(GPU_RESERVE_FILE.with_suffix(".lock"), "a+", encoding="utf-8") as lfp:
        fcntl.flock(lfp, fcntl.LOCK_EX)
        try:
            rows = json.loads(GPU_RESERVE_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            rows = []
        rows = _live_reservations(rows if isinstance(rows, list) else [], time.time())
        out = fn(rows)
        tmp = GPU_RESERVE_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(rows, indent=1), encoding="utf-8")
        tmp.replace(GPU_RESERVE_FILE)
        return out


def gpu_shortage(costs: dict[int, int], gpus: list[dict], rows: list[dict]) -> str:
    """``costs`` 按真实剩余显存放不下时返回缺口说明,放得下返回空串。

    剩余 = total - used(nvidia-smi,含别的用户) - 启动期预留;要求剩余 ≥ 预算 + ``EVAL_RESERVE_GIB``。
    空卡(占用 < ``FREE_GPU_MIB`` 且无预留)总是放行,免得预算大于整卡时永远排不上。"""
    by_idx = {g["index"]: g for g in gpus}
    short = []
    for g_id, inc in costs.items():
        g = by_idx.get(g_id)
        if g is None or inc <= 0:
            continue
        reserved = sum(int(r.get("gib") or 0) for r in rows if int(r.get("gpu", -1)) == g_id)
        if g["used"] < FREE_GPU_MIB and reserved == 0:
            continue
        free = (g["total"] - g["used"]) / 1024 - reserved
        if free < inc + EVAL_RESERVE_GIB:
            note = f",其中 {reserved}G 是刚启动的评测预留" if reserved else ""
            short.append(f"GPU {g_id} 剩 {max(0.0, free):.0f}G{note},要 {inc}+{EVAL_RESERVE_GIB}G")
    return ";".join(short)


def try_reserve_eval_gpus(costs: dict[int, int], tag: str) -> tuple[str | None, str]:
    """按真实显存检查并登记一条评测的启动期预留;成功返回 ``(预留 id, "")``,放不下返回 ``(None, 缺口说明)``。"""
    gpus = gpu_usage()
    if not gpus:  # nvidia-smi 读不到就不拦(和以前一样只按预算排)
        return "", ""

    def _do(rows: list[dict]):
        short = gpu_shortage(costs, gpus, rows)
        if short:
            return None, short
        rid = f"{os.getpid()}-{time.time_ns()}"
        until = time.time() + EVAL_WARMUP_S
        rows.extend({"id": rid, "pid": os.getpid(), "gpu": g, "gib": inc, "until": until, "tag": tag}
                    for g, inc in costs.items() if inc > 0)
        return rid, ""

    return _locked_reservations(_do)


def release_eval_gpus(rid: str | None) -> None:
    if not rid:
        return

    def _do(rows: list[dict]):
        rows[:] = [r for r in rows if r.get("id") != rid]

    _locked_reservations(_do)


def _real_eval_costs(pair: tuple[int, int], item: dict, gpu_gib: int) -> dict[int, int]:
    """真实显存把关用的成本:常驻服务已在跑(含启动中)时 policy 端不再算(权重已在卡上 / 已被预留)。"""
    cost = _eval_cost_by_gpu(pair, item["policy"], gpu_gib)
    if pair[0] >= 0 and supports_shared_policy_server(item["policy"]) \
            and active_shared_server(item["policy"], item["ckpt"], include_starting=True):
        cost[pair[0]] = cost.get(pair[0], 0) - _policy_eval_gib(item["policy"], gpu_gib)
        if cost[pair[0]] <= 0:
            cost.pop(pair[0])
    return cost


def _plan_remote_eval_lanes(queue: list[dict], pairs: list[tuple[int, int]],
                            explicit_counts: dict[tuple[int, int], int],
                            gpu_gib: int) -> list[tuple[tuple[int, int], list[dict]]]:
    """为远端 shell 编排并行流水线 ``[(pair, [item, ...]), ...]``。

    重型模型(>=20G,如 OpenWAM / LingBot_VLA)在 <64G 的卡上固定排进所属卡对的第 0 条 lane 串行,
    轻量模型排进其余 lane,保证同一张 48G 卡上不会同时跑两个重型模型导致 OOM。"""
    lanes_by_pair: dict[tuple[int, int], list[list[dict]]] = {}
    for pair in pairs:
        n_lanes = max(explicit_counts.get(pair, 1), eval_pair_slots(gpu_gib, same_gpu=(pair[0] == pair[1])))
        lanes_by_pair[pair] = [[] for _ in range(n_lanes)]
    heavy_rr, light_rr = 0, 0
    for item in queue:
        cost = _policy_eval_gib(item["policy"], gpu_gib)
        if cost >= 20 and gpu_gib < 64:
            pair = pairs[heavy_rr % len(pairs)]
            heavy_rr += 1
            lanes_by_pair[pair][0].append(item)
        else:
            # 选当前总任务数最少的 (pair, lane);<64G 且该对有多条 lane 时优先填非 0 号 lane,把 0 号留给重型模型
            candidates = []
            for p_idx, pair in enumerate(pairs):
                p_lanes = lanes_by_pair[pair]
                for l_idx, lane in enumerate(p_lanes):
                    prefer = 1 if (gpu_gib < 64 and len(p_lanes) > 1 and l_idx == 0) else 0
                    candidates.append((len(lane), prefer, (light_rr + p_idx) % len(pairs), l_idx, pair))
            _, _, _, best_l, best_pair = min(candidates)
            light_rr += 1
            lanes_by_pair[best_pair][best_l].append(item)
    return [(pair, lane) for pair in pairs for lane in lanes_by_pair[pair] if lane]


def _eval_cmd(item: dict, task: str, pair: tuple[int, int], target: int, variant: str,
              traj: bool = False) -> list[str]:
    """一个模型的 ``robosafejanus.sh eval`` 命令(本机 / 远端一样);``traj`` 时加 ``--save-traj``(每条存轨迹 HDF5)。"""
    cmd = ["bash", "scripts/robosafejanus.sh", "eval", "--policy-dir", f"XPolicyLab/policy/{item['policy']}",
           "--task", task, "--ckpt", item["ckpt"], "--policy-env", policy_env(item["policy"]),
           "--action-type", policy_action_type(item["policy"]),
           "--env-cfg", EVAL_CFG, "--eval-num", str(target), "--seed", str(EVAL_SEED),
           "--policy-gpu", str(pair[0]), "--env-gpu", str(pair[1])]
    return (cmd + (["--variant", variant] if variant else [])
            + (["--save-traj"] if traj else []))


def _eval_client_cmd(item: dict, task: str, env_gpu: int, target: int, variant: str,
                     port: int, host: str = "127.0.0.1", traj: bool = False) -> list[str]:
    """连接常驻多客户端 Policy Server 的 ``robosafejanus.sh client`` 命令。"""
    cmd = ["bash", "scripts/robosafejanus.sh", "client", "--policy-dir", f"XPolicyLab/policy/{item['policy']}",
           "--task", task, "--ckpt", item["ckpt"],
           "--action-type", policy_action_type(item["policy"]),
           "--env-cfg", EVAL_CFG, "--eval-num", str(target), "--seed", str(EVAL_SEED),
           "--env-gpu", str(env_gpu), "--policy-host", host, "--policy-port", str(port)]
    return (cmd + (["--variant", variant] if variant else [])
            + (["--save-traj"] if traj else []))


def model_ckpt(policy: str, key: str) -> str:
    """返回本地模型目录 ``<MODEL_DIR>/<policy>/<key>`` 最新一个 run 目录名(即评测用 ckpt),没有则空串。"""
    if not policy or not key:
        return ""
    base = MODEL_DIR / policy / key
    runs = sorted(d for d in base.iterdir() if d.is_dir()) if base.is_dir() else []
    return runs[-1].name if runs else ""


def supports_shared_policy_server(policy: str) -> bool:
    """该策略是否支持启用同模型常驻多客户端 Policy Server。

    deploy.yml 设了 ``eval_batch: true`` 的策略走 ``update_obs_batch`` / ``get_action_batch``,
    上游 ``ws/model_server.py`` 的 ``allow_multi_client`` 未对 batch 接口做会话隔离,
    并发复用会导致多客户端互相覆盖内部观测缓存,因此自动排除。"""
    return (
        SHARED_SERVER_ENABLED
        and policy not in SHARED_SERVER_UNSUPPORTED
        and not is_direct_s3_policy(policy)
        and not bool(_deploy_cfg(policy).get("eval_batch", False))
    )


def _shared_server_key(policy: str, ckpt: str) -> str:
    raw = f"{policy}__{ckpt}__{EVAL_CFG}__{policy_action_type(policy)}__{EVAL_SEED}"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw)


def _pid_alive(pid: int) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:  # Linux:僵尸进程(Z/X) kill(0) 仍返回 0,但不算活着
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        rparen = stat.rfind(")")
        if rparen != -1 and stat[rparen + 2:rparen + 3] in ("Z", "X"):
            return False
    except OSError:
        return False
    return True


def _tcp_listening(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _kill_pgid(pid: int) -> None:
    _check_stop_pid(pid)
    if not _pid_alive(pid):
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pid, sig)
        except ProcessLookupError:
            return
        except PermissionError:
            try:
                os.kill(pid, sig)
            except OSError:
                return
        for _ in range(10):
            if not _pid_alive(pid):
                return
            time.sleep(0.2)


def _read_shared_server_state(state_path: Path) -> dict | None:
    if not state_path.is_file():
        return None
    try:
        state = json.loads(state_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    pid = int(state.get("pid") or 0)
    port = int(state.get("port") or 0)
    host = str(state.get("host") or "127.0.0.1")
    if pid <= 0 or port <= 0 or not _pid_alive(pid):
        return None
    ready = _tcp_listening(host, port)
    clients = [int(p) for p in (state.get("clients") or []) if _pid_alive(int(p))]
    return {
        **state,
        "pid": pid,
        "port": port,
        "host": host,
        "gpu": int(state.get("gpu") or 0),
        "manual": bool(state.get("manual", False)),
        "clients": clients,
        "client_count": len(clients),
        "status": "ready" if ready else "starting",
    }


def list_shared_servers() -> dict[str, dict]:
    """列出本机所有存活的常驻 Policy Server(含启动中与已就绪),自动跳过已退出进程。"""
    if not SHARED_SERVER_DIR.is_dir():
        return {}
    out: dict[str, dict] = {}
    for path in sorted(SHARED_SERVER_DIR.glob("*.json")):
        info = _read_shared_server_state(path)
        if info:
            out[info.get("key") or path.stem] = info
    return out


def active_shared_server(policy: str, ckpt: str, include_starting: bool = False) -> dict | None:
    """查询本机是否已有存活的 ``(policy, ckpt)`` 常驻 Policy Server。"""
    state_path = SHARED_SERVER_DIR / f"{_shared_server_key(policy, ckpt)}.json"
    info = _read_shared_server_state(state_path)
    if not info:
        return None
    if info["status"] == "ready" or include_starting:
        return info
    return None


def policy_server_plan(policy: str, ckpt: str, task: str = "") -> dict:
    """模型列「▶ 启动服务」的计划:检查模型是否支持并就绪,推荐一张本机空闲 policy 卡。"""
    if not supports_shared_policy_server(policy):
        raise PlanError(f"{policy_label(policy)} 不支持常驻多客户端服务(如 LingBot_VA 共享全局 KV/VAE cache)")
    if not ckpt:
        raise PlanError(f"{policy_label(policy)} 还没有可用的本地 checkpoint")
    existing = active_shared_server(policy, ckpt, include_starting=True)
    if existing:
        st = "运行中" if existing["status"] == "ready" else "启动中"
        return {
            "kind": "policy_server", "policy": policy, "ckpt": ckpt, "task": task, "nothing": True,
            "text": (f"{policy_label(policy)} · {ckpt} 常驻服务已{st}"
                     f"(GPU {existing['gpu']}, port {existing['port']}, "
                     f"当前 {existing['client_count']} 个评测连接)。"),
        }
    env_missing = policy_env_vars(policy)[1]
    if env_missing:
        raise PlanError(f"{policy_label(policy)} 缺少环境变量:{'; '.join(env_missing)}")
    link = ROOT / "XPolicyLab" / "policy" / policy / "checkpoints" / ckpt
    if not link.exists():
        raise PlanError(f"缺 XPolicyLab/policy/{policy}/checkpoints/{ckpt} 链接(先在模型列点下载)")
    m = machine_cfg("")
    if not sv.is_local(m):
        raise PlanError("常驻 Policy Server 目前仅支持本机启动")
    gpus = machine_gpus(m)
    busy_info = busy_gpu_details(("collect", "eval", "layouts"), "", m["key"])
    busy = set(busy_info)
    free = [g["index"] for g in gpus if g["used"] < FREE_GPU_MIB and g["index"] not in busy]
    lines = [
        f"启动常驻 Policy Server:{policy_label(policy)} · {ckpt}",
        f"  协议:多客户端共享(XPOLICYLAB_MULTI_CLIENT=1),seed {EVAL_SEED},{EVAL_CFG},{policy_action_type(policy)}",
        "  启动后会一直常驻,直到在模型列点「⏹ 终止」;期间各 S1 评测格只需选择 sim 卡即可并发复用。",
    ]
    lines += gpu_lines(gpus, busy_info, m)
    lines += ["", "下面填 1 张空闲卡作为 policy 卡(加载模型权重)。"]
    return {
        "kind": "policy_server", "policy": policy, "ckpt": ckpt, "task": task,
        "free_gpus": free[:1], "need_gpus": True, "nothing": False,
        "machine": m["key"], "text": "\n".join(lines),
    }


def start_policy_server(policy: str, ckpt: str, gpus: str, task: str = "") -> dict:
    """在指定 policy 卡上后台启动常驻多客户端 Policy Server(手动模式,不会随单个评测结束退出)。"""
    p = policy_server_plan(policy, ckpt, task)
    if p["nothing"]:
        raise PlanError(p["text"])
    gpu_list = _gpu_list(gpus)
    if len(gpu_list) != 1:
        raise PlanError(f"常驻 Policy Server 只能填 1 张 policy 卡(填了 {gpus!r})")
    policy_gpu = gpu_list[0]
    key = _shared_server_key(policy, ckpt)
    SHARED_SERVER_DIR.mkdir(parents=True, exist_ok=True)
    server_log_dir().mkdir(parents=True, exist_ok=True)
    lock_path = SHARED_SERVER_DIR / f"{key}.lock"
    state_path = SHARED_SERVER_DIR / f"{key}.json"
    with open(lock_path, "a+", encoding="utf-8") as lfp:
        fcntl.flock(lfp, fcntl.LOCK_EX)
        existing = _read_shared_server_state(state_path)
        if existing:
            raise PlanError(f"{policy_label(policy)} 常驻服务已在 GPU {existing['gpu']} 运行"
                            f"(port {existing['port']})")
        port = _free_tcp_port()
        host = "127.0.0.1"
        srv_log = server_log_dir() / f"_server_{policy}_g{policy_gpu}_{datetime.now():%Y%m%d_%H%M%S}.log"
        srv_cmd = [
            "bash", "scripts/robosafejanus.sh", "server",
            "--policy-dir", f"XPolicyLab/policy/{policy}",
            "--task", task or ckpt, "--ckpt", ckpt,
            "--env-cfg", EVAL_CFG, "--action-type", policy_action_type(policy),
            "--seed", str(EVAL_SEED), "--policy-gpu", str(policy_gpu),
            "--policy-env", policy_env(policy),
            "--policy-port", str(port), "--bind-host", host, "--multi-client",
        ]
        srv_env = {
            **os.environ,
            "OMNI_KIT_ACCEPT_EULA": "YES",
            "ROBOSAFEJANUS_ROOT": str(ROOT),
            "ROBODOJO_ROOT": str(ROOT),  # XPolicyLab 策略仍读上游变量名
            "XPOLICYLAB_MULTI_CLIENT": "1",
            **policy_env_vars(policy)[0],
        }
        with open(srv_log, "w", encoding="utf-8") as sfp:
            proc = subprocess.Popen(
                srv_cmd, cwd=str(ROOT), stdout=sfp, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, env=srv_env, start_new_session=True,
            )
        state = {
            "key": key, "policy": policy, "ckpt": ckpt,
            "pid": proc.pid, "port": port, "host": host, "gpu": policy_gpu,
            "log": str(srv_log), "started_at": now(), "clients": [], "manual": True,
        }
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
    return {**state, "status": "starting", "client_count": 0}


def stop_policy_server(policy: str, ckpt: str) -> str:
    """终止指定 ``(policy, ckpt)`` 的常驻 Policy Server 并释放其占用的 GPU。"""
    key = _shared_server_key(policy, ckpt)
    lock_path = SHARED_SERVER_DIR / f"{key}.lock"
    state_path = SHARED_SERVER_DIR / f"{key}.json"
    if not state_path.is_file():
        raise PlanError(f"{policy_label(policy)} 没有运行中的常驻服务")
    SHARED_SERVER_DIR.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lfp:
        fcntl.flock(lfp, fcntl.LOCK_EX)
        if not state_path.is_file():
            raise PlanError(f"{policy_label(policy)} 没有运行中的常驻服务")
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state_path.unlink(missing_ok=True)
            raise PlanError(f"{policy_label(policy)} 服务状态文件损坏,已清理") from None
        pid = int(state.get("pid") or 0)
        gpu = state.get("gpu")
        port = state.get("port")
        clients = [int(p) for p in (state.get("clients") or []) if _pid_alive(int(p))]
        if pid > 0:
            _kill_pgid(pid)
        state_path.unlink(missing_ok=True)
    extra = f"(原连接 {len(clients)} 个评测进程)" if clients else ""
    return f"已终止 {policy_label(policy)} 常驻服务(GPU {gpu}, port {port}){extra}"


def _acquire_shared_server(item: dict, task: str, policy_gpu: int,
                           client_pid: int | None = None) -> dict:
    """获取或启动 ``(policy, ckpt)`` 的本机常驻多客户端 Policy Server,并登记引用计数。"""
    policy, ckpt = item["policy"], item["ckpt"]
    key = _shared_server_key(policy, ckpt)
    owner_pid = client_pid or os.getpid()
    SHARED_SERVER_DIR.mkdir(parents=True, exist_ok=True)
    server_log_dir().mkdir(parents=True, exist_ok=True)
    lock_path = SHARED_SERVER_DIR / f"{key}.lock"
    state_path = SHARED_SERVER_DIR / f"{key}.json"
    with open(lock_path, "a+", encoding="utf-8") as lfp:
        fcntl.flock(lfp, fcntl.LOCK_EX)
        state = None
        if state_path.is_file():
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                state = None
        if state:
            pid = int(state.get("pid") or 0)
            port = int(state.get("port") or 0)
            host = str(state.get("host") or "127.0.0.1")
            if pid > 0 and port > 0 and _pid_alive(pid):
                ready = _tcp_listening(host, port)
                if not ready and state.get("manual"):
                    # 手动启动的常驻服务还在加载权重:直接等待它就绪并复用,不要杀掉重起
                    wait_rc = subprocess.call(
                        ["bash", str(ROOT / "XPolicyLab" / "utils" / "wait_for_policy_server.sh"),
                         host, str(port), str(pid), f"{policy} shared server",
                         str(SHARED_SERVER_WAIT_TIMEOUT)],
                        cwd=str(ROOT), stdin=subprocess.DEVNULL,
                    )
                    ready = wait_rc == 0 and _pid_alive(pid)
                if ready:
                    clients = [int(p) for p in (state.get("clients") or []) if _pid_alive(int(p))]
                    if owner_pid not in clients:
                        clients.append(owner_pid)
                    state["clients"] = clients
                    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
                    return {**state, "key": key, "reused": True}
            if pid > 0 and _pid_alive(pid):
                _kill_pgid(pid)
            state_path.unlink(missing_ok=True)

        port = _free_tcp_port()
        host = "127.0.0.1"
        srv_log = server_log_dir() / f"_server_{policy}_g{policy_gpu}_{datetime.now():%Y%m%d_%H%M%S}.log"
        srv_cmd = [
            "bash", "scripts/robosafejanus.sh", "server",
            "--policy-dir", f"XPolicyLab/policy/{policy}",
            "--task", task, "--ckpt", ckpt,
            "--env-cfg", EVAL_CFG, "--action-type", policy_action_type(policy),
            "--seed", str(EVAL_SEED), "--policy-gpu", str(policy_gpu),
            "--policy-env", policy_env(policy),
            "--policy-port", str(port), "--bind-host", host, "--multi-client",
        ]
        srv_env = {
            **os.environ,
            "OMNI_KIT_ACCEPT_EULA": "YES",
            "ROBOSAFEJANUS_ROOT": str(ROOT),
            "ROBODOJO_ROOT": str(ROOT),  # XPolicyLab 策略仍读上游变量名
            "XPOLICYLAB_MULTI_CLIENT": "1",
            **policy_env_vars(policy)[0],
        }
        with open(srv_log, "w", encoding="utf-8") as sfp:
            proc = subprocess.Popen(
                srv_cmd, cwd=str(ROOT), stdout=sfp, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, env=srv_env, start_new_session=True,
            )
        wait_rc = subprocess.call(
            ["bash", str(ROOT / "XPolicyLab" / "utils" / "wait_for_policy_server.sh"),
             host, str(port), str(proc.pid), f"{policy} shared server", str(SHARED_SERVER_WAIT_TIMEOUT)],
            cwd=str(ROOT), stdin=subprocess.DEVNULL,
        )
        if wait_rc != 0:
            _kill_pgid(proc.pid)
            raise RuntimeError(f"常驻 {policy} 服务启动失败(exit {wait_rc}),日志 {srv_log}")
        state = {
            "key": key, "policy": policy, "ckpt": ckpt,
            "pid": proc.pid, "port": port, "host": host, "gpu": policy_gpu,
            "log": str(srv_log), "started_at": now(), "clients": [owner_pid], "manual": False,
        }
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        return {**state, "reused": False}


def _release_shared_server(key: str, client_pid: int | None = None) -> None:
    """减少常驻 Policy Server 引用计数;手动启动的服务保持常驻,自动启动的服务在无存活 client 时自动停止。"""
    if not key:
        return
    owner_pid = client_pid or os.getpid()
    lock_path = SHARED_SERVER_DIR / f"{key}.lock"
    state_path = SHARED_SERVER_DIR / f"{key}.json"
    if not state_path.is_file():
        return
    SHARED_SERVER_DIR.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lfp:
        fcntl.flock(lfp, fcntl.LOCK_EX)
        if not state_path.is_file():
            return
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state_path.unlink(missing_ok=True)
            return
        clients = [int(p) for p in (state.get("clients") or [])
                   if int(p) != owner_pid and _pid_alive(int(p))]
        if clients or state.get("manual"):
            state["clients"] = clients
            state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
            return
        pid = int(state.get("pid") or 0)
        if pid > 0:
            _kill_pgid(pid)
        state_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# 远端常驻多客户端 Policy Server(和本机一样 1 policy 卡 : N sim 卡)
# ---------------------------------------------------------------------------

REMOTE_SERVER_WAIT_TIMEOUT = 1800


def _remote_server_state(m: dict, policy: str, ckpt: str) -> Path:
    return REMOTE_SERVER_DIR / f"{m['key']}__{_shared_server_key(policy, ckpt)}.json"


def _remote_pid_alive(m: dict, pid) -> bool:
    try:
        out = sv.run(m, f"kill -0 {int(pid)} 2>/dev/null && echo alive", timeout=30).stdout
    except (sv.ServerError, TypeError, ValueError):
        return False
    return "alive" in out


def _remote_port_ready(m: dict, port) -> bool:
    try:
        out = sv.run(m, f"(exec 3<>/dev/tcp/127.0.0.1/{int(port)}) 2>/dev/null && echo up || echo down",
                     timeout=30).stdout
    except (sv.ServerError, TypeError, ValueError):
        return False
    return "up" in out


def remote_shared_server(m: dict, policy: str, ckpt: str, policy_gpu: int, task: str = "") -> dict:
    """确保远端这台机器上有 ``(policy, ckpt)`` 的常驻多客户端 Policy Server,返回它的状态。

    没有就在 ``policy_gpu`` 上起一个(``XPOLICYLAB_MULTI_CLIENT=1`` + ``setsid nohup``,不随单条评测
    退出);已经在跑的直接复用。状态(远端 pid / port)记在本地 ``data/.cache/policy_servers/remote/``。"""
    if not supports_shared_policy_server(policy):
        raise PlanError(f"{policy_label(policy)} 不支持常驻多客户端服务")
    key = _shared_server_key(policy, ckpt)
    state_path = _remote_server_state(m, policy, ckpt)
    lock_path = REMOTE_SERVER_DIR / f"{m['key']}__{key}.lock"
    REMOTE_SERVER_DIR.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lfp:
        fcntl.flock(lfp, fcntl.LOCK_EX)
        state = None
        if state_path.is_file():
            try:
                state = json.loads(state_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                state = None
        if state and _remote_pid_alive(m, state.get("pid")):
            deadline = time.time() + REMOTE_SERVER_WAIT_TIMEOUT
            while time.time() < deadline:
                if _remote_port_ready(m, state["port"]):
                    return state
                if not _remote_pid_alive(m, state["pid"]):
                    break
                time.sleep(10)
            if state_path.is_file():
                state_path.unlink(missing_ok=True)
        proc = sv.run(m, "python3 - <<'PY'\nimport socket\ns = socket.socket()\ns.bind(('127.0.0.1', 0))\n"
                        "print(s.getsockname()[1])\ns.close()\nPY", timeout=60)
        try:
            port = int((proc.stdout or "").strip())
        except ValueError:
            port = 0
        if port <= 0:
            raise PlanError(f"{m['key']} 上找不到空闲端口")
        envs = "".join(f"{k}={shlex.quote(v)} " for k, v in policy_env_vars(policy, m)[0].items())
        inner = (f"XPOLICYLAB_MULTI_CLIENT=1 ROBOSAFEJANUS_ROOT={shlex.quote(m['repo_path'])} "
                 f"ROBODOJO_ROOT={shlex.quote(m['repo_path'])} {envs}"
                 f"bash scripts/robosafejanus.sh server --policy-dir XPolicyLab/policy/{policy}"
                 f" --task {shlex.quote(task or ckpt)} --ckpt {shlex.quote(ckpt)} --env-cfg {EVAL_CFG}"
                 f" --action-type {policy_action_type(policy)} --seed {EVAL_SEED}"
                 f" --policy-gpu {int(policy_gpu)} --policy-env {policy_env(policy)}"
                 f" --policy-port {port} --bind-host 127.0.0.1 --multi-client")
        rdir = f"{REMOTE_DIR}/_server_{key}"
        pid = remote_launch(m, rdir, inner)
        state = {"machine": m["key"], "policy": policy, "ckpt": ckpt, "pid": pid, "port": port,
                 "host": "127.0.0.1", "gpu": int(policy_gpu), "log": f"{rdir}.log", "started_at": now()}
        state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")
        print(f"[group_jobs] {now()} 启动 {m['key']} 常驻 {policy_label(policy)} 服务(GPU {policy_gpu},"
              f" port {port}, pid {pid}, 日志 {rdir}.log)", flush=True)
        deadline = time.time() + REMOTE_SERVER_WAIT_TIMEOUT
        while time.time() < deadline:
            if _remote_port_ready(m, port):
                return state
            if not _remote_pid_alive(m, pid):
                break
            time.sleep(15)
        state_path.unlink(missing_ok=True)
        raise PlanError(f"{m['key']} 上常驻 {policy_label(policy)} 服务没起来,看 {rdir}.log")


def stop_remote_shared_server(m: dict, policy: str, ckpt: str) -> str:
    """停掉远端这台机器上的常驻 Policy Server(删状态文件)。"""
    state_path = _remote_server_state(m, policy, ckpt)
    if not state_path.is_file():
        raise PlanError(f"{m['key']} 上没有 {policy_label(policy)} 的常驻服务记录")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    pid = int(state.get("pid") or 0)
    if pid > 0:
        _check_stop_pid(pid)
        sv.run(m, f"kill -TERM -- -{pid} 2>/dev/null || kill -TERM {pid} 2>/dev/null; sleep 2;"
                  f" kill -KILL -- -{pid} 2>/dev/null || kill -KILL {pid} 2>/dev/null; true", timeout=60)
    state_path.unlink(missing_ok=True)
    return (f"已停止 {m['key']} 上的 {policy_label(policy)} 常驻服务"
            f"(GPU {state.get('gpu')}, port {state.get('port')})")


def run_eval(group: str, task: str, gpus: str, policy: str = "", machine: str = "", variant: str = "",
             traj: bool = False, policies: tuple[str, ...] | list[str] = ()) -> int:
    m = machine_cfg(machine)
    if not sv.is_local(m):
        return run_eval_remote(group, task, gpus, policy, m, variant, traj, policies)
    plan_info = eval_plan(group, task, policy, m["key"], variant, policies=policies)  # 再确认一次闸门,重新算续评
    queue = plan_info["queue"]
    tag = f"_{variant}" if variant else ""
    gpu_gib = sv.gpu_mem_gib(m)
    if plan_info.get("sim_only"):
        pairs, explicit_counts = _eval_sim_pairs(gpus, queue)
    else:
        pairs, explicit_counts = _eval_pairs(gpus)
    pair_caps = {p: max(explicit_counts[p], eval_pair_slots(gpu_gib, same_gpu=(p[0] == p[1]))) for p in pairs}
    max_total = sum(pair_caps.values())
    eval_log_dir(task, variant).mkdir(parents=True, exist_ok=True)
    todo, procs, results = list(queue), [], []
    held_servers: set[str] = set()
    wait_note = ""
    _step(group, task, f"评测 {len(queue)} 个模型(最多 {min(len(queue), max_total)} 条并发)")

    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_term(_signum, _frame):
        raise SystemExit(143)

    signal.signal(signal.SIGTERM, _on_term)
    try:
        while todo or procs:
            used_gib: dict[int, int] = {}
            pair_cnt: dict[tuple[int, int], int] = {p: 0 for p in pairs}
            for p, item_m, *_ in procs:
                pair_cnt[p] = pair_cnt.get(p, 0) + 1
                for g_id, inc in _eval_cost_by_gpu(p, item_m["policy"], gpu_gib).items():
                    used_gib[g_id] = used_gib.get(g_id, 0) + inc
            # 按当前卡对负载从低到高尝试派发:先把每对空卡各跑上 1 条,再往大显存卡里叠加能放得下的模型;
            # 预算放得下之后再按 nvidia-smi 真实剩余显存把关(别的用户 / 别的任务也在用这些卡),放不下就等
            shortages: list[str] = []
            launched = False
            for pair in sorted(pairs, key=lambda p: (pair_cnt[p], used_gib.get(p[0], 0) + used_gib.get(p[1], 0))):
                if not todo:
                    break
                pick_idx, rid = None, None
                for idx, it in enumerate(todo):
                    if not _can_fit_eval(pair, it["policy"], used_gib, pair_cnt[pair], gpu_gib, pair_caps[pair]):
                        continue
                    rid, short = try_reserve_eval_gpus(_real_eval_costs(pair, it, gpu_gib),
                                                       f"{task}{tag} {it['policy']}")
                    if rid is not None:
                        pick_idx = idx
                        break
                    shortages.append(f"{it['policy']}:{short}")
                if pick_idx is None:
                    continue
                launched = True
                item_m = todo.pop(pick_idx)
                pair_cnt[pair] += 1
                for g_id, inc in _eval_cost_by_gpu(pair, item_m["policy"], gpu_gib).items():
                    used_gib[g_id] = used_gib.get(g_id, 0) + inc
                p_gpu = int(item_m["shared_gpu"]) if pair[0] < 0 else pair[0]
                log = eval_log_dir(task, variant) / f"{item_m['policy']}_p{p_gpu}_{datetime.now():%Y%m%d_%H%M%S}.log"
                srv_key = ""
                srv_gpu = p_gpu
                if supports_shared_policy_server(item_m["policy"]):
                    try:
                        srv = _acquire_shared_server(item_m, task, p_gpu)
                    except RuntimeError as err:
                        print(f"[group_jobs] {now()} {err}", flush=True)
                        release_eval_gpus(rid)
                        runs = eval_runs(task, item_m["policy"], item_m["ckpt"], variant)
                        n = max((r["eval_time"] for r in runs), default=0)
                        results.append((item_m, 1, n, eval_done(runs, item_m["target"])))
                        continue
                    srv_key = srv["key"]
                    srv_gpu = int(srv["gpu"])
                    held_servers.add(srv_key)
                    how_srv = "复用" if srv["reused"] else "启动"
                    print(f"[group_jobs] {now()} {how_srv}常驻 {item_m['policy']} 服务"
                          f"(GPU {srv_gpu}, port {srv['port']}, clients={len(srv['clients'])}, 日志 {srv['log']})",
                          flush=True)
                    cmd = _eval_client_cmd(item_m, task, pair[1], item_m["target"], variant,
                                           int(srv["port"]), str(srv["host"]), traj)
                else:
                    cmd = _eval_cmd(item_m, task, pair, item_m["target"], variant, traj)
                # 本机评测:RoboSafeJanus 根目录就是仓库根;不设时 setup_eval_env_client.sh 会退回到
                # 不存在的 ../RoboSafeJanus-eval,客户端直接 bash: no such file。
                env = {**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES", "ROBOSAFEJANUS_ROOT": str(ROOT),
                       "ROBODOJO_ROOT": str(ROOT),
                       "ROBOSAFEJANUS_SKIP_ASSET_CHECK": "1", "PYTHONFAULTHANDLER": "1",
                       **policy_env_vars(item_m["policy"])[0]}
                if item_m["run_id"]:
                    env["ROBOSAFEJANUS_RUN_ID"] = item_m["run_id"]
                prefix = f"ROBOSAFEJANUS_RUN_ID={item_m['run_id']} " if item_m["run_id"] else ""
                print(f"$ {prefix}{' '.join(cmd)}\n  日志 {log}", flush=True)
                fp = open(log, "w", encoding="utf-8")  # noqa: SIM115 - 进程结束后关
                procs.append((pair, item_m, subprocess.Popen(cmd, cwd=str(ROOT), stdout=fp, stderr=subprocess.STDOUT,
                                                             env=env, stdin=subprocess.DEVNULL), fp, srv_key, srv_gpu,
                              rid))
                _step(group, task, "评测中:" + "、".join(f"{x[1]['policy']}(GPU {x[5]}/{x[0][1]})" for x in procs))
                time.sleep(8)  # 错开启动,policy server 抢端口 / Isaac 同时初始化容易出问题
            if todo and not launched and shortages:
                note = "等显存(别的进程占着,够了自动开始):" + ";".join(dict.fromkeys(shortages))
                if note != wait_note:
                    _step(group, task, note)
                    wait_note = note
            elif launched:
                wait_note = ""
            for item in list(procs):
                pair, m_item, proc, fp, srv_key, _srv_gpu, rid = item
                if proc.poll() is None:
                    continue
                fp.close()
                procs.remove(item)
                release_eval_gpus(rid)
                if srv_key:
                    _release_shared_server(srv_key)
                    held_servers.discard(srv_key)
                runs = eval_runs(task, m_item["policy"], m_item["ckpt"], variant)
                n = max((r["eval_time"] for r in runs), default=0)
                results.append((m_item, proc.returncode, n, eval_done(runs, m_item["target"])))
                print(f"[group_jobs] {now()} {m_item['policy']} 结束 exit {proc.returncode},"
                      f"评了 {n}/{m_item['target']} 条", flush=True)
            time.sleep(5)
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        for _pair, _m_item, proc, fp, srv_key, _srv_gpu, rid in procs:
            if proc.poll() is None:
                proc.terminate()
            fp.close()
            release_eval_gpus(rid)
            if srv_key:
                _release_shared_server(srv_key)
                held_servers.discard(srv_key)
        for srv_key in list(held_servers):
            _release_shared_server(srv_key)
            held_servers.discard(srv_key)
    short = []
    for m_item, _rc, n, done in results:
        if done < m_item["target"]:
            note = eval_pause_note(task, m_item["policy"], m_item["ckpt"], variant)
            short.append(f"{m_item['policy']} {n}/{m_item['target']}" + (f"({note})" if note else ""))
    finished = "、".join(f"{m_item['policy']} {n} 条" + ("(布局崩掉,已放弃)" if done > n else "")
                         for m_item, _, n, done in results)
    if short:
        _step(group, task, f"没评满:{'、'.join(short)}(再点一次续评)")
        return 1
    _step(group, task, f"评完:{finished}")
    return 0


# ---------------------------------------------------------------------------
# 远端机器(docs/servers.json):同步 → 远端后台运行 → 轮询 → 拉回
# ---------------------------------------------------------------------------


def _rsync(m: dict, *args: str) -> int:
    return _sh(["rsync", "-a", "--partial", "-e", sv.rsync_rsh(m), *args])


def _rsync_data(m: dict, *args: str) -> int:
    """拉数据(采集分片、评测结果):不带 ``--partial``——传一半被打断(远端还在写、停任务)不留副本,下一轮整份重传。
    带 ``--partial`` 时被 kill 的 rsync 会把半截文件改成正式文件名,之后被当成完整轨迹上传(2026-11-23 出过)。"""
    return _sh(["rsync", "-a", "-e", sv.rsync_rsh(m), *args])


SHARD_EXCLUDES = ("--exclude", "/logs/", "--exclude", "video_fail/")  # 分片里 worker 日志和失败视频不拉(merge 也不用)


def remote_shards(m: dict, rdir: str, task: str) -> bool:
    """远端这次运行的采集分片还在(``--keep_shards`` 启动,合并后不删)。"""
    out = sv.run(m, f"ls -d {shlex.quote(f'{rdir}/_shards/{task}')}/w* 2>/dev/null | head -1", timeout=60).stdout
    return bool(out.strip())


def remote_seeds(m: dict, rdir: str, task: str) -> set[int]:
    """远端合并好的 ``<rdir>/<task>/<config>/seed.txt``:这批采到的全部 seed(核对分片拉全了没有)。"""
    path = shlex.quote(f"{rdir}/{task}/{rp.CONFIG_NAME}/seed.txt")
    return {int(s) for s in sv.run(m, f"cat {path} 2>/dev/null", timeout=60).stdout.split() if s.isdigit()}


def shard_seeds(root: Path, task: str) -> set[int]:
    """``<root>/w*/<task>/<config>/seed.txt`` 的并集。"""
    seeds: set[int] = set()
    for path in root.glob(f"w*/{task}/{rp.CONFIG_NAME}/seed.txt"):
        seeds.update(_seeds(path))
    return seeds


def sync_code(m: dict) -> None:
    """代码 + 抓取缓存同步到远端仓库(不加 --delete;task/RoboSafeJanus 的相对软链接原样保留)。

    ``task/overview`` 例外:这个目录是任务定义(索引 + design)的镜像,单独带
    ``--delete`` 同步。本地删掉 / 改名的组在远端也要删掉,否则 ``load_tasks()`` 的组文件校验会报
    「not in index ...」,所有 S1.x 变体在 Isaac 启动完就 ValueError 退出(2026-11-25 Autodl-863 上
    S1.3 / S1.5 就是这样,一条都没评)。"""
    dest = f"{sv.target(m)}:{m['repo_path']}/"
    if _rsync(m, "--checksum", "--exclude", "__pycache__", *sv.CODE_DIRS, dest) != 0:
        raise PlanError(f"同步代码到 {m['key']} 失败")
    if _rsync(m, "--checksum", "--delete", "task/overview", f"{dest}task/") != 0:
        raise PlanError(f"镜像 task/overview 到 {m['key']} 失败")
    if (ROOT / "data" / "grasp_pose").is_dir():
        sv.run(m, "mkdir -p data", timeout=30)
        if _rsync(m, "data/grasp_pose", f"{dest}data/") != 0:
            raise PlanError(f"同步 data/grasp_pose 到 {m['key']} 失败")
    if (ROOT / ".env.s2").is_file():
        if _rsync(m, "--checksum", ".env.s2", dest) != 0:
            raise PlanError(f"同步 .env.s2 到 {m['key']} 失败")

def remote_launch(m: dict, rdir: str, inner: str) -> int:
    """远端 ``setsid nohup`` 跑 ``inner``(已在 conda 环境里),日志 ``<rdir>.log``,结束写 ``<rdir>/exit_code``。
    已经在跑时不重复启动,返回正在跑的 pid。"""
    body = f"{sv.conda_activate(m)} && export OMNI_KIT_ACCEPT_EULA=YES && {{ {inner} ; }}; echo $? > {shlex.quote(rdir)}/exit_code"
    q = shlex.quote
    script = f"""mkdir -p {q(rdir)}
if [ -f {q(rdir)}.pid ] && kill -0 "$(cat {q(rdir)}.pid)" 2>/dev/null; then echo "PID $(cat {q(rdir)}.pid)"; exit 0; fi
rm -f {q(rdir)}/exit_code
echo "[group_jobs] $(date -Iseconds) start on $(hostname)" >> {q(rdir)}.log
setsid nohup bash -c {q(body)} >> {q(rdir)}.log 2>&1 < /dev/null &
echo $! > {q(rdir)}.pid
echo "PID $!"
"""
    out = sv.run(m, script, timeout=60).stdout
    found = re.search(r"PID (\d+)", out)
    if not found:
        raise PlanError(f"{m['key']} 上启动失败:{out.strip()[-300:]}")
    return int(found.group(1))


def remote_cleanup(m: dict, rdir: str) -> None:
    """拉回并核对通过后删远端这次运行的目录、日志和 pid 文件;失败只提示,不影响任务结论。

    只在调用方确认数据已落回本地、seed / 条数已核对后调用。``RSJ_KEEP_REMOTE=1`` 时保留(排查用)。"""
    if KEEP_REMOTE:
        print(f"[group_jobs] {now()} RSJ_KEEP_REMOTE=1,保留 {m['key']} 上的 {rdir}", flush=True)
        return
    q = shlex.quote
    try:
        proc = sv.run(m, f"rm -rf -- {q(rdir)} {q(rdir + '.log')} {q(rdir + '.pid')}", timeout=180, check=False)
    except sv.ServerError as error:
        print(f"[group_jobs] {now()} 清理 {m['key']} 上的 {rdir} 失败(不影响结果):{error}", flush=True)
        return
    if proc.returncode != 0:
        print(f"[group_jobs] {now()} 清理 {m['key']} 上的 {rdir} 失败(不影响结果):"
              f"{(proc.stderr or proc.stdout).strip()[-200:]}", flush=True)
        return
    print(f"[group_jobs] {now()} 已清理 {m['key']} 上的 {rdir}", flush=True)


def remote_status(m: dict, rdir: str, offset: int, count_cmd: str = "", health_cmd: str = "") -> dict:
    """``{alive, exit, size, new, count, health}``:进程还在不在、退出码、日志新增的最后几十行、``count_cmd`` 的输出、
    ``health_cmd`` 打的 ``@@HEALTH …`` 行(去掉前缀)。"""
    q = shlex.quote
    log = q(f"{rdir}.log")
    script = f"""pid=$(cat {q(rdir)}.pid 2>/dev/null)
# 没有 pid 文件时 pid 为空:不能退化成 ``kill -0 0``(那是检查远端 ssh 自己的进程组,恒成功,
# 会把从没启动过的运行误判成「还在跑」,watcher 无限空等)
if [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null; then echo "@@ALIVE 1"; else echo "@@ALIVE 0"; fi
echo "@@EXIT $(cat {q(rdir)}/exit_code 2>/dev/null)"
n=$(stat -c %s {log} 2>/dev/null || echo 0)
echo "@@SIZE $n"
{('echo "@@COUNT $(' + count_cmd + ')"') if count_cmd else ''}
{health_cmd}
if [ "$n" -gt {offset} ]; then tail -c +{offset + 1} {log} | head -c $((n - {offset})) | tr '\\r' '\\n' | tail -n 40; fi
"""
    out = sv.run(m, script, timeout=90).stdout
    info = {"alive": False, "exit": None, "size": offset, "count": None, "new": [], "health": []}
    for line in out.splitlines():
        if line.startswith("@@ALIVE "):
            info["alive"] = line.endswith("1")
        elif line.startswith("@@EXIT "):
            value = line[7:].strip()
            info["exit"] = int(value) if value.lstrip("-").isdigit() else None
        elif line.startswith("@@SIZE "):
            info["size"] = int(line[7:].strip() or offset)
        elif line.startswith("@@COUNT "):
            info["count"] = line[8:].strip()
        elif line.startswith("@@HEALTH "):
            info["health"].append(line[9:].strip())
        else:
            info["new"].append(line)
    return info


def remote_watch(group: str, task: str, m: dict, rdir: str, what: str, count_cmd: str = "", on_count=None,
                 on_tick=None, health_cmd: str = "", on_health=None) -> int:
    """每分钟看一次远端,把远端日志新增的部分接到本地日志;返回远端退出码(进程没了又没写退出码时 -1)。
    ``on_tick(count)`` 每轮调一次(采集用它增量拉分片,失败不影响继续看);``on_health(lines)`` 收 ``health_cmd`` 的结果。
    SSH 偶尔断开不算失败,连着 10 次连不上才放弃(远端照样在跑,再点一次按钮会接上)。"""
    offset, failures = 0, 0
    while True:
        try:
            info = remote_status(m, rdir, offset, count_cmd, health_cmd)
            failures = 0
        except sv.ServerError as error:
            failures += 1
            print(f"[group_jobs] {now()} {error}(第 {failures} 次)", flush=True)
            if failures >= 10:
                raise PlanError(f"连不上 {m['key']},不再等;远端进程不受影响,恢复后再点一次按钮接上") from None
            time.sleep(REMOTE_POLL)
            continue
        if info["new"]:
            print("\n".join(f"  [{m['key']}] {ln}" for ln in info["new"]), flush=True)
        offset = info["size"]
        if on_count and info["count"] is not None:
            on_count(info["count"])
        if on_health and info["alive"]:
            on_health(info["health"])
        if on_tick:
            try:
                on_tick(info["count"])
            except (sv.ServerError, OSError) as error:
                print(f"[group_jobs] {now()} 增量拉回跳过:{error}", flush=True)
        if not info["alive"]:
            return info["exit"] if info["exit"] is not None else -1
        update_job(group, task, step=f"{what}({m['key']} 上运行中)")
        time.sleep(REMOTE_POLL)


def _collect_via_modelscope(group: str, task: str, m: dict, r: dict, rdir: str, staging: Path) -> Path | None:
    """采完后经 ModelScope 中转:远端上传 → 本机下载。返回 ``merge_shards`` 的根;失败返回 None(远端数据保留,
    再点一次会续传 / 续下)。"""
    run_id = Path(rdir).name
    if not r.get("ms_uploaded") and not (staging / "w0").exists():
        # 还没按新流程传过、也没有下过整树:staging 里可能是老流程 rsync 到一半的分片,清掉免得混进进度 / 合并
        shutil.rmtree(staging, ignore_errors=True)
    if not r.get("ms_uploaded"):
        code = remote_collect_upload(group, task, m, rdir)
        if code != 0:
            _step(group, task, f"{m['key']} 上传 ModelScope 失败(exit {code});远端数据在 {rdir},再点一次会续传")
            return None
        r["ms_uploaded"] = run_id
        update_job(group, task, remote=r)
    if local_collect_download(group, task, run_id, staging) != 0:
        _step(group, task, "从 ModelScope 下载没下全(远端已上传);再点一次会续下")
        return None
    # 先看整树(<staging>/w0):老流程 rsync 到一半留下的 <staging>/shards 可能还在,别把它当成这次下载的结果
    if (staging / "w0").is_dir():
        return staging
    if (staging / "shards").is_dir():
        return staging / "shards"
    _step(group, task, f"下载下来没有 w0/ 或 shards/(看 {rp.rel(staging)}),让 Claude 看一下")
    return None


def _collect_via_rsync(group: str, task: str, m: dict, rdir: str, staging: Path, shard_dst: Path,
                       pull_shards) -> Path | None:
    """老办法(远端不能传 ModelScope 时):优先补齐分片(<staging>/shards/w*/<task>/<config>,和整包是同一种
    merge_shards 输入);分片不在(老记录、分片被删)或没拉全时,退回整包拉 <rdir>/<task>[_failed]/ 到 <staging>/w0/。"""
    merge_root = staging
    try:
        if remote_shards(m, rdir, task):
            pull_shards(force=True)
            want = remote_seeds(m, rdir, task)
            missing = sorted(want - shard_seeds(shard_dst, task)) if want else []
            if want and not missing:
                merge_root = shard_dst
            else:
                why = "远端没有合并好的 seed.txt" if not want else f"分片缺 {len(missing)} 条(如 {missing[:3]})"
                _step(group, task, f"{why},整包拉回")
    except sv.ServerError as error:
        _step(group, task, f"分片核对失败({error}),整包拉回")
    if merge_root is not staging:
        return merge_root
    (staging / "w0").mkdir(parents=True, exist_ok=True)
    _step(group, task, f"从 {m['key']} 拉回数据")
    src = f"{sv.target(m)}:{m['repo_path']}/{rdir}/"
    if _rsync(m, "--include", f"/{task}/***", "--include", f"/{task}_failed/***", "--exclude", "*",
              src, f"{staging / 'w0'}/") != 0:
        _step(group, task, "拉回失败(远端数据还在);再点一次重新拉")
        return None
    return staging


def run_collect_remote(group: str, task: str, gpus: str, m: dict, per_gpu: int | None) -> int:
    p = collect_plan(group, task, m["key"])  # 再确认一次闸门;有没拉回的就续那一批
    t = p["plan"]
    if not t["episode_num"]:
        return 0
    if COLLECT_VIA_MODELSCOPE:
        why_not = remote_upload_ready(m)  # 中转可用才走 ModelScope
        direct = not why_not
    else:
        direct, why_not = False, "采集数据直接 rsync 拉回(不走 ModelScope 中转)"
    old = pending_remote_collect(group, task)
    r = dict(old) if old else {"machine": m["key"], "dir": f"{REMOTE_DIR}/{task}_collect_{datetime.now():%Y%m%d_%H%M%S}",
                               "episode_num": t["episode_num"], "start_seed": t["start_seed"] or START_SEED,
                               "template": t["template"], "multi_quota": t["multi_quota"], "started_at": now()}
    rdir = r["dir"]
    update_job(group, task, remote=r)
    # 已合并的(<rdir>/<task>/<config>/data)和分片里的取大的:采到一半只有分片,采完两边都有(--keep_shards)
    q = shlex.quote
    count_cmd = (f"a=$(ls {q(f'{rdir}/{task}/{rp.CONFIG_NAME}/data')} 2>/dev/null | grep -c '[.]hdf5$'); "
                 f"b=$(find {q(f'{rdir}/_shards/{task}')} -path '*/{task}/{rp.CONFIG_NAME}/data/*.hdf5' 2>/dev/null"
                 " | grep -c .); echo $(( a > b ? a : b ))")
    info = remote_status(m, rdir, 0) if old else {"alive": False, "exit": None}
    if info["alive"]:
        _step(group, task, f"{m['key']} 上还在采,接着看({rdir})")
    elif info["exit"] == 0:
        _step(group, task, f"{m['key']} 上已采完,直接{'上传 ModelScope' if direct else '拉回'}")
    else:
        _step(group, task, f"同步代码到 {m['key']}")
        sync_code(m)
        miss_dirs, miss_tpls = missing_collect_assets(m, task)
        if miss_dirs or miss_tpls:
            _step(group, task, f"同步缺失资产({len(miss_dirs)} 个目录,{len(miss_tpls)} 个模板)到 {m['key']}")
            sync_assets(m, miss_dirs, miss_tpls)
        n = per_gpu or sv.per_gpu_default(m)
        # 走 rsync 时加 --keep_shards 供本地边采边拉;走 ModelScope 中转时合并成功后即删分片,省一倍远端磁盘
        cmd = ["bash", "scripts/collect_data_parallel.sh", task, str(r["episode_num"]), gpus,
               "--save_dir", rdir, "--start_seed", str(r["start_seed"])]
        if not direct:
            cmd.append("--keep_shards")
        if r.get("template"):
            cmd += ["--layout_template", r["template"]]
        if r.get("multi_quota"):
            cmd += ["--multi_quota", r["multi_quota"]]
        inner = f"export ROBOSAFEJANUS_PER_GPU={n} && " + " ".join(shlex.quote(c) for c in cmd)
        _step(group, task, f"{m['key']} 上采集 {r['episode_num']} 条(GPU {gpus},每卡 {n} 个 worker)")
        print(f"$ [{m['key']}] {inner}", flush=True)
        r["pid"] = remote_launch(m, rdir, inner)
        update_job(group, task, remote=r)

    if direct:
        _step(group, task, f"{m['key']} 采完经 ModelScope 中转(上传 → 本机下载)")
    elif COLLECT_VIA_MODELSCOPE:
        _step(group, task, f"{m['key']} 不能直接传 ModelScope({why_not}):采集数据照旧 rsync 拉回")
    else:
        _step(group, task, f"{m['key']} 采完直接 rsync 拉回本机")
    # 走 rsync 时采集期间就把新完成的分片增量拉回,和采集重叠(远端出口限速时这一步能省十几分钟);
    # 走 ModelScope 时不在采集期间传(正在写的 hdf5 传上去还是半截),采完一次性传
    staging = PULL_DIR / Path(rdir).name
    shard_dst = staging / "shards"
    shard_src = f"{sv.target(m)}:{m['repo_path']}/{rdir}/_shards/{task}/"
    pulled_upto = {"count": -1}

    def pull_shards(force: bool = False) -> int:
        """增量拉分片:rsync 只传新增 / 变化的文件;采集期间传了一半的文件下一轮整份重传。"""
        count = int(r.get("count") or 0)
        if not force and count <= pulled_upto["count"]:
            return 0
        shard_dst.mkdir(parents=True, exist_ok=True)
        code = _rsync_data(m, *SHARD_EXCLUDES, shard_src, f"{shard_dst}/")
        if code == 0:
            pulled_upto["count"] = count
        return code

    def on_count(value: str) -> None:
        if value.isdigit():
            r["count"] = int(value)
            update_job(group, task, remote=r)

    def on_tick(value: str | None) -> None:
        if value and value.isdigit() and int(value) > 0 and int(value) > pulled_upto["count"] and pull_shards() == 0:
            print(f"[group_jobs] {now()} 已增量拉回 {value} 条分片", flush=True)

    code = remote_watch(group, task, m, rdir, f"采集 {r['episode_num']} 条", count_cmd, on_count,
                        None if direct else on_tick)
    if code != 0:
        _step(group, task, f"{m['key']} 上没采完(exit {code}):远端分片保留在 {rdir},再点一次、选 {m['key']} 续采")
        return 1
    if direct:
        merge_root = _collect_via_modelscope(group, task, m, r, rdir, staging)
    else:
        _step(group, task, f"补齐从 {m['key']} 拉回的分片")
        merge_root = _collect_via_rsync(group, task, m, rdir, staging, shard_dst, pull_shards)
    if merge_root is None:
        return 1
    if merge_root == staging:  # 整树(<staging>/w0/<task>/<config>)
        data_dir = staging / "w0" / task / rp.CONFIG_NAME / "data"
        pulled = len(list(data_dir.glob("*.hdf5")))
        expected = set(_seeds(data_dir.parent / "seed.txt"))
    else:  # 分片(<staging>/shards/w*/<task>/<config>)
        pulled = len(list(merge_root.glob(f"w*/{task}/{rp.CONFIG_NAME}/data/*.hdf5")))
        expected = shard_seeds(merge_root, task)
    remote_n = int(r.get("count") or 0)
    if remote_n and pulled < remote_n:
        _step(group, task, f"拉回的条数不对:本地 {pulled},远端 {remote_n};再点一次重新拉")
        return 1
    _step(group, task, f"合并 {pulled} 条到本地")
    # --keep_shards:先不删拉回的副本,确认远端的 seed 都进了本地 seed.txt 再删(合并按 seed 去重,重跑安全)
    if _sh([sys.executable, "src/data_collect/merge_shards.py", "--task_name", task, "--shard_root", str(merge_root),
            "--save_dir", rp.DEFAULT_SAVE_DIR, "--config_name", rp.CONFIG_NAME, "--keep_shards"]) != 0:
        _step(group, task, f"合并失败:拉回的数据在 {rp.rel(staging)},让 Claude 看一下")
        return 1
    local_seeds = set(_seeds(rp._bench_dir(task) / "seed.txt"))
    lost = [x for x in sorted(expected) if x not in local_seeds]
    if lost:
        _step(group, task, f"合并后本地缺 {len(lost)} 个远端 seed(如 {lost[:3]}),拉回的数据留在 {rp.rel(staging)}")
        return 1
    shutil.rmtree(staging, ignore_errors=True)
    r["merged"] = True
    update_job(group, task, remote=r)
    if direct:  # 数据已合并、seed 核对过,中转仓库里这次运行可以删了
        cleanup_collect_repo(Path(rdir).name)
    n = rp._hdf5_count(task)
    if _collected(task):
        _step(group, task, f"合并后 {n}/{rp.COLLECT_TARGET} 条,还不够;再点一次补采")
        return 1
    _step(group, task, f"采够 {n} 条({m['key']} 采的 {pulled} 条已合并)")
    remote_cleanup(m, rdir)
    return 0


def eval_pull_done(m: dict, result_rel: str, task: str, policies: list[str], variant: str = "") -> int:
    """评测中把远端已经写完的结果增量拉回本地(和采集边采边拉一样),返回 rsync 退出码。

    只拉 ``EVAL_TICK_MIN_AGE`` 分钟前就不再变化的文件:正在写的轨迹 HDF5 / 视频拉回来也是半截,
    下一轮还得整份重传。``--files-from`` 隐含 ``--relative``,远端给的相对路径原样落到本地。"""
    q = shlex.quote
    repo = f"{m['repo_path']}/{result_rel}"
    roots = " ".join(q(f"{p}/") for p in dict.fromkeys(policies))
    listing = sv.run(m, f"cd {q(repo)} && find {roots} -type f -mmin +{EVAL_TICK_MIN_AGE} -print 2>/dev/null",
                     timeout=120).stdout
    names = [ln.strip() for ln in listing.splitlines() if ln.strip()]
    if not names:
        return 0
    with tempfile.NamedTemporaryFile("w", prefix="rsj_eval_pull_", suffix=".txt", delete=False,
                                     encoding="utf-8") as fp:
        fp.write("".join(f"{name}\n" for name in names))
        list_path = fp.name
    try:
        local_dir = rsj_paths.eval_variant_dir(ROOT, task, variant)
        local_dir.mkdir(parents=True, exist_ok=True)
        return _rsync_data(m, "--files-from", list_path, f"{sv.target(m)}:{repo}/", f"{local_dir}/")
    finally:
        try:
            os.unlink(list_path)
        except OSError:
            pass


def run_eval_remote(group: str, task: str, gpus: str, policy: str, m: dict, variant: str = "",
                    traj: bool = False, policies: tuple[str, ...] | list[str] = ()) -> int:
    wanted = parse_policies(policy, policies)
    pull_policy = wanted[0] if len(wanted) == 1 else ""  # 只评一个模型时,拉回范围也限定到 <policy>/
    dest = f"{sv.target(m)}:{m['repo_path']}"
    local_variant_dir = rsj_paths.eval_variant_dir(ROOT, task, variant)
    result_rel = rp.rel(local_variant_dir)
    # 先把远端已有的本模型本变体结果拉回来(上次评完但拉回失败的、远端评得更多的);--update:本地更新的不盖。
    # -m:过滤掉别的模型后不留空目录壳
    _step(group, task, f"先拉回 {m['key']} 上已有的评测结果")
    local_variant_dir.mkdir(parents=True, exist_ok=True)
    sub = f"/{pull_policy}" if pull_policy else ""
    if sv.run(m, f"test -d {shlex.quote(result_rel + sub)}", timeout=30).returncode == 0 \
            and _rsync_data(m, "--update", "-m",
                       f"{dest}/{result_rel}{sub}/", f"{local_variant_dir}{sub}/") != 0:
        raise PlanError(f"从 {m['key']} 拉回已有评测结果失败,没开评(避免把远端更全的结果当成没评)")
    # 再确认一次闸门(含远端模型检查),重新算续评
    plan = eval_plan(group, task, policy, m["key"], variant, policies=policies)
    queue, missing_assets = plan["queue"], plan.get("missing_assets") or []
    if not queue:
        _step(group, task, f"{m['key']} 上的结果拉回后已评满,不用再跑")
        return 0
    rdir = f"{REMOTE_DIR}/{task}_eval_{datetime.now():%Y%m%d_%H%M%S}"
    r = {"machine": m["key"], "dir": rdir, "started_at": now(),
         "counts": {item["policy"]: 0 for item in queue}}
    update_job(group, task, remote=r)
    _step(group, task, f"同步代码 + 评测布局到 {m['key']}")
    sync_code(m)
    log_rel = rp.rel(eval_log_dir(task, variant))
    sv.run(m, f"mkdir -p {shlex.quote(log_rel)}", timeout=30)
    for ldir in layout_sync_dirs(variant):
        rel_ld = rp.rel(ldir)
        sv.run(m, f"mkdir -p {shlex.quote(rel_ld)}", timeout=30)
        if ldir.is_dir() and _rsync(m, "--include", f"{task}_*.json", "--exclude", "*",
                                    f"{ldir}/", f"{dest}/{rel_ld}/") != 0:
            raise PlanError(f"同步评测布局到 {m['key']} 失败")
    if missing_assets:  # 缺的资产 + 它们引用到的原件;传完把写死的本机绝对路径改成远端仓库路径
        _step(group, task, f"同步 {len(missing_assets)} 个缺少的资产到 {m['key']}")
        sync_assets(m, missing_assets)
    for item in queue:  # 要续评的结果(+ 还在的续评清单)先推过去(ROBOSAFEJANUS_RUN_ID 接着同一个目录评)
        if item["run_id"]:
            base = eval_result_base(task, item["policy"], item["ckpt"], variant)
            rel = rp.rel(base / item["run_id"])
            manifest = eval_manifest(task, item["policy"], item["ckpt"], item["run_id"], variant)
            sv.run(m, f"mkdir -p {shlex.quote(rel)}", timeout=30)
            # --update:远端比本地新的文件不盖(远端可能评得更多)
            # 轨迹不推:续评只看 _result.json / 清单,轨迹远端有自己的(或已在 ModelScope 上)
            pushed = _rsync(m, "--update", TRAJ_EXCLUDE, f"{base / item['run_id']}/", f"{dest}/{rel}/")
            # 清单正常结束时会被 main.py 删掉;不在时远端 main.py 从 _result.json 重建进度
            if manifest.is_file():
                pushed = pushed or _rsync(m, "--update", str(manifest), f"{dest}/{rp.rel(manifest)}")
            if pushed != 0:
                raise PlanError(f"推送续评结果 {rel} 到 {m['key']} 失败")
    pairs, explicit_counts = _eval_pairs(gpus)
    # 远端也接常驻多客户端服务:所有条目同一个 (policy, ckpt) 且支持共享时,--gpus 的第一张卡放
    # Policy Server,其余卡各跑 1 个 sim(只填 1 张时 policy 和 sim 同卡)。
    srv = None
    if queue and all(supports_shared_policy_server(it["policy"]) for it in queue) \
            and len({(it["policy"], it["ckpt"]) for it in queue}) == 1:
        gpu_ids = _gpu_list(gpus) or [0]
        srv = remote_shared_server(m, queue[0]["policy"], queue[0]["ckpt"], gpu_ids[0], task)
        sim_ids = gpu_ids[1:] or [gpu_ids[0]]
        pairs = [(-1, g) for g in sim_ids]
        explicit_counts = {p: 1 for p in pairs}
    planned_lanes = _plan_remote_eval_lanes(queue, pairs, explicit_counts, sv.gpu_mem_gib(m))
    lanes: list[list[str]] = []
    stamp = f"{datetime.now():%Y%m%d_%H%M%S}"
    item_logs: dict[str, str] = {}  # 模型 → 远端评测日志(卡住检测用)
    for pair, lane_items in planned_lanes:
        cmds: list[str] = []
        for item in lane_items:
            if srv is not None:
                cmd = _eval_client_cmd(item, task, pair[1], item["target"], variant,
                                       int(srv["port"]), str(srv["host"]), traj)
                p_gpu = pair[1]
            else:
                cmd = _eval_cmd(item, task, pair, item["target"], variant, traj)
                p_gpu = pair[0]
            log = f"{log_rel}/{item['policy']}_p{p_gpu}_{stamp}.log"
            item_logs[item["policy"]] = log
            run_id = f"ROBOSAFEJANUS_RUN_ID={shlex.quote(item['run_id'])} " if item["run_id"] else ""
            # 远端仓库路径和本机不同名,必须显式告诉适配器 / setup 脚本
            run_id += f"ROBOSAFEJANUS_ROOT={shlex.quote(m['repo_path'])} "
            run_id += f"ROBODOJO_ROOT={shlex.quote(m['repo_path'])} "
            if srv is not None:  # 复用远端常驻服务:client 模式不用再查资产版本
                run_id += "ROBOSAFEJANUS_SKIP_ASSET_CHECK=1 "
            run_id += "".join(f"{k}={shlex.quote(v)} " for k, v in policy_env_vars(item["policy"], m)[0].items())
            cmds.append(f"{run_id}{' '.join(shlex.quote(c) for c in cmd)} > {shlex.quote(log)} 2>&1 || fail=1")
        lanes.append(cmds)
    body = "fail=0; " + " ".join(f"( {'; '.join(lane)}; exit $fail ) & sleep 8;" for lane in lanes if lane)
    inner = body + " ok=0; for j in $(jobs -p); do wait $j || ok=1; done; (exit $ok)"  # 不能 exit:后面要写退出码
    _step(group, task, f"{m['key']} 上评测 {len(queue)} 个模型({len(lanes)} 条并行)")
    print(f"$ [{m['key']}] {_redact_policy_env(inner, [item['policy'] for item in queue], m)}", flush=True)
    r["pid"] = remote_launch(m, rdir, inner)
    update_job(group, task, remote=r)
    # 进度:远端各模型最新一次 _result.json 的 eval_time
    probes = []
    for item in queue:
        base = rp.rel(eval_result_base(task, item["policy"], item["ckpt"], variant))
        probes.append(f"echo -n \"{item['policy']}=$(cat {shlex.quote(base)}/*/_result.json 2>/dev/null"
                      " | grep -o '\"eval_time\": *[0-9]*' | grep -o '[0-9]*$' | sort -n | tail -1) \"")
    count_cmd = "; ".join(probes)

    def on_count(value: str) -> None:
        for part in value.split():
            name, _, n = part.partition("=")
            if name in r["counts"] and n.isdigit():
                r["counts"][name] = int(n)
        update_job(group, task, remote=r)

    pulled_upto = {"n": 0}  # 增量拉回到第几条(远端 eval_time 涨了才拉,和采集的分片一样)

    def on_tick(value: str | None) -> None:
        n = sum(int(x.rpartition("=")[2]) for x in (value or "").split() if x.rpartition("=")[2].isdigit())
        if n <= pulled_upto["n"]:
            return
        rc = eval_pull_done(m, result_rel, task, [item["policy"] for item in queue], variant)
        if rc != 0:
            print(f"[group_jobs] {now()} 增量拉回跳过(rsync {rc}),评完再整包拉", flush=True)
            return
        pulled_upto["n"] = n
        print(f"[group_jobs] {now()} 已增量拉回评测结果(远端已评 {n} 条)", flush=True)

    # 卡住检测:每个已经开始的评测日志的「mtime 远端现在 step 行数 标记」(判据见 stall_health)
    health_cmd = "\n".join(
        f"f={shlex.quote(log)}; [ -f \"$f\" ] && echo \"@@HEALTH {p} $(stat -c %Y \"$f\") $(date +%s)"
        f" $(tr '\\r' '\\n' < \"$f\" | {HEALTH_AWK})\""
        for p, log in item_logs.items())

    def on_health(lines: list[str]) -> None:
        items = {}
        for line in lines:
            parts = line.split()
            if len(parts) != 6 or not all(x.isdigit() for x in parts[1:4] + parts[5:6]):
                continue
            p, mtime, now_ts, steps, mark, ngx = (parts[0], float(parts[1]), float(parts[2]),
                                                  int(parts[3]), parts[4], parts[5] == "1")
            if mark == "end":
                continue
            items[p] = stall_health(f"{m['key']}:{item_logs.get(p)}", steps, mark, now_ts, mtime,
                                    ngx=ngx)
        r["health"] = {"at": time.time(), "items": items}
        update_job(group, task, remote=r)

    code = remote_watch(group, task, m, rdir, f"评测 {len(queue)} 个模型", count_cmd, on_count, on_tick,
                        health_cmd, on_health)
    _step(group, task, f"从 {m['key']} {EVAL_PULL_STEP}")
    local_variant_dir.mkdir(parents=True, exist_ok=True)
    pulled = 0  # 只拉本次评的模型、本变体(和「先拉回」同样的范围;整目录拉会把别的变体几个 G 一起拖过来)
    for p in dict.fromkeys(item["policy"] for item in queue):
        sub = f"/{p}"
        if sv.run(m, f"test -d {shlex.quote(result_rel + sub)}", timeout=30).returncode != 0:
            continue
        pulled = pulled or _rsync_data(m, "-m",
                                  f"{dest}/{result_rel}{sub}/", f"{local_variant_dir}{sub}/")
    eval_log_dir(task, variant).mkdir(parents=True, exist_ok=True)
    _rsync(m, "--include", f"*_{stamp}.log", "--exclude", "*", f"{dest}/{log_rel}/", f"{eval_log_dir(task, variant)}/")
    if pulled != 0:
        _step(group, task, f"拉回评测结果失败(远端结果还在 {result_rel});再点一次会重新拉")
        return 1
    targets = {item["policy"]: item["target"] for item in queue}
    runs = {item["policy"]: eval_runs(task, item["policy"], item["ckpt"], variant) for item in queue}
    counts = {p: max((r["eval_time"] for r in rs), default=0) for p, rs in runs.items()}
    done = {p: eval_done(rs, targets[p]) for p, rs in runs.items()}
    ckpts = {item["policy"]: item["ckpt"] for item in queue}
    short = []
    for p, n in counts.items():
        if done[p] < targets[p]:
            note = eval_pause_note(task, p, ckpts[p], variant)
            short.append(f"{p} {n}/{targets[p]}" + (f"({note})" if note else ""))
    if short or code != 0:
        _step(group, task, f"没评满:{'、'.join(short) or '(远端 exit ' + str(code) + ')'};再点一次续评")
        return 1
    summary = ("评完:" + "、".join(f"{p} {n} 条" + ("(布局崩掉,已放弃)" if done[p] > n else "")
                                  for p, n in counts.items()) + f"({m['key']})")
    _step(group, task, summary)
    remote_cleanup(m, rdir)  # 结果在 repo 的 eval_result/ 里,这次运行的日志/exit_code 已拉回,可删
    return 0


def run(kind: str, group: str, task: str, gpus: str = "", delete: bool = False, policy: str = "",
        machine: str = "", per_gpu: int | None = None, variant: str = "", traj: bool = False,
        models: str = "", policies: tuple[str, ...] | list[str] = ()) -> int:
    global _RUN_POLICY, _RUN_VARIANT, _RUN_KIND
    _RUN_KIND = kind
    if kind == "eval":
        _RUN_POLICY = policy_key(parse_policies(policy, policies))
    else:
        _RUN_POLICY = policy if kind == "upload_eval" else ""
    _RUN_VARIANT = norm_variant(variant) if kind in ("eval", "upload_eval") else ""
    update_job(group, task, pid=os.getpid())
    code = 1
    try:
        if kind in QUEUED_KINDS:
            _turn = _wait_turn(group, task, kind)  # noqa: F841 - 锁要拿到进程结束
        if kind == "ingest":
            code = run_ingest(group)
        elif kind == "collect":
            code = run_collect(group, task, gpus, machine, per_gpu)
        elif kind == "export":
            code = run_export(group, task)
        elif kind == "eval":
            code = run_eval(group, task, gpus, policy, machine, _RUN_VARIANT, traj, policies)
        elif kind == "upload_eval":
            code = run_eval_upload(group, task, policy, _RUN_VARIANT)
        elif kind == "layouts":
            code = run_layouts(group, task, gpus)
        elif kind == "s2":
            import s2_jobs

            code = s2_jobs.run(group, task, models, update_job)
        else:
            code = run_upload(group, task, delete)
    except (PlanError, sv.ServerError) as error:
        print(f"[group_jobs] {error}", flush=True)
        update_job(group, task, step=str(error).splitlines()[0][:200])
    finally:
        job = read_job(run_job_id(group, task)) or {}
        keep_step = kind in ("ingest", "eval", "upload_eval", "layouts", "s2")
        if not job.get("stopped"):
            update_job(group, task, returncode=code, finished_at=now(),
                       step=((job.get("step") if keep_step else "完成") if code == 0
                             else (job.get("step") or "") + "(失败)"))
        print(f"\n[group_jobs] {now()} exit {code}", flush=True)
    return code


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("plan", "start"):
        s = sub.add_parser(name)
        s.add_argument("button", choices=BUTTONS)
        s.add_argument("group")
        s.add_argument("task")
        s.add_argument("--policy", default="", help="eval 时只评这个模型(如 Pi_05);默认都评;"
                                                    "upload_eval 时传这个模型")
        s.add_argument("--policies", default="", help="eval 时评这几个模型(逗号分隔,如 Pi_0,GR00T_N17);"
                                                      "和 --policy 同时给时合并")
        s.add_argument("--variant", default="", help="eval 时评这个 S1 变体(S1.0-m / S1.1 …);默认 S1.0-s(单物体原任务);"
                                                     "upload_eval 时传这个变体")
        s.add_argument(
            "--machine", default="", help="collect / eval 在哪台机器上跑(docs/servers.json 的键;默认 default_machine)"
        )
        if name == "start":
            s.add_argument("--gpus", default="")
            s.add_argument("--delete", action="store_true", help="上传时删除远端多余文件(默认保留)")
            s.add_argument("--per_gpu", type=int, default=None, help="collect:每卡几个 worker")
    s = sub.add_parser("run", help="内部用:后台会话里执行")
    s.add_argument("kind", choices=("ingest", "collect", "export", "upload", "eval", "upload_eval", "layouts", "s2"))
    s.add_argument("group")
    s.add_argument("task")
    s.add_argument("--gpus", default="")
    s.add_argument("--delete", action="store_true")
    s.add_argument("--policy", default="")
    s.add_argument("--policies", default="")
    s.add_argument("--variant", default="")
    s.add_argument("--machine", default="")
    s.add_argument("--per_gpu", type=int, default=None)
    s.add_argument("--traj", action="store_true")
    s.add_argument("--models", default="", help="s2:逗号分隔的 API 模型(s2_jobs.py)")
    sub.add_parser("status")
    s = sub.add_parser("stop")
    s.add_argument("group")
    s.add_argument("task")
    s.add_argument("--policy", default="", help="停这个模型的评测(按模型的评测记录)")
    s.add_argument("--policies", default="", help="停这几个模型的评测(逗号分隔,和 plan/start 一致)")
    s.add_argument("--variant", default="", help="停这个 S1 变体的评测")
    s.add_argument("--s2", action="store_true", help="停这个任务的 S2 评测")
    s = sub.add_parser("server-stop", help="停掉常驻 Policy Server(本机 / 远端)")
    s.add_argument("policy")
    s.add_argument("--ckpt", default="", help="默认取本地该模型最新的 run")
    s.add_argument("--machine", default="", help="docs/servers.json 的键;默认本机")
    a = ap.parse_args()
    try:
        if a.cmd == "plan":
            print(plan(a.button, a.group, a.task, policy=a.policy, machine=a.machine, variant=a.variant,
                       policies=a.policies)["text"])
        elif a.cmd == "start":
            job = start(a.button, a.group, a.task, a.gpus, a.delete, a.policy, a.machine, a.per_gpu, a.variant,
                        policies=a.policies)
            print(f"已启动 {job_label(job)} {a.group}/{a.task}:pid {job['pid']},日志 {job['log']}")
        elif a.cmd == "run":
            return run(a.kind, a.group, a.task, a.gpus, a.delete, a.policy, a.machine, a.per_gpu, a.variant, a.traj,
                       a.models, policies=a.policies)
        elif a.cmd == "server-stop":
            m = machine_cfg(a.machine)
            ckpt = a.ckpt
            if not ckpt:
                base = MODEL_DIR / a.policy
                runs = sorted(p.name for d in base.iterdir() if d.is_dir()
                              for p in d.iterdir() if p.is_dir()) if base.is_dir() else []
                ckpt = runs[-1] if runs else ""
            if not ckpt:
                raise PlanError(f"{a.policy} 没有本地模型,用 --ckpt 指定")
            print(stop_policy_server(a.policy, ckpt) if sv.is_local(m)
                  else stop_remote_shared_server(m, a.policy, ckpt))
        elif a.cmd == "status":
            for jid, j in all_jobs(tail=False).items():
                where = f" @{j['machine']}" if j.get("machine") else ""
                health = job_health(j) if j["state"] == "running" else None
                warn = f" · ⚠ {health['text']}" if health else ""
                print(f"{jid}: {j['label']}{where} {j['state']}{warn} · {j.get('step')} · {j.get('started_at')}"
                      f" · {j.get('log')}")
        else:
            print(stop(a.group, a.task, a.policy, a.variant, "s2" if a.s2 else "", policies=a.policies))
    except PlanError as error:
        print(error, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
