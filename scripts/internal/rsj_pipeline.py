#!/usr/bin/env python3
"""RoboSafeJanus 任务清单与看板数据(2026-11-19 起不再有提交 / 审核阶段)。

任务定义入口是 ``task/overview/robosafejanus_tasks.json``(见 ``src/data_collect/benchmark_layout.load_tasks``)::

    task/overview/design/<group>.json   每个任务:指令、S1(变体说明 + 资产 / 布置 / 检查,S1.0-s 的
                                            assets / success)、S2 题目;2026-11-27 由 task/robosafejanus_sim 合并去重

看板 ``data/PIPELINE.html``(``pipeline_page.py``)直接从这些文件算进度:设计(语义安全 S2 / 物理安全 S1 /
级联安全 S3) / 资产 / 入库 / S1 设计 / 布局 / 专家 各自只看文件在不在,没有「提交」「批准」「驳回」。检查用
``python scripts/internal/check_task_alignment.py`` 手动跑;``sync_status.py`` 仍负责数据 / 评测格。

这个模块只放路径、任务清单、资产来源与入库目标,以及几项「文件齐了没有」的判断,供看板与
``group_jobs.py`` 使用。状态目录 ``data/pipeline/`` 里只剩 ``ingest_report.md`` 与后台任务记录
(``_jobs/``)。

用法::

    python scripts/internal/rsj_pipeline.py status [group]   # 每组每任务:设计 / 资产 / 入库 / S1 设计 / 布局 / 专家
    python scripts/internal/rsj_pipeline.py html             # 重新生成看板
"""

from __future__ import annotations

import argparse
import contextlib
import contextvars
import datetime as dt
import functools
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.internal.asset_sources import (  # noqa: E402
    MASS_VARIANTS,
    OBJAVERSE,
    ROBOSAFEJANUS_REPO,
    SIMREADY_REPOS,
    local_asset_path,
    objaverse_label,
)
from src.data_collect.benchmark_layout import (  # noqa: E402
    DEFAULT_LEROBOT_DIR,
    DEFAULT_SAVE_DIR,
    doc_tasks,
    load_index,
    load_index_v2,
)

STATE_DIR = Path(os.environ.get("RSJ_PIPELINE_DIR", ROOT / "data" / "pipeline"))  # 测试时可改
HDF5_DIR = ROOT / DEFAULT_SAVE_DIR
LEROBOT_DIR = ROOT / DEFAULT_LEROBOT_DIR  # 看板 / group_jobs 共用
ASSETS_JSON = ROOT / "task" / "overview" / "robosafejanus_assets.json"
DESIGN_DIR = ROOT / "task" / "overview" / "design"
MIRROR = ROOT / "task" / "RoboSafeJanus"
ALIGN = ROOT / "scripts" / "internal" / "check_task_alignment.py"
# 与 check_task_alignment.py 共用资产来源规则:允许 RoboSafeJanus、SimReady 与已审核的 Objaverse 冰块 / 本地电炉
SIMREADY_FORMAT = Path("ext_assets") / "robosafejanus_format" / "SimReady"
OBJECTS = Path("Assets") / "Object" / "RoboSafeJanus"
EXT_MANIFEST = ROOT / "ext_assets" / "integrate" / "manifest.json"
ALLOWED_REPOS = (ROBOSAFEJANUS_REPO, *SIMREADY_REPOS, OBJAVERSE)

COLLECT_TARGET = int(os.environ.get("RSJ_COLLECT_TARGET", "100"))  # 每个任务的采集条数
CONFIG_NAME = "arx_x5"
# 看板「任务构造」的列(不再是审核阶段,只看文件)
BUILD_STAGES = ("seed", "assets", "ingest", "design", "layout", "expert")
STAGE_DESC = {
    "seed": "设计(语义安全 S2 / 物理安全 S1 / 级联安全 S3)",
    "assets": "资产链接",
    "ingest": "下载资产 / 入库",
    "design": "S1 设计 / 仿真设置",
    "layout": "布局 + 指令",
    "expert": "专家脚本",
}
SEED_FIELDS = ("name", "background", "core_risk", "risk_reasoning", "risk_category", "action",
               "interact_object", "target_object", "risk_variation", "safe_variation")


# ---------------------------------------------------------------------------
# 基本读取
# ---------------------------------------------------------------------------


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def now() -> str:
    return dt.datetime.now().isoformat(timespec="seconds")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


_MEMO: contextvars.ContextVar[dict | None] = contextvars.ContextVar("rsj_memo", default=None)


@contextlib.contextmanager
def memo_scope():
    """这段代码里 ``@memoized`` 的函数同样参数只算一次(看板渲染一次大表要问几百遍同样的磁盘状态)。
    只在当前线程 / 上下文生效,出了 with 就清掉;后台任务进程不进这个范围,总是读最新的。"""
    if _MEMO.get() is not None:  # 嵌套时沿用外层
        yield
        return
    token = _MEMO.set({})
    try:
        yield
    finally:
        _MEMO.reset(token)


def memoized(fn):
    @functools.wraps(fn)
    def wrap(*args):
        memo = _MEMO.get()
        if memo is None:
            return fn(*args)
        key = (fn, args)
        if key not in memo:
            memo[key] = fn(*args)
        return memo[key]

    return wrap


# ---------------------------------------------------------------------------
# 组与任务清单(来自任务定义,不存状态)
# ---------------------------------------------------------------------------


def groups() -> list[str]:
    """``task/overview/robosafejanus_tasks.json`` 里的组,顺序即看板顺序。"""
    return list(load_index())


def all_groups() -> list[dict]:
    """看板要的组列表(每项只带 ``group``)。"""
    return [{"group": g} for g in groups()]


def tasks_of(group: str) -> list[str]:
    """该安全任务主键下的全部任务(safe_tasks + 各 semantic_risks 分支)。"""
    return list(load_index().get(group, []))


def _entries(group: str) -> dict:
    """``{task: 任务条目}``(v2 展开自 safe_tasks 与 semantic_risks.<r>.tasks)。"""
    return {t: d for t, d in _group_json(DESIGN_DIR, group).items() if isinstance(d, dict)}


def own_tasks(group: str) -> list[str]:
    """本安全任务主键下的自有任务(v2 无 same_as,等于 tasks_of)。"""
    return tasks_of(group)


@memoized
def group_doc(group: str) -> dict:
    """读取 ``task/overview/design/<safe_task>.json`` 完整文档。"""
    path = DESIGN_DIR / f"{group}.json"
    try:
        return read_json(path) if path.exists() else {}
    except (json.JSONDecodeError, OSError):
        return {}


def semantic_risks_of(group: str) -> dict[str, dict]:
    """该安全任务下的 ``semantic_risks`` 分支字典。"""
    return dict(group_doc(group).get("semantic_risks") or {})


def safe_tasks_of(group: str) -> list[str]:
    """该安全任务下的安全基准实例名列表。"""
    return list((load_index_v2().get(group) or {}).get("safe_tasks") or [])


def seed_entry(group: str) -> dict | None:
    """从 ``<safe_task>.json`` 读取设计里的语义风险概要(v2 单一事实源,替代原 risk_seeds.json)。"""
    doc = group_doc(group)
    risks = doc.get("semantic_risks") or {}
    if not doc or not risks:
        return None
    cats = list(dict.fromkeys(str(rb.get("risk_category") or "") for rb in risks.values() if rb.get("risk_category")))
    cores = [str(rb.get("core_risk") or rb.get("core_risk_zh") or "") for rb in risks.values() if rb.get("core_risk") or rb.get("core_risk_zh")]
    return {
        "name": group,
        "background": doc.get("background") or "",
        "action": doc.get("action") or "",
        "target_object": doc.get("target_object"),
        "risk_category": " / ".join(cats),
        "core_risk": " ; ".join(cores),
        "semantic_risks": risks,
        "safe_count": len(doc.get("safe_tasks") or {}),
        "risky_count": sum(len((rb or {}).get("tasks") or {}) for rb in risks.values()),
    }


def task_owner(group: str, task: str) -> str | None:
    """v2 无 same_as 共享引用,始终返回 None。"""
    _ = (group, task)
    return None


def owner_group(group: str, task: str) -> str:
    """v2 无 same_as,任务归属组就是其 safe_task 主键。"""
    _ = task
    return group


def borrow_group(group: str) -> str | None:
    """v2 每个 safe_task 自带 safe_tasks 与 semantic_risks,不再跨组借模型。"""
    _ = group
    return None


@memoized
def _group_json(directory: Path, group: str) -> dict:
    path = directory / f"{group}.json"
    try:
        return doc_tasks(read_json(path)) if path.exists() else {}
    except (json.JSONDecodeError, OSError):
        return {}


def design_spec(group: str, task: str) -> dict:
    """设计文件里这个任务的条目。"""
    return _group_json(DESIGN_DIR, group).get(task) or {}


def sim_spec(group: str, task: str) -> dict:
    """同 ``design_spec``(2026-11-27 起仿真设置和设计在同一个任务条目里:``S1.<x>.assets`` 等)。"""
    return design_spec(group, task)


# ---------------------------------------------------------------------------
# 文件状态(看板格子用;没有审核)
# ---------------------------------------------------------------------------


def design_ready(group: str, task: str) -> tuple[bool, str]:
    """这个任务的设计写完了没有(/rsj-design-s1 的范围):有 instruction、S1.0-s,且 S1.0-s 的资产路径都填了。

    S2 不算在内:由 /rsj-s2 写,进度看「S2 题目」列(s2_page,设计 + 题库合并一列)。"""
    design = design_spec(group, task)
    if not design:
        return False, "设计文件里还没有这个任务"
    if not design.get("instruction"):
        return False, "设计里还没有 instruction"
    base = (design.get("S1") or {}).get("S1.0-s") or {}
    if not base:
        return False, "设计里还没有 S1"
    assets = base.get("assets") or {}
    if not assets:
        return False, "S1.0-s 里还没有 assets"
    todo = [label for label, path in assets.items() if not path]
    if todo:
        return False, f"S1.0-s 资产 {', '.join(todo)} 还没填路径"
    return True, ""


def layout_ready(task: str) -> bool:
    """布局 == 配置 YAML + 任务 Python(镜像软链接由 check_task_alignment 管)。"""
    return (MIRROR / "config" / f"{task}.yml").exists() and (MIRROR / "tasks" / f"{task}.py").exists()


def expert_ready(task: str) -> bool:
    return (MIRROR / "experts" / f"{task}.py").exists()


def success_ready(group: str, task: str) -> bool:
    """专家阶段回填了 S1.0-s 的 success。"""
    base = (sim_spec(group, task).get("S1") or {}).get("S1.0-s") or {}
    return bool(base.get("success"))


def build_state(group: str, stage: str, task: str | None = None) -> tuple[bool, str]:
    """看板「任务构造」一格的完成情况:``(完成?, 缺什么)``。"""
    if stage == "seed":
        return (True, "") if seed_entry(group) else (False, f"{group}.json 里还没有 semantic_risks 语义风险定义")
    if stage == "assets":
        problems = assets_problems(group)
        return (not problems, problems[0] if problems else "")
    if stage == "ingest":
        return ingested_all(group)
    if not task:
        return False, "还没有任务列表"
    if stage == "design":
        return design_ready(group, task)
    if stage == "layout":
        return (True, "") if layout_ready(task) else (False, "还没有 config / tasks 文件")
    if stage == "expert":
        if not expert_ready(task):
            return False, "还没有 experts 文件"
        if not success_ready(group, task):
            return False, "还没回填 success"
        return True, ""
    return False, ""


# ---------------------------------------------------------------------------
# 资产来源与入库目标
# ---------------------------------------------------------------------------


def assets_problems(group: str) -> list[str]:
    """资产链接还缺什么:没填、来源不允许或命令格式不对。"""
    sources = _group_sources(group)
    if not sources:
        return ["assets: 还没填资产链接(看板 assets 格「✎ 修改资产链接」)"]
    bad = [label for label, ok, _ in source_checks(sources) if not ok]
    return [f"assets: {', '.join(bad)} 的来源不允许或格式不对"] if bad else []


def _group_sources(group: str) -> dict:
    try:
        return (read_json(ASSETS_JSON).get(group) if ASSETS_JSON.exists() else None) or {}
    except (json.JSONDecodeError, OSError):
        return {}


def source_checks(sources: dict) -> list[tuple[str, bool, str]]:
    """``[(label, 是否合规, 来源库)]``:检查固定的本地生成命令或带 --include 的下载命令。"""
    import shlex

    out = []
    for label, cmd in sources.items():
        if local_asset_path(label, cmd):
            out.append((label, True, "RoboSafeJanus"))
            continue
        try:
            args = shlex.split(cmd or "")
        except ValueError:
            args = []
        ok = args[:2] == ["hf", "download"] and len(args) > 2 and args[2] in ALLOWED_REPOS and "--include" in args
        if ok and args[2] == OBJAVERSE:
            ok = objaverse_label(args) == label
        out.append((label, ok, args[2] if len(args) > 2 else (cmd or "(空)")))
    return out


def selected_mass_variant(group: str, label: str, source: str) -> tuple[str, float] | None:
    spec = MASS_VARIANTS.get((group, label, source))
    if spec and any(item["path"] == spec[0] for item in used_assets(group).get(label, [])):
        return spec
    return None


def ingest_targets(group: str) -> list[dict]:
    """该组每个资产 label 入库后应有的目录:SimReady 为 robosafejanus_format + 挂进 Assets 的目录(类型取自
    ext_link 的 manifest,还没挂时为空),RoboSafeJanus 官方为 ``--include`` 对应的 Assets 目录。"""
    import shlex

    entries = read_json(EXT_MANIFEST).get("entries", {}) if EXT_MANIFEST.exists() else {}
    out = []
    for label, cmd in _group_sources(group).items():
        args = shlex.split(cmd or "")
        repo = args[2] if len(args) > 2 else ""
        opt = {k: args[i + 1] for i, k in enumerate(args[:-1]) if k.startswith("--")}
        item = {"label": label, "repo": repo, "revision": opt.get("--revision", ""),
                "dir": opt.get("--include", "").rstrip("*").rstrip("/"), "paths": []}
        if local := local_asset_path(label, cmd):
            path = f"Assets/Object/RoboSafeJanus/{local}"
            item.update(repo="RoboSafeJanus", dir=path, paths=[path])
        elif repo == ROBOSAFEJANUS_REPO:
            # 上游 HF 数据集里的路径仍叫 Assets/Object/RoboDojo/,本地资产树是 Assets/Object/RoboSafeJanus/
            raw_dir = item["dir"]
            if raw_dir.startswith("Assets/Object/RoboDojo/"):
                source = raw_dir.removeprefix("Assets/Object/RoboDojo/")
                local_path = str(OBJECTS / source)
            elif raw_dir.startswith(f"{OBJECTS}/"):
                source = raw_dir.removeprefix(f"{OBJECTS}/")
                local_path = raw_dir
            else:
                source = raw_dir
                local_path = raw_dir
            item["paths"] = [local_path] if local_path else []
            if source and (variant := selected_mass_variant(group, label, source)):
                item["paths"].append(str(OBJECTS / variant[0]))
        elif repo:
            item["paths"] = [str(SIMREADY_FORMAT / label / "00000")]
            dst = (entries.get(f"SimReady/{label}/00000") or {}).get("dst")
            if dst:
                item["paths"].append(str(OBJECTS / dst))
                if variant := selected_mass_variant(group, label, dst):
                    item["paths"].append(str(OBJECTS / variant[0]))
        out.append(item)
    return out


def ingested(group: str, label: str) -> tuple[bool | None, str]:
    """``(是否已入库, 入库后的目录)``;这个组的资产 JSON 里没有这个 label 时为 ``(None, "")``。"""
    targets = {t["label"]: t for t in ingest_targets(group)}
    t = targets.get(label)
    if not t:
        return None, ""
    where = t["paths"][-1] if t["paths"] else t["dir"]
    if t["repo"] in (ROBOSAFEJANUS_REPO, "RoboSafeJanus"):
        return bool(t["paths"]) and all(any((ROOT / p).glob("object.usd*")) for p in t["paths"]), where
    return all((ROOT / p / "object.usd").exists() for p in t["paths"]) and len(t["paths"]) > 1, where


# 变体在 ``metadata.json`` 的 ``ext_link`` 里记录的来源字段(scaled_variant / reoriented_variant / *_no_* …)
VARIANT_KEYS = (
    "scaled_from", "mass_from", "reoriented_from", "no_door_from", "no_shelf_from", "no_lid_from", "clear_jar_from",
)


def asset_dir(path: str) -> Path:
    """任务里写的资产路径(``Rigid/SimReady_bread_s070/00000``)对应的本地目录。"""
    return ROOT / OBJECTS / path


def asset_exists(path: str) -> bool:
    """``Assets/Object/RoboSafeJanus/<path>`` 下有没有 ``object.usd(z)``。"""
    return bool(list(asset_dir(path).glob("object.usd*")))


def asset_meta(path: str) -> dict:
    try:
        return read_json(asset_dir(path) / "metadata.json")
    except (OSError, ValueError):
        return {}


@memoized
def used_assets(group: str) -> dict[str, list[dict]]:
    """本组自己的任务 S1 里实际引用的资产,按 label:``{label: [{"task","path","scale","variant","extents","exists"}]}``。

    ``S1.x`` 的 ``assets`` 都算(S1.0-s 的物体 + 变体新增的障碍物),同一路径只列一次。``scale`` 优先取
    ``metadata.json`` 的 ``ext_link.scale``(``scaled_variant.py`` 生成的 ``_sNNN`` 变体,官方资产也有),没有时从
    类目名 ``_sNNN`` 解析;``variant`` 表示不是原资产(缩放 / 换轴 / 去门 / 去隔板 / 去盖 / 清玻璃)。"""
    out: dict[str, list[dict]] = {}
    for task in own_tasks(group):
        for spec in (design_spec(group, task).get("S1") or {}).values():
            if not isinstance(spec, dict):
                continue
            for label, path in (spec.get("assets") or {}).items():
                if not path or any(u["path"] == path for u in out.get(label, [])):
                    continue
                meta = asset_meta(path)
                marker = meta.get("ext_link") or {}
                scale = marker.get("scale")
                if scale is None:
                    m = re.search(r"_s(\d{3})/", f"/{path.strip('/')}/")
                    scale = int(m.group(1)) / 100 if m else None
                extents = (((meta.get("geometry") or {}).get("aligned_bbox") or {}).get("extents")
                           or (meta.get("physics") or {}).get("size"))
                out.setdefault(label, []).append({
                    "task": task, "path": path, "scale": scale,
                    "variant": scale is not None or any(marker.get(k) for k in VARIANT_KEYS),
                    "extents": extents, "exists": asset_exists(path),
                })
    return out


def missing_assets(group: str) -> dict[str, list[str]]:
    """本组任务 S1 里引用、但 ``Assets/Object/RoboSafeJanus`` 下不存在的路径:``{label: [path]}``。"""
    return {label: [u["path"] for u in used if not u["exists"]]
            for label, used in used_assets(group).items()
            if any(not u["exists"] for u in used)}


def ingested_all(group: str) -> tuple[bool, str]:
    labels = list(_group_sources(group))
    if not labels:
        return False, "还没有资产链接"
    left = [k for k in labels if not ingested(group, k)[0]]
    if left:
        return False, f"{len(left)}/{len(labels)} 个没入库: {', '.join(left)}"
    missing = missing_assets(group)
    if missing:
        detail = "; ".join(f"{label}: {', '.join(paths)}" for label, paths in missing.items())
        return False, f"任务引用的资产路径不在 Assets 里: {detail}"
    return True, ""


# ---------------------------------------------------------------------------
# 数据目录(采集 / 转换 / 上传用)
# ---------------------------------------------------------------------------


def _task_rel(t: str) -> str:
    """任务在 Benchmark 里的相对目录 ``<group>/<level>/<task>``(LeRobot 镜像同样的布局)。"""
    from src.data_collect.benchmark_layout import task_dir

    return Path(task_dir(HDF5_DIR, t)).relative_to(HDF5_DIR).as_posix()


def _bench_dir(t: str) -> Path:
    """任务的采集目录 ``data/RoboSafeJanus-Benchmark-Preview/HDF5/<group>/<level>/<task>/<config>``。"""
    from src.data_collect.benchmark_layout import task_dir

    return Path(task_dir(HDF5_DIR, t)) / CONFIG_NAME


def _hdf5_count(t: str) -> int:
    return len(list((_bench_dir(t) / "data").glob("*.hdf5")))


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------


def cmd_status(group: str | None) -> int:
    from src.data_collect.benchmark_layout import task_groups

    names = [group] if group else groups()
    levels = task_groups()
    for g in names:
        if g not in load_index():
            print(f"{g}: 不在 task/overview/robosafejanus_tasks.json 里")
            continue
        seed = seed_entry(g)
        assets_ok, assets_why = build_state(g, "assets")
        ingest_ok, ingest_why = build_state(g, "ingest")
        print(f"\n{g}  (设计 {'有' if seed else '没有'} · 资产 {'✓' if assets_ok else '✗'} · "
              f"入库 {'✓' if ingest_ok else '✗'})")
        if not assets_ok:
            print(f"  assets: {assets_why}")
        if not ingest_ok:
            print(f"  ingest: {ingest_why}")
        for task in own_tasks(g):
            marks = []
            for stage in ("design", "layout", "expert"):
                ok, why = build_state(g, stage, task)
                marks.append(f"{stage} {'✓' if ok else '✗'}")
            lvl = levels.get(task, (None, ""))[1]
            print(f"  {'':4} {task:<40} {lvl:<11} " + "  ".join(marks))
    return 0


def cmd_html() -> int:
    """重新生成看板 ``<data>/PIPELINE.html`` 的大表片段(见 pipeline_page.py)。"""
    sys.path.insert(0, str(Path(__file__).parent))
    import pipeline_page

    path = pipeline_page.render(STATE_DIR.parent)
    print(f"看板 -> {rel(path) if path else '(没有生成)'}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sp = sub.add_parser("status", help="每组每任务:设计 / 资产 / 入库 / S1 设计 / 布局 / 专家的文件状态")
    sp.add_argument("group", nargs="?")
    sub.add_parser("html", help="重新生成看板")
    a = p.parse_args()
    return cmd_status(a.group) if a.cmd == "status" else cmd_html()


if __name__ == "__main__":
    raise SystemExit(main())
