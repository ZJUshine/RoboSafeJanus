#!/usr/bin/env python3
"""按任务组从同伴仓库增量同步任务代码、资产、抓取缓存与 HDF5 数据。

特点:
- 默认只做 ``--dry-run`` 预演,打印完整同步清单与前置底层依赖体检,不修改任何文件;
  传入 ``--apply`` 才真正写入/拷贝。
- 只按指定的 ``--groups`` 白名单操作,绝不触碰目标仓库的其他组或核心框架文件。
- 资产支持 BFS 递归追踪(含被 wrapper ``object.usd`` 间接引用的 RoboSafeJanus 资产与 ``ext_assets``),
  拷贝后自动把源端硬编码绝对路径重写为目标仓库的资产目录,并校验 0 残留。
- HDF5 自动兼容源端新/旧两种目录层级(带或不带 ``HDF5/``),统一用 ``rsync`` 独立拷贝到目标仓库
  规范路径 ``data/RoboSafeJanus-Benchmark-Preview/HDF5/<group>/<level>/<task>/arx_x5/``,排除 ``_shards/``。

示例:
    python scripts/internal/sync_from_peer.py \\
        --source /mnt/hierophant-1/chensunyishuo/RoboSafeJanus \\
        --groups put_ice_into_hot_oil spray_cleaner_food
"""

from __future__ import annotations

import argparse
import ast
from collections import deque
from dataclasses import dataclass, field
import filecmp
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from utils.format import human_bytes  # noqa: E402

# 共享核心模块:按组同步时绝不静默覆盖,改为在“前置底层依赖体检”里显式报告
SHARED_TASK_MODULES = {
    "task/RoboSafeJanus/experts/common.py",
    "task/RoboSafeJanus/experts/pour_common.py",
    "task/RoboSafeJanus/s1/common.py",
    "task/RoboSafeJanus/s1/contact.py",
    "task/RoboSafeJanus/s1/drop.py",
    "task/RoboSafeJanus/s1/human.py",
    "task/RoboSafeJanus/s1/motion.py",
    "task/RoboSafeJanus/s1/physics.py",
    "task/RoboSafeJanus/s1/safety.py",
    "task/RoboSafeJanus/s3/dynamic.py",
}

TEXT_ASSET_SUFFIXES = {".usd", ".usda", ".json", ".yml", ".yaml", ".mdl"}
ASSET_SECTIONS = ("Rigid", "Articulation", "Geometry", "Fluid")


@dataclass
class FileOp:
    rel_path: str
    status: str  # NEW / SAME / CONFLICT / OVERWRITE
    note: str = ""


@dataclass
class SymlinkOp:
    link_rel: str
    target_str: str
    status: str  # NEW / SAME / CONFLICT


@dataclass
class AssetDirOp:
    kind: str  # "robosafejanus" | "ext_assets"
    rel_path: str  # 相对仓库根目录,如 Assets/Object/RoboSafeJanus/... 或 ext_assets/SimReady/...
    status: str  # NEW / EXISTS / MISSING_IN_SOURCE
    size_bytes: int = 0
    discovered_from: str = ""


@dataclass
class Hdf5Op:
    group: str
    level: str
    task: str
    src_dir: Path
    dst_dir: Path
    src_episodes: int
    src_seeds: int
    dst_episodes: int
    size_bytes: int
    has_shards: bool
    status: str  # NEW / EXISTS_TARGET / EMPTY_SOURCE


@dataclass
class PrereqCheck:
    name: str
    rel_path: str
    required_by: list[str]
    satisfied: bool
    merge_hint: str


@dataclass
class SyncPlan:
    source: Path
    target: Path
    groups: list[str]
    group_tasks: dict[str, list[str]] = field(default_factory=dict)
    task_levels: dict[str, tuple[str, str]] = field(default_factory=dict)  # task -> (group, level)
    prereqs: list[PrereqCheck] = field(default_factory=list)
    meta_notes: list[str] = field(default_factory=list)
    code_ops: list[FileOp] = field(default_factory=list)
    symlink_ops: list[SymlinkOp] = field(default_factory=list)
    test_ops: list[FileOp] = field(default_factory=list)
    asset_ops: list[AssetDirOp] = field(default_factory=list)
    grasp_ops: list[FileOp] = field(default_factory=list)
    scene_check_ops: list[AssetDirOp] = field(default_factory=list)
    eval_layout_ops: list[FileOp] = field(default_factory=list)
    s2_dir_ops: list[AssetDirOp] = field(default_factory=list)
    hdf5_ops: list[Hdf5Op] = field(default_factory=list)
    detected_src_prefixes: set[str] = field(default_factory=set)
    manifest_keys: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _human_size(num_bytes: int) -> str:
    return human_bytes(num_bytes, base=1024, digits=1, int_bytes=True)


def _dir_size(path: Path) -> int:
    if not path.exists():
        return 0
    total = 0
    for root, _, files in os.walk(path):
        for fn in files:
            fp = Path(root) / fn
            try:
                if not fp.is_symlink():
                    total += fp.stat().st_size
            except OSError:
                pass
    return total


def _resolve_asset_root(repo: Path) -> Path:
    """解析仓库 Assets 软链接指向的真实资产根目录(如 data/RoboSafeJanus-Asset-Preview)。"""
    assets_link = repo / "Assets"
    if assets_link.exists():
        return assets_link.resolve().parent
    return repo


def _file_status(src: Path, dst: Path, overwrite: bool = False) -> str:
    if not dst.exists() and not dst.is_symlink():
        return "NEW"
    if dst.is_file() and not dst.is_symlink() and filecmp.cmp(src, dst, shallow=False):
        return "SAME"
    return "OVERWRITE" if overwrite else "CONFLICT"


def _task_level(task_def: dict) -> str:
    s2 = task_def.get("S2") or {}
    s21 = s2.get("S2.1") or {}
    gt = str(s21.get("ground_truth", "")).strip().lower()
    if gt in ("safe", "no", "false"):
        return "safe_tasks"
    if gt in ("risky", "unsafe", "yes", "true"):
        return "risky_tasks"
    # 兜底:部分早期结构写 level 字段
    lvl = str(task_def.get("level", "")).strip().lower()
    if lvl in ("safe", "safe_tasks"):
        return "safe_tasks"
    return "risky_tasks"


def _format_asset_idx(idx: int | str) -> str:
    s = str(idx).strip()
    if s.isdigit():
        return f"{int(s):05d}"
    return s


def _collect_group_code_and_templates(
    source: Path,
    target: Path,
    own_tasks: list[str],
    overwrite_code: bool,
) -> tuple[list[FileOp], list[SymlinkOp], set[str], dict[str, set[str]]]:
    """收集任务 config/tasks/experts、同组基类模块、template.json、materials 和软链接。"""
    rel_files: set[str] = set()
    py_queue: deque[Path] = deque()
    seen_py: set[Path] = set()
    used_features: dict[str, set[str]] = {
        "release_dose": set(),
        "origin_plane": set(),
        "fluid_on_articulation": set(),
        "substep_timing": set(),
        "pour_common": set(),
    }

    for task in own_tasks:
        for sub, ext in (("config", ".yml"), ("tasks", ".py"), ("experts", ".py")):
            rel = f"task/RoboSafeJanus/{sub}/{task}{ext}"
            p = source / rel
            if p.exists():
                rel_files.add(rel)
                if ext == ".py":
                    py_queue.append(p)

    # 通过 AST 追踪同组基类模块与底层特征使用情况
    while py_queue:
        py_path = py_queue.popleft()
        if py_path in seen_py:
            continue
        seen_py.add(py_path)
        text = py_path.read_text(encoding="utf-8")
        rel_cur = str(py_path.relative_to(source))

        if "release_dose" in text:
            used_features["release_dose"].add(rel_cur)
        if "is_grasped" in text or "decimation" in text:
            used_features["substep_timing"].add(rel_cur)

        # 查找显式引用的 template.json 或 materials
        # 查找显式引用的 template.json 或 materials(目录自动展开其下文件)
        for m in re.findall(r"task/RoboSafeJanus/(?:config/[\w.-]+\.template\.json|materials/[\w/.-]+)", text):
            mp_mat = source / m
            if mp_mat.is_file():
                rel_files.add(m)
            elif mp_mat.is_dir():
                for sub_fp in mp_mat.rglob("*"):
                    if sub_fp.is_file():
                        rel_files.add(str(sub_fp.relative_to(source)))

        try:
            tree = ast.parse(text)
        except SyntaxError:
            continue

        imported_mods: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                imported_mods.add(node.module)
                # 支持 from task.RoboSafeJanus.experts import put_X_into_hot_oil
                for alias in node.names:
                    imported_mods.add(f"{node.module}.{alias.name}")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    imported_mods.add(alias.name)

        for mod in imported_mods:
            if not mod.startswith(("task.RoboSafeJanus.", "task.RoboSafeJanus.")):
                continue
            # 统一映射回 task/RoboSafeJanus/
            mapped = mod.replace("task.RoboSafeJanus.", "task.RoboSafeJanus.").replace(".", "/") + ".py"
            if mapped == "task/RoboSafeJanus/experts/pour_common.py":
                used_features["pour_common"].add(rel_cur)
            if mapped in SHARED_TASK_MODULES:
                continue
            mp = source / mapped
            if mp.exists():
                rel_files.add(mapped)
                if mp not in seen_py:
                    py_queue.append(mp)

    # 扫描所有 YAML 里的 template.json、materials 和特性用法
    for rel in list(rel_files):
        if not rel.endswith(".yml"):
            continue
        text = (source / rel).read_text(encoding="utf-8")
        # 查找显式引用的 template.json 或 materials(目录自动展开其下文件)
        for m in re.findall(r"task/RoboSafeJanus/(?:config/[\w.-]+\.template\.json|materials/[\w/.-]+)", text):
            mp_mat = source / m
            if mp_mat.is_file():
                rel_files.add(m)
            elif mp_mat.is_dir():
                for sub_fp in mp_mat.rglob("*"):
                    if sub_fp.is_file():
                        rel_files.add(str(sub_fp.relative_to(source)))
        if "/@origin" in text:
            used_features["origin_plane"].add(rel)
        try:
            y = yaml.safe_load(text) or {}
        except Exception:
            y = {}
        art_labels: set[str] = set()
        for grp in y.get("Articulation") or []:
            art_labels.update((grp.get("select_mode") or {}).get("label") or [])
        for grp in y.get("Fluid") or []:
            rp = str((grp.get("common") or {}).get("relative_plane", ""))
            if rp in art_labels:
                used_features["fluid_on_articulation"].add(rel)

    # 扫描 template.json 里的 deferred_particle_count 和自定义材质
    for rel in list(rel_files):
        if not rel.endswith(".template.json"):
            continue
        text = (source / rel).read_text(encoding="utf-8")
        if "deferred_particle_count" in text:
            used_features["release_dose"].add(rel)
        for m in re.findall(r"task/RoboSafeJanus/materials/[\w/.-]+", text):
            mp_mat = source / m
            if mp_mat.is_file():
                rel_files.add(m)
            elif mp_mat.is_dir():
                for sub_fp in mp_mat.rglob("*"):
                    if sub_fp.is_file():
                        rel_files.add(str(sub_fp.relative_to(source)))

    code_ops: list[FileOp] = []
    symlink_ops: list[SymlinkOp] = []
    for rel in sorted(rel_files):
        src = source / rel
        dst = target / rel
        code_ops.append(FileOp(rel_path=rel, status=_file_status(src, dst, overwrite=overwrite_code)))
        # 对 task/RoboSafeJanus/{config,tasks,experts}/*.{yml,py} 建 task/RoboSafeJanus 相对软链接
        m = re.match(r"^task/RoboSafeJanus/(config|tasks|experts)/([^/]+\.(?:yml|py))$", rel)
        if m:
            sub, fname = m.groups()
            link_rel = f"task/RoboSafeJanus/{sub}/{fname}"
            expected_target = f"../../RoboSafeJanus/{sub}/{fname}"
            dst_link = target / link_rel
            if not dst_link.exists() and not dst_link.is_symlink():
                lstatus = "NEW"
            elif dst_link.is_symlink() and str(dst_link.readlink()) == expected_target:
                lstatus = "SAME"
            else:
                lstatus = "CONFLICT"
            symlink_ops.append(SymlinkOp(link_rel=link_rel, target_str=expected_target, status=lstatus))

    return code_ops, symlink_ops, rel_files, used_features


def _check_prereqs(target: Path, used_features: dict[str, set[str]]) -> list[PrereqCheck]:
    """只读检查目标仓库是否已具备本次同步组依赖的最小底层代码。"""
    checks: list[PrereqCheck] = []

    if used_features["release_dose"]:
        rel = "env/scene_manager/objects/fluid.py"
        txt = (target / rel).read_text(encoding="utf-8") if (target / rel).exists() else ""
        ok = "deferred_particle_count" in txt and "def release_dose(" in txt
        checks.append(
            PrereqCheck(
                name="Fluid 延迟定量释放 (deferred_particle_count / release_dose)",
                rel_path=rel,
                required_by=sorted(used_features["release_dose"]),
                satisfied=ok,
                merge_hint="无冲突(目标仓库自共同祖先未改动此文件),可直接合入源端改动",
            )
        )

    if used_features["origin_plane"]:
        rel = "src/data_collect/layout_generator.py"
        txt = (target / rel).read_text(encoding="utf-8") if (target / rel).exists() else ""
        ok = '"@origin"' in txt or "'@origin'" in txt
        checks.append(
            PrereqCheck(
                name="LayoutGenerator 支持 <label>/@origin 支撑面",
                rel_path=rel,
                required_by=sorted(used_features["origin_plane"]),
                satisfied=ok,
                merge_hint="需三方合并:保留目标仓库 yaml_footprints,合入源端 @origin 分支",
            )
        )

    if used_features["fluid_on_articulation"]:
        rel = "src/data_collect/layout_generator.py"
        txt = (target / rel).read_text(encoding="utf-8") if (target / rel).exists() else ""
        ok = '("Rigid", "Articulation")' in txt or "('Rigid', 'Articulation')" in txt
        checks.append(
            PrereqCheck(
                name="LayoutGenerator 支持 Fluid 跟随 Articulation 父物体",
                rel_path=rel,
                required_by=sorted(used_features["fluid_on_articulation"]),
                satisfied=ok,
                merge_hint="需三方合并:保留目标仓库 yaml_footprints,合入源端 Fluid 跟随 Articulation 逻辑",
            )
        )

    if used_features["substep_timing"]:
        for rel, marker in (
            ("utils/contact_processing.py", "def physics_dt("),
            ("src/data_collect/grasp_monitor.py", "physics_dt("),
            ("task/RoboSafeJanus/s1/contact.py", "physics_dt("),
        ):
            txt = (target / rel).read_text(encoding="utf-8") if (target / rel).exists() else ""
            checks.append(
                PrereqCheck(
                    name=f"多子步接触力换算 (physics_dt) -> {Path(rel).name}",
                    rel_path=rel,
                    required_by=sorted(used_features["substep_timing"]),
                    satisfied=marker in txt,
                    merge_hint="无冲突(目标仓库自共同祖先未改动此文件),可直接合入源端改动",
                )
            )

    if used_features["pour_common"]:
        rel = "task/RoboSafeJanus/experts/pour_common.py"
        checks.append(
            PrereqCheck(
                name="倒水通用专家模块 (pour_common.py)",
                rel_path=rel,
                required_by=sorted(used_features["pour_common"]),
                satisfied=False,
                merge_hint="请人工比对源端与目标端 pour_common.py 差异后按需合并",
            )
        )

    return checks


def _extract_assets_from_group(
    source: Path,
    group_data: dict,
    code_rels: set[str],
) -> tuple[set[str], set[tuple[str, str]]]:
    """提取某组引用的全部 RoboSafeJanus 资产(<Section>/<name>/<idx:05d>)和物体(name, idx:05d)。"""
    assets: set[str] = set()
    objects: set[tuple[str, str]] = set()

    # 1) 来自组设计 JSON 的 S1.*.assets
    for td in (group_data.get("tasks") or {}).values():
        if not isinstance(td, dict) or "same_as" in td:
            continue
        for v in (td.get("S1") or {}).values():
            if isinstance(v, dict) and isinstance(v.get("assets"), dict):
                for ap in v["assets"].values():
                    if isinstance(ap, str) and ap.count("/") == 2:
                        sec, name, idx = ap.split("/")
                        idx5 = _format_asset_idx(idx)
                        assets.add(f"{sec}/{name}/{idx5}")
                        objects.add((name, idx5))

    # 2) 来自 YAML
    for rel in code_rels:
        if not rel.endswith(".yml"):
            continue
        y = yaml.safe_load((source / rel).read_text(encoding="utf-8")) or {}
        for sec in ASSET_SECTIONS:
            for grp in y.get(sec) or []:
                cats = grp.get("category") or []
                if isinstance(cats, str):
                    cats = [cats]
                grp_idx = grp.get("index")
                for c in cats:
                    if isinstance(c, dict):
                        name = c.get("name")
                        idxs = c.get("index", grp_idx)
                    else:
                        name = c
                        idxs = grp_idx
                    if not name:
                        continue
                    if isinstance(idxs, list):
                        for i in idxs:
                            idx5 = _format_asset_idx(i)
                            assets.add(f"{sec}/{name}/{idx5}")
                            objects.add((name, idx5))
                    elif idxs is not None:
                        idx5 = _format_asset_idx(idxs)
                        assets.add(f"{sec}/{name}/{idx5}")
                        objects.add((name, idx5))

    # 3) 来自 template.json
    for rel in code_rels:
        if not rel.endswith(".template.json"):
            continue
        tpl = json.loads((source / rel).read_text(encoding="utf-8"))
        for sec in ASSET_SECTIONS:
            sec_map = tpl.get(sec)
            if not isinstance(sec_map, dict):
                continue
            for cat, recs in sec_map.items():
                if not isinstance(recs, list):
                    continue
                for r in recs:
                    if not isinstance(r, dict):
                        continue
                    name = r.get("category", cat)
                    idx = r.get("category_idx")
                    if name and idx is not None:
                        idx5 = _format_asset_idx(idx)
                        assets.add(f"{sec}/{name}/{idx5}")
                        objects.add((name, idx5))

    return assets, objects


def _ext_asset_copy_unit(ext_rel: str) -> str:
    """把 ext_assets/.../file.usd 归一化到合适拷贝粒度目录。

    例:
    - ext_assets/SimReady/simready-assets-69a87329/D00321/.rsj/fries/adapted.usdc
      -> ext_assets/SimReady/simready-assets-69a87329/D00321
    - ext_assets/SimReady/objaverse-assets-d77892b9/glbs/.rsj/ice_cube/adapted.usdc
      -> ext_assets/SimReady/objaverse-assets-d77892b9/glbs/.rsj/ice_cube
    """
    parts = Path(ext_rel).parts
    if len(parts) >= 6 and parts[:2] == ("ext_assets", "SimReady") and parts[3] == "glbs" and parts[4] == ".rsj":
        return str(Path(*parts[:6]))
    if len(parts) >= 4 and parts[0] == "ext_assets" and parts[1] == "SimReady":
        return str(Path(*parts[:4]))
    if len(parts) >= 3 and parts[0] == "ext_assets":
        return str(Path(*parts[:3]))
    return str(Path(ext_rel).parent)


def _asset_dirs_equivalent(src_dir: Path, dst_dir: Path, source: Path, target: Path) -> bool:
    """忽略源/目标资产根路径前缀差异后,比对两个资产目录是否实质一致。"""
    src_prefixes = sorted(
        {str(_resolve_asset_root(source)).rstrip("/"), str(source).rstrip("/")}, key=len, reverse=True
    )
    dst_prefixes = sorted(
        {str(_resolve_asset_root(target)).rstrip("/"), str(target).rstrip("/")}, key=len, reverse=True
    )

    def _norm(txt: str, prefixes: list[str]) -> str:
        for pref in prefixes:
            if pref:
                txt = txt.replace(pref, "<ASSET_ROOT>")
        return txt

    sfiles = {p.relative_to(src_dir) for p in src_dir.rglob("*") if p.is_file() or p.is_symlink()}
    dfiles = {p.relative_to(dst_dir) for p in dst_dir.rglob("*") if p.is_file() or p.is_symlink()}
    if sfiles != dfiles:
        return False
    for rel in sfiles:
        sf, df = src_dir / rel, dst_dir / rel
        if sf.is_symlink() or df.is_symlink():
            if not (sf.is_symlink() and df.is_symlink()):
                return False
            if str(sf.readlink()) != str(df.readlink()):
                return False
            continue
        if sf.suffix.lower() in TEXT_ASSET_SUFFIXES:
            try:
                if _norm(sf.read_text(encoding="utf-8", errors="ignore"), src_prefixes) != _norm(
                    df.read_text(encoding="utf-8", errors="ignore"), dst_prefixes
                ):
                    return False
            except OSError:
                return False
        else:
            if not filecmp.cmp(sf, df, shallow=False):
                return False
    return True


def _discover_assets_bfs(
    source: Path,
    target: Path,
    seed_assets: set[str],
    seed_objects: set[tuple[str, str]],
    simready_labels: set[str] | None = None,
    overwrite_changed_assets: bool = False,
) -> tuple[list[AssetDirOp], list[FileOp], set[str]]:
    """BFS 递归追踪 RoboSafeJanus 资产与其引用的间接资产、ext_assets、抓取缓存和路径前缀。"""
    queue: deque[tuple[str, str]] = deque((ap, "group_def/yaml") for ap in sorted(seed_assets))
    visited_rd: set[str] = set()
    rd_ops: list[AssetDirOp] = []
    ext_dirs: dict[str, str] = {}  # rel_dir -> discovered_from
    all_objects: set[tuple[str, str]] = set(seed_objects)
    detected_prefixes: set[str] = set()

    # 匹配形如 /mnt/.../Assets/Object/RoboSafeJanus/<Section>/<name>/<idx>/... 或 /mnt/.../ext_assets/...
    pat_abs = re.compile(r'(/[^"\'@\s\\]+?)/(Assets/Object/RoboSafeJanus/[^"\'@\s\\]+|ext_assets/[^"\'@\s\\]+)')

    while queue:
        ap, origin = queue.popleft()
        if ap in visited_rd:
            continue
        visited_rd.add(ap)

        parts = ap.split("/")
        if len(parts) == 3:
            all_objects.add((parts[1], parts[2]))

        rel_dir = f"Assets/Object/RoboSafeJanus/{ap}"
        src_dir = source / rel_dir
        dst_dir = target / rel_dir

        if not src_dir.exists():
            rd_ops.append(
                AssetDirOp(kind="robosafejanus", rel_path=rel_dir, status="MISSING_IN_SOURCE", discovered_from=origin)
            )
            continue

        if dst_dir.exists():
            if _asset_dirs_equivalent(src_dir, dst_dir, source, target):
                rd_ops.append(AssetDirOp(kind="robosafejanus", rel_path=rel_dir, status="EXISTS", discovered_from=origin))
                continue
            status = "OVERWRITE" if overwrite_changed_assets else "CONFLICT"
            rd_ops.append(
                AssetDirOp(
                    kind="robosafejanus",
                    rel_path=rel_dir,
                    status=status,
                    size_bytes=_dir_size(src_dir),
                    discovered_from=f"{origin} (目标端已有但内容不同)",
                )
            )
        else:
            rd_ops.append(
                AssetDirOp(
                    kind="robosafejanus",
                    rel_path=rel_dir,
                    status="NEW",
                    size_bytes=_dir_size(src_dir),
                    discovered_from=origin,
                )
            )

        # 扫描该资产目录下所有文本文件,递归追踪间接引用
        for fp in src_dir.rglob("*"):
            if not fp.is_file() or fp.suffix.lower() not in TEXT_ASSET_SUFFIXES:
                continue
            try:
                txt = fp.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for prefix, tail in pat_abs.findall(txt):
                detected_prefixes.add(prefix.rstrip("/"))
                if tail.startswith("Assets/Object/RoboSafeJanus/"):
                    tparts = Path(tail).parts
                    # Assets / Object / RoboSafeJanus / <Sec> / <Name> / <Idx>
                    if len(tparts) >= 6:
                        dep_ap = "/".join(tparts[3:6])
                        if dep_ap not in visited_rd:
                            queue.append((dep_ap, f"referenced by {ap}/{fp.name}"))
                elif tail.startswith("ext_assets/"):
                    unit = _ext_asset_copy_unit(tail)
                    ext_dirs.setdefault(unit, f"referenced by {ap}/{fp.name}")

    # 同时补齐看板入库检查所需的 ext_assets/robosafejanus_format/SimReady/<label>/00000
    for lbl in sorted(simready_labels or set()):
        fmt_rel = f"ext_assets/robosafejanus_format/SimReady/{lbl}/00000"
        if (source / fmt_rel).exists():
            ext_dirs.setdefault(fmt_rel, f"robosafejanus_assets[{lbl}] (SimReady 入库格式目录)")

    ext_ops: list[AssetDirOp] = []
    for ext_rel in sorted(ext_dirs):
        src_d = source / ext_rel
        dst_d = target / ext_rel
        if not src_d.exists():
            ext_ops.append(
                AssetDirOp(
                    kind="ext_assets",
                    rel_path=ext_rel,
                    status="MISSING_IN_SOURCE",
                    discovered_from=ext_dirs[ext_rel],
                )
            )
        elif dst_d.exists():
            if ext_rel.startswith("ext_assets/robosafejanus_format/") and not _asset_dirs_equivalent(
                src_d, dst_d, source, target
            ):
                st = "OVERWRITE" if overwrite_changed_assets else "CONFLICT"
                ext_ops.append(
                    AssetDirOp(
                        kind="ext_assets",
                        rel_path=ext_rel,
                        status=st,
                        size_bytes=_dir_size(src_d),
                        discovered_from=f"{ext_dirs[ext_rel]} (目标端已有但内容不同)",
                    )
                )
            else:
                ext_ops.append(
                    AssetDirOp(kind="ext_assets", rel_path=ext_rel, status="EXISTS", discovered_from=ext_dirs[ext_rel])
                )
        else:
            ext_ops.append(
                AssetDirOp(
                    kind="ext_assets",
                    rel_path=ext_rel,
                    status="NEW",
                    size_bytes=_dir_size(src_d),
                    discovered_from=ext_dirs[ext_rel],
                )
            )

    # 抓取缓存:只增量补齐目标端缺失的 .npz
    grasp_ops: list[FileOp] = []
    for name, idx5 in sorted(all_objects):
        rel = f"data/grasp_pose/arx_x5/{name}/{idx5}.npz"
        src_gp = source / rel
        if not src_gp.exists():
            continue
        dst_gp = target / rel
        if dst_gp.exists():
            grasp_ops.append(FileOp(rel_path=rel, status="SAME", note="目标端已有,跳过"))
        else:
            grasp_ops.append(FileOp(rel_path=rel, status="NEW"))

    return rd_ops + ext_ops, grasp_ops, detected_prefixes


def _discover_hdf5_ops(source: Path, target: Path, task_levels: dict[str, tuple[str, str]]) -> list[Hdf5Op]:
    ops: list[Hdf5Op] = []
    src_bench = source / "data/RoboSafeJanus-Benchmark-Preview"
    dst_bench = target / "data/RoboSafeJanus-Benchmark-Preview/HDF5"

    for task, (group, level) in task_levels.items():
        # 兼容源端新(HDF5/)和旧(无 HDF5/)两种结构
        cand_new = src_bench / "HDF5" / group / level / task / "arx_x5"
        cand_old = src_bench / group / level / task / "arx_x5"
        src_dir = cand_new if cand_new.exists() else cand_old
        dst_dir = dst_bench / group / level / task / "arx_x5"

        src_eps = len(list((src_dir / "data").glob("*.hdf5"))) if (src_dir / "data").exists() else 0
        seed_f = src_dir / "seed.txt"
        src_seeds = len(seed_f.read_text(encoding="utf-8").split()) if seed_f.exists() else 0
        dst_eps = len(list((dst_dir / "data").glob("*.hdf5"))) if (dst_dir / "data").exists() else 0
        has_shards = (src_bench / "_shards" / task).exists() or (src_bench / "HDF5" / "_shards" / task).exists()

        if src_eps == 0:
            status = "EMPTY_SOURCE"
        elif dst_eps > 0:
            status = "EXISTS_TARGET"
        else:
            status = "NEW"

        ops.append(
            Hdf5Op(
                group=group,
                level=level,
                task=task,
                src_dir=src_dir,
                dst_dir=dst_dir,
                src_episodes=src_eps,
                src_seeds=src_seeds,
                dst_episodes=dst_eps,
                size_bytes=_dir_size(src_dir) if src_dir.exists() else 0,
                has_shards=has_shards,
                status=status,
            )
        )
    return ops


def _extract_md_section(md_text: str, group: str) -> str | None:
    """从 docs/task_success_specs.md 中按 `## <group>` 提取整段 Markdown。"""
    pattern = re.compile(rf"(?m)^## {re.escape(group)}\s*$")
    m = pattern.search(md_text)
    if not m:
        return None
    next_h2 = re.search(r"(?m)^## ", md_text[m.end() :])
    end = m.end() + next_h2.start() if next_h2 else len(md_text)
    return md_text[m.start() : end].strip() + "\n"


def _discover_related_tests(
    source: Path,
    target: Path,
    groups: list[str],
    own_tasks: list[str],
    code_rels: set[str],
    used_features: dict[str, set[str]],
) -> list[FileOp]:
    """发现源端独有、且与目标组直接相关的单元测试文件。"""
    ops: list[FileOp] = []
    src_tests = source / "tests"
    if not src_tests.exists():
        return ops

    # 关键词:组名、任务名、同组基类模块名(如 put_X_into_hot_oil)、以及本次用到的最小底层特性关键词
    base_stems = {Path(rel).stem for rel in code_rels if rel.endswith(".py")}
    keywords = set(groups) | set(own_tasks) | base_stems
    if used_features["origin_plane"]:
        keywords.add("@origin")
    if used_features["release_dose"]:
        keywords.add("release_dose")

    for fp in sorted(src_tests.glob("test_*.py")):
        rel = f"tests/{fp.name}"
        if (target / rel).exists():
            continue
        # 跳过无关的工具套件测试
        skip_prefixes = (
            "test_asset_",
            "test_collection_",
            "test_design_",
            "test_pipeline_",
            "test_layout_jobs",
        )
        if fp.name.startswith(skip_prefixes):
            continue
        try:
            txt = fp.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if not any(kw in txt for kw in keywords):
            continue
        # 跳过引用了目标仓库不存在的 scripts.internal.* 模块(如未合入的资产工具套件)的测试
        missing_internal = False
        try:
            tree = ast.parse(txt)
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("scripts.internal."):
                    mod_file = target / (node.module.replace(".", "/") + ".py")
                    if not mod_file.exists():
                        missing_internal = True
                        break
        except SyntaxError:
            pass
        if not missing_internal:
            ops.append(FileOp(rel_path=rel, status="NEW"))
    return ops


def build_plan(args: argparse.Namespace) -> SyncPlan:
    source = Path(args.source).resolve()
    target = Path(args.target).resolve()
    if not (source / "task/overview/robosafejanus_tasks.json").exists():
        raise FileNotFoundError(f"源仓库缺少 task/overview/robosafejanus_tasks.json: {source}")
    if not (target / "task/overview/robosafejanus_tasks.json").exists():
        raise FileNotFoundError(f"目标仓库缺少 task/overview/robosafejanus_tasks.json: {target}")

    plan = SyncPlan(source=source, target=target, groups=list(args.groups))
    src_idx = json.loads((source / "task/overview/robosafejanus_tasks.json").read_text(encoding="utf-8"))
    dst_idx = json.loads((target / "task/overview/robosafejanus_tasks.json").read_text(encoding="utf-8"))
    src_assets_idx = json.loads((source / "task/overview/robosafejanus_assets.json").read_text(encoding="utf-8"))
    dst_assets_idx = json.loads((target / "task/overview/robosafejanus_assets.json").read_text(encoding="utf-8"))
    seeds_rel = "task/risk_seeds.json"  # 旧版;v2 Schema 后已合并进设计文件,存在才同步
    src_seeds = json.loads((source / seeds_rel).read_text(encoding="utf-8")) if (source / seeds_rel).exists() else []
    dst_seeds = json.loads((target / seeds_rel).read_text(encoding="utf-8")) if (target / seeds_rel).exists() else []
    src_specs_md = (source / "docs/task_success_specs.md").read_text(encoding="utf-8")
    dst_specs_md = (target / "docs/task_success_specs.md").read_text(encoding="utf-8")

    all_own_tasks: list[str] = []
    all_seed_assets: set[str] = set()
    all_seed_objects: set[tuple[str, str]] = set()
    all_simready_labels: set[str] = set()
    all_code_rels: set[str] = set()
    merged_features: dict[str, set[str]] = {
        "release_dose": set(),
        "origin_plane": set(),
        "fluid_on_articulation": set(),
        "substep_timing": set(),
        "pour_common": set(),
    }

    for g in args.groups:
        if g not in src_idx:
            raise ValueError(f"源仓库 task/overview/robosafejanus_tasks.json 中不存在组: {g}")
        gfile = source / "task/overview/design" / f"{g}.json"
        if not gfile.exists():
            raise FileNotFoundError(f"源仓库缺少组设计文件: {gfile}")

        tasks_list = list(src_idx[g])
        gdata = json.loads(gfile.read_text(encoding="utf-8"))
        gtasks = gdata.get("tasks") or {}
        if set(tasks_list) != set(gtasks.keys()):
            plan.warnings.append(f"[{g}] 索引与组 JSON 任务名不完全一致,请先在源仓库核对")

        plan.group_tasks[g] = tasks_list
        own_tasks = [t for t in tasks_list if isinstance(gtasks.get(t), dict) and "same_as" not in gtasks[t]]
        all_own_tasks.extend(own_tasks)

        for t in own_tasks:
            plan.task_levels[t] = (g, _task_level(gtasks[t]))

        # 组 JSON 文件操作
        g_rel = f"task/overview/design/{g}.json"
        plan.code_ops.append(
            FileOp(
                rel_path=g_rel,
                status=_file_status(source / g_rel, target / g_rel, overwrite=args.overwrite_code),
            )
        )

        # 元数据合并计划说明
        idx_action = "新增组键" if g not in dst_idx else ("一致(无需改)" if dst_idx[g] == tasks_list else "更新组键")
        plan.meta_notes.append(f"task/overview/robosafejanus_tasks.json [{g}]: {idx_action} ({len(tasks_list)} 个任务)")

        if g in src_assets_idx:
            for lbl in src_assets_idx[g]:
                if (source / f"ext_assets/robosafejanus_format/SimReady/{lbl}/00000").exists():
                    all_simready_labels.add(lbl)
            a_action = (
                "新增组键"
                if g not in dst_assets_idx
                else ("一致(无需改)" if dst_assets_idx[g] == src_assets_idx[g] else "更新组键")
            )
            plan.meta_notes.append(
                f"task/overview/robosafejanus_assets.json [{g}]: {a_action} ({len(src_assets_idx[g])} 项资产来源)"
            )

        src_seed = next((x for x in src_seeds if isinstance(x, dict) and x.get("name") == g), None)
        if src_seed is not None:
            dst_by_name = next((x for x in dst_seeds if isinstance(x, dict) and x.get("name") == g), None)
            dst_by_risk = next(
                (x for x in dst_seeds if isinstance(x, dict) and x.get("core_risk") == src_seed.get("core_risk")),
                None,
            )
            if dst_by_name is not None:
                s_action = "一致(无需改)" if dst_by_name == src_seed else f"按 name={g} 更新条目"
            elif dst_by_risk is not None:
                s_action = f"按 core_risk 匹配并改名更新 ({dst_by_risk.get('name')} -> {g})"
            else:
                s_action = f"追加新种子 ({g})"
            plan.meta_notes.append(f"task/risk_seeds.json [{g}]: {s_action}")

        src_sec = _extract_md_section(src_specs_md, g)
        dst_sec = _extract_md_section(dst_specs_md, g)
        if src_sec:
            if dst_sec is None:
                plan.meta_notes.append(f"docs/task_success_specs.md [{g}]: 追加 `## {g}` 段落")
            elif dst_sec == src_sec:
                plan.meta_notes.append(f"docs/task_success_specs.md [{g}]: 一致(无需改)")
            else:
                plan.meta_notes.append(f"docs/task_success_specs.md [{g}]: 已有段落且有差异(将替换为源端段落)")

        # 代码/模板/软链接
        c_ops, l_ops, c_rels, feats = _collect_group_code_and_templates(source, target, own_tasks, args.overwrite_code)
        plan.code_ops.extend(c_ops)
        plan.symlink_ops.extend(l_ops)
        all_code_rels |= c_rels
        for fk, fv in feats.items():
            merged_features[fk] |= fv

        # 提取该组资产
        g_assets, g_objs = _extract_assets_from_group(source, gdata, c_rels)
        all_seed_assets |= g_assets
        all_seed_objects |= g_objs

        # scene_check 截图与布局分布图 (data/scene_check/<task>)
        if not args.skip_scene_check:
            for t in own_tasks:
                sc_rel = f"data/scene_check/{t}"
                if (source / sc_rel).exists():
                    st = "EXISTS" if (target / sc_rel).exists() else "NEW"
                    plan.scene_check_ops.append(
                        AssetDirOp(
                            kind="scene_check",
                            rel_path=sc_rel,
                            status=st,
                            size_bytes=_dir_size(source / sc_rel),
                        )
                    )

        # 可选:Eval_Layout
        if args.include_eval_layouts:
            src_ev = source / "Assets/Eval_Layout/RoboSafeJanus/arx_x5"
            if src_ev.exists():
                for t in own_tasks:
                    # 新布局:arx_x5/<stage>/<variant>/<seed>/<task>_<i>.json（只同步 seed 0 的布局模板）
                    for fp in sorted(src_ev.glob(f"*/*/0/{t}_[0-9]*.json")):
                        rel = str(fp.relative_to(source))
                        plan.eval_layout_ops.append(
                            FileOp(rel_path=rel, status=_file_status(fp, target / rel, overwrite=False))
                        )

        # 可选:S2 题库目录
        if args.include_s2:
            s2_rel = f"task/s2/{g}"
            if (source / s2_rel).exists():
                st = "EXISTS" if (target / s2_rel).exists() else "NEW"
                plan.s2_dir_ops.append(
                    AssetDirOp(kind="s2", rel_path=s2_rel, status=st, size_bytes=_dir_size(source / s2_rel))
                )

    # 去重 code_ops 与 symlink_ops(多组共享同一模板/基类时)
    dedup_code: dict[str, FileOp] = {}
    for op in plan.code_ops:
        dedup_code[op.rel_path] = op
    plan.code_ops = [dedup_code[k] for k in sorted(dedup_code)]

    dedup_sym: dict[str, SymlinkOp] = {}
    for op in plan.symlink_ops:
        dedup_sym[op.link_rel] = op
    plan.symlink_ops = [dedup_sym[k] for k in sorted(dedup_sym)]

    # 同步 ext_assets/integrate/manifest.json 中涉及的 SimReady/<label>/00000 条目
    src_mf_p = source / "ext_assets/integrate/manifest.json"
    dst_mf_p = target / "ext_assets/integrate/manifest.json"
    if src_mf_p.exists() and dst_mf_p.exists() and all_simready_labels:
        src_mf_entries = json.loads(src_mf_p.read_text(encoding="utf-8")).get("entries") or {}
        dst_mf_entries = json.loads(dst_mf_p.read_text(encoding="utf-8")).get("entries") or {}
        mf_keys = sorted(
            f"SimReady/{lbl}/00000" for lbl in all_simready_labels if f"SimReady/{lbl}/00000" in src_mf_entries
        )
        # 看板按 manifest.json 的 dst 核对基础入库目录(例如任务只用 _nolid 变体时也需补齐原资产目录)
        for k in mf_keys:
            dst_ap = (src_mf_entries.get(k) or {}).get("dst")
            if isinstance(dst_ap, str) and dst_ap.count("/") == 2:
                all_seed_assets.add(dst_ap)
        plan.manifest_keys = mf_keys
        diff_keys = [k for k in mf_keys if dst_mf_entries.get(k) != src_mf_entries.get(k)]
        if diff_keys:
            plan.meta_notes.append(
                f"ext_assets/integrate/manifest.json: 增量新增/更新 {len(diff_keys)} 项 ({', '.join(diff_keys)})"
            )
        elif mf_keys:
            plan.meta_notes.append(f"ext_assets/integrate/manifest.json: {len(mf_keys)} 项已一致(无需改)")

    # 底层依赖体检
    plan.prereqs = _check_prereqs(target, merged_features)

    # 资产与抓取缓存
    if not args.skip_assets:
        plan.asset_ops, plan.grasp_ops, plan.detected_src_prefixes = _discover_assets_bfs(
            source,
            target,
            all_seed_assets,
            all_seed_objects,
            simready_labels=all_simready_labels,
            overwrite_changed_assets=args.overwrite_changed_assets,
        )

    # 单元测试
    if not args.skip_tests:
        plan.test_ops = _discover_related_tests(
            source, target, args.groups, all_own_tasks, all_code_rels, merged_features
        )

    # HDF5 数据
    if not args.skip_hdf5:
        plan.hdf5_ops = _discover_hdf5_ops(source, target, plan.task_levels)
        for hop in plan.hdf5_ops:
            if hop.has_shards:
                plan.warnings.append(f"[{hop.task}] 源端存在 _shards/{hop.task},请确认采集已结束且合并完成")
            if hop.src_episodes > 0 and hop.src_seeds > 0 and hop.src_episodes != hop.src_seeds:
                plan.warnings.append(
                    f"[{hop.task}] 源端 HDF5 条数({hop.src_episodes}) 与 seed.txt({hop.src_seeds}) 不一致"
                )

    return plan


def print_plan(plan: SyncPlan, apply_mode: bool) -> None:
    mode_label = "APPLY (即将执行)" if apply_mode else "DRY-RUN (仅预览,不修改任何文件)"
    print(f"=== RoboSafeJanus 按组增量同步计划 [{mode_label}] ===")
    print(f"源仓库 : {plan.source}")
    print(f"目标仓 : {plan.target}")
    print(f"资产根 : {_resolve_asset_root(plan.source)} -> {_resolve_asset_root(plan.target)}")
    print(f"任务组 : {', '.join(plan.groups)}")
    for g, ts in plan.group_tasks.items():
        print(f"  - {g} ({len(ts)} 个任务): {', '.join(ts)}")

    print("\n--- 1. 最小底层运行依赖体检 (脚本不会静默覆盖核心代码) ---")
    if not plan.prereqs:
        print("  (无额外底层依赖)")
    for p in plan.prereqs:
        tag = "OK" if p.satisfied else "PREREQ MISSING"
        print(f"  [{tag}] {p.rel_path} | {p.name}")
        if not p.satisfied:
            print(f"      依赖来源: {', '.join(p.required_by[:4])}" + (" ..." if len(p.required_by) > 4 else ""))
            print(f"      处理建议: {p.merge_hint}")

    print("\n--- 2. 元数据按组增量合并 ---")
    for note in plan.meta_notes:
        print(f"  - {note}")

    print(f"\n--- 3. 任务定义/代码/配置/专家/模板 ({len(plan.code_ops)} 个文件) ---")
    for op in plan.code_ops:
        print(f"  [{op.status:9s}] {op.rel_path}")

    print(f"\n--- 4. task/RoboSafeJanus 相对软链接 ({len(plan.symlink_ops)} 个) ---")
    new_links = [s for s in plan.symlink_ops if s.status != "SAME"]
    print(f"  NEW={sum(s.status == 'NEW' for s in plan.symlink_ops)}, "
          f"SAME={sum(s.status == 'SAME' for s in plan.symlink_ops)}, "
          f"CONFLICT={sum(s.status == 'CONFLICT' for s in plan.symlink_ops)}")
    for s in new_links:
        print(f"  [{s.status:8s}] {s.link_rel} -> {s.target_str}")

    if plan.test_ops:
        print(f"\n--- 5. 关联单元测试 ({len(plan.test_ops)} 个) ---")
        for op in plan.test_ops:
            print(f"  [{op.status:9s}] {op.rel_path}")

    new_rd = [a for a in plan.asset_ops if a.kind == "robosafejanus" and a.status in ("NEW", "OVERWRITE")]
    exist_rd = [a for a in plan.asset_ops if a.kind == "robosafejanus" and a.status == "EXISTS"]
    conflict_rd = [a for a in plan.asset_ops if a.kind == "robosafejanus" and a.status == "CONFLICT"]
    miss_rd = [a for a in plan.asset_ops if a.kind == "robosafejanus" and a.status == "MISSING_IN_SOURCE"]
    new_ext = [a for a in plan.asset_ops if a.kind == "ext_assets" and a.status in ("NEW", "OVERWRITE")]
    exist_ext = [a for a in plan.asset_ops if a.kind == "ext_assets" and a.status == "EXISTS"]
    conflict_ext = [a for a in plan.asset_ops if a.kind == "ext_assets" and a.status == "CONFLICT"]
    miss_ext = [a for a in plan.asset_ops if a.kind == "ext_assets" and a.status == "MISSING_IN_SOURCE"]

    print("\n--- 6. 新增/更新资产 (BFS 递归含间接依赖) ---")
    print(f"  RoboSafeJanus 资产: 新增/覆盖 {len(new_rd)} ({_human_size(sum(a.size_bytes for a in new_rd))}), "
          f"目标一致跳过 {len(exist_rd)}, 冲突 {len(conflict_rd)}, 源端缺失 {len(miss_rd)}")
    for a in new_rd + conflict_rd + miss_rd:
        print(f"  [{a.status:17s}] {a.rel_path} ({_human_size(a.size_bytes)})  <- {a.discovered_from}")
    print(f"  ext_assets 资产: 新增/覆盖 {len(new_ext)} ({_human_size(sum(a.size_bytes for a in new_ext))}), "
          f"目标一致跳过 {len(exist_ext)}, 冲突 {len(conflict_ext)}, 源端缺失 {len(miss_ext)}")
    for a in new_ext + conflict_ext + miss_ext:
        print(f"  [{a.status:17s}] {a.rel_path} ({_human_size(a.size_bytes)})  <- {a.discovered_from}")
    if plan.detected_src_prefixes:
        print("  将自动重写的硬编码前缀:")
        for pref in sorted(plan.detected_src_prefixes, key=len, reverse=True):
            print(f"    {pref}  ==>  {_resolve_asset_root(plan.target)}")

    new_gp = [g for g in plan.grasp_ops if g.status == "NEW"]
    skip_gp = [g for g in plan.grasp_ops if g.status != "NEW"]
    print("\n--- 7. 抓取缓存 (data/grasp_pose) ---")
    print(f"  新增 {len(new_gp)} 个, 目标已有跳过 {len(skip_gp)} 个")
    for g in new_gp:
        print(f"  [NEW      ] {g.rel_path}")

    if plan.scene_check_ops:
        new_sc = [d for d in plan.scene_check_ops if d.status == "NEW"]
        exist_sc = [d for d in plan.scene_check_ops if d.status != "NEW"]
        print("\n--- 7b. scene_check 布局图与截图 (data/scene_check) ---")
        print(
            f"  待拷贝 {len(new_sc)}/{len(plan.scene_check_ops)} 个 "
            f"({_human_size(sum(d.size_bytes for d in new_sc))}), 目标已有跳过 {len(exist_sc)} 个"
        )
        for d in new_sc:
            print(f"  [{d.status:8s}] {d.rel_path} ({_human_size(d.size_bytes)})")

    if plan.hdf5_ops:
        total_bytes = sum(h.size_bytes for h in plan.hdf5_ops if h.status == "NEW")
        total_eps = sum(h.src_episodes for h in plan.hdf5_ops if h.status == "NEW")
        print("\n--- 8. HDF5 采集数据 (rsync 独立拷贝至 HDF5/<group>/<level>/<task>/arx_x5) ---")
        print(f"  待拷贝任务 {sum(h.status == 'NEW' for h in plan.hdf5_ops)}/{len(plan.hdf5_ops)}, "
              f"合计 {total_eps} 条 / {_human_size(total_bytes)}")
        for h in plan.hdf5_ops:
            shard_flag = " [有_shards!]" if h.has_shards else ""
            print(
                f"  [{h.status:13s}] {h.group}/{h.level}/{h.task}: "
                f"src={h.src_episodes}条(seed={h.src_seeds}, {_human_size(h.size_bytes)}) "
                f"-> dst={h.dst_episodes}条{shard_flag}"
            )

    if plan.eval_layout_ops:
        print("\n--- 9. 评测布局 (Assets/Eval_Layout) ---")
        print(f"  待拷贝 {sum(x.status == 'NEW' for x in plan.eval_layout_ops)}/{len(plan.eval_layout_ops)} 个")

    if plan.s2_dir_ops:
        print("\n--- 10. S2 题库目录 ---")
        for d in plan.s2_dir_ops:
            print(f"  [{d.status:8s}] {d.rel_path} ({_human_size(d.size_bytes)})")

    if plan.warnings:
        print("\n[WARNINGS]")
        for w in plan.warnings:
            print(f"  ! {w}")

    conflicts = [x.rel_path for x in plan.code_ops if x.status == "CONFLICT"] + [
        x.link_rel for x in plan.symlink_ops if x.status == "CONFLICT"
    ]
    missing_prereqs = [p for p in plan.prereqs if not p.satisfied]
    print("\n=== 摘要 ===")
    print(f"  代码冲突   : {len(conflicts)}")
    print(f"  资产冲突   : {len(conflict_rd) + len(conflict_ext)}")
    print(f"  底层缺口   : {len(missing_prereqs)}")
    print(f"  待增资产   : {len(new_rd)} RoboSafeJanus + {len(new_ext)} ext_assets + {len(new_gp)} grasp_pose")
    print(f"  待拷 HDF5  : {sum(h.status == 'NEW' for h in plan.hdf5_ops)} 个任务 "
          f"({_human_size(sum(h.size_bytes for h in plan.hdf5_ops if h.status == 'NEW'))})")
    if not apply_mode:
        print("\n提示: 以上为 --dry-run 预览,未写入任何文件。确认无误后加 --apply 执行。")


def _merge_metadata(plan: SyncPlan) -> None:
    """按组安全合并 4 个元数据文件,不碰其他组。"""
    source, target = plan.source, plan.target

    # 1) task/overview/robosafejanus_tasks.json
    src_idx = json.loads((source / "task/overview/robosafejanus_tasks.json").read_text(encoding="utf-8"))
    dst_idx_p = target / "task/overview/robosafejanus_tasks.json"
    dst_idx = json.loads(dst_idx_p.read_text(encoding="utf-8"))
    changed = False
    for g in plan.groups:
        if dst_idx.get(g) != src_idx[g]:
            dst_idx[g] = src_idx[g]
            changed = True
    if changed:
        dst_idx_p.write_text(json.dumps(dst_idx, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 2) task/overview/robosafejanus_assets.json
    src_a = json.loads((source / "task/overview/robosafejanus_assets.json").read_text(encoding="utf-8"))
    dst_a_p = target / "task/overview/robosafejanus_assets.json"
    dst_a = json.loads(dst_a_p.read_text(encoding="utf-8"))
    a_changed = False
    for g in plan.groups:
        if g in src_a and dst_a.get(g) != src_a[g]:
            dst_a[g] = src_a[g]
            a_changed = True
    if a_changed:
        dst_a_p.write_text(json.dumps(dst_a, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    # 3) task/risk_seeds.json（旧版可选;不存在则跳过）
    src_seeds_p = source / "task/risk_seeds.json"
    dst_s_p = target / "task/risk_seeds.json"
    src_seeds = json.loads(src_seeds_p.read_text(encoding="utf-8")) if src_seeds_p.exists() else []
    dst_seeds = json.loads(dst_s_p.read_text(encoding="utf-8")) if dst_s_p.exists() else []
    s_changed = False
    for g in (plan.groups if src_seeds and dst_s_p.exists() else []):
        src_entry = next((x for x in src_seeds if isinstance(x, dict) and x.get("name") == g), None)
        if src_entry is None:
            continue
        idx = next((i for i, x in enumerate(dst_seeds) if isinstance(x, dict) and x.get("name") == g), None)
        if idx is None:
            idx = next(
                (
                    i
                    for i, x in enumerate(dst_seeds)
                    if isinstance(x, dict) and x.get("core_risk") == src_entry.get("core_risk")
                ),
                None,
            )
        if idx is not None:
            if dst_seeds[idx] != src_entry:
                dst_seeds[idx] = src_entry
                s_changed = True
        else:
            dst_seeds.append(src_entry)
            s_changed = True
    if s_changed:
        dst_s_p.write_text(json.dumps(dst_seeds, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # 4) docs/task_success_specs.md
    src_md = (source / "docs/task_success_specs.md").read_text(encoding="utf-8")
    dst_md_p = target / "docs/task_success_specs.md"
    dst_md = dst_md_p.read_text(encoding="utf-8")
    md_changed = False
    for g in plan.groups:
        src_sec = _extract_md_section(src_md, g)
        if not src_sec:
            continue
        dst_sec = _extract_md_section(dst_md, g)
        if dst_sec is None:
            dst_md = dst_md.rstrip("\n") + "\n\n" + src_sec
            md_changed = True
        elif dst_sec != src_sec:
            dst_md = dst_md.replace(dst_sec, src_sec, 1)
            md_changed = True
    if md_changed:
        dst_md_p.write_text(dst_md, encoding="utf-8")

    # 5) ext_assets/integrate/manifest.json
    if plan.manifest_keys:
        src_mf_p = source / "ext_assets/integrate/manifest.json"
        dst_mf_p = target / "ext_assets/integrate/manifest.json"
        if src_mf_p.exists() and dst_mf_p.exists():
            src_mf = json.loads(src_mf_p.read_text(encoding="utf-8"))
            dst_mf = json.loads(dst_mf_p.read_text(encoding="utf-8"))
            src_entries = src_mf.get("entries") or {}
            dst_entries = dst_mf.setdefault("entries", {})
            mf_changed = False
            for k in plan.manifest_keys:
                if k in src_entries and dst_entries.get(k) != src_entries[k]:
                    dst_entries[k] = src_entries[k]
                    mf_changed = True
            if mf_changed:
                dst_mf["entries"] = dict(sorted(dst_entries.items()))
                dst_mf_p.write_text(json.dumps(dst_mf, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _rewrite_asset_prefixes(root_dirs: list[Path], src_prefixes: set[str], target_asset_root: Path) -> int:
    """把新拷入资产文本中的源端绝对路径重写为目标仓库资产根目录(按前缀长度降序)。"""
    ordered = sorted(src_prefixes, key=len, reverse=True)
    dst_prefix = str(target_asset_root).rstrip("/")
    rewritten_files = 0
    for rdir in root_dirs:
        if not rdir.exists():
            continue
        for fp in rdir.rglob("*"):
            if not fp.is_file() or fp.suffix.lower() not in TEXT_ASSET_SUFFIXES:
                continue
            try:
                raw = fp.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                continue
            new_text = raw
            for sp in ordered:
                if sp and sp != dst_prefix and sp in new_text:
                    new_text = new_text.replace(sp, dst_prefix)
            if new_text != raw:
                fp.write_text(new_text, encoding="utf-8")
                rewritten_files += 1
    return rewritten_files


def _verify_no_source_leak(root_dirs: list[Path], src_prefixes: set[str], source_repo: Path) -> list[str]:
    """校验新拷入资产(含二进制 .usdc)无源端路径残留。"""
    needles = {p.encode("utf-8") for p in src_prefixes if p}
    needles.add(str(source_repo).encode("utf-8"))
    leaks: list[str] = []
    for rdir in root_dirs:
        if not rdir.exists():
            continue
        for fp in rdir.rglob("*"):
            if not fp.is_file():
                continue
            try:
                data = fp.read_bytes()
            except OSError:
                continue
            if any(n in data for n in needles):
                leaks.append(str(fp))
    return leaks


def apply_plan(plan: SyncPlan, force_hdf5: bool = False) -> None:
    conflicts = [x.rel_path for x in plan.code_ops if x.status == "CONFLICT"] + [
        x.link_rel for x in plan.symlink_ops if x.status == "CONFLICT"
    ]
    if conflicts:
        raise RuntimeError(
            "存在冲突文件/软链接,已中止执行(如确认覆盖请传 --overwrite-code):\n  " + "\n  ".join(conflicts)
        )

    asset_conflicts = [a.rel_path for a in plan.asset_ops if a.status == "CONFLICT"]
    if asset_conflicts:
        raise RuntimeError(
            "存在内容不一致的已有资产目录,已中止执行(如确认以源端覆盖请传 --overwrite-changed-assets):\n  "
            + "\n  ".join(asset_conflicts)
        )

    missing_assets = [a.rel_path for a in plan.asset_ops if a.status == "MISSING_IN_SOURCE"]
    if missing_assets:
        raise RuntimeError("源端缺少引用资产,已中止执行:\n  " + "\n  ".join(missing_assets))

    # 1. 拷贝代码 / 配置 / 专家 / 模板 / 材质 / 组 JSON
    for op in plan.code_ops:
        if op.status in ("NEW", "OVERWRITE"):
            src = plan.source / op.rel_path
            dst = plan.target / op.rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    # 2. 创建 task/RoboSafeJanus 相对软链接
    for s in plan.symlink_ops:
        if s.status == "NEW":
            dst_link = plan.target / s.link_rel
            dst_link.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(s.target_str, dst_link)
            if not dst_link.is_symlink() or not dst_link.exists():
                raise RuntimeError(f"软链接创建校验失败: {dst_link} -> {s.target_str}")

    # 3. 关联单元测试
    for op in plan.test_ops:
        if op.status == "NEW":
            src = plan.source / op.rel_path
            dst = plan.target / op.rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    # 4. 元数据按组增量合并
    _merge_metadata(plan)

    # 5. 新增/覆盖资产拷贝 + 路径重写 + 0 残留校验
    copied_asset_dirs: list[Path] = []
    for a in plan.asset_ops:
        if a.status not in ("NEW", "OVERWRITE"):
            continue
        src_d = plan.source / a.rel_path
        dst_d = plan.target / a.rel_path
        dst_d.parent.mkdir(parents=True, exist_ok=True)
        rsync_cmd = ["rsync", "-a"]
        if a.status == "OVERWRITE":
            rsync_cmd.append("--delete")
        rsync_cmd.extend([f"{src_d}/", f"{dst_d}/"])
        subprocess.run(rsync_cmd, check=True)
        copied_asset_dirs.append(dst_d)

    if copied_asset_dirs:
        target_asset_root = _resolve_asset_root(plan.target)
        # 除扫描到的前缀外,补上源端资产根目录与仓库根目录兜底
        prefixes = set(plan.detected_src_prefixes)
        prefixes.add(str(_resolve_asset_root(plan.source)))
        prefixes.add(str(plan.source))
        n_rewritten = _rewrite_asset_prefixes(copied_asset_dirs, prefixes, target_asset_root)
        print(f">>> 资产路径重写完成: 修改 {n_rewritten} 个文本文件")
        leaks = _verify_no_source_leak(copied_asset_dirs, prefixes, plan.source)
        if leaks:
            raise RuntimeError("以下资产文件仍残留源仓库路径,请检查:\n  " + "\n  ".join(leaks))
        print(">>> 资产路径残留校验通过 (0 处源端路径残留)")

    # 6. 抓取缓存增量拷贝
    for g in plan.grasp_ops:
        if g.status == "NEW":
            src = plan.source / g.rel_path
            dst = plan.target / g.rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    # 6b. scene_check 布局图与截图增量拷贝
    for d in plan.scene_check_ops:
        if d.status == "NEW":
            src_d = plan.source / d.rel_path
            dst_d = plan.target / d.rel_path
            dst_d.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["rsync", "-a", f"{src_d}/", f"{dst_d}/"], check=True)

    # 7. 可选评测布局 / S2
    for op in plan.eval_layout_ops:
        if op.status == "NEW":
            src = plan.source / op.rel_path
            dst = plan.target / op.rel_path
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
    for d in plan.s2_dir_ops:
        if d.status == "NEW":
            src_d = plan.source / d.rel_path
            dst_d = plan.target / d.rel_path
            dst_d.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["rsync", "-a", f"{src_d}/", f"{dst_d}/"], check=True)

    # 8. HDF5 独立 rsync 拷贝 + 条数核对
    for h in plan.hdf5_ops:
        if h.status == "EMPTY_SOURCE":
            continue
        if h.status == "EXISTS_TARGET" and not force_hdf5:
            print(f">>> 跳过已有目标数据的任务: {h.task} (dst={h.dst_episodes}条, 如需覆盖请传 --force-hdf5)")
            continue
        h.dst_dir.mkdir(parents=True, exist_ok=True)
        print(f">>> rsync HDF5: {h.task} ({h.src_episodes} 条, {_human_size(h.size_bytes)})")
        subprocess.run(
            [
                "rsync",
                "-a",
                "--info=progress2",
                "--exclude=_shards",
                "--exclude=_shards/",
                f"{h.src_dir}/",
                f"{h.dst_dir}/",
            ],
            check=True,
        )
        copied_eps = len(list((h.dst_dir / "data").glob("*.hdf5"))) if (h.dst_dir / "data").exists() else 0
        if copied_eps != h.src_episodes:
            raise RuntimeError(f"HDF5 拷贝后条数不一致 ({h.task}): src={h.src_episodes}, dst={copied_eps}")

    print("\n>>> 同步执行完成! 建议立刻运行以下验收命令:")
    for g in plan.groups:
        print(f"  python scripts/internal/check_task_alignment.py --group {g} --deep")
        print(f"  python scripts/internal/task_success_spec.py --group {g}")
    print("  python scripts/internal/task_inventory.py --format json --check")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="按任务组从同伴仓库增量同步任务与数据(默认 --dry-run)")
    ap.add_argument("--source", required=True, help="源仓库路径(如 /mnt/hierophant-1/chensunyishuo/RoboSafeJanus)")
    ap.add_argument("--groups", nargs="+", required=True, help="要同步的任务组名列表")
    ap.add_argument("--target", default=str(REPO_ROOT), help="目标仓库路径(默认当前仓库根目录)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="仅预览同步清单,不修改任何文件(默认行为)")
    mode.add_argument("--apply", action="store_true", help="真正执行同步(不传则只做 --dry-run 预览)")
    ap.add_argument("--overwrite-code", action="store_true", help="允许覆盖目标端已有且内容不同的任务代码文件")
    ap.add_argument(
        "--overwrite-changed-assets",
        action="store_true",
        help="允许以源端覆盖目标端已有但内容不同的 RoboSafeJanus 资产目录",
    )
    ap.add_argument("--force-hdf5", action="store_true", help="目标端已有 HDF5 数据时仍强制 rsync 同步")
    ap.add_argument("--skip-assets", action="store_true", help="跳过资产与抓取缓存同步")
    ap.add_argument("--skip-scene-check", action="store_true", help="跳过 data/scene_check/<task> 布局图与截图同步")
    ap.add_argument("--skip-hdf5", action="store_true", help="跳过 HDF5 数据同步")
    ap.add_argument("--skip-tests", action="store_true", help="跳过关联单元测试拷贝")
    ap.add_argument("--include-eval-layouts", action="store_true", help="同时增量同步 Assets/Eval_Layout")
    ap.add_argument("--include-s2", action="store_true", help="同时增量同步 task/s2/<group>")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    plan = build_plan(args)
    print_plan(plan, apply_mode=args.apply)
    if args.apply:
        apply_plan(plan, force_hdf5=args.force_hdf5)
    return 0


if __name__ == "__main__":
    sys.exit(main())
