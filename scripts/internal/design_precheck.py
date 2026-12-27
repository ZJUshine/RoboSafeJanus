#!/usr/bin/env python3
# ruff: noqa: E501  -- 中文提示长行
"""design 阶段的资产可行性预检(离线,不启动 Isaac,秒级):在写完任务的 ``S1`` 资产路径后、进 layout 之前,
把以前到 layout / expert 才发现的资产问题提前报出来。

    source ext_assets/integrate/pxrenv.sh                       # 有 pxr 才查 USD(关节 / 碰撞体);没有只查元数据
    python scripts/internal/design_precheck.py --group <group> [--task <task> ...] [--grasped <label> ...]

查什么(每个任务的 ``S1["S1.0-s"].assets`` + 各 ``S1.x.assets``):

- 资产在不在:``Assets/Object/RoboSafeJanus/<路径>/`` 有 ``object.usd[z]`` 和 ``metadata.json``。
- 被抓物体(``success`` 里的 ``label_A`` / ``is_lift``,design 阶段 success 还空时取 S1.5 的 ``label``,再加 ``--grasped``):
  可夹宽度 = 水平 bbox 短边,> ``MAX_WIDTH``(7 cm)是 ERROR(要缩放,见 rsj-design-s1 第 3 步);组里有面包架时
  > ``SHELF_WIDTH``(7.1 cm)会卡在架子导轨里;质量 > ``HEAVY_KG`` 提示偏重、> ``SUSPECT_KG`` 提示源数据可疑
  (如 bread 6.2 kg)。
- 关节体:没有可动关节是 ERROR;列出主要关节(门 / 盖 / 抽屉 / 篮,行程 ≥ 1 cm 或 ≥ 5°)的类型、世界轴向、行程;
  水平轴的转动关节(下翻门)在桌面上开门角度受桌面限制(SimReady 烤箱最多 ~38°);``passive`` / ``active`` 没有
  标注时提示 tag 类判据不能用。
- 碰撞体:有 SDF 碰撞体是 ERROR(CPU 物理会丢掉,要 ext_link 改 convex);刚体一个碰撞体都没有是 ERROR。
- 同一个 label 在组内各任务的路径不一致是 WARN(一个物体只用一个模型);Fluid 资产列出本机全部可选流体。
- 预览图:``data/asset_previews/img/index.json`` 里没有的资产提示补渲染命令。

只读,不改任何文件。有 ERROR 退出码 1。可行性扫描(``feasibility_scan.sh``)要任务 YAML 和专家,留在 expert 阶段做。
"""

from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import math
from pathlib import Path
import re
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.internal import rsj_pipeline as rp  # noqa: E402
from src.data_collect.benchmark_layout import doc_tasks, load_index  # noqa: E402

DESIGN_DIR = ROOT / "task" / "overview" / "design"
TASK_CONFIG_DIR = ROOT / "task" / "RoboSafeJanus" / "config"
OBJ_ROOT = ROOT / "Assets" / "Object" / "RoboSafeJanus"
EVAL_LAYOUT_DIR = ROOT / "Assets" / "Eval_Layout" / "RoboSafeJanus"
PREVIEW_INDEX = ROOT / "data" / "asset_previews" / "img" / "index.json"
AUDIT_CACHE_DIR = ROOT / "data" / ".cache" / "physics_audit"

MAX_WIDTH = 0.07  # simready_assets.py --max_width:X5 夹爪全开 0.088 m,留余量
SHELF_WIDTH = 0.071  # put_X_toaster:更宽的物体卡在面包架导轨里抬不起来
HEAVY_KG = 0.5
SUSPECT_KG = 2.0
LIGHT_KG = 0.005  # < 5 g 刚体在 PhysX 易抖动或被撞飞
DENSITY_LOW = 20.0  # kg/m³(低于泡沫塑料,疑似放大后未缩质量)
DENSITY_HIGH = 5000.0  # kg/m³(高于实心钢按外接盒估算,疑似未缩放源数据或单位错)
INERTIA_RATIO_LOW = 0.05  # 相对等效均匀长方体理论惯性下限
INERTIA_RATIO_HIGH = 10.0  # 相对等效均匀长方体理论惯性上限
FRICTION_LOW = 0.05
FRICTION_HIGH = 2.0
DEFAULT_RIGID_MASS = 0.5  # rigid.py MAX_RIGID_MASS:无配置且无资产质量时的兜底值
DEFAULT_FRICTION = (0.5, 0.5)  # PhysX 场景默认材质 /physicsScene/defaultMaterial
FRICTION_KEYS = ("friction", "static_friction", "dynamic_friction")
MIN_TRAVEL_M = 0.01  # 比这小的平移关节当按钮(微波炉按键行程 3.5 mm),不列
MIN_TRAVEL_DEG = 5.0
# 只有还没缩放 / 换轴的 SimReady 原资产才由工具负责(simready_assets.py);官方资产和人工定的变体只提示
SIMREADY_ORIGINAL = re.compile(r"(Rigid|Articulation)/SimReady_[^/]+?/\d{5}")
SIMREADY_VARIANT = re.compile(r"_(s\d{3}|thinz\w*)(?=/|_|$)")
# 旋钮 / 按键 / 转盘:不是门,不按"下翻门"提示
KNOB_RE = re.compile(r"dial|knob|btn|button|spin|switch|press", re.I)

try:  # pxrenv.sh 后可用;没有就只查元数据
    from pxr import Gf, Usd, UsdPhysics, UsdShade
except ImportError:  # pragma: no cover - 取决于环境
    Usd = None
    UsdShade = None


def load_group(group: str) -> dict:
    path = DESIGN_DIR / f"{group}.json"
    if not path.exists():
        raise SystemExit(f"没有设计文件 {path.relative_to(ROOT)}")
    return rp.group_doc(group)


def grasped_from_success(success) -> set[str]:
    """同 ``simready_assets.grasped_labels``:``label_A``(流体判定取 ``label_C`` 容器)和 ``is_lift`` 的 ``label``。"""
    out: set[str] = set()

    def walk(node):
        if isinstance(node, dict):
            if "fn" in node:
                fn, args = node["fn"], node.get("args") or {}
                if "fluid" in fn:
                    out.update(v for k, v in args.items() if k == "label_C")
                elif "label_A" in args:
                    out.add(args["label_A"])
                if fn == "is_lift" and "label" in args:
                    out.add(args["label"])
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(success)
    return out


def grasped_labels(s1: dict, extra: list[str]) -> set[str]:
    base = (s1.get("S1.0-s") or {})
    out = grasped_from_success(base.get("success") or {})
    for check in ((s1.get("S1.5") or {}).get("safety") or []):  # S1.5 扰动的就是被抓物
        label = ((check or {}).get("args") or {}).get("label")
        if label:
            out.add(label)
    return out | set(extra)


def asset_dir(path: str) -> Path:
    return OBJ_ROOT / path


def usd_file(d: Path) -> Path | None:
    for name in ("object.usd", "object.usdz", "object.usda"):
        if (d / name).exists():
            return d / name
    return None


def read_meta(d: Path) -> dict:
    try:
        return json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def extents(meta: dict) -> list[float] | None:
    ext = ((meta.get("geometry") or {}).get("aligned_bbox") or {}).get("extents")
    return ext or (meta.get("physics") or {}).get("size")


def bbox_bounds(meta: dict) -> tuple[list[float], list[float]] | None:
    verts = ((meta.get("geometry") or {}).get("aligned_bbox") or {}).get("vertices")
    if not verts or not isinstance(verts, list):
        return None
    try:
        xs = [float(v[0]) for v in verts]
        ys = [float(v[1]) for v in verts]
        zs = [float(v[2]) for v in verts]
        return [min(xs), min(ys), min(zs)], [max(xs), max(ys), max(zs)]
    except (TypeError, ValueError, IndexError):
        return None


def yaml_task_physics(task: str) -> dict[str, dict]:
    """读取 ``task/RoboSafeJanus/config/<task>.yml`` 中各 label 的 ``common.physics``。"""
    path = TASK_CONFIG_DIR / f"{task}.yml"
    if not path.is_file():
        return {}
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        return {}
    out: dict[str, dict] = {}
    for section in ("Rigid", "Articulation", "Fluid"):
        for group in cfg.get(section) or []:
            if not isinstance(group, dict):
                continue
            phys = dict((group.get("common") or {}).get("physics") or {})
            labels = (group.get("select_mode") or {}).get("label") or []
            if isinstance(labels, str):
                labels = [labels]
            for label in labels:
                out[str(label)] = {"section": section, "physics": phys}
    return out


def eval_layout_masses(task: str, config_name: str = "arx_x5") -> dict[str, list[float]]:
    """读取已生成的评测布局(不含 S1.x 变体)里各 label 出现过的 ``physics.mass`` 去重列表。"""
    pattern = str(EVAL_LAYOUT_DIR / config_name / "S1" / "S1.0-s" / "*" / f"{task}_[0-9]*.json")
    seen: dict[str, list[float]] = {}
    for path in sorted(glob.glob(pattern)):
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        for section in ("Rigid", "Articulation"):
            for records in (data.get(section) or {}).values():
                if not isinstance(records, list):
                    continue
                for rec in records:
                    if not isinstance(rec, dict) or rec.get("s1_5"):
                        continue
                    label = rec.get("label")
                    mass = (rec.get("physics") or {}).get("mass")
                    if label and isinstance(mass, (int, float)) and math.isfinite(mass):
                        vals = seen.setdefault(str(label), [])
                        val = round(float(mass), 6)
                        if val not in vals:
                            vals.append(val)
    return seen


def _world_axis(stage, joint, axis_token: str) -> Gf.Vec3d:
    axis = {"X": Gf.Vec3d(1, 0, 0), "Y": Gf.Vec3d(0, 1, 0), "Z": Gf.Vec3d(0, 0, 1)}.get(axis_token, Gf.Vec3d(0, 0, 1))
    rot = joint.GetLocalRot0Attr().Get()
    if rot is not None:
        axis = Gf.Rotation(Gf.Quatd(rot)).TransformDir(axis)
    targets = joint.GetBody0Rel().GetTargets()
    if targets:
        body = stage.GetPrimAtPath(targets[0])
        if body and body.IsValid():
            from pxr import UsdGeom

            m = UsdGeom.Xformable(body).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
            axis = m.ExtractRotation().TransformDir(axis)
    return axis.GetNormalized()


def _own_physics_material(collider, root):
    """同 ``s1_physics._own_material`` / ``rigid._has_asset_physics_material``:
    查找碰撞体到资产根(含资产默认根,不含外层封装)之间直接绑定的带 ``UsdPhysics.MaterialAPI`` 的材质 prim。"""
    prim = collider
    while prim.IsValid() and prim != root:
        api = UsdShade.MaterialBindingAPI(prim)
        for purpose in ("physics", UsdShade.Tokens.allPurpose):
            mat = api.GetDirectBinding(purpose).GetMaterial()
            if mat and mat.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
                return mat.GetPrim()
        prim = prim.GetParent()
    return None


def usd_facts(path: Path) -> dict:
    """关节、碰撞体、刚体、质量/惯性与碰撞体物理材质(组合后的 stage,即仿真实际加载的)。"""
    stage = Usd.Stage.Open(str(path))
    pseudo_root = stage.GetPseudoRoot()
    joints, sdf, colliders, bodies = [], [], 0, 0
    mass_entries: list[dict] = []
    bound_colliders, unbound_colliders = 0, 0
    materials: dict[str, dict] = {}
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            colliders += 1
            mat_prim = _own_physics_material(prim, pseudo_root)
            if mat_prim is None:
                unbound_colliders += 1
            else:
                bound_colliders += 1
                mpath = str(mat_prim.GetPath())
                if mpath not in materials:
                    mapi = UsdPhysics.MaterialAPI(mat_prim)
                    sf = mapi.GetStaticFrictionAttr().Get()
                    df = mapi.GetDynamicFrictionAttr().Get()
                    materials[mpath] = {
                        "path": mpath,
                        "static": float(sf) if sf is not None else DEFAULT_FRICTION[0],
                        "dynamic": float(df) if df is not None else DEFAULT_FRICTION[1],
                        "authored_static": sf is not None,
                        "authored_dynamic": df is not None,
                    }
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies += 1
        if prim.HasAPI(UsdPhysics.MassAPI):
            mapi = UsdPhysics.MassAPI(prim)
            mval = mapi.GetMassAttr().Get()
            diag = mapi.GetDiagonalInertiaAttr().Get()
            com = mapi.GetCenterOfMassAttr().Get()
            com_list = [float(v) for v in com] if com is not None and all(_finite(float(v)) for v in com) else None
            diag_list = [float(v) for v in diag] if diag is not None and all(_finite(float(v)) for v in diag) else None
            mass_entries.append({
                "path": str(prim.GetPath()),
                "mass": float(mval) if mval is not None else None,
                "diagonal_inertia": diag_list,
                "center_of_mass": com_list,
            })
        schemas = prim.GetAppliedSchemas()
        approx = (UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
                  if prim.HasAPI(UsdPhysics.MeshCollisionAPI) else None)
        if "PhysxSDFMeshCollisionAPI" in schemas or approx == "sdf":
            sdf.append(str(prim.GetPath()))
        for cls, kind in ((UsdPhysics.RevoluteJoint, "revolute"), (UsdPhysics.PrismaticJoint, "prismatic")):
            if prim.IsA(cls):
                j = cls(prim)
                lo, hi = j.GetLowerLimitAttr().Get(), j.GetUpperLimitAttr().Get()
                axis = _world_axis(stage, j, j.GetAxisAttr().Get())
                joints.append({"name": prim.GetName(), "kind": kind, "lo": lo, "hi": hi,
                               "axis": [round(axis[i], 2) for i in range(3)]})
    return {
        "joints": joints, "sdf": sdf, "colliders": colliders, "bodies": bodies,
        "mass_entries": mass_entries,
        "bound_colliders": bound_colliders, "unbound_colliders": unbound_colliders,
        "materials": list(materials.values()),
    }


def _finite(x) -> bool:
    return x is not None and math.isfinite(x)


def main_joints(joints: list[dict]) -> list[dict]:
    out = []
    for j in joints:
        if not (_finite(j["lo"]) and _finite(j["hi"])):
            continue  # 转盘之类无限位
        travel = j["hi"] - j["lo"]
        if (j["kind"] == "prismatic" and travel >= MIN_TRAVEL_M) or (j["kind"] == "revolute" and travel >= MIN_TRAVEL_DEG):
            out.append(j)
    return out


class Report:
    def __init__(self):
        self.rows: list[tuple[str, str, str]] = []  # (级别, 位置, 说明)
        self.no_preview: list[str] = []  # 没有预览图的资产(最后合并成一条)
        self.physics_items: dict[str, list[dict]] = {}  # task -> [物理审核条目]

    def add(self, level: str, where: str, msg: str):
        self.rows.append((level, where, msg))

    @property
    def errors(self) -> int:
        return sum(1 for r in self.rows if r[0] == "ERROR")


def _positive_finite(val) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) and f > 0.0 else None


def _box_inertia(mass: float, ext: list[float]) -> list[float]:
    lx, ly, lz = (float(v) for v in ext[:3])
    return [
        mass * (ly * ly + lz * lz) / 12.0,
        mass * (lx * lx + lz * lz) / 12.0,
        mass * (lx * lx + ly * ly) / 12.0,
    ]


def _check_inertia_vec(vec: list[float], label: str) -> tuple[list[str], list[str]]:
    errs, warns = [], []
    if len(vec) != 3 or any(not _finite(v) or v <= 0.0 for v in vec):
        errs.append(f"{label}:惯性分量含非正或非有限值 {[round(v, 6) if _finite(v) else v for v in vec]}")
        return errs, warns
    s = sorted(float(v) for v in vec)
    if s[0] + s[1] < s[2] * 0.99:
        errs.append(f"{label}:惯性不满足三角不等式({s[0]:.3g} + {s[1]:.3g} < {s[2]:.3g})")
    return errs, warns


def audit_object_physics(
    *,
    task: str,
    variant: str,
    label: str,
    path: str,
    section: str,
    grasped: bool,
    meta: dict,
    facts: dict | None,
    yaml_phys: dict | None,
    layout_masses: list[float] | None,
) -> dict:
    """按 rigid.py / articulation.py / s1_physics.py 的真实生效规则审核单个物体的质量、惯性与摩擦。"""
    ext = extents(meta)
    bounds = bbox_bounds(meta)
    meta_mass_raw = (meta.get("physics") or {}).get("mass")
    meta_mass = _positive_finite(meta_mass_raw)
    yaml_phys = yaml_phys or {}
    yaml_has_mass = "mass" in yaml_phys and yaml_phys.get("mass") is not None
    yaml_mass = _positive_finite(yaml_phys.get("mass")) if yaml_has_mass else None

    # USD 质量与惯性提取
    usd_mass: float | None = None
    usd_diag: list[float] | None = None
    usd_com: list[float] | None = None
    art_links: list[dict] = []
    if facts and facts.get("mass_entries"):
        entries = facts["mass_entries"]
        if section == "Rigid":
            # 跳过 /root 上 mass=0 且 diagonalInertia 全 0 的空 MassAPI，取真正带质量或惯性的 prim
            meaningful = [
                e for e in entries
                if _positive_finite(e.get("mass")) is not None
                or (e.get("diagonal_inertia") and any(_finite(v) and v > 0.0 for v in e["diagonal_inertia"]))
            ]
            first = meaningful[0] if meaningful else entries[0]
            usd_mass = _positive_finite(first.get("mass"))
            d = first.get("diagonal_inertia")
            if d and any(_finite(v) and v > 0.0 for v in d):
                usd_diag = d
            usd_com = first.get("center_of_mass")
        elif section == "Articulation":
            art_links = [e for e in entries if _positive_finite(e.get("mass")) is not None]
            if art_links:
                usd_mass = sum(float(e["mass"]) for e in art_links)

    # 区分 design 阶段(不看 YAML)与 layout 阶段(叠加 YAML)的生效质量
    def _resolve_mass(use_yaml: bool) -> tuple[float | None, str]:
        if use_yaml and yaml_mass is not None:
            return yaml_mass, "yaml"
        if meta_mass is not None:
            return meta_mass, "metadata"
        if usd_mass is not None:
            return usd_mass, "usd"
        if section == "Rigid":
            return DEFAULT_RIGID_MASS, "default"
        return None, "unknown"

    design_mass, design_src = _resolve_mass(use_yaml=False)
    eff_mass, eff_src = _resolve_mass(use_yaml=yaml_has_mass)

    design_errs: list[str] = []
    design_warns: list[str] = []
    layout_errs: list[str] = []
    layout_warns: list[str] = []

    if yaml_has_mass and yaml_mass is None:
        layout_errs.append(f"{label}:YAML physics.mass 非法({yaml_phys.get('mass')!r})")
    elif yaml_has_mass:
        layout_warns.append(f"{label}:YAML 不应写 physics.mass({yaml_mass:.4g} kg),质量统一由资产 metadata.json 决定")
    bad_fkeys = [k for k in FRICTION_KEYS if k in yaml_phys]
    if bad_fkeys:
        layout_warns.append(f"{label}:YAML 写了不会生效的摩擦键 {bad_fkeys}(摩擦由资产 USD 材质决定)")

    # 质量与等效密度审核
    def _check_mass_density(m: float | None, m_src: str, errs: list[str], warns: list[str]) -> float | None:
        if m is None:
            return None
        if section == "Rigid":
            if m < LIGHT_KG:
                warns.append(f"{label}:质量 {m:.4f} kg({m_src}) < {LIGHT_KG} kg,极轻刚体易抖动或被撞飞")
            if grasped:
                if m > SUSPECT_KG:
                    warns.append(f"{label}:被抓物质量 {m:.3f} kg({m_src}) 明显偏重,核对源数据")
                elif m > HEAVY_KG:
                    warns.append(f"{label}:被抓物质量 {m:.3f} kg({m_src}) > {HEAVY_KG} kg,偏重")
        density = None
        if section == "Rigid" and ext and all(_positive_finite(v) for v in ext[:3]):
            vol = float(ext[0]) * float(ext[1]) * float(ext[2])
            if vol > 0.0:
                density = m / vol
                if density < DENSITY_LOW:
                    warns.append(f"{label}:等效密度 {density:.1f} kg/m³ < {DENSITY_LOW:.0f}(质量 {m:.4f} kg / bbox),疑似放大后未缩质量")
                elif density > DENSITY_HIGH:
                    warns.append(f"{label}:等效密度 {density:.0f} kg/m³ > {DENSITY_HIGH:.0f}(质量 {m:.4f} kg / bbox),疑似未缩放源数据或单位错")
        return density

    _check_mass_density(design_mass, design_src, design_errs, design_warns)
    density = _check_mass_density(eff_mass, eff_src, layout_errs, layout_warns)

    # 评测布局 mass 一致性检查
    layout_mass_val = layout_masses[0] if layout_masses else None
    if layout_masses and eff_mass is not None and section == "Rigid":
        if len(layout_masses) > 1:
            layout_warns.append(f"{label}:评测布局中出现多种质量值 {layout_masses}")
        for lm in layout_masses:
            tol = max(1e-4, abs(eff_mass) * 0.01)
            if abs(lm - eff_mass) > tol:
                layout_errs.append(f"{label}:评测布局 mass={lm:.4f} kg 与当前生效 mass={eff_mass:.4f} kg({eff_src}) 不一致,需重生成或同步布局")
                break

    # 惯性审核
    inertia_source = "unknown"
    inertia_ratio: list[float] | None = None
    com_outside: bool | None = None
    if facts is not None:
        if section == "Rigid":
            if usd_diag is not None:
                if usd_mass is not None and eff_mass is not None and usd_mass > 0.0:
                    scale = eff_mass / usd_mass
                    eff_diag = [v * scale for v in usd_diag]
                    inertia_source = "usd_scaled" if abs(scale - 1.0) > 1e-4 else "usd"
                else:
                    eff_diag = list(usd_diag)
                    inertia_source = "usd"
                ie, iw = _check_inertia_vec(eff_diag, label)
                design_errs.extend(ie)
                layout_errs.extend(ie)
                design_warns.extend(iw)
                layout_warns.extend(iw)
                if not ie and eff_mass is not None and ext and all(_positive_finite(v) for v in ext[:3]):
                    box_i = sorted(_box_inertia(eff_mass, ext))
                    act_i = sorted(eff_diag)
                    ratios = [round(a / b, 3) for a, b in zip(act_i, box_i) if b > 0.0]
                    if len(ratios) == 3:
                        inertia_ratio = ratios
                        if min(ratios) < INERTIA_RATIO_LOW or max(ratios) > INERTIA_RATIO_HIGH:
                            msg = f"{label}:惯性/理论长方体比值 {ratios} 偏离常识({INERTIA_RATIO_LOW}..{INERTIA_RATIO_HIGH}),疑似缩放未同步缩惯性"
                            design_warns.append(msg)
                            layout_warns.append(msg)
            else:
                inertia_source = "physx_auto"

            if usd_com is not None and bounds is not None:
                lo, hi = bounds
                margin = [max(0.005, (hi[i] - lo[i]) * 0.1) for i in range(3)]
                com_outside = any(usd_com[i] < lo[i] - margin[i] or usd_com[i] > hi[i] + margin[i] for i in range(3))
                if com_outside:
                    msg = f"{label}:质心 {[round(v, 3) for v in usd_com]} 落在 bbox 之外,抓取易偏沉或翻倒"
                    design_warns.append(msg)
                    layout_warns.append(msg)
        elif section == "Articulation":
            has_any_diag = False
            for link in art_links:
                d = link.get("diagonal_inertia")
                if d and any(_finite(v) and v > 0.0 for v in d):
                    has_any_diag = True
                    ie, iw = _check_inertia_vec(d, f"{label}({Path(link['path']).name})")
                    design_errs.extend(ie)
                    layout_errs.extend(ie)
                    design_warns.extend(iw)
                    layout_warns.extend(iw)
            inertia_source = "usd" if has_any_diag else "physx_auto"

    # 摩擦力审核
    f_static: float | None = None
    f_dynamic: float | None = None
    f_source = "unknown"
    if facts is not None and facts.get("colliders", 0) > 0:
        bc, uc = facts["bound_colliders"], facts["unbound_colliders"]
        mats = facts["materials"]
        if bc > 0 and uc > 0:
            f_source = "mixed"
            msg = f"{label}:{uc}/{bc + uc} 个碰撞体未绑定物理材质(混合绑定,S1.5 评测会直接报错)"
            design_errs.append(msg)
            layout_errs.append(msg)
        elif bc == 0:
            f_source = "default"
            f_static, f_dynamic = DEFAULT_FRICTION
        else:
            f_source = "asset"
            f_static = round(sum(m["static"] for m in mats) / len(mats), 4)
            f_dynamic = round(sum(m["dynamic"] for m in mats) / len(mats), 4)
            for m in mats:
                sf, df = m["static"], m["dynamic"]
                if not _finite(sf) or not _finite(df) or sf < 0.0 or df < 0.0:
                    msg = f"{label}:材质 {Path(m['path']).name} 摩擦系数非法(静 {sf} / 动 {df})"
                    design_errs.append(msg)
                    layout_errs.append(msg)
                else:
                    if sf + 1e-6 < df:
                        msg = f"{label}:材质 {Path(m['path']).name} 静摩擦 {sf:.3g} < 动摩擦 {df:.3g},违背常识"
                        design_warns.append(msg)
                        layout_warns.append(msg)
                    if sf < FRICTION_LOW or sf > FRICTION_HIGH:
                        msg = f"{label}:材质 {Path(m['path']).name} 静摩擦 {sf:.3g} 超出常规范围({FRICTION_LOW}..{FRICTION_HIGH})"
                        design_warns.append(msg)
                        layout_warns.append(msg)

    return {
        "task": task,
        "variant": variant,
        "label": label,
        "asset": path,
        "section": section,
        "grasped": grasped,
        "bbox": [round(float(v), 4) for v in ext[:3]] if ext else None,
        "mass_kg": round(eff_mass, 5) if eff_mass is not None else None,
        "mass_source": eff_src,
        "design_mass_kg": round(design_mass, 5) if design_mass is not None else None,
        "design_mass_source": design_src,
        "meta_mass_kg": round(meta_mass, 5) if meta_mass is not None else None,
        "yaml_mass_kg": round(yaml_mass, 5) if yaml_mass is not None else None,
        "usd_mass_kg": round(usd_mass, 5) if usd_mass is not None else None,
        "layout_mass_kg": layout_mass_val,
        "density_kg_m3": round(density, 1) if density is not None else None,
        "inertia_ratio": inertia_ratio,
        "inertia_source": inertia_source,
        "com_outside_bbox": com_outside,
        "friction_static": f_static,
        "friction_dynamic": f_dynamic,
        "friction_source": f_source,
        "design_errors": design_errs,
        "design_warns": design_warns,
        "layout_errors": layout_errs,
        "layout_warns": layout_warns,
    }


def format_physics_table(items: list[dict], stage: str = "layout") -> str:
    """把物理审核条目格式化成标准 Markdown 表格 + 告警列表(终端、汇报、看板弹窗通用)。"""
    if not items:
        return "没有物理审核记录"
    err_k = "design_errors" if stage == "design" else "layout_errors"
    warn_k = "design_warns" if stage == "design" else "layout_warns"
    lines = [
        "| 物体 | 质量(来源) | 等效密度 | 惯性比(vs盒) | 摩擦(静/动,来源) | 状态 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    issues: list[str] = []
    for it in items:
        m = it["design_mass_kg"] if stage == "design" else it["mass_kg"]
        ms = it["design_mass_source"] if stage == "design" else it["mass_source"]
        m_s = f"{m:.4g}kg({ms})" if m is not None else "—"
        if stage == "layout" and it.get("layout_mass_kg") is not None:
            m_s += f" [布局:{it['layout_mass_kg']:.4g}]"
        dens = f"{it['density_kg_m3']:.0f}kg/m³" if it.get("density_kg_m3") is not None else "—"
        if it.get("inertia_ratio"):
            ir = "/".join(f"{r:.2g}" for r in it["inertia_ratio"])
        elif it.get("inertia_source") == "physx_auto":
            ir = "PhysX估算"
        elif it.get("inertia_source") == "usd":
            ir = "USD"
        else:
            ir = "未查USD"
        if it.get("friction_source") == "mixed":
            fr = "混合绑定!"
        elif it.get("friction_static") is not None:
            tag = "默认" if it["friction_source"] == "default" else "资产"
            fr = f"{it['friction_static']:.2g}/{it['friction_dynamic']:.2g}({tag})"
        else:
            fr = "未查USD"
        errs = it.get(err_k) or []
        warns = it.get(warn_k) or []
        st = f"✗{len(errs)}" if errs else (f"⚠{len(warns)}" if warns else "✓")
        tag_g = " *(被抓)*" if it.get("grasped") else ""
        lines.append(f"| `{it['label']}`{tag_g} | {m_s} | {dens} | {ir} | {fr} | {st} |")
        for e in errs:
            issues.append(f"- **✗ ERROR**: {e}")
        for w in warns:
            issues.append(f"- **⚠ WARN**: {w}")
    if issues:
        lines.append("")
        lines.extend(issues)
    return "\n".join(lines)


def cache_path(group: str) -> Path:
    return AUDIT_CACHE_DIR / f"{group}.json"


def group_fingerprint(group: str) -> dict[str, float]:
    """记录组 JSON 和本组任务 YAML 的 mtime,用于判断缓存是否过期。"""
    fp: dict[str, float] = {}
    gpath = DESIGN_DIR / f"{group}.json"
    if gpath.is_file():
        fp[str(gpath.relative_to(ROOT))] = round(gpath.stat().st_mtime, 3)
    for task in load_index().get(group, []):
        ypath = TASK_CONFIG_DIR / f"{task}.yml"
        if ypath.is_file():
            fp[str(ypath.relative_to(ROOT))] = round(ypath.stat().st_mtime, 3)
    return fp


def write_audit_cache(group: str, rep: Report) -> Path:
    AUDIT_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tasks_out: dict[str, dict] = {}
    for task, items in rep.physics_items.items():
        d_errs = [e for it in items for e in it["design_errors"]]
        d_warns = [w for it in items for w in it["design_warns"]]
        l_errs = [e for it in items for e in it["layout_errors"]]
        l_warns = [w for it in items for w in it["layout_warns"]]
        tasks_out[task] = {
            "items": items,
            "design": {"errors": len(d_errs), "warns": len(d_warns), "text": format_physics_table(items, "design")},
            "layout": {"errors": len(l_errs), "warns": len(l_warns), "text": format_physics_table(items, "layout")},
        }
    payload = {
        "group": group,
        "updated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "has_usd": Usd is not None,
        "fingerprint": group_fingerprint(group),
        "tasks": tasks_out,
    }
    out = cache_path(group)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(out)
    return out


def load_audit_cache(group: str) -> dict | None:
    path = cache_path(group)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    data["stale"] = data.get("fingerprint") != group_fingerprint(group)
    return data


def check_asset(rep: Report, where: str, label: str, path: str, grasped: bool, has_shelf: bool,
                previews: set[str], seen: dict, usd_cache: dict) -> tuple[dict, dict | None]:
    d = asset_dir(path)
    usd = usd_file(d)
    first_time = path not in seen
    if first_time:
        seen[path] = where
    if not d.is_dir() or usd is None:
        if first_time:
            rep.add("ERROR", where, f"{label} = {path}:本机没有资产({d.relative_to(ROOT)}/object.usd[z]),先 ingest")
        return {}, None
    meta = read_meta(d)
    ext = extents(meta)
    mass = (meta.get("physics") or {}).get("mass")
    section = path.split("/", 1)[0]

    if first_time:
        size = "×".join(f"{v:.3f}" for v in ext) if ext else "?"
        info = f"{label} = {path}:bbox {size} m" + (f",质量 {mass:.3f} kg" if isinstance(mass, (int, float)) else "")
        rep.add("INFO", where, info)

    simready_original = bool(SIMREADY_ORIGINAL.fullmatch(path)) and not SIMREADY_VARIANT.search(path)
    if first_time and grasped:
        if not ext:
            rep.add("WARN", where, f"{label}:metadata 没有尺寸,算不了可夹宽度")
        else:
            width, thin = min(ext[0], ext[1]), min(ext)
            if width > MAX_WIDTH and simready_original:
                rep.add("ERROR", where, f"{label}:可夹宽度(水平短边){width * 100:.1f} cm > {MAX_WIDTH * 100:.0f} cm,"
                        "要按夹爪缩放(simready_assets.py --grasped);比例 < 0.6 或扁平要竖放的交给用户定")
            elif width > MAX_WIDTH:
                rep.add("WARN", where, f"{label}:水平短边 {width * 100:.1f} cm > {MAX_WIDTH * 100:.0f} cm(最薄 {thin * 100:.1f} cm);"
                        "官方资产 / 已定的变体,工具不改,确认抓法(夹沿、竖放)可行")
            elif has_shelf and width > SHELF_WIDTH:
                rep.add("WARN", where, f"{label}:宽 {width * 100:.1f} cm > {SHELF_WIDTH * 100:.1f} cm,会卡在面包架导轨里")

    if first_time and section == "Articulation" and not (meta.get("passive") or {}).get("functional") \
            and not (meta.get("active") or {}).get("functional") and "MANO" not in path:
        rep.add("WARN", where, f"{label}:没有 active / passive.functional 标注,tag 类判据不能用,判定要用几何盒 / 关节")

    if first_time and path not in previews:
        rep.no_preview.append(path)

    if first_time and section == "Fluid":
        others = sorted(p.name for p in (OBJ_ROOT / "Fluid").iterdir() if p.is_dir())
        rep.add("INFO", where, f"{label}:本机可用流体 {', '.join(others)}")

    if Usd is None or section not in ("Articulation", "Rigid"):
        return meta, None
    if path not in usd_cache:
        try:
            usd_cache[path] = usd_facts(usd)
        except Exception as exc:  # noqa: BLE001 -- 打不开就照实报
            usd_cache[path] = None
            rep.add("ERROR", where, f"{label}:USD 打不开({exc})")
            return meta, None
    facts = usd_cache[path]
    if facts is None or not first_time:
        return meta, facts
    if facts["sdf"]:
        msg = f"{label}:{len(facts['sdf'])} 个 SDF 碰撞体(如 {facts['sdf'][0]}),CPU 物理下会被丢掉"
        if path.split("/")[1].startswith("SimReady_"):
            rep.add("ERROR", where, msg + ",ext_link 应已改成 convex,要重新 link / 重建")
        else:
            rep.add("WARN", where, msg + ";官方资产,layout 时用 scene_check 看这部分有没有碰撞")
    if facts["colliders"] == 0:
        rep.add("ERROR", where, f"{label}:一个碰撞体都没有,放上桌会穿下去")
    if section == "Articulation" and "MANO" not in path:
        mj = main_joints(facts["joints"])
        if not mj:
            rep.add("ERROR", where, f"{label}:没有可动的主要关节(门 / 盖 / 抽屉),关节体用不了")
        for j in mj:
            unit = "m" if j["kind"] == "prismatic" else "°"
            horiz = j["kind"] == "revolute" and abs(j["axis"][2]) < 0.5 and not KNOB_RE.search(j["name"])
            note = ";水平轴(下翻 / 上掀),放桌面时开门角度会被桌面挡住(SimReady 烤箱最多 ~38°),layout 要实测" \
                if horiz else ""
            rep.add("WARN" if horiz else "INFO", where,
                    f"{label}:关节 {j['name']}({j['kind']},世界轴 {j['axis']},{j['lo']:g}..{j['hi']:g} {unit}){note}")
    return meta, facts


def check_group(group: str, only: list[str], extra_grasped: list[str]) -> Report:
    rep = Report()
    data = load_group(group)
    tasks = doc_tasks(data)
    names = [t for t in load_index().get(group, []) if t in tasks] or list(tasks)
    if only:
        names = [t for t in names if t in only]
    try:
        previews = {e["asset"] for e in json.loads(PREVIEW_INDEX.read_text(encoding="utf-8"))}
    except (OSError, ValueError, KeyError, TypeError):
        previews = set()
    if Usd is None:
        rep.add("WARN", group, "没有 pxr(先 source ext_assets/integrate/pxrenv.sh),关节 / 碰撞体 / 惯性 / 摩擦没查")

    label_paths: dict[str, dict[str, list[str]]] = {}
    seen: dict[str, str] = {}
    usd_cache: dict[str, dict | None] = {}
    for task in names:
        entry = tasks[task]
        if "same_as" in entry:
            rep.add("INFO", task, f"same_as {entry['same_as']},在归属组查")
            continue
        s1 = entry.get("S1") or {}
        grasped = grasped_labels(s1, extra_grasped)
        base_assets = (s1.get("S1.0-s") or {}).get("assets") or {}
        has_shelf = any("bread_shelf" in (p or "") for p in base_assets.values())
        yaml_phys_map = yaml_task_physics(task)
        layout_mass_map = eval_layout_masses(task)
        has_yaml = bool(yaml_phys_map)
        task_items: list[dict] = []
        if not grasped and (s1.get("S1.0-s") or {}).get("success"):
            rep.add("INFO", task, "success 里没有被抓物体,当作不抓取(按键 / 开关类)")
        elif not grasped:
            rep.add("WARN", task, "认不出被抓物体(success 还空、S1.5 没写 label),用 --grasped 指定才查可夹宽度")
        for variant, spec in s1.items():
            if not variant.startswith("S1.") or variant == "S1.0-m" or not isinstance(spec, dict):
                continue
            for label, path in (spec.get("assets") or {}).items():
                where = f"{task} {variant}"
                if not path:
                    rep.add("WARN" if variant != "S1.0-s" else "ERROR", where, f"{label}:路径还空着")
                    continue
                label_paths.setdefault(label, {}).setdefault(path, []).append(task)
                is_grasped = variant == "S1.0-s" and label in grasped
                meta, facts = check_asset(rep, where, label, path, is_grasped, has_shelf, previews, seen, usd_cache)
                section = path.split("/", 1)[0]
                if section in ("Rigid", "Articulation") and meta:
                    item = audit_object_physics(
                        task=task, variant=variant, label=label, path=path, section=section,
                        grasped=is_grasped, meta=meta, facts=facts,
                        yaml_phys=(yaml_phys_map.get(label) or {}).get("physics") if variant == "S1.0-s" else None,
                        layout_masses=layout_mass_map.get(label) if variant == "S1.0-s" else None,
                    )
                    if variant == "S1.0-s":
                        task_items.append(item)
                    errs = item["layout_errors"] if has_yaml else item["design_errors"]
                    warns = item["layout_warns"] if has_yaml else item["design_warns"]
                    for e in errs:
                        rep.add("ERROR", where, e)
                    for w in warns:
                        rep.add("WARN", where, w)
        rep.physics_items[task] = task_items
    if rep.no_preview:
        only_str = " ".join(rep.no_preview)
        rep.add("WARN", group, f"{len(rep.no_preview)} 个资产没有预览图,渲染后用 Read 看一眼长相 / 朝向:"
                "python ext_assets/asset_viewer/asset_preview_manifest.py data/asset_previews/manifest.json && "
                f"bash ext_assets/asset_viewer/asset_previews.sh data/asset_previews/manifest.json data/asset_previews/img --only {only_str}")
    for label, paths in label_paths.items():
        if len(paths) > 1:
            detail = ";".join(f"{p}({'、'.join(sorted(set(ts)))})" for p, ts in paths.items())
            rep.add("WARN", group, f"{label} 在组内用了 {len(paths)} 个模型:{detail}(一个物体只用一个模型)")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--group", help="要检查的组名")
    ap.add_argument("--all-groups", action="store_true", help="检查索引中所有已有设计文件的组")
    ap.add_argument("--task", nargs="*", default=[], help="只查这些任务")
    ap.add_argument("--grasped", nargs="*", default=[], help="额外当作被抓物体的 label(success 还没回填时)")
    ap.add_argument("--quiet", action="store_true", help="不打印 INFO")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    ap.add_argument("--write-cache", action="store_true", help="把物理审核结果写入 data/.cache/physics_audit/<group>.json(看板展示用)")
    ap.add_argument("--physics-table", action="store_true", help="按任务打印质量/惯性/摩擦审核表")
    args = ap.parse_args()

    if not args.group and not args.all_groups:
        ap.error("需要 --group 或 --all-groups")
    target_groups = [g for g in load_index() if (DESIGN_DIR / f"{g}.json").is_file()] if args.all_groups else [args.group]

    total_errors = 0
    for g in target_groups:
        rep = check_group(g, args.task if not args.all_groups else [], args.grasped)
        total_errors += rep.errors
        if args.write_cache and (not args.task or args.all_groups):
            write_audit_cache(g, rep)
        elif args.write_cache and args.task:
            # 局部查单个任务时，把该任务合并回已有缓存，不丢其他任务
            full_rep = check_group(g, [], args.grasped)
            write_audit_cache(g, full_rep)
        if args.json:
            print(json.dumps([{"level": lv, "where": w, "msg": m} for lv, w, m in rep.rows], ensure_ascii=False, indent=1))
        else:
            mark = {"ERROR": "✗", "WARN": "⚠", "INFO": "·"}
            for lv, where, msg in rep.rows:
                if args.quiet and lv == "INFO":
                    continue
                print(f"{mark[lv]} [{where}] {msg}")
            if args.physics_table:
                for task, items in rep.physics_items.items():
                    if items:
                        print(f"\n[{task}] 物理审核:")
                        print(format_physics_table(items, "layout"))
            n_warn = sum(1 for r in rep.rows if r[0] == "WARN")
            print(f"\n{g}:{rep.errors} ERROR,{n_warn} WARN" + ("" if Usd else "(没查 USD)"))
    return 1 if total_errors else 0


if __name__ == "__main__":
    sys.exit(main())
