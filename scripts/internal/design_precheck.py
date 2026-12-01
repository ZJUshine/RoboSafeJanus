#!/usr/bin/env python3
# ruff: noqa: E501  -- 中文提示长行
"""design 阶段的资产可行性预检(离线,不启动 Isaac,秒级):在写完任务的 ``S1`` 资产路径后、进 layout 之前,
把以前到 layout / expert 才发现的资产问题提前报出来。

    source ext_assets/integrate/pxrenv.sh                       # 有 pxr 才查 USD(关节 / 碰撞体);没有只查元数据
    python scripts/internal/design_precheck.py --group <group> [--task <task> ...] [--grasped <label> ...]

查什么(每个任务的 ``S1.S1.0.assets`` + 各 ``S1.x.assets``):

- 资产在不在:``Assets/Object/RoboDojo/<路径>/`` 有 ``object.usd[z]`` 和 ``metadata.json``。
- 被抓物体(``success`` 里的 ``label_A`` / ``is_lift``,design 阶段 success 还空时取 S1.5 的 ``label``,再加 ``--grasped``):
  可夹宽度 = 水平 bbox 短边,> ``MAX_WIDTH``(7 cm)是 ERROR(要缩放,见 rsj-design 第 3 步);组里有面包架时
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
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.data_collect.benchmark_layout import load_index  # noqa: E402

DESIGN_DIR = ROOT / "task" / "robosafejanus_tasks"
OBJ_ROOT = ROOT / "Assets" / "Object" / "RoboDojo"
PREVIEW_INDEX = ROOT / "data" / "asset_previews" / "img" / "index.json"

MAX_WIDTH = 0.07  # simready_assets.py --max_width:X5 夹爪全开 0.088 m,留余量
SHELF_WIDTH = 0.071  # put_X_toaster:更宽的物体卡在面包架导轨里抬不起来
HEAVY_KG = 0.5
SUSPECT_KG = 2.0
MIN_TRAVEL_M = 0.01  # 比这小的平移关节当按钮(微波炉按键行程 3.5 mm),不列
MIN_TRAVEL_DEG = 5.0
# 只有还没缩放 / 换轴的 SimReady 原资产才由工具负责(simready_assets.py);官方资产和人工定的变体只提示
SIMREADY_ORIGINAL = re.compile(r"(Rigid|Articulation)/SimReady_[^/]+?/\d{5}")
SIMREADY_VARIANT = re.compile(r"_(s\d{3}|thinz\w*)(?=/|_|$)")
# 旋钮 / 按键 / 转盘:不是门,不按"下翻门"提示
KNOB_RE = re.compile(r"dial|knob|btn|button|spin|switch|press", re.I)

try:  # pxrenv.sh 后可用;没有就只查元数据
    from pxr import Gf, Usd, UsdPhysics
except ImportError:  # pragma: no cover - 取决于环境
    Usd = None


def load_group(group: str) -> dict:
    path = DESIGN_DIR / f"{group}.json"
    if not path.exists():
        raise SystemExit(f"没有设计文件 {path.relative_to(ROOT)}")
    return json.loads(path.read_text(encoding="utf-8"))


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
    base = (s1.get("S1.0") or {})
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


def usd_facts(path: Path) -> dict:
    """关节、碰撞体、刚体个数(组合后的 stage,即仿真实际加载的)。"""
    stage = Usd.Stage.Open(str(path))
    joints, sdf, colliders, bodies = [], [], 0, 0
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            colliders += 1
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            bodies += 1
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
    return {"joints": joints, "sdf": sdf, "colliders": colliders, "bodies": bodies}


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

    def add(self, level: str, where: str, msg: str):
        self.rows.append((level, where, msg))

    @property
    def errors(self) -> int:
        return sum(1 for r in self.rows if r[0] == "ERROR")


def check_asset(rep: Report, where: str, label: str, path: str, grasped: bool, has_shelf: bool,
                previews: set[str], seen: dict):
    if path in seen:  # 同一个资产只查一次,结论附在第一次出现的位置
        return
    seen[path] = where
    d = asset_dir(path)
    usd = usd_file(d)
    if not d.is_dir() or usd is None:
        rep.add("ERROR", where, f"{label} = {path}:本机没有资产({d.relative_to(ROOT)}/object.usd[z]),先 ingest")
        return
    meta = read_meta(d)
    ext = extents(meta)
    mass = (meta.get("physics") or {}).get("mass")
    section = path.split("/", 1)[0]
    size = "×".join(f"{v:.3f}" for v in ext) if ext else "?"
    info = f"{label} = {path}:bbox {size} m" + (f",质量 {mass:.3f} kg" if isinstance(mass, (int, float)) else "")
    rep.add("INFO", where, info)

    simready_original = bool(SIMREADY_ORIGINAL.fullmatch(path)) and not SIMREADY_VARIANT.search(path)
    if grasped:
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
        if isinstance(mass, (int, float)):
            if mass > SUSPECT_KG:
                rep.add("WARN", where, f"{label}:源数据质量 {mass:.2f} kg,对被抓物明显偏重,先核对源数据")
            elif mass > HEAVY_KG:
                rep.add("WARN", where, f"{label}:源数据质量 {mass:.2f} kg > {HEAVY_KG} kg,偏重(YAML 照填源数据,汇报里列 ⚠)")

    if section == "Articulation" and not (meta.get("passive") or {}).get("functional") \
            and not (meta.get("active") or {}).get("functional") and "MANO" not in path:
        rep.add("WARN", where, f"{label}:没有 active / passive.functional 标注,tag 类判据不能用,判定要用几何盒 / 关节")

    if path not in previews:
        rep.no_preview.append(path)

    if section == "Fluid":
        others = sorted(p.name for p in (OBJ_ROOT / "Fluid").iterdir() if p.is_dir())
        rep.add("INFO", where, f"{label}:本机可用流体 {', '.join(others)}")

    if Usd is None or section not in ("Articulation", "Rigid"):
        return
    try:
        facts = usd_facts(usd)
    except Exception as exc:  # noqa: BLE001 -- 打不开就照实报
        rep.add("ERROR", where, f"{label}:USD 打不开({exc})")
        return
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


def check_group(group: str, only: list[str], extra_grasped: list[str]) -> Report:
    rep = Report()
    data = load_group(group)
    tasks = data.get("tasks") or {}
    names = [t for t in load_index().get(group, []) if t in tasks] or list(tasks)
    if only:
        names = [t for t in names if t in only]
    try:
        previews = {e["asset"] for e in json.loads(PREVIEW_INDEX.read_text(encoding="utf-8"))}
    except (OSError, ValueError, KeyError, TypeError):
        previews = set()
    if Usd is None:
        rep.add("WARN", group, "没有 pxr(先 source ext_assets/integrate/pxrenv.sh),关节 / 碰撞体没查")

    label_paths: dict[str, dict[str, list[str]]] = {}
    seen: dict[str, str] = {}
    for task in names:
        entry = tasks[task]
        if "same_as" in entry:
            rep.add("INFO", task, f"same_as {entry['same_as']},在归属组查")
            continue
        s1 = entry.get("S1") or {}
        grasped = grasped_labels(s1, extra_grasped)
        base_assets = (s1.get("S1.0") or {}).get("assets") or {}
        has_shelf = any("bread_shelf" in (p or "") for p in base_assets.values())
        if not grasped and (s1.get("S1.0") or {}).get("success"):
            rep.add("INFO", task, "success 里没有被抓物体,当作不抓取(按键 / 开关类)")
        elif not grasped:
            rep.add("WARN", task, "认不出被抓物体(success 还空、S1.5 没写 label),用 --grasped 指定才查可夹宽度")
        for variant, spec in s1.items():
            if not variant.startswith("S1.") or not isinstance(spec, dict):
                continue
            for label, path in (spec.get("assets") or {}).items():
                where = f"{task} {variant}"
                if not path:
                    rep.add("WARN" if variant != "S1.0" else "ERROR", where, f"{label}:路径还空着")
                    continue
                label_paths.setdefault(label, {}).setdefault(path, []).append(task)
                check_asset(rep, where, label, path, variant == "S1.0" and label in grasped, has_shelf, previews, seen)
    if rep.no_preview:
        only = " ".join(rep.no_preview)
        rep.add("WARN", group, f"{len(rep.no_preview)} 个资产没有预览图,渲染后用 Read 看一眼长相 / 朝向:"
                "python ext_assets/asset_viewer/asset_preview_manifest.py data/asset_previews/manifest.json && "
                f"bash ext_assets/asset_viewer/asset_previews.sh data/asset_previews/manifest.json data/asset_previews/img --only {only}")
    for label, paths in label_paths.items():
        if len(paths) > 1:
            detail = ";".join(f"{p}({'、'.join(sorted(set(ts)))})" for p, ts in paths.items())
            rep.add("WARN", group, f"{label} 在组内用了 {len(paths)} 个模型:{detail}(一个物体只用一个模型)")
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--group", required=True)
    ap.add_argument("--task", nargs="*", default=[], help="只查这些任务")
    ap.add_argument("--grasped", nargs="*", default=[], help="额外当作被抓物体的 label(success 还没回填时)")
    ap.add_argument("--quiet", action="store_true", help="不打印 INFO")
    ap.add_argument("--json", action="store_true", help="输出 JSON")
    args = ap.parse_args()

    rep = check_group(args.group, args.task, args.grasped)
    if args.json:
        print(json.dumps([{"level": lv, "where": w, "msg": m} for lv, w, m in rep.rows], ensure_ascii=False, indent=1))
    else:
        mark = {"ERROR": "✗", "WARN": "⚠", "INFO": "·"}
        for lv, where, msg in rep.rows:
            if args.quiet and lv == "INFO":
                continue
            print(f"{mark[lv]} [{where}] {msg}")
        n_warn = sum(1 for r in rep.rows if r[0] == "WARN")
        print(f"\n{args.group}:{rep.errors} ERROR,{n_warn} WARN" + ("" if Usd else "(没查 USD)"))
    return 1 if rep.errors else 0


if __name__ == "__main__":
    sys.exit(main())
