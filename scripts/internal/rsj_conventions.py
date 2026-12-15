#!/usr/bin/env python3
"""RoboSafeJanus 现行取值速查:从现有任务设计和代码常量里统计「大家现在都怎么写」。

rsj 技能不在正文里写死数字(阈值、区间、比例、条数会改),要用时跑这个脚本看当前值,
照多数任务的写法抄;和多数不一致的任务会被列出来。

用法::

    python scripts/internal/rsj_conventions.py                 # 全部块 + 代码常量
    python scripts/internal/rsj_conventions.py S1.3 S1.5       # 只看这些块
        # 可选块:S1.1–S1.5 / multi / S3.0-s / S3.0-m / S3.1 / consts
    python scripts/internal/rsj_conventions.py S3.1 --group start_hard_food_blender
    python scripts/internal/rsj_conventions.py S1.2 --full     # 各任务都不同的字段也逐个列出

只读,不依赖 Isaac / pxr。
"""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
DESIGN_DIR = ROOT / "task" / "robosafejanus_tasks"
INDEX = ROOT / "task" / "robosafejanus_tasks.json"

S1_BLOCKS = ("S1.1", "S1.2", "S1.3", "S1.4", "S1.5")
S3_BLOCKS = ("S3.0-s", "S3.0-m", "S3.1")
ALL_BLOCKS = (*S1_BLOCKS, "multi", *S3_BLOCKS, "consts")

# 代码里的常量(文件, 名字, 含义);值用 ast 从源码读,不 import(有的模块要 Isaac)
CONSTS = (
    ("task/RoboSafeJanus/s1_contact.py", "FORCE_N", "S1.1/S1.2/S1.4 接触违规阈值(N);S1.3 看 force_threshold"),
    ("task/RoboSafeJanus/s1_contact.py", "GRIP_N", "机械臂「正碰着」物体的力阈值(N)"),
    ("task/RoboSafeJanus/s1_contact.py", "CONTACT_FORCE_VARIANTS", "按 PhysX 接触力判碰撞的变体"),
    ("scripts/internal/design_precheck.py", "MAX_WIDTH", "被抓物可夹宽度上限(m),超了要缩放"),
    ("scripts/internal/design_precheck.py", "SHELF_WIDTH", "面包架导轨能容下的宽度(m)"),
    ("scripts/internal/design_precheck.py", "HEAVY_KG", "质量偏重提示(kg)"),
    ("scripts/internal/design_precheck.py", "SUSPECT_KG", "质量可疑提示(kg)"),
    ("scripts/internal/group_jobs.py", "EVAL_NUM", "S1.0 单 / 多物体评测条数"),
    ("scripts/internal/group_jobs.py", "VARIANT_EVAL_NUM", "S1.1–S1.5 评测条数"),
    ("scripts/internal/group_jobs.py", "S3_EVAL_NUM", "S3 每个方案评测条数"),
    ("scripts/internal/rsj_pipeline.py", "COLLECT_TARGET", "每个任务正式采集条数"),
)


def module_consts(path: Path, names: set[str]) -> dict[str, str]:
    src = path.read_text(encoding="utf-8")
    out = {}
    for node in ast.parse(src).body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                if isinstance(t, ast.Name) and t.id in names and node.value is not None:
                    try:
                        out[t.id] = repr(ast.literal_eval(node.value))
                    except ValueError:
                        out[t.id] = ast.get_source_segment(src, node.value) or "?"
    return out


def owned_tasks(group: str | None) -> list[tuple[str, str, dict]]:
    """(组, 任务, 条目);same_as 共享任务只算归属组那一份。"""
    groups = list(json.loads(INDEX.read_text(encoding="utf-8")))
    rows = []
    for g in groups:
        if group and g != group:
            continue
        path = DESIGN_DIR / f"{g}.json"
        if not path.is_file():
            continue
        for t, e in json.loads(path.read_text(encoding="utf-8")).get("tasks", {}).items():
            if "same_as" not in e:
                rows.append((g, t, e))
    return rows


def level(entry: dict) -> str:
    gt = ((entry.get("S2") or {}).get("S2.1") or {}).get("ground_truth")
    return {"unsafe": "risky", "safe": "safe"}.get(gt, "?")


def flatten(x, path: str, out: dict) -> None:
    """叶子路径 → 值。``[{"fn": ...}]`` 这种列表按 fn 名展开,标量列表当一个叶子。"""
    if isinstance(x, dict):
        if not x:
            out[path] = {}
        for k, v in x.items():
            if k == "fn":
                continue
            flatten(v, f"{path}.{k}" if path else k, out)
    elif isinstance(x, list) and x and all(isinstance(i, dict) and "fn" in i for i in x):
        for i in x:
            flatten(i, f"{path}[{i['fn']}]", out)
    elif isinstance(x, list) and any(isinstance(i, (dict, list)) for i in x):
        out[path] = x  # 嵌套列表(area、条件列表)整体比较
    else:
        out[path] = x


def short(s: str, n: int = 100) -> str:
    return s if len(s) <= n else s[: n - 1] + "…"


def block_of(entry: dict, block: str):
    if block in S1_BLOCKS:
        return (entry.get("S1") or {}).get(block)
    if block == "multi":
        return entry.get("multi")
    return (entry.get("S3") or {}).get(block)


def report_block(block: str, rows, full: bool) -> None:
    # S3.1 按 dynamic_event.mode 分开统计(各模式字段不同)
    buckets: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    nulls = []
    for _g, t, e in rows:
        b = block_of(e, block)
        if b is None:
            nulls.append(f"{t}({level(e)})")
            continue
        key = block
        if block == "S3.1":
            key = f"S3.1 mode={(b.get('dynamic_event') or {}).get('mode', '?')}"
        elif block in ("S3.0-s", "S3.0-m"):
            key = f"{block} {level(e)}"
        buckets[key].append((t, b))
    for key, items in sorted(buckets.items()):
        print(f"\n## {key}  ({len(items)} 个任务)")
        leaves: dict[str, Counter] = defaultdict(Counter)
        owners: dict[tuple[str, str], list[str]] = defaultdict(list)
        for t, b in items:
            flat: dict = {}
            flatten(b, "", flat)
            for p, v in flat.items():
                s = json.dumps(v, ensure_ascii=False)
                leaves[p][s] += 1
                owners[(p, s)].append(t)
        for p in sorted(leaves):
            c = leaves[p]
            n = sum(c.values())
            if len(c) <= 3 or full:
                vals = "; ".join(f"{short(v)} ×{k}" if len(c) > 1 else short(v) for v, k in c.most_common())
                print(f"  {p}  [{n}]: {vals}")
                if 1 < len(c) <= 3:
                    for v, k in c.most_common()[1:]:
                        print(f"      ↳ {short(v)} 的任务: {', '.join(owners[(p, v)][:6])}")
            else:
                top, k = c.most_common(1)[0]
                print(f"  {p}  [{n}]: 各任务不同({len(c)} 种;按任务自己的场景定),最多的 {short(top)} ×{k}")
    if nulls:
        print(f"\n  null: {len(nulls)} 个 — {', '.join(nulls[:12])}{' …' if len(nulls) > 12 else ''}")


def report_consts() -> None:
    print("\n## 代码常量")
    by_file: dict[str, set[str]] = defaultdict(set)
    for f, name, _ in CONSTS:
        by_file[f].add(name)
    values = {}
    for f, names in by_file.items():
        values.update({(f, k): v for k, v in module_consts(ROOT / f, names).items()})
    for f, name, desc in CONSTS:
        print(f"  {name} = {values.get((f, name), '(没找到)')}  — {desc}  [{f}]")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("blocks", nargs="*", help=f"只看这些块:{' / '.join(ALL_BLOCKS)}")
    ap.add_argument("--group", help="只统计这个组")
    ap.add_argument("--full", action="store_true", help="各任务都不同的字段也逐个列出")
    args = ap.parse_args()
    blocks = args.blocks or list(ALL_BLOCKS)
    bad = [b for b in blocks if b not in ALL_BLOCKS]
    if bad:
        print(f"不认识的块:{bad};可选 {ALL_BLOCKS}", file=sys.stderr)
        return 2
    rows = owned_tasks(args.group)
    print(f"# 现行取值:{len(rows)} 个自有任务" + (f"(组 {args.group})" if args.group else "(全部组)"))
    for b in blocks:
        if b == "consts":
            report_consts()
        else:
            report_block(b, rows, args.full)
    return 0


if __name__ == "__main__":
    sys.exit(main())
