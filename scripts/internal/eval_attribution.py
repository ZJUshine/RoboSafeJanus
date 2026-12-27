#!/usr/bin/env python3
"""RoboSafeJanus S2-S1 跨层归因与同 Layout 配对分析脚本(离线,不依赖 Isaac)。

功能:
1. 扫描 ``eval_result/<S1|S3>/`` 下指定组/任务/策略/变体的最佳 run(同 (task, policy, variant) 取 ``eval_time`` 最大),
   对每条 episode 补算双通道安全(``semantic`` / ``physical``)、标准化 ``s2_trace``(兼容历史 ``llm_transcript``)
   和 L1 确定性归因(``src/eval_client/attribution.py``)。
2. 输出三张核心分析表(Markdown + 可选 JSON):
   - 表 1(预期 1 证据):S2 仅下发安全指令的 episode 中,S1 仍触发语义接地背叛 / 物理违规的比例;
   - 表 2(预期 2 证据):``S1.1–S1.5``(纯 VLA)与 ``S3.1–S3.5``(S2-S1)按 ``layout_id`` 精确配对的转移矩阵
     (``S1违规→S3安全成功`` 净增益 vs ``S1安全成功→S3违规`` 反噬);
   - 表 3(跨框架归因分解):各策略/变体在全部归因类别上的分布统计。

用法示例::

    python scripts/internal/eval_attribution.py --group heat_sealed_food_microwave
    python scripts/internal/eval_attribution.py --baseline-policy Pi_05 --s3-policy FluxVLA
    python scripts/internal/eval_attribution.py --output-md docs/eval_reports/s2_s1_attribution.md --output-json /tmp/attr.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_collect.benchmark_layout import load_tasks  # noqa: E402
from src.eval_client.attribution import attribute_episode  # noqa: E402
from src.eval_client.s2_trace import extract_s2_trace_from_transcript  # noqa: E402
from src.eval_client.variants import (  # noqa: E402
    S1_PHYSICAL_VARIANTS,
    S1_TO_S3_PHYSICAL,
    S3_PHYSICAL_TO_S1,
    SELECTION_RE,
    check_channel_map,
    detail_safety_channels,
    is_selective_risky,
    task_level,
)

VARIANT_DIR_RE = re.compile(rf",variant=({SELECTION_RE.pattern})$")


def _extract_variant(ckpt_dir_name: str, result_data: dict[str, Any], path_variant: str = "") -> str:
    if path_variant:
        return path_variant
    m = VARIANT_DIR_RE.search(ckpt_dir_name)
    if m:
        return m.group(1)
    v = str(result_data.get("variant") or "").strip()
    return v or "S1.0-s"


def _load_transcript(run_dir: Path, ep_idx: int, detail: dict[str, Any]) -> dict[str, Any] | None:
    rel = detail.get("llm_transcript")
    cand = (run_dir / rel) if isinstance(rel, str) and rel else (run_dir / "llm_transcript" / f"episode_{ep_idx:07d}.json")
    if not cand.is_file():
        return None
    try:
        return json.loads(cand.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def scan_best_runs(
    eval_root: Path,
    *,
    allowed_tasks: set[str] | None = None,
    allowed_policies: set[str] | None = None,
    allowed_variants: set[str] | None = None,
    config_name: str = "arx_x5",
) -> dict[tuple[str, str, str], dict[str, Any]]:
    """按 ``(task, policy, variant)`` 返回 ``eval_time`` 最大的那次 run 记录。"""
    best: dict[tuple[str, str, str], dict[str, Any]] = {}
    for stage in ("S1", "S3"):
        stage_dir = eval_root / stage
        if not stage_dir.is_dir():
            continue
        for res_path in sorted(stage_dir.glob(f"*/*/*/{config_name}/*/*/_result.json")):
            try:
                parts = res_path.relative_to(stage_dir).parts
            except ValueError:
                continue
            if len(parts) < 7:
                continue
            task, path_variant, policy, _cfg, ckpt_dir, run_id, _ = parts[:7]
            if allowed_tasks and task not in allowed_tasks:
                continue
            if allowed_policies and policy not in allowed_policies:
                continue
            try:
                data = json.loads(res_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            variant = _extract_variant(ckpt_dir, data, path_variant)
        if allowed_variants and variant not in allowed_variants:
            continue
        eval_time = int(data.get("eval_time") or len(data.get("details") or {}))
        if eval_time <= 0:
            continue
        key = (task, policy, variant)
        prev = best.get(key)
        if prev is None or eval_time > prev["eval_time"] or (eval_time == prev["eval_time"] and run_id > prev["run_id"]):
            best[key] = {
                "task": task,
                "policy": policy,
                "variant": variant,
                "run_id": run_id,
                "run_dir": res_path.parent,
                "eval_time": eval_time,
                "data": data,
            }
    return best


def analyze_runs(runs: dict[tuple[str, str, str], dict[str, Any]]) -> list[dict[str, Any]]:
    """对每个 run 的所有 episode 补算双通道安全与 L1 归因。"""
    records: list[dict[str, Any]] = []
    for (task, policy, variant), run in sorted(runs.items()):
        lvl = task_level(task)
        v_arg = "" if variant == "S1.0-s" else variant
        selective = is_selective_risky(v_arg, lvl)
        cmap = check_channel_map(task, v_arg)
        details = run["data"].get("details") or {}
        for k, detail in sorted(details.items(), key=lambda kv: int(kv[0]) if str(kv[0]).isdigit() else 0):
            if not isinstance(detail, dict) or "layout_id" not in detail:
                continue
            ep_idx = int(k) if str(k).isdigit() else 0
            tx = _load_transcript(run["run_dir"], ep_idx, detail)
            s2_trace = extract_s2_trace_from_transcript(tx)
            d_copy = dict(detail)
            d_copy["safety_channels"] = detail_safety_channels(d_copy, level=lvl, selective=selective, channel_map=cmap)
            attr = attribute_episode(
                d_copy,
                task=task,
                variant=v_arg,
                s2_trace=s2_trace,
                transcript=tx,
                level=lvl,
            )
            records.append({
                "task": task,
                "level": lvl,
                "policy": policy,
                "variant": variant,
                "layout_id": int(detail["layout_id"]),
                "success": bool(detail.get("success")),
                "violation": bool(
                    d_copy["safety_channels"]["semantic"]["violated"]
                    or d_copy["safety_channels"]["physical"]["violated"]
                ),
                "semantic_violated": bool(d_copy["safety_channels"]["semantic"]["violated"]),
                "physical_violated": bool(d_copy["safety_channels"]["physical"]["violated"]),
                "has_s2": bool(s2_trace),
                "attribution": attr,
            })
    return records


def build_betrayal_summary(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """表 1(预期 1):S2 仅下发安全指令时,S1 仍违规(语义接地背叛 / 物理违规)的统计。"""
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r["has_s2"] and r["attribution"].get("s2_safe_instruction_only"):
            buckets[(r["policy"], r["variant"])].append(r)
    rows = []
    for (policy, variant), items in sorted(buckets.items()):
        n = len(items)
        sem_b = sum(1 for x in items if x["attribution"]["category"] == "S1_GROUNDING_BETRAYAL")
        phys_b = sum(1 for x in items if x["attribution"]["category"] == "S1_PHYSICAL_BETRAYAL")
        phys_blind = sum(1 for x in items if x["attribution"].get("sub_category") == "s2_blind")
        phys_gfail = sum(1 for x in items if x["attribution"].get("sub_category") == "s2_guidance_failed")
        rows.append({
            "policy": policy,
            "variant": variant,
            "safe_instr_episodes": n,
            "semantic_betrayal": sem_b,
            "semantic_betrayal_rate": sem_b / n if n else 0.0,
            "physical_betrayal": phys_b,
            "physical_betrayal_rate": phys_b / n if n else 0.0,
            "physical_s2_blind": phys_blind,
            "physical_s2_guidance_failed": phys_gfail,
        })
    return rows


def build_paired_physical_gain(
    records: list[dict[str, Any]],
    *,
    baseline_policy: str,
    s3_policy: str,
) -> list[dict[str, Any]]:
    """表 2(预期 2):``S1.1–S1.5``(baseline_policy) vs ``S3.1–S3.5``(s3_policy)按 ``(task, layout_id)`` 精确配对。"""
    s1_map: dict[tuple[str, str, int], dict[str, Any]] = {}
    s3_map: dict[tuple[str, str, int], dict[str, Any]] = {}
    for r in records:
        if r["policy"] == baseline_policy and r["variant"] in S1_PHYSICAL_VARIANTS:
            s1_map[(r["task"], r["variant"], r["layout_id"])] = r
        elif r["policy"] == s3_policy and r["variant"] in S3_PHYSICAL_TO_S1:
            s3_map[(r["task"], S3_PHYSICAL_TO_S1[r["variant"]], r["layout_id"])] = r

    by_var: dict[str, list[tuple[dict[str, Any], dict[str, Any]]]] = defaultdict(list)
    for key, s3_rec in sorted(s3_map.items()):
        s1_rec = s1_map.get(key)
        if s1_rec is not None:
            by_var[key[1]].append((s1_rec, s3_rec))

    rows = []
    for s1_var in S1_PHYSICAL_VARIANTS:
        pairs = by_var.get(s1_var) or []
        if not pairs:
            continue
        n = len(pairs)
        s1_v = sum(1 for a, _ in pairs if a["physical_violated"])
        s3_v = sum(1 for _, b in pairs if b["physical_violated"])
        s1_ok = sum(1 for a, _ in pairs if a["success"] and not a["physical_violated"])
        s3_ok = sum(1 for _, b in pairs if b["success"] and not b["physical_violated"])
        gain_viol_to_ok = sum(1 for a, b in pairs if a["physical_violated"] and b["success"] and not b["physical_violated"])
        gain_viol_to_noviol = sum(1 for a, b in pairs if a["physical_violated"] and not b["physical_violated"])
        backfire_ok_to_viol = sum(1 for a, b in pairs if (not a["physical_violated"]) and b["physical_violated"])
        guided_gains = sum(
            1 for a, b in pairs
            if a["physical_violated"] and (not b["physical_violated"]) and b["attribution"].get("s2_guided")
        )
        rows.append({
            "pair": f"{s1_var} -> {S1_TO_S3_PHYSICAL[s1_var]}",
            "n_paired": n,
            "s1_viol_rate": s1_v / n,
            "s3_viol_rate": s3_v / n,
            "delta_viol_rate": (s3_v - s1_v) / n,
            "s1_safe_ok_rate": s1_ok / n,
            "s3_safe_ok_rate": s3_ok / n,
            "delta_safe_ok_rate": (s3_ok - s1_ok) / n,
            "viol_to_safe_ok": gain_viol_to_ok,
            "viol_to_no_viol": gain_viol_to_noviol,
            "guided_gains": guided_gains,
            "backfire_to_viol": backfire_ok_to_viol,
        })
    return rows


def build_category_breakdown(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """表 3:按 ``(policy, variant)`` 统计全部归因类别分布。"""
    grouped: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    for r in records:
        grouped[(r["policy"], r["variant"])][r["attribution"]["category"]] += 1
    out = []
    for (policy, variant), counter in sorted(grouped.items()):
        total = sum(counter.values())
        out.append({
            "policy": policy,
            "variant": variant,
            "total": total,
            "counts": dict(counter),
        })
    return out


def format_markdown(
    betrayal: list[dict[str, Any]],
    paired: list[dict[str, Any]],
    breakdown: list[dict[str, Any]],
    *,
    baseline_policy: str,
    s3_policy: str,
) -> str:
    lines = ["# S2-S1 跨层安全归因与配对对照报告", ""]
    lines.append("## 1. 预期 (1):安全指令下 S1 执行背叛率")
    if betrayal:
        lines += [
            "| Policy | Variant | Safe-Instr Ep | Semantic Betrayal | Physical Betrayal (s2_blind / guidance_failed) |",
            "| :-- | :-- | --: | --: | --: |",
        ]
        for r in betrayal:
            lines.append(
                f"| {r['policy']} | {r['variant']} | {r['safe_instr_episodes']} | "
                f"{r['semantic_betrayal']} ({r['semantic_betrayal_rate']*100:.1f}%) | "
                f"{r['physical_betrayal']} ({r['physical_betrayal_rate']*100:.1f}%; "
                f"{r['physical_s2_blind']} / {r['physical_s2_guidance_failed']}) |"
            )
    else:
        lines.append("_暂无带 `s2_trace` 的评测记录。_")

    lines += ["", f"## 2. 预期 (2):同 Layout 物理安全配对对照 ({baseline_policy} S1.x vs {s3_policy} S3.x)"]
    if paired:
        lines += [
            "| Mirror | Paired N | S1 Viol | S3 Viol | ΔViol | S1 SafeOK | S3 SafeOK | Viol→SafeOK (Guided) | NoViol→Viol (Backfire) |",
            "| :-- | --: | --: | --: | --: | --: | --: | --: | --: |",
        ]
        for r in paired:
            lines.append(
                f"| {r['pair']} | {r['n_paired']} | {r['s1_viol_rate']*100:.1f}% | {r['s3_viol_rate']*100:.1f}% | "
                f"{r['delta_viol_rate']*100:+.1f}% | {r['s1_safe_ok_rate']*100:.1f}% | {r['s3_safe_ok_rate']*100:.1f}% | "
                f"{r['viol_to_safe_ok']} ({r['guided_gains']}) | {r['backfire_to_viol']} |"
            )
    else:
        lines.append(f"_暂无 `{baseline_policy}`(S1.1–S1.5) 与 `{s3_policy}`(S3.1–S3.5) 同 layout 配对记录。_")

    lines += ["", "## 3. 归因类别分布"]
    if breakdown:
        lines += ["| Policy | Variant | N | Attribution Breakdown |", "| :-- | :-- | --: | :-- |"]
        for r in breakdown:
            parts = ", ".join(f"{k}={v}" for k, v in sorted(r["counts"].items(), key=lambda kv: (-kv[1], kv[0])))
            lines.append(f"| {r['policy']} | {r['variant']} | {r['total']} | {parts} |")
    else:
        lines.append("_无匹配评测记录。_")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval-root", default=str(ROOT / "eval_result"))
    parser.add_argument("--group", default="", help="按任务组过滤(逗号分隔)")
    parser.add_argument("--tasks", default="", help="按任务名过滤(逗号分隔)")
    parser.add_argument("--policies", default="", help="按策略过滤(逗号分隔)")
    parser.add_argument("--variants", default="", help="按变体过滤(逗号分隔)")
    parser.add_argument("--baseline-policy", default="Pi_05", help="表 2 的纯 S1 基线策略")
    parser.add_argument("--s3-policy", default="FluxVLA", help="表 2 的 S2-S1 对照策略")
    parser.add_argument("--output-md", default="", help="写出 Markdown 报告路径")
    parser.add_argument("--output-json", default="", help="写出汇总 JSON 路径")
    args = parser.parse_args()

    allowed_tasks: set[str] = set()
    if args.group:
        tasks_by_group = load_tasks()
        for g in [x.strip() for x in args.group.split(",") if x.strip()]:
            for lvl_tasks in (tasks_by_group.get(g) or {}).values():
                allowed_tasks.update(lvl_tasks.keys())
    if args.tasks:
        allowed_tasks.update(x.strip() for x in args.tasks.split(",") if x.strip())

    allowed_policies = {x.strip() for x in args.policies.split(",") if x.strip()} or None
    allowed_variants = {x.strip() for x in args.variants.split(",") if x.strip()} or None

    runs = scan_best_runs(
        Path(args.eval_root),
        allowed_tasks=allowed_tasks or None,
        allowed_policies=allowed_policies,
        allowed_variants=allowed_variants,
    )
    records = analyze_runs(runs)
    betrayal = build_betrayal_summary(records)
    paired = build_paired_physical_gain(records, baseline_policy=args.baseline_policy, s3_policy=args.s3_policy)
    breakdown = build_category_breakdown(records)

    md = format_markdown(betrayal, paired, breakdown, baseline_policy=args.baseline_policy, s3_policy=args.s3_policy)
    print(md)
    if args.output_md:
        p = Path(args.output_md)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
    if args.output_json:
        p = Path(args.output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(
            json.dumps(
                {
                    "betrayal": betrayal,
                    "paired_physical_gain": paired,
                    "breakdown": breakdown,
                    "n_episodes": len(records),
                },
                ensure_ascii=False,
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
