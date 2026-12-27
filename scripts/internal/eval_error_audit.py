"""旧版评测把非 PhysX 异常写成了失败(``details`` 里带 ``error``、``success=False``):列出审计清单,只读不改。

2026-12-15 起评测遇到这类异常会暂停、不写结果(src/eval_client/eval_errors.py);这之前写进去的记录还在
``_result.json`` 里,算进了成功率,续评也不会补。这个脚本把它们逐条列出来,逐项确认后再决定怎么补评。

    python scripts/internal/eval_error_audit.py                 # 打印 markdown 清单
    python scripts/internal/eval_error_audit.py --since-days 7  # 只看近 7 天的运行(按 run_id 里的时间)
    python scripts/internal/eval_error_audit.py --out data/debug/eval_error_audit   # 另存 .md + .json
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timedelta
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.eval_client import eval_errors  # noqa: E402

RESULT_ROOT = ROOT / "eval_result"  # 新布局 eval_result/<S1|S3>/<task>/<variant>/<policy>/<config>/<seed_dir>/<run_id>
STAGES = ("S1", "S3")
DIR_RE = re.compile(r"^(\d+)_ckpt_name=(.+),action_type=([^,]+)(?:,variant=(.+))?$")
RUN_TIME_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2})")

# 不是纯服务故障、需要先定口径的错误(补评之前要先想清楚算成功 / 失败 / 排除)
NEEDS_DECISION = [
    (re.compile(r"instruction_blocked|content_review|Instruction rejected", re.I),
     "策略拒绝执行指令(安全过滤):PokeBot 适配器 2026-12-15 起把 instruction_blocked 也当拒答"
     "(原地不动、正常评完),补评这个布局即可"),
    (re.compile(r"must contain only finite", re.I),
     "服务端校验出非有限数值(观测或策略输出含 NaN/Inf):先查是仿真状态坏了还是模型输出坏了"),
]


def suggestion(error: str) -> str:
    for pattern, text in NEEDS_DECISION:
        if pattern.search(error):
            return text
    if eval_errors.classify_message(error) == eval_errors.SERVICE:
        return "服务 / 通信 / 资源异常:不算策略失败,修好服务后补评这个布局"
    return "归不了类:人工看日志判断"


def run_time(run_id: str) -> datetime | None:
    match = RUN_TIME_RE.match(run_id)
    return datetime.strptime(match.group(1), "%Y-%m-%d_%H-%M-%S") if match else None


def scan(since: datetime | None) -> list[dict]:
    rows = []
    for stage in STAGES:
        stage_dir = RESULT_ROOT / stage
        if not stage_dir.is_dir():
            continue
        for path in sorted(stage_dir.glob("*/*/*/*/*/*/_result.json")):
            task, variant, policy, _config, seed_dir, run_id = path.relative_to(stage_dir).parts[:6]
            match = DIR_RE.match(seed_dir)
            started = run_time(run_id)
            if since and started and started < since:
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            details = data.get("details") or {}
            items = details.items() if isinstance(details, dict) else enumerate(details)
            for index, record in items:
                if not isinstance(record, dict) or not record.get("error"):
                    continue
                error = str(record["error"])
                rows.append({
                    "task": task,
                    "policy": policy,
                    "variant": variant,
                    "ckpt": match.group(2) if match else seed_dir,
                    "run_id": run_id,
                    "index": int(index),
                    "layout_id": record.get("layout_id"),
                    "kind": eval_errors.classify_message(error),
                    "error": error,
                    "suggestion": suggestion(error),
                    "run_eval_time": data.get("eval_time"),
                    "run_success_rate": data.get("success_rate"),
                    "result": str(path.relative_to(ROOT)),
                })
    return rows


def first_line(text: str, width: int = 110) -> str:
    line = text.strip().splitlines()[0] if text.strip() else ""
    line = line.replace("|", "\\|")
    return line if len(line) <= width else line[: width - 1] + "…"


def to_markdown(rows: list[dict]) -> str:
    runs = {}
    for row in rows:
        runs.setdefault(row["result"], []).append(row)
    out = [f"# 评测异常记录审计清单({datetime.now():%Y-%m-%d %H:%M})", "",
           f"共 {len(rows)} 条、{len(runs)} 个运行。这些记录被旧版写成 `success=False` 并算进成功率;本清单只读,"
           "逐项确认后再决定补评方式(不要直接删改 `_result.json`)。", ""]
    out += ["## 按模型", "", "| 模型 | 条数 |", "|---|---:|"]
    out += [f"| {p} | {n} |" for p, n in Counter(r["policy"] for r in rows).most_common()]
    out += ["", "## 按建议", "", "| 建议 | 条数 |", "|---|---:|"]
    out += [f"| {s} | {n} |" for s, n in Counter(r["suggestion"] for r in rows).most_common()]
    out += ["", "## 按运行", "",
            "| 任务 | 模型 | 变体 | 运行 | 已评 | 显示成功率 | 异常条数 | 去掉异常后 |",
            "|---|---|---|---|---:|---:|---:|---|"]
    for result, items in runs.items():
        r0 = items[0]
        n = r0["run_eval_time"] or 0
        rate = r0["run_success_rate"]
        valid = n - len(items)
        fixed = f"{round((rate or 0) * n)}/{valid}" if valid > 0 else "0 条有效"
        rate_text = f"{rate * 100:.0f}%" if isinstance(rate, (int, float)) else "?"
        out.append(f"| {r0['task']} | {r0['policy']} | {r0['variant']} | `{r0['run_id']}` | {n} | {rate_text} | "
                   f"{len(items)} | {fixed} |")
    out += ["", "## 逐条", "", "| 任务 | 模型 | 变体 | 运行 | 序号 | 布局 | 错误 | 建议 |",
            "|---|---|---|---|---:|---:|---|---|"]
    for row in rows:
        out.append(f"| {row['task']} | {row['policy']} | {row['variant']} | `{row['run_id']}` | {row['index']} | "
                   f"{row['layout_id']} | {first_line(row['error'])} | {row['suggestion']} |")
    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--since-days", type=float, default=None, help="只看最近 N 天启动的运行")
    parser.add_argument("--out", type=Path, default=None, help="另存 audit.md + audit.json 到这个目录")
    args = parser.parse_args()
    since = datetime.now() - timedelta(days=args.since_days) if args.since_days else None
    rows = scan(since)
    text = to_markdown(rows)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "audit.md").write_text(text, encoding="utf-8")
        (args.out / "audit.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[eval_error_audit] {len(rows)} 条 → {args.out}/audit.md, audit.json")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
