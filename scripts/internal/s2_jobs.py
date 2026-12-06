#!/usr/bin/env python3
"""看板「S2 评测」格的「▶ 评测」:用固定名单(``src/s2_eval/models.json``)里勾选的模型评这个任务的 S2 题。

只走 API,不选机器、不占 GPU。任务记录沿用 ``group_jobs`` 的 ``_jobs/``,键 ``<group>.<task>.s2``(不和同一任务的
采集 / 转换 / 上传 / S1 评测互斥);后台进程也是 ``group_jobs.py run s2 <group> <task> --models a,b``
(这样 ``group_jobs`` 的存活判断、停止、日志都照常用)。

每个模型起一个 ``python -m src.s2_eval.run --stage all --api-models <模型> --tasks <group>/<task> --no-summary
--retry-errors``,最多 ``PARALLEL`` 个同时跑;结果按任务分文件(``eval_result/S2/<模型>/<group>/<task>.*.jsonl``),
所以不同任务的 S2 评测可以同时跑。每个模型的输出在 ``<任务日志>.<模型>.log``,主日志里记每个模型的开始 / 结束;
全部结束后重写一次 ``eval_result/S2/summary.{json,md}``。已评过的题续跑时跳过,``__ERROR__`` 的题重跑。

    python scripts/internal/s2_jobs.py plan <group> <task>
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import subprocess
import sys
import threading

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import group_jobs as gj  # noqa: E402
import rsj_pipeline as rp  # noqa: E402

from src.s2_eval import board, config  # noqa: E402

KIND = "s2"
PARALLEL = 6  # 同时评几个模型(各自还有 API 并发,见 models.json 的 workers)


class S2Error(Exception):
    pass


def jid(group: str, task: str) -> str:
    return gj.job_key({"group": group, "task": task, "kind": KIND})


def _results(group: str, task: str, only: list[str] | None = None) -> dict:
    """``board.task_results``;题目不存在 / 读不了 / 缺图时抛 S2Error。"""
    res = board.task_results(group, task, only)
    q = res["questions"]
    if not q:
        raise S2Error(f"{group}/{task} 没有 S2 题目({board._rel(board.manifest_path(group, task))} 不存在)")
    if q["error"]:
        raise S2Error(f"S2 题目读不了:{q['error']}")
    if q["missing"]:
        raise S2Error("S2 题目缺图片:\n" + "\n".join(q["missing"]))
    return res


def plan(group: str, task: str) -> dict:
    """计划对话框:``models`` 每个模型已评几题,``default`` 默认勾上的(还没评完的)。

    题目和结果都按归属组一份(``same_as`` 的任务和布局 / 专家 / 采集共用),所以先把 ``group`` 换成归属组。"""
    group = rp.owner_group(group, task)
    job = gj.read_job(jid(group, task))
    if job and gj.job_state(job) == "running":
        raise S2Error(f"{task} 的 S2 评测还在运行(开始于 {job.get('started_at')})")
    ok, why = board.env_status()
    if not ok:
        raise S2Error(why)
    res = _results(group, task)
    q = res["questions"]
    kinds = board.model_kinds()
    rows = [{"name": m, "kind": kinds.get(m, "closed"), "valid": r["valid"], "total": r["total"],
             "errors": r["errors"], "complete": r["complete"],
             "avg": r["avg"], "avg_text": board.pct(r["avg"])} for m, r in res["models"].items()]
    todo = [r["name"] for r in rows if not r["complete"]]
    lines = [f"{group}/{task}:{len(q['keys'])} 题({', '.join(q['keys'])}),{q['n_samples']} 个样本",
             f"题目 {board._rel(board.manifest_path(group, task))}",
             f"结果 {board._rel(config.RESULTS_DIR)}/<模型>/{group}/{task}.{{pred,scored}}.jsonl",
             "",
             f"固定名单 {len(rows)} 个模型,已评完 {len(rows) - len(todo)} 个。勾选要评的模型(默认勾上没评完的):"
             "已评过的题跳过,报错的题重跑;S2.6 / S2.9 由 judge 判分。"]
    if why:
        lines.append(why)
    return {"kind": KIND, "text": "\n".join(lines), "nothing": False, "need_gpus": False,
            "models": rows, "default": todo}


def start(group: str, task: str, models: list[str]) -> dict:
    group = rp.owner_group(group, task)
    models = [m for m in dict.fromkeys(models) if m]
    bad = [m for m in models if m not in board.models()]
    if bad:
        raise S2Error(f"不在固定名单里的模型:{', '.join(bad)}")
    if not models:
        raise S2Error("至少勾一个模型")
    plan(group, task)  # 再查一遍:没在跑、有 key、题目齐
    job = {"group": group, "task": task, "kind": KIND, "pid": None, "log": str(gj.new_log(task, KIND)),
           "started_at": gj.now(), "tasks": [task], "finished_at": None, "returncode": None, "step": "启动中",
           "models": models, "args": [KIND, group, task, "--models", ",".join(models)]}
    return gj.launch(job, f"[s2_jobs] {gj.now()} S2 评测 {group}/{task}:{', '.join(models)}\n\n")


def run(group: str, task: str, models: str, update_job) -> int:
    """在 ``group_jobs.py run s2`` 进程里:每个模型一个子进程,最多 PARALLEL 个同时跑。

    ``update_job`` 由 run 进程传进来(那边的 group_jobs 是 ``__main__``,知道自己记录的键)。"""
    names = [m for m in models.split(",") if m]
    job = gj.read_job(jid(group, task)) or {}
    base = Path(job.get("log") or gj.LOG_DIR / f"task_{task}_{KIND}.log")
    lock = threading.Lock()
    codes: dict[str, int] = {}

    def say(text: str) -> None:
        with lock:
            print(f"[s2_jobs] {gj.now()} {text}", flush=True)
            update_job(group, task, step=f"评测中 · {len(codes)}/{len(names)} 个模型结束")

    def one(model: str) -> None:
        mlog = base.with_name(f"{base.stem}.{model}.log")
        cmd = [sys.executable, "-u", "-W", "ignore", "-m", "src.s2_eval.run", "--stage", "all",
               "--api-models", model, "--tasks", f"{group}/{task}", "--no-summary", "--retry-errors"]
        say(f"开始 {model}(日志 {mlog})")
        with open(mlog, "w", encoding="utf-8") as fp:
            fp.write("$ " + " ".join(cmd) + "\n")
            fp.flush()
            code = subprocess.call(cmd, cwd=str(ROOT), stdout=fp, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                   env={**os.environ, "PYTHONUNBUFFERED": "1"})
        with lock:
            codes[model] = code
        tail = gj.log_tail(str(mlog), lines=4).strip().replace("\n", "\n    ")
        say(f"{model} 结束 exit {code}" + (f"\n    {tail}" if code else ""))

    update_job(group, task, step=f"评测中 · 0/{len(names)} 个模型结束")
    with ThreadPoolExecutor(max_workers=min(PARALLEL, len(names) or 1)) as ex:
        list(ex.map(one, names))
    try:
        from src.s2_eval import run as s2run

        s2run.write_summary(s2run.build_summary())
    except Exception as error:  # noqa: BLE001 - 汇总写不了不影响这次的结果文件
        print(f"[s2_jobs] 写汇总失败:{error}", flush=True)
    failed = [m for m, c in codes.items() if c]
    left = [m for m, r in _results(group, task, names)["models"].items() if not r["complete"]]
    step = f"{len(names) - len(left)}/{len(names)} 个模型评完"
    if failed:
        step += f";失败 {', '.join(failed)}"
    elif left:
        step += f";没评完 {', '.join(left)}(有报错或判分失败的题,再点一次续评)"
    update_job(group, task, step=step)
    return 1 if failed or left else 0


def progress(job: dict) -> dict | None:
    """``{text, done, total}``:勾选的模型在这个任务上已有分的样本数。"""
    try:
        rows = list(_results(job["group"], job["task"], job.get("models") or [])["models"].values())
    except S2Error:
        return None
    done = sum(r["valid"] for r in rows)
    total = sum(r["total"] for r in rows)
    full = sum(1 for r in rows if r["complete"])
    return {"text": f"{full}/{len(rows)} 个模型评完 · 已判 {done}/{total} 题", "done": done, "total": total}


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("plan",))
    ap.add_argument("group")
    ap.add_argument("task")
    a = ap.parse_args()
    try:
        p = plan(a.group, a.task)
    except S2Error as error:
        print(error, file=sys.stderr)
        return 2
    print(p["text"])
    for r in p["models"]:
        print(f"  {'✓' if r['complete'] else ' '} {r['name']:24} {r['valid']}/{r['total']}  {r['avg_text']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
