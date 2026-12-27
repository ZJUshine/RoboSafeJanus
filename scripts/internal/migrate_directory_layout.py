#!/usr/bin/env python3
"""一次性目录重构：把旧布局迁移到 ``utils/rsj_paths.py`` 规定的 overview / S1 / S2 / S3 分层结构。

迁移内容（默认 ``--dry-run`` 只打印计划，``--apply`` 才真正移动）::

    task/robosafejanus_tasks.json      -> task/overview/robosafejanus_tasks.json
    task/robosafejanus_assets.json     -> task/overview/robosafejanus_assets.json
    task/Task_Design.md                -> task/overview/Task_Design.md
    task/robosafejanus_tasks/*.json    -> task/overview/design/*.json
    task/robosafejanus_s2/             -> task/s2/
    (新建 task/s1/、task/s3/ 占位)

    eval_result/RoboSafeJanus/<task>/<policy>/<config>/<seed>_ckpt_name=...,action_type=...[,variant=X]/...
        -> eval_result/<S1|S3>/<task>/<variant>/<policy>/<config>/<seed>_ckpt_name=...,action_type=.../...
    (无 variant → S1.0-s；S1.0-multi → S1.0-m；S3.0 → S3.0-s；新建 eval_result/overview/)

    eval_result/S2/<model>/<group>/<task>.{pred,scored}.jsonl
        -> eval_result/S2/<task>/<model>/<task>.{pred,scored}.jsonl

    eval_logs/<task>[_<variant>]_<policy>_p<gpu>_<ts>.log
        -> eval_logs/<S1|S3|S2>/<task>/<variant>/<policy>_p<gpu>_<ts>.log
    eval_logs/_server_*.log -> eval_logs/overview/

    Assets/Eval_Layout/RoboSafeJanus/<config>/<seed>/<task>__<variant>_<i>.json
        -> Assets/Eval_Layout/RoboSafeJanus/<config>/<stage>/<variant>/<seed>/<task>_<i>.json
    (无 __variant → S1/S1.0-s；S3.0-m / S3.1–S3.5 落到源 S1 变体目录)

    data/.cache/jobs/download_model_* | sync_wandb_*  -> data/.cache/jobs/models/
    data/.cache/jobs/task_* | orchestrator_*          -> data/.cache/jobs/pipeline/
    (锁文件留在根；data/pipeline/_jobs/*.json 里的 log 路径同步改写)

幂等：源不存在而目标已存在时跳过；目标已存在且内容不同时记为冲突、不覆盖。迁移后可重复执行。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import shutil
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from utils import rsj_paths  # noqa: E402

TEXT_SUFFIXES = {".json", ".md", ".yml", ".yaml", ".txt"}
TASK_PATH_REWRITES = (
    ("task/robosafejanus_tasks.json", "task/overview/robosafejanus_tasks.json"),
    ("task/robosafejanus_assets.json", "task/overview/robosafejanus_assets.json"),
    ("task/Task_Design.md", "task/overview/Task_Design.md"),
    ("task/robosafejanus_tasks/", "task/overview/design/"),
    ("task/robosafejanus_s2/", "task/s2/"),
    ("task/robosafejanus_s2", "task/s2"),
)
LOG_VARIANT_RE = re.compile(r"^(S1\.0-multi|S1\.0-m|S1\.[1-5]|S3\.0-s|S3\.0-m|S3\.[1-6]|S2-[0-9]+(?:\.[0-9]+)?)_")
S2_RESULT_RE = re.compile(r"^(?P<task>.+)\.(?P<kind>pred|scored)\.jsonl$")
LAYOUT_RE = re.compile(r"^(?P<task>.+?)(?:__(?P<variant>[^_]+(?:_[^_]+)*))?_(?P<idx>\d+)\.json$")


class Plan:
    def __init__(self, root: Path, apply: bool) -> None:
        self.root = root
        self.apply = apply
        self.moves: list[tuple[Path, Path, str]] = []
        self.mkdirs: list[Path] = []
        self.conflicts: list[tuple[Path, Path, str]] = []
        self.warnings: list[str] = []
        self.rewrites: list[tuple[Path, int]] = []

    def mkdir(self, path: Path) -> None:
        if path.is_dir():
            return
        self.mkdirs.append(path)
        if self.apply:
            path.mkdir(parents=True, exist_ok=True)

    def move(self, src: Path, dst: Path, kind: str) -> None:
        if not src.exists() and dst.exists():
            return  # 已迁移
        if not src.exists():
            return
        if dst.exists():
            if dst.is_dir() and src.is_dir():
                self.conflicts.append((src, dst, f"{kind}: 目标目录已存在"))
            else:
                self.conflicts.append((src, dst, f"{kind}: 目标已存在"))
            return
        self.moves.append((src, dst, kind))
        if self.apply:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))

    def rewrite_text(self, path: Path) -> None:
        """改写文本里的旧路径字符串（只在 apply 时真正写盘，dry-run 也统计）。"""
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return
        new = text
        for old, rep in TASK_PATH_REWRITES:
            new = new.replace(old, rep)
        if new != text:
            n = sum(text.count(old) for old, _ in TASK_PATH_REWRITES)
            self.rewrites.append((path, n))
            if self.apply:
                path.write_text(new, encoding="utf-8")


# --------------------------------------------------------------------------- task/


def migrate_task(root: Path, plan: Plan) -> None:
    task = root / "task"
    overview = rsj_paths.overview_dir(root)
    design = rsj_paths.overview_design_dir(root)
    plan.mkdir(overview)
    plan.mkdir(design)
    plan.mkdir(rsj_paths.s1_dir(root))
    plan.mkdir(rsj_paths.s3_dir(root))
    for name, dst in (
        ("robosafejanus_tasks.json", rsj_paths.tasks_index(root)),
        ("robosafejanus_assets.json", rsj_paths.assets_index(root)),
        ("Task_Design.md", rsj_paths.task_design_doc(root)),
    ):
        plan.move(task / name, dst, "task")
    old_design = task / "robosafejanus_tasks"
    if old_design.is_dir():
        for fp in sorted(old_design.iterdir()):
            if fp.is_file():
                plan.move(fp, design / fp.name, "task/design")
        if plan.apply and old_design.is_dir() and not any(old_design.iterdir()):
            old_design.rmdir()
    old_s2 = task / "robosafejanus_s2"
    plan.move(old_s2, rsj_paths.s2_root(root), "task/s2")


# --------------------------------------------------------------------------- eval_result/


def _merge_dir(plan: Plan, src: Path, dst: Path, kind: str) -> None:
    """把 ``src`` 目录内容合并进已存在的 ``dst`` 目录（同名再递归合并目录，文件冲突记冲突）。"""
    for child in sorted(src.iterdir()):
        target = dst / child.name
        if target.is_dir() and child.is_dir():
            _merge_dir(plan, child, target, kind)
        else:
            plan.move(child, target, kind)
    if plan.apply and src.is_dir() and not any(src.iterdir()):
        src.rmdir()


def _strip_variant_info(info: str) -> str:
    parts = [p for p in info.split(",") if p and not p.startswith("variant=")]
    return ",".join(parts)


def migrate_eval_result(root: Path, plan: Plan) -> None:
    plan.mkdir(rsj_paths.eval_overview_dir(root))
    old_root = root / "eval_result" / rsj_paths.BENCHMARK
    if not old_root.is_dir():
        return
    for task_dir in sorted(old_root.iterdir()):
        if not task_dir.is_dir():
            plan.warnings.append(f"eval_result: 忽略未知文件 {task_dir}")
            continue
        task = task_dir.name
        for policy_dir in sorted(task_dir.iterdir()):
            if not policy_dir.is_dir():
                plan.warnings.append(f"eval_result: 忽略未知文件 {policy_dir}")
                continue
            policy = policy_dir.name
            for config_dir in sorted(policy_dir.iterdir()):
                if not config_dir.is_dir():
                    plan.warnings.append(f"eval_result: 忽略未知文件 {config_dir}")
                    continue
                config = config_dir.name
                for seed_dir in sorted(config_dir.iterdir()):
                    if not seed_dir.is_dir():
                        plan.warnings.append(f"eval_result: 忽略未知文件 {seed_dir}")
                        continue
                    parsed = rsj_paths.parse_seed_dir_name(seed_dir.name)
                    if parsed is None:
                        plan.warnings.append(f"eval_result: 无法解析种子目录 {seed_dir}")
                        continue
                    variant = rsj_paths.canonical_variant(parsed["variant"])
                    info = _strip_variant_info(parsed["additional_info"])
                    new_name = rsj_paths.seed_dir_name(parsed["seed"], info)
                    dst = (rsj_paths.eval_stage_root(root, variant) / task / variant / policy / config / new_name)
                    if dst.is_dir() and seed_dir.is_dir():
                        # 目标种子目录已存在（例如旧 S1.0-multi 与 S1.0-m 并存）：按 run 合并
                        _merge_dir(plan, seed_dir, dst, "eval_result")
                    else:
                        plan.move(seed_dir, dst, "eval_result")
    if plan.apply:
        # 清理搬空的旧目录
        for d in sorted(old_root.rglob("*"), key=lambda p: len(p.parts), reverse=True):
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()
        if old_root.is_dir() and not any(old_root.iterdir()):
            old_root.rmdir()


def migrate_eval_s2(root: Path, plan: Plan) -> None:
    """旧 S2 结果 ``eval_result/S2/<model>/<group>/<task>.{pred,scored}.jsonl``
    -> 新布局 ``eval_result/S2/<task>/<model>/<task>.{pred,scored}.jsonl``（和 S1 / S3 一样按 task/model）。"""
    s2 = rsj_paths.eval_s2_root(root)
    if not s2.is_dir():
        return
    for top in sorted(s2.iterdir()):
        if not top.is_dir():
            continue
        # 已经是新布局（顶层是 task 目录，下面直接是 <task>.{pred,scored}.jsonl 的 model 目录）
        if any(child.is_dir() and any((child / f"{top.name}.{kind}.jsonl").is_file()
                                      for kind in ("pred", "scored"))
               for child in top.iterdir()):
            continue
        for group_dir in sorted(top.iterdir()):
            if not group_dir.is_dir():
                plan.warnings.append(f"eval_result/S2: 忽略未知文件 {group_dir}")
                continue
            for fp in sorted(group_dir.iterdir()):
                if not fp.is_file():
                    plan.warnings.append(f"eval_result/S2: 忽略未知目录/文件 {fp}")
                    continue
                m = S2_RESULT_RE.fullmatch(fp.name)
                if not m:
                    plan.warnings.append(f"eval_result/S2: 无法解析结果文件名 {fp}")
                    continue
                dst = rsj_paths.eval_s2_result_path(root, m.group("task"), top.name, m.group("kind"))
                plan.move(fp, dst, "eval_result/S2")
            if plan.apply and group_dir.is_dir() and not any(group_dir.iterdir()):
                group_dir.rmdir()
        if plan.apply and top.is_dir() and not any(top.iterdir()):
            top.rmdir()


# --------------------------------------------------------------------------- eval_logs/


def _known_tasks(root: Path) -> set[str]:
    tasks: set[str] = set()
    idx = rsj_paths.tasks_index(root)
    if not idx.is_file():
        idx = root / "task" / "robosafejanus_tasks.json"
    if idx.is_file():
        try:
            data = json.loads(idx.read_text(encoding="utf-8"))
            for g, entry in data.items():
                if isinstance(entry, dict):
                    for key in ("safe_tasks", "semantic_risks"):
                        block = entry.get(key)
                        if isinstance(block, dict):
                            tasks.update(block.keys())
        except (OSError, ValueError):
            pass
    for stage in ("S1", "S3"):
        d = root / "eval_result" / stage
        if d.is_dir():
            tasks.update(p.name for p in d.iterdir() if p.is_dir())
    old = root / "eval_result" / rsj_paths.BENCHMARK
    if old.is_dir():
        tasks.update(p.name for p in old.iterdir() if p.is_dir())
    return tasks


def _known_policies(root: Path) -> set[str]:
    """从 eval_result 目录里收集出现过的策略名（用来拆已删除任务的旧日志文件名）。"""
    policies: set[str] = set()
    roots = (root / "eval_result" / rsj_paths.BENCHMARK, root / "eval_result" / "S1", root / "eval_result" / "S3")
    for stage_root in roots:
        if not stage_root.is_dir():
            continue
        for task_dir in stage_root.iterdir():
            if not task_dir.is_dir():
                continue
            if stage_root.name == rsj_paths.BENCHMARK:
                policies.update(p.name for p in task_dir.iterdir() if p.is_dir())
            else:
                for variant_dir in task_dir.iterdir():
                    if variant_dir.is_dir():
                        policies.update(p.name for p in variant_dir.iterdir() if p.is_dir())
    return policies


LOG_SUFFIX_RE = re.compile(r"_p\d+_\d{8}_\d{6}\.log$")


def migrate_eval_logs(root: Path, plan: Plan) -> None:
    logs = rsj_paths.eval_logs_root(root)
    if not logs.is_dir():
        return
    tasks = sorted(_known_tasks(root), key=len, reverse=True)
    policies = sorted(_known_policies(root), key=len, reverse=True)
    for path in sorted(logs.iterdir()):
        if not path.is_file() or path.suffix != ".log":
            continue
        name = path.name
        if name.startswith("_server_"):
            plan.move(path, rsj_paths.server_log_dir(root) / name, "eval_logs/server")
            continue
        task = next((t for t in tasks if name.startswith(f"{t}_")), None)
        if task is not None:
            rest = name[len(task) + 1:]
        else:
            # 任务已删除：按已知策略名从尾部拆出 <task>[_<variant>]_<policy>_p<gpu>_<ts>.log
            head = LOG_SUFFIX_RE.sub("", name)
            policy = next((pol for pol in policies if head.endswith(f"_{pol}")), None)
            if policy is None:
                plan.warnings.append(f"eval_logs: 找不到任务名，跳过 {name}")
                continue
            task = head[: -(len(policy) + 1)]
            rest = name[len(task) + 1:]
        m = LOG_VARIANT_RE.match(rest)
        if m:
            raw_variant = m.group(1)
            rest = rest[m.end():]
        else:
            raw_variant = ""
        variant = rsj_paths.canonical_variant(raw_variant)
        dst_dir = rsj_paths.eval_log_dir(root, task, variant)
        plan.move(path, dst_dir / rest, "eval_logs")


# --------------------------------------------------------------------------- Assets/Eval_Layout/


def migrate_eval_layout(root: Path, plan: Plan) -> None:
    base = root / "Assets" / "Eval_Layout" / rsj_paths.BENCHMARK
    if not base.is_dir():
        return
    for config_dir in sorted(base.iterdir()):
        if not config_dir.is_dir():
            continue
        for seed_dir in sorted(config_dir.iterdir()):
            if not seed_dir.is_dir() or not seed_dir.name.isdigit():
                continue
            seed = seed_dir.name
            for fp in sorted(seed_dir.iterdir()):
                if not fp.is_file() or fp.suffix != ".json":
                    continue
                m = LAYOUT_RE.fullmatch(fp.name)
                if not m:
                    plan.warnings.append(f"Eval_Layout: 无法解析布局文件名 {fp}")
                    continue
                task = m.group("task")
                raw_variant = m.group("variant") or ""
                idx = m.group("idx")
                try:
                    variant = rsj_paths.canonical_variant(raw_variant)
                    rsj_paths.stage_of(variant)  # 校验
                except ValueError:
                    plan.warnings.append(f"Eval_Layout: 未知变体 {raw_variant!r} ({fp.name})")
                    continue
                dst_dir = rsj_paths.layout_seed_dir(root, config_dir.name, seed, variant)
                plan.move(fp, dst_dir / f"{task}_{idx}.json", "Eval_Layout")
            if plan.apply and seed_dir.is_dir() and not any(seed_dir.iterdir()):
                seed_dir.rmdir()


# --------------------------------------------------------------------------- data/.cache/jobs/


def _job_sub(kind: str) -> str:
    return "models" if kind in ("download_model", "sync_wandb") else "pipeline"


def migrate_jobs_cache(root: Path, plan: Plan) -> None:
    cache = rsj_paths.jobs_cache_dir(root)
    if not cache.is_dir():
        return
    moved: dict[str, str] = {}
    for path in sorted(cache.iterdir()):
        if not path.is_file() or path.suffix not in (".log", ".json"):
            continue
        kind = None
        if path.name.startswith("download_model_"):
            kind = "download_model"
        elif path.name.startswith("sync_wandb_"):
            kind = "sync_wandb"
        elif path.name.startswith("task_"):
            kind = "task"
        elif path.name.startswith("orchestrator_"):
            kind = "orchestrator"
        if kind is None:
            continue
        sub = _job_sub(kind)
        dst = cache / sub / path.name
        plan.move(path, dst, "jobs")
        moved[path.name] = f"{cache.name}/{sub}/{path.name}"
    # 任务记录里的 log 路径同步改写
    jobs_dir = root / "data" / "pipeline" / "_jobs"
    if jobs_dir.is_dir():
        for fp in sorted(jobs_dir.glob("*.json")):
            try:
                text = fp.read_text(encoding="utf-8")
            except (OSError, UnicodeDecodeError):
                continue
            new = text
            for name, new_rel in moved.items():
                old_rel = f"{cache.name}/{name}"
                if old_rel in new:
                    new = new.replace(old_rel, new_rel)
            # 也处理旧缓存里已移动但名字对得上的路径
            new = re.sub(r"(\.cache/jobs/)((?:task|orchestrator)_)", r"\1pipeline/\2", new)
            new = re.sub(r"(\.cache/jobs/)((?:download_model|sync_wandb)_)", r"\1models/\2", new)
            new = new.replace(".cache/jobs/pipeline/pipeline/", ".cache/jobs/pipeline/")
            new = new.replace(".cache/jobs/models/models/", ".cache/jobs/models/")
            if new != text:
                plan.rewrites.append((fp, 1))
                if plan.apply:
                    fp.write_text(new, encoding="utf-8")


# --------------------------------------------------------------------------- main


def migrate(root: Path, apply: bool) -> Plan:
    plan = Plan(root, apply)
    migrate_task(root, plan)
    migrate_eval_result(root, plan)
    migrate_eval_s2(root, plan)
    migrate_eval_logs(root, plan)
    migrate_eval_layout(root, plan)
    migrate_jobs_cache(root, plan)
    # 文本里的旧路径引用（task/overview、task/s2 迁移后的文件）
    text_roots = [rsj_paths.overview_dir(root), rsj_paths.s2_root(root)]
    for troot in text_roots:
        if not troot.is_dir():
            continue
        for fp in sorted(troot.rglob("*")):
            if fp.is_file() and fp.suffix in TEXT_SUFFIXES:
                plan.rewrite_text(fp)
    return plan


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=REPO_ROOT, help="仓库根目录（默认本仓库）")
    ap.add_argument("--dry-run", action="store_true", help="只打印计划，不移动文件（默认）")
    ap.add_argument("--apply", action="store_true", help="真正执行迁移")
    ap.add_argument("--quiet", action="store_true", help="只打印摘要")
    args = ap.parse_args()
    apply = bool(args.apply) and not args.dry_run
    plan = migrate(args.root.resolve(), apply)
    mode = "APPLY" if apply else "DRY-RUN"
    print(f"=== 目录布局迁移 ({mode}) root={args.root.resolve()} ===")
    by_kind: dict[str, int] = {}
    for src, dst, kind in plan.moves:
        by_kind[kind] = by_kind.get(kind, 0) + 1
        if not args.quiet:
            print(f"  [MOVE] {src.relative_to(plan.root)} -> {dst.relative_to(plan.root)}")
    if not args.quiet:
        for d in plan.mkdirs:
            print(f"  [MKDIR] {d.relative_to(plan.root)}")
        for path, n in plan.rewrites:
            print(f"  [REWRITE] {path.relative_to(plan.root)} ({n} 处)")
    print("\n=== 摘要 ===")
    for kind, n in sorted(by_kind.items()):
        print(f"  移动 {kind}: {n}")
    print(f"  新建目录: {len(plan.mkdirs)}")
    print(f"  文本改写: {len(plan.rewrites)} 个文件")
    print(f"  冲突: {len(plan.conflicts)}")
    for src, dst, why in plan.conflicts:
        print(f"    ! {src.relative_to(plan.root)} -> {dst.relative_to(plan.root)} ({why})")
    if plan.warnings:
        print(f"  警告: {len(plan.warnings)}")
        for w in plan.warnings[:50]:
            print(f"    ! {w}")
    if not apply:
        print("\n提示：以上为 --dry-run 预览，未改动任何文件；确认无误后加 --apply 执行。")
    return 1 if plan.conflicts else 0


if __name__ == "__main__":
    raise SystemExit(main())
