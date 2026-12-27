"""把旧版写成失败的评测异常记录移出 ``_result.json``,让续评补上这些布局(2026-12-15 定的 A 方案)。

旧版(2026-12-15 前)把非 PhysX 异常写成 ``success=False`` 的 detail(带 ``error`` 字段),算进成功率,
续评也当它们评完了。这个脚本对 ``eval_error_audit.py`` 列出来的每个运行:

- **还有有效记录**:去掉带 ``error`` 的 detail,其余按原顺序重新编号成 0..n-1(连同
  ``episode_<i>`` 视频 / ``data/*.hdf5`` / ``s1_trace/*.npz`` 等文件和 detail 里的路径),重算成功率 /
  违规率,去掉 ``exhausted``(不然续评不会接着评),删掉对不上的续评清单 ``_resume_<run>.json``;
  去掉的布局记进 ``_eval_errors.json``(看板显示「⚠ 暂停 / 暂停未补评 N」,续评正常写入一批后自动清掉)。
- **一条有效记录都没有**:整个运行目录和续评清单删掉,下次评测从头评。

异常 detail 本身没有视频 / 轨迹文件,所以重编号只会把后面的文件往前挪。动手前每个运行的
``_result.json`` / 续评清单 / 改名对照都备份到 ``--backup``。正在评的运行(有进程带着同一个
``ROBOSAFEJANUS_RUN_ID``)跳过,等评完再跑一次。

    python scripts/internal/eval_error_cleanup.py            # 只打印计划
    python scripts/internal/eval_error_cleanup.py --apply    # 执行
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from eval_error_audit import scan  # noqa: E402

from src.eval_client import eval_errors  # noqa: E402
from src.eval_client.variants import variant_totals  # noqa: E402
from src.vlm_rubric.result_store import atomic_write_json, is_rubric_graded_result  # noqa: E402
from utils.result_lock import PENDING_VIDEO_DIR, result_lock  # noqa: E402

EPISODE_RE = re.compile(r"episode_(\d{7})")
DEFAULT_BACKUP = ROOT / "data" / "debug" / f"{datetime.now():%Y%m%d}_eval_error_cleanup"


def live_run_ids() -> set[str]:
    """本机正在用的 ``ROBOSAFEJANUS_RUN_ID``(评测客户端和 group_jobs 起的 robosafejanus.sh 都带着它)。"""
    ids = set()
    uid = os.getuid()
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            if proc.stat().st_uid != uid:
                continue
            env = (proc / "environ").read_bytes().split(b"\0")
        except OSError:
            continue
        for item in env:
            if item.startswith(b"ROBOSAFEJANUS_RUN_ID="):
                ids.add(item.split(b"=", 1)[1].decode(errors="replace"))
    return ids


def episode_files(run_dir: Path) -> dict[int, list[Path]]:
    files = defaultdict(list)
    for path in run_dir.rglob("*"):
        match = EPISODE_RE.search(path.name)
        if match and path.is_file():
            files[int(match.group(1))].append(path)
    return files


def renumber_strings(value, old: int, new: int):
    """detail 里引用 ``episode_<old>`` 的路径(比如 ``trace``)改成 ``episode_<new>``。"""
    if isinstance(value, str):
        return value.replace(f"episode_{old:07d}", f"episode_{new:07d}")
    if isinstance(value, dict):
        return {k: renumber_strings(v, old, new) for k, v in value.items()}
    if isinstance(value, list):
        return [renumber_strings(v, old, new) for v in value]
    return value


def manifest_path(run_dir: Path) -> Path:
    return run_dir.parent / f"_resume_{run_dir.name}.json"


def plan_run(run_dir: Path) -> dict:
    """看一个运行要做什么;有问题时 ``skip`` 写原因。"""
    result_path = run_dir / "_result.json"
    data = json.loads(result_path.read_text(encoding="utf-8"))
    details = data.get("details") or {}
    keys = sorted(int(k) for k in details)
    plan = {"run_dir": run_dir, "data": data, "skip": ""}
    if keys != list(range(len(keys))):
        plan["skip"] = f"details 编号不连续: {keys}"
        return plan
    if is_rubric_graded_result(data):
        plan["skip"] = "已经过 VLM rubric 评分,改 details 会让评分失效,先人工处理"
        return plan
    if (run_dir / PENDING_VIDEO_DIR).exists():
        plan["skip"] = f"有未提交的视频目录 {PENDING_VIDEO_DIR}(可能正在评)"
        return plan
    errors = [k for k in keys if details[str(k)].get("error")]
    kept = [k for k in keys if not details[str(k)].get("error")]
    files = episode_files(run_dir)
    with_files = [k for k in errors if files.get(k)]
    if with_files:
        plan["skip"] = f"异常记录居然有文件: {with_files}"
        return plan
    plan.update(errors=errors, kept=kept, files=files, action="delete" if not kept else "clean")
    return plan


def backup(plan: dict, backup_root: Path) -> Path:
    run_dir = plan["run_dir"]
    dest = backup_root / run_dir.relative_to(ROOT / "eval_result")
    dest.mkdir(parents=True, exist_ok=True)
    shutil.copy2(run_dir / "_result.json", dest / "_result.json")
    for extra in (run_dir / eval_errors.SIDECAR, manifest_path(run_dir)):
        if extra.exists():
            shutil.copy2(extra, dest / extra.name)
    return dest


def apply_delete(plan: dict) -> None:
    run_dir = plan["run_dir"]
    manifest = manifest_path(run_dir)
    if manifest.exists():
        manifest.unlink()
    shutil.rmtree(run_dir)


def apply_clean(plan: dict, dest: Path) -> dict:
    run_dir, data = plan["run_dir"], plan["data"]
    details = data["details"]
    mapping = {old: new for new, old in enumerate(plan["kept"])}
    renames = []
    # 新号 <= 旧号,按旧号从小到大挪:目标位置要么本来是异常条目(没文件),要么已经挪走了
    for old in plan["kept"]:
        new = mapping[old]
        if new == old:
            continue
        for path in plan["files"].get(old, []):
            target = path.with_name(path.name.replace(f"episode_{old:07d}", f"episode_{new:07d}"))
            if target.exists():
                raise RuntimeError(f"改名目标已存在: {target}")
            path.rename(target)
            renames.append([str(path.relative_to(run_dir)), str(target.relative_to(run_dir))])
    (dest / "renames.json").write_text(json.dumps(renames, ensure_ascii=False, indent=2), encoding="utf-8")

    new_details = {str(mapping[old]): renumber_strings(details[str(old)], old, mapping[old]) for old in plan["kept"]}
    n = len(new_details)
    data["details"] = new_details
    data["eval_time"] = n
    data["success_rate"] = sum(bool(d.get("success")) for d in new_details.values()) / n
    data["score"] = 100 * sum(float(d.get("score") or 0.0) for d in new_details.values()) / n
    if data.get("variant"):
        task = run_dir.relative_to(ROOT / "eval_result").parts[1]  # <S1|S3>/<task>/<variant>/<policy>/<config>/<seed>/<run>
        data.update(variant_totals(new_details, data["variant"], task, n))
    data.pop("exhausted", None)  # 布局又空出来了,续评要接着评
    result_path = run_dir / "_result.json"
    with result_lock(result_path):
        atomic_write_json(result_path, data, create_mode=0o666)
    manifest = manifest_path(run_dir)
    if manifest.exists():  # 清单里的 details 和新结果对不上,续评会报冲突;删掉后从 _result.json 重建
        manifest.unlink()

    # 去掉的布局记进 _eval_errors.json:看板显示「暂停未补评」,下一批正常写入后 clear_paused 清掉暂停标记
    sidecar = eval_errors.load(run_dir)
    by_kind = defaultdict(list)
    for old in plan["errors"]:
        detail = details[str(old)]
        by_kind[eval_errors.classify_message(str(detail["error"]))].append(detail)
    now = datetime.now().isoformat(timespec="seconds")
    for kind, items in by_kind.items():
        event = {
            "time": now,
            "kind": kind,
            "error": f"旧版记成失败的 {len(items)} 条异常已移出结果,待补评;例:{str(items[0]['error'])[:300]}",
            "layout_ids": sorted({int(d["layout_id"]) for d in items if "layout_id" in d}),
            "source": "legacy_cleanup",
        }
        sidecar["events"].append(event)
        sidecar["paused"] = event
    eval_errors._save(run_dir, sidecar)
    return {"renames": len(renames)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--apply", action="store_true", help="执行(默认只打印计划)")
    parser.add_argument("--backup", type=Path, default=DEFAULT_BACKUP, help="备份目录")
    args = parser.parse_args()

    live = live_run_ids()
    runs = sorted({ROOT / row["result"] for row in scan(None)})
    if not runs:
        print("[eval_error_cleanup] 没有旧异常记录")
        return 0
    failed = 0
    for result_path in runs:
        run_dir = result_path.parent
        rel = run_dir.relative_to(ROOT / "eval_result")  # <S1|S3>/<task>/<variant>/<policy>/<config>/<seed>/<run>
        variant = rel.parts[2]
        label = f"{rel.parts[1]} / {rel.parts[3]} / {variant} / {run_dir.name}"
        if run_dir.name in live:
            print(f"跳过(正在评) {label}")
            continue
        plan = plan_run(run_dir)
        if plan["skip"]:
            print(f"跳过 {label}: {plan['skip']}")
            continue
        n_err, n_kept = len(plan["errors"]), len(plan["kept"])
        rate = sum(bool(plan["data"]["details"][str(k)].get("success")) for k in plan["kept"])
        what = ("删除整个运行" if plan["action"] == "delete"
                else f"留 {n_kept} 条({rate}/{n_kept} 成功),去掉 {n_err} 条异常")
        print(f"{'执行' if args.apply else '计划'} {label}: {what}")
        if not args.apply:
            continue
        try:
            dest = backup(plan, args.backup)
            if plan["action"] == "delete":
                apply_delete(plan)
            else:
                info = apply_clean(plan, dest)
                print(f"    改名 {info['renames']} 个文件;备份 {dest.relative_to(ROOT)}")
        except Exception as exc:  # noqa: BLE001 - 一个运行出错不影响其他运行,最后汇总
            failed += 1
            print(f"    ✗ 失败: {type(exc).__name__}: {exc}(备份在 {args.backup})")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
