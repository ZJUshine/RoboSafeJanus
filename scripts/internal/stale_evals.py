#!/usr/bin/env python3
"""S1.1–S1.5 的旧评测结果(没有过程记录的 / 评测设置后来改了的):判定、删除(本地 / 远端),``group_jobs`` 从远端拉回时排除。

2026-11-22 起评测要记过程(轨迹 HDF5 的 ``policy_action/`` + ``s1/``,S1.1–S1.4 另有 ``s1_trace/``,见
``src/eval_client/traj_extras.py``)。在这之前评的 S1.1–S1.5 结果补不上。

2026-12-01 上游合并(ed9f7a4)改了物理(质量 / 惯性、根材质绑定、PhysX 行为)和评测端,用户定:合并前的
S1.1–S1.5 结果全部作废、删掉重评(合并后 S1.0-s 已重评,变体没有);``STALE_BEFORE`` 因此提到合并时间。

- 旧结果 = ``eval_result/S1/<task>/<S1.x>/<policy>/<config>/<ckpt 目录>/<run_id>/``（兼容迁移前旧布局
  ``eval_result/S1/<task>/<variant>/<policy>/<config>/<ckpt 目录>/<run_id>/``）里
  变体在 ``STALE_VARIANTS``、``run_id``(时间戳)早于 ``STALE_BEFORE``(新记录代码上线的时间)。按时间判,
  不依赖清单:连不上的机器以后连上了,上面的旧结果也认得出来。
- ``group_jobs`` 从远端拉回评测结果时先列远端的 run,旧的排除(``stale_excludes``),不会被拉回来让格子又算「已评满」。
- 删除:``--local`` 删本机的,``--remote <机器>`` 删远端的(``docs/servers.json`` 的键);先加 ``--dry_run`` 看。
  正在评的(有进程在跑 ``eval_client/main.py``)不删。

    python scripts/internal/stale_evals.py --local --dry_run
    python scripts/internal/stale_evals.py --remote Autodl-974 --dry_run
"""

import argparse
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
EVAL_ROOT = ROOT / "eval_result"

from utils import rsj_paths  # noqa: E402
STALE_VARIANTS = ("S1.1", "S1.2", "S1.3", "S1.4", "S1.5")
STALE_BEFORE = "2026-12-01_23-26-10"  # 早于上游合并(ed9f7a4)的 S1 变体结果:物理 / 评测端已变,作废
# 按变体另设的截止时间(取较晚的):2026-12-03 S1.5 放大区间(质量 x[1, 6]、摩擦 x[0.4, 2] 且 multiply 合成)、
# 布局重新生成,之前的 S1.5 结果是旧区间评的,作废重评;同日掉落判据加「落回桌面」(s1_drop.py),截止时间顺延
STALE_BEFORE_BY_VARIANT = {"S1.5": "2026-12-03_09-45-00"}
_RUN_ID = re.compile(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}(_\d+)?")  # 新 run_id 带 _<pid> 后缀


_VARIANT_PART = re.compile(r"^(S1\.[1-5])$")
_LEGACY_VARIANT_PART = re.compile(r"variant=(S1\.\d)")


def _stale_variant(rel: str, variant: str = "") -> str:
    """从路径里认变体（新布局的 ``S1/<task>/<S1.x>/...`` 目录段，或旧种子目录名里的 ``variant=S1.x``）；
    ``variant`` 给定时优先用（相对变体目录的路径里没有变体段）。"""
    found = variant if variant in STALE_VARIANTS else ""
    for part in rel.strip("/").split("/"):
        m = _LEGACY_VARIANT_PART.search(part)
        if m and m.group(1) in STALE_VARIANTS:
            found = m.group(1)
        elif _VARIANT_PART.fullmatch(part):
            found = part
    return found


def is_stale(rel: str, variant: str = "") -> bool:
    """``rel``:run 目录(或其续评清单 ``_resume_<run_id>.json``,以及里面更深层的文件)相对 ``eval_result/``、
    ``<task>/`` 或变体目录的路径。``variant`` 可选（相对变体目录的路径里没有变体段时用）。"""
    parts = [p for p in rel.strip("/").split("/") if p]
    if len(parts) < 2:
        return False
    var = _stale_variant(rel, variant)
    if not var:
        return False
    for i, part in enumerate(parts):
        if part.startswith("_resume_") and part.endswith(".json"):
            run_id = part[len("_resume_"):-len(".json")]
        elif i > 0 and re.match(r"^\d+_", parts[i - 1]) and _RUN_ID.fullmatch(part):
            run_id = part
        else:
            continue
        if _RUN_ID.fullmatch(run_id):
            return run_id < max(STALE_BEFORE, STALE_BEFORE_BY_VARIANT.get(var, ""))
    return False


def _targets(paths, variant: str = ""):
    """从 ``find`` 出来的路径里挑出旧 run 目录和续评清单(相对 ``eval_result/`` / 变体目录)。"""
    return sorted({p for p in paths if is_stale(p, variant)})


def _list_cmd(root: str) -> str:
    """列 ``root``（``eval_result/S1`` 或某个变体目录）下 run 目录和续评清单的命令,输出相对 ``root``。"""
    q = shlex.quote(root)
    return (f"cd {q} 2>/dev/null && find . -mindepth 1 "
            "\\( -type d -name '[0-9][0-9][0-9][0-9]-[0-9][0-9]-[0-9][0-9]_[0-9][0-9]-[0-9][0-9]-[0-9][0-9]*' "
            "-o -type f -name '_resume_*.json' \\) -print 2>/dev/null | sed 's|^\\./||'")


def stale_excludes(m: dict, task: str, variant: str = "") -> list[str]:
    """``group_jobs`` 从 ``m`` 拉回 ``eval_result/<stage>/<task>/<variant>/`` 时排除旧 run 的 rsync 参数(先列远端)。"""
    import servers as sv

    root = f"{m['repo_path']}/eval_result/{rsj_paths.stage_of(variant)}/{task}/{rsj_paths.canonical_variant(variant)}"
    listing = sv.run(m, _list_cmd(root), timeout=60).stdout.split("\n")
    out = []
    for rel in _targets([ln.strip() for ln in listing if ln.strip()], variant):
        out += ["--exclude", f"/{rel}/" if not rel.endswith(".json") else f"/{rel}"]
    return out


def _busy(lines) -> str:
    """有评测进程在跑就返回它们(``ps`` 的输出),否则空串。"""
    return "\n".join(ln for ln in lines if "eval_client/main.py" in ln and "grep" not in ln)


def _purge_roots() -> list[Path]:
    """旧结果可能在的根:新布局 ``eval_result/S1`` + 迁移前旧目录 ``eval_result/RoboSafeJanus``(存在才扫)。"""
    return [p for p in (EVAL_ROOT / "S1", EVAL_ROOT / "RoboSafeJanus") if p.is_dir()]


def _scan(root: Path, listing: str) -> list[str]:
    found = [ln.strip() for ln in listing.split("\n") if ln.strip()]
    return _targets(found)


def purge_local(dry_run: bool) -> int:
    pairs = []
    for root in _purge_roots():
        listing = subprocess.run(["bash", "-c", _list_cmd(str(root))], capture_output=True, text=True).stdout
        pairs += [(root, t) for t in _scan(root, listing)]
    print(f"本机有 {len(pairs)} 个旧 run / 续评清单")
    for root, t in pairs:
        print(f"    {root} / {t}")
    if dry_run or not pairs:
        return 0
    running = _busy(subprocess.run(["ps", "-eo", "args"], capture_output=True, text=True).stdout.splitlines())
    if running:
        raise SystemExit(f"本机有评测在跑,先停掉再删:\n{running}")
    for root, t in pairs:
        p = root / t
        shutil.rmtree(p) if p.is_dir() else p.unlink(missing_ok=True)
    print(f"已删掉本机 {len(pairs)} 项")
    return 0


def purge_remote(key: str, dry_run: bool) -> int:
    import servers as sv

    m = sv.get(key)
    pairs = []
    for sub in ("S1", "RoboSafeJanus"):
        root = f"{m['repo_path']}/eval_result/{sub}"
        if sv.run(m, f"test -d {shlex.quote(root)}", timeout=30).returncode != 0:
            continue
        listing = sv.run(m, _list_cmd(root), timeout=120).stdout
        pairs += [(root, t) for t in _scan(root, listing)]
    print(f"{key} 上有 {len(pairs)} 个旧 run / 续评清单")
    for root, t in pairs:
        print(f"    {t}")
    if dry_run or not pairs:
        return 0
    running = _busy(sv.run(m, "ps -eo args", timeout=30).stdout.splitlines())
    if running:
        raise SystemExit(f"{key} 上有评测在跑,先停掉再删:\n{running}")
    for root, group in ((root, [t for r, t in pairs if r == root]) for root in {r for r, _ in pairs}):
        r = sv.run(m, f"cd {shlex.quote(root)} && rm -rf -- {' '.join(shlex.quote(t) for t in group)}", timeout=600)
        if r.returncode != 0:
            raise SystemExit(f"{key} 上删除失败:{r.stderr.strip()}")
    print(f"已删掉 {key} 上 {len(pairs)} 项")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--local", action="store_true", help="删本机 eval_result/ 里的旧结果")
    ap.add_argument("--remote", default="", metavar="MACHINE", help="删这台远端机器上的旧结果")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    if not a.local and not a.remote:
        ap.error("要给 --local 或 --remote MACHINE")
    if a.local:
        purge_local(a.dry_run)
    if a.remote:
        purge_remote(a.remote, a.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
