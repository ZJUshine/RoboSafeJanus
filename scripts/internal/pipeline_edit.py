#!/usr/bin/env python3
"""看板 assets 格的「🔗 填资产链接」:一行一个物体(label + 链接),写回 ``task/robosafejanus_assets.json[<group>]``。

链接可以是 huggingface.co / hf-mirror.com 上资产目录的网页链接(``tree`` / ``blob`` / ``resolve``)、SimReady
Central 的 ``hf://...`` 路径、``Assets/Object/RoboDojo/...`` 目录,或者完整的 ``hf download ...`` 命令。保存时
统一换成带 40 位 commit 的 ``hf download`` 命令;来源只允许 RoboDojo 官方和 4 个 SimReady 库。有一行不对就整组不写。

2026-11-19 起看板不再有审核,这个模块只剩资产链接的读写(以前的按阶段编辑区已删除)。
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import sys
import urllib.error
import urllib.parse
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rsj_pipeline as rp  # noqa: E402

ROOT = rp.ROOT


class EditError(Exception):
    """不能读 / 写,消息直接给用户看。"""


def _indent(text: str) -> int:
    m = re.search(r"\n( +)\S", text)
    return len(m.group(1)) if m else 2


def _dump(data, indent: int) -> str:
    return json.dumps(data, indent=indent, ensure_ascii=False) + "\n"


def _version(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# assets 格的「填资产链接」:一行一个物体(label + 链接),回填 task/robosafejanus_assets.json[<group>]
# ---------------------------------------------------------------------------

ALLOWED_REPOS = rp.ALLOWED_REPOS
LABEL_RE = re.compile(r"[a-z][a-z0-9_]*")
SHA_RE = re.compile(r"[0-9a-f]{40}")
# huggingface.co / hf-mirror.com 网页链接(tree / blob / resolve),以及 SimReady Central 给的 hf://...
HF_LINK = re.compile(r"(?:hf://|https?://)?(?:www\.)?(?:huggingface\.co/|hf-mirror\.com/)?datasets/"
                     r"([^/\s]+/[^/\s]+)/(?:tree|blob|resolve)/([^/\s]+)/([^?#\s]+)")
MIRROR = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")


def _resolve_revision(repo: str, rev: str) -> str:
    """链接里是分支名(如 main)时查出 commit;查不到就让用户换带 commit 的链接。"""
    url = f"{MIRROR}/api/datasets/{repo}/revision/{urllib.parse.quote(rev, safe='')}"
    try:
        with urllib.request.urlopen(url, timeout=20) as res:
            sha = json.loads(res.read()).get("sha") or ""
    except (urllib.error.URLError, OSError, ValueError) as error:
        raise EditError(f"链接里的版本是 {rev}(不是 commit),去 {MIRROR} 查 commit 失败:{error};"
                        "换成带 commit 的链接或直接贴 hf download 命令") from None
    if not SHA_RE.fullmatch(sha):
        raise EditError(f"查不到 {repo} 的 {rev} 对应的 commit")
    return sha


def _command(repo: str, rev: str, folder: str) -> str:
    local = ("robodojo" if repo == rp.ROBODOJO_REPO else "simready") + f"-assets-{rev[:8]}"
    return f"hf download {repo} --repo-type dataset --revision {rev} --include '{folder}/*' --local-dir {local}"


def _asset_dir(repo: str, path: str) -> str:
    parts = [x for x in path.strip("/").split("/") if x]
    if repo == rp.ROBODOJO_REPO:  # Assets/Object/RoboDojo/<类型>/<名字>/<编号>
        if len(parts) < 6 or parts[:3] != ["Assets", "Object", "RoboDojo"]:
            raise EditError("RoboDojo 官方的链接要指到具体模型目录,如 Assets/Object/RoboDojo/Rigid/bread/00000")
        return "/".join(parts[:6])
    if not parts:
        raise EditError("链接里没有资产目录")
    return parts[0]  # SimReady 库:第一级目录就是一个资产(如 D00738、food_egg_chicken_b03)


def link_to_command(link: str, robodojo_rev: str | None) -> str:
    """把用户贴的链接换成 ``hf download`` 命令;已经是命令时只检查格式。不合规时抛 ``EditError``。"""
    link = link.strip()
    if link.startswith("hf download"):
        try:
            args = shlex.split(link)
        except ValueError as error:
            raise EditError(f"命令解析不了:{error}") from None
        opt = {k: args[i + 1] for i, k in enumerate(args[:-1]) if k.startswith("--")}
        repo = args[2] if len(args) > 2 else ""
        if repo not in ALLOWED_REPOS:
            raise EditError(f"来源 {repo or '(空)'} 不允许(只能是 RoboDojo 官方和 4 个 SimReady 库)")
        if opt.get("--repo-type") != "dataset" or not SHA_RE.fullmatch(opt.get("--revision", "")) \
                or not opt.get("--include"):
            raise EditError("命令要带 --repo-type dataset、--revision <40 位 commit> 和 --include '<目录>/*'")
        _asset_dir(repo, opt["--include"].rstrip("*"))
        return " ".join(link.split())
    m = HF_LINK.search(urllib.parse.unquote(link))
    if m:
        repo, rev, path = m.groups()
        if repo not in ALLOWED_REPOS:
            raise EditError(f"来源 {repo} 不允许(只能是 RoboDojo 官方和 4 个 SimReady 库)")
        folder = _asset_dir(repo, path)
        return _command(repo, rev if SHA_RE.fullmatch(rev) else _resolve_revision(repo, rev), folder)
    if link.startswith("Assets/Object/RoboDojo/"):
        if not robodojo_rev:
            raise EditError("不知道 RoboDojo 官方用哪个 revision:贴完整的 huggingface 链接或 hf download 命令")
        return _command(rp.ROBODOJO_REPO, robodojo_rev, _asset_dir(rp.ROBODOJO_REPO, link))
    raise EditError("认不出这个链接:贴 huggingface.co / hf-mirror.com 上资产目录的网页链接、SimReady Central 的 "
                    "hf://... 路径、Assets/Object/RoboDojo/... 目录或 hf download 命令")


def describe_command(cmd: str) -> str:
    try:
        args = shlex.split(cmd)
    except ValueError:
        return ""
    opt = {k: args[i + 1] for i, k in enumerate(args[:-1]) if k.startswith("--")}
    repo = args[2] if len(args) > 2 else ""
    kind = "RoboDojo 官方" if repo == rp.ROBODOJO_REPO else f"SimReady · {repo.split('/')[0]}"
    return f"{kind} · {opt.get('--include', '').rstrip('*').rstrip('/')} · {opt.get('--revision', '')[:8]}"


def seed_labels(group: str) -> list[str]:
    """从种子里猜的 label(括号里的英文名):目标物体、交互物体、风险 / 安全变体。"""
    try:
        seeds = rp.read_json(rp.ROOT / "task" / "risk_seeds.json")
    except (OSError, ValueError):
        return []
    seed = next((s for s in seeds if isinstance(s, dict) and s.get("name") == group), None) or {}
    words = [seed.get("target_object"), seed.get("interact_object")]
    for key in ("risk_variation", "safe_variation"):
        words += (seed.get(key) or {}).get("elements") or []
    out = []
    for w in words:
        m = re.search(r"[(（]\s*([A-Za-z][A-Za-z0-9 _\-]*)\s*[)）]", str(w or ""))
        if m:
            label = re.sub(r"[\s\-]+", "_", m.group(1).strip()).lower()
            if label not in out:
                out.append(label)
    return out


def _assets_version(sources: dict) -> str:
    return _version(json.dumps(sources, ensure_ascii=False))


def assets_load(group: str) -> dict:
    """「填资产链接」打开时:该组现有的 label → 命令、按种子猜的 label、种子摘要。"""
    data = rp.read_json(rp.ASSETS_JSON) if rp.ASSETS_JSON.exists() else {}
    sources = data.get(group) or {}
    rows = [{"label": k, "link": v, "info": describe_command(v)} for k, v in sources.items()]
    return {"group": group, "rows": rows, "suggest": [x for x in seed_labels(group) if x not in sources],
            "version": _assets_version(sources), "warn": "", "can_save": True}


def assets_save(group: str, rows: list, version: str, dry_run: bool = False) -> dict:
    """检查每一行并(``dry_run`` 为假时)写回;有一行不对就整体不写,``errors`` 按行号给原因。"""
    if not isinstance(rows, list):
        raise EditError("rows 不合法")
    data = rp.read_json(rp.ASSETS_JSON) if rp.ASSETS_JSON.exists() else {}
    old = data.get(group) or {}
    rd_rev = None
    try:
        import asset_candidates

        rd_rev = asset_candidates.robodojo_revision(data)
    except Exception:  # noqa: BLE001 - 只是给 Assets/Object/RoboDojo/... 补 revision
        rd_rev = None
    out, errors, new = [], {}, {}
    for i, row in enumerate(rows):
        label = str((row or {}).get("label") or "").strip()
        link = str((row or {}).get("link") or "").strip()
        if not label and not link:
            continue
        try:
            if not LABEL_RE.fullmatch(label):
                raise EditError("label 用英文小写 snake_case(如 metal_tray),将来就是 sim assets 的键")
            if label in new:
                raise EditError(f"label {label} 重复了")
            if not link:
                if label in old:
                    raise EditError("链接清空了:要删掉这个物体请点 ×")
                out.append({"row": i, "label": label, "link": "", "skip": True})  # 按种子列出来还没填的,不写
                continue
            cmd = old[label] if old.get(label) == link else link_to_command(link, rd_rev)
            repo = shlex.split(cmd)[2]
            if repo != rp.ROBODOJO_REPO:  # 同一个 label 在别的组也用 SimReady 时必须是同一个模型
                clash = [g for g, s in data.items() if g != group and isinstance(s, dict) and s.get(label)
                         and s[label] != cmd and shlex.split(s[label])[2:3] != [rp.ROBODOJO_REPO]]
                if clash:
                    raise EditError(f"{', '.join(clash)} 组的 {label} 用的是另一个 SimReady 模型(挂进 Assets 都叫 "
                                    f"SimReady_{label},会冲突):用同一个链接,或者换个 label 名")
            new[label] = cmd
            out.append({"row": i, "label": label, "link": cmd, "info": describe_command(cmd)})
        except EditError as error:
            errors[i] = str(error)
            out.append({"row": i, "label": label, "link": link, "error": str(error)})
    added = [k for k in new if k not in old]
    changed = [k for k in new if k in old and new[k] != old[k]]
    removed = [k for k in old if k not in new]
    parts = (f"新增 {', '.join(added)}" if added else "", f"改了 {', '.join(changed)}" if changed else "",
             f"删掉 {', '.join(removed)}" if removed else "")
    diff = "; ".join(x for x in parts if x) or "没有改动"
    result = {"rows": out, "errors": errors, "diff": diff, "version": _assets_version(old)}
    if errors or dry_run:
        return result
    if _assets_version(old) != version:
        raise EditError("资产 JSON 里这个组在你打开之后被改过了(可能是 Claude 或终端里改的),关掉重新打开再填")
    if diff == "没有改动":
        return {**result, "message": "没有改动"}
    raw = rp.ASSETS_JSON.read_text(encoding="utf-8") if rp.ASSETS_JSON.exists() else "{}"
    data[group] = new
    rp.ASSETS_JSON.write_text(_dump(data, _indent(raw)), encoding="utf-8")
    message = f"已写回 task/{rp.ASSETS_JSON.name}[{group}]:{diff}。下一步:ingest 格的「⬇ 下载资产」"
    return {**result, "message": message, "version": _assets_version(new)}


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("show", "check"):
        s = sub.add_parser(name)
        s.add_argument("group")
    a = ap.parse_args()
    try:
        data = assets_load(a.group)
    except EditError as error:
        print(error, file=sys.stderr)
        return 2
    print(json.dumps(data, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
