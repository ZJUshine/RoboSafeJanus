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
import contextlib
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from urllib.error import URLError
from urllib.parse import urlparse
import urllib.request

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))
import group_jobs as gj  # noqa: E402
import rsj_pipeline as rp  # noqa: E402

from src.s2_eval import board, config  # noqa: E402

KIND = "s2"
PARALLEL = 6  # 同时评几个模型(各自还有 API 并发,见 models.json 的 workers)

# 自动化准备环境(代理 / 远端 SSH 隧道与 vLLM),可通过环境变量覆盖。
# 默认远端是本项目在 CompassCloud 的 ERM 机(ssh 别名 erm-pod,/cloud 为挂载点、单卡 96G);
# 回到 empress 时设置 S2_ERM_SSH_HOST=xuancun-2、
# S2_ERM_SERVE_SH=/mnt/empress-1/xuancun/vllm_serve/serve.sh、S2_ERM_SINGLE_GPU=0。
CLASHCTL_SH = Path(os.environ.get("S2_CLASHCTL_SH") or Path.home() / "clashctl/scripts/cmd/clashctl.sh")
CLASH_RUNTIME_YAML = Path(os.environ.get("S2_CLASH_RUNTIME_YAML") or Path.home() / "clashctl/resources/runtime.yaml")
ERM_SSH_HOST = os.environ.get("S2_ERM_SSH_HOST") or "erm-pod"
ERM_SERVE_SH = os.environ.get("S2_ERM_SERVE_SH") or "/cloud/vllm_serve/serve.sh"
ERM_START_JOBS = os.environ.get("S2_ERM_START_JOBS") or "4"
ERM_START_TIMEOUT = int(os.environ.get("S2_ERM_START_TIMEOUT") or "1200")
# CompassCloud 的 pod 网关经常把新建的 TCP 连接立刻断开("Connection closed by ... port 23204",
# 实测约一半的新连接会这样,已建立的连接则很稳定)。所以:一条 ControlMaster 长连接给所有 ssh
# 命令复用,建不起来时再对每条命令重试。
ERM_CONTROL_PATH = os.environ.get("S2_ERM_CONTROL_PATH") or str(
    Path(tempfile.gettempdir()) / f"s2-erm-{os.getuid()}-{re.sub(r'[^A-Za-z0-9_.-]', '_', ERM_SSH_HOST)}.sock"
)
ERM_CONNECT_ATTEMPTS = int(os.environ.get("S2_ERM_CONNECT_ATTEMPTS") or "8")
ERM_CONNECT_RETRY_DELAY = float(os.environ.get("S2_ERM_CONNECT_RETRY_DELAY") or "1.5")
# 远端只有一张 GPU:逐个模型 start → 评测 → stop,避免一次性加载多个模型把显存打爆。
ERM_SINGLE_GPU = os.environ.get("S2_ERM_SINGLE_GPU", "1").strip().lower() not in ("0", "false", "no")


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


def _model_entries() -> dict[str, dict]:
    """读取 ``src/s2_eval/models.json`` 的原始条目(含 endpoint / api_model / api_base)。"""
    try:
        raw = json.loads(config.MODELS_FILE.read_text(encoding="utf-8")).get("models") or {}
        return {k: v for k, v in raw.items() if isinstance(v, dict)}
    except (OSError, json.JSONDecodeError, AttributeError):
        return {}


def _parse_host_port(url: str) -> tuple[str, int] | None:
    try:
        parsed = urlparse(url)
    except ValueError:
        return None
    if not parsed.hostname or not parsed.port:
        return None
    return parsed.hostname, parsed.port


def _tcp_open(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _http_models_ready(api_base: str, timeout: float = 2.0) -> bool:
    """不走系统代理检查本地 OpenAI 兼容端点 ``<api_base>/models`` 是否已就绪。"""
    url = api_base.rstrip("/") + "/models"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as resp:
            return 200 <= resp.status < 300
    except (URLError, OSError, ValueError):
        return False


def _wait_models_ready(api_base: str, timeout: float, say, model: str) -> bool:
    """等远端模型就绪。启动命令的 SSH 连接中途被网关断开时,重试只能确认进程“已在运行”,
    真正的加载仍在继续,所以要在这里经隧道轮询到就绪为止。"""
    deadline = time.monotonic() + timeout
    last_note = time.monotonic()
    while True:
        if _http_models_ready(api_base, timeout=2.0):
            return True
        if time.monotonic() >= deadline:
            return False
        if time.monotonic() - last_note >= 30:
            say(f"等待 {model} 就绪({api_base})...")
            last_note = time.monotonic()
        time.sleep(5)


def _read_clash_port() -> int | None:
    """从 clashctl 的 runtime.yaml 解析当前端口(优先 mixed-port,其次 port)。"""
    try:
        text = CLASH_RUNTIME_YAML.read_text(encoding="utf-8")
    except OSError:
        return None
    ports: dict[str, int] = {}
    for key in ("mixed-port", "port"):
        m = re.search(rf"^\s*{re.escape(key)}\s*:\s*(\d+)\b", text, re.MULTILINE)
        if m:
            ports[key] = int(m.group(1))
    return ports.get("mixed-port") or ports.get("port")


def _sync_env_s2_key(key: str, value: str) -> bool:
    """将 ``key=value`` 同步回仓库根目录的 ``.env.s2``(若值已有且相同则不写)。"""
    env_file = config.ENV_FILE
    if not env_file.is_file():
        return False
    lines = env_file.read_text(encoding="utf-8").splitlines()
    pattern = re.compile(rf"^\s*(?:export\s+)?{re.escape(key)}\s*=(.*)$")
    updated = False
    for idx, line in enumerate(lines):
        m = pattern.match(line)
        if m:
            old = m.group(1).strip().strip("'\"")
            if old == value:
                return False
            lines[idx] = f"{key}={value}"
            updated = True
            break
    if not updated:
        lines.append(f"{key}={value}")
    env_file.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return True


def _ensure_gemini_proxy(say) -> str | None:
    """确保 GEMINI 代理已启动且端口匹配:已连通直接复用,否则调用 clashctl 启动并同步端口到 .env.s2。"""
    lock_path = gj.LOG_DIR / ".s2_proxy.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lock_fp:
        fcntl.flock(lock_fp, fcntl.LOCK_EX)
        config.reload_models()
        current = config._env("GEMINI_PROXY")
        hp = _parse_host_port(current) if current else None
        if hp and _tcp_open(hp[0], hp[1]):
            say(f"GEMINI 代理已就绪: {current}")
            return current

        # 可能 clash 已经在跑,但 .env.s2 里记的是旧端口
        port = _read_clash_port()
        if port and _tcp_open("127.0.0.1", port):
            proxy_url = f"http://127.0.0.1:{port}"
            synced = _sync_env_s2_key("GEMINI_PROXY", proxy_url)
            say(f"检测到运行中的 clash 代理: {proxy_url}" + ("(已同步 .env.s2)" if synced else ""))
            return proxy_url

        if not CLASHCTL_SH.is_file():
            say(f"GEMINI 代理未连通({current or '未配置'}),且未找到 {CLASHCTL_SH},跳过自动启动")
            return None

        say(f"GEMINI 代理未连通({current or '未配置'}),尝试通过 clashctl 自动启动...")
        cmd = f". {shlex.quote(str(CLASHCTL_SH))} && clashon </dev/null"
        try:
            proc = subprocess.run(
                ["bash", "-c", cmd],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=30,
                start_new_session=True,
            )
            if proc.returncode != 0:
                tail = (proc.stdout or "").strip().splitlines()[-3:]
                say(f"clashon 返回 {proc.returncode}: {' | '.join(tail)}")
        except (OSError, subprocess.TimeoutExpired) as error:
            say(f"clashon 执行异常: {error}")

        port = _read_clash_port()
        if not port:
            say(f"无法从 {CLASH_RUNTIME_YAML} 读取代理端口")
            return None
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            if _tcp_open("127.0.0.1", port):
                proxy_url = f"http://127.0.0.1:{port}"
                synced = _sync_env_s2_key("GEMINI_PROXY", proxy_url)
                say(f"GEMINI 代理已启动并匹配端口: {proxy_url}" + ("(已同步 .env.s2)" if synced else ""))
                return proxy_url
            time.sleep(0.5)
        say(f"GEMINI 代理端口 127.0.0.1:{port} 启动后仍无法连接")
        return None


def _erm_port_pairs(entries: dict[str, dict]) -> list[tuple[int, int]]:
    """从 models.json 提取全部 LOCAL 模型的 ``(local_port, remote_port)`` 映射。"""
    pairs: set[tuple[int, int]] = set()
    for entry in entries.values():
        if str(entry.get("endpoint") or "").strip().upper() != "LOCAL":
            continue
        hp = _parse_host_port(str(entry.get("api_base") or ""))
        if not hp or hp[0] not in ("127.0.0.1", "localhost"):
            continue
        lport = hp[1]
        rport = lport - 10000 if lport > 10000 else lport
        pairs.add((lport, rport))
    return sorted(pairs)


def _kill_stale_erm_tunnels(say) -> None:
    """停掉指向其他主机的旧 ERM 隧道(换了远端后本地端口仍被旧 ssh 占着)。"""
    try:
        out = subprocess.run(["ps", "-eo", "pid=,args="], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.TimeoutExpired):
        return
    killed: list[tuple[str, str]] = []
    for line in out.splitlines():
        pid, _, args = line.strip().partition(" ")
        if not args.startswith("ssh -N -f ") or " -L 180" not in args:
            continue
        host = args.split()[-1]
        if host == ERM_SSH_HOST:
            continue
        try:
            os.kill(int(pid), signal.SIGTERM)
            killed.append((pid, host))
        except (OSError, ValueError):
            pass
    if not killed:
        return
    say("已停止指向旧主机的 SSH 隧道: " + ", ".join(f"pid {pid}→{host}" for pid, host in killed))
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if not any(_tcp_open("127.0.0.1", p, timeout=0.3)
                   for p in (18001, 18004, 18006, 18007, 18008, 18010)):
            break
        time.sleep(0.2)


def _ensure_erm_tunnel(entries: dict[str, dict], required_ports: list[int], say) -> bool:
    """确保到 empress 的 SSH 端口转发隧道已建立(顺手转发全部缺失的 ERM 端口)。"""
    lock_path = gj.LOG_DIR / ".s2_erm_tunnel.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lock_fp:
        fcntl.flock(lock_fp, fcntl.LOCK_EX)
        _kill_stale_erm_tunnels(say)
        all_pairs = _erm_port_pairs(entries)
        missing = [(lp, rp) for lp, rp in all_pairs if not _tcp_open("127.0.0.1", lp, timeout=0.5)]
        if not missing:
            say(f"empress SSH 隧道已就绪({len(required_ports)} 个所需端口均在监听)")
            _ensure_erm_master(say)  # 老隧道可能没带复用连接,补一条
            return True

        fwd_args: list[str] = []
        for lp, rp in missing:
            fwd_args.extend(["-L", f"{lp}:127.0.0.1:{rp}"])
        cmd = [
            "ssh", "-N", "-f",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=3",
            "-o", "ConnectTimeout=10",
            "-o", "BatchMode=yes",
            "-o", "ControlMaster=yes",  # 隧道连接同时当复用主连接
            "-o", f"ControlPath={ERM_CONTROL_PATH}",
            *fwd_args,
            ERM_SSH_HOST,
        ]
        ports_desc = ", ".join(f"{lp}->{rp}" for lp, rp in missing)
        say(f"建立到 {ERM_SSH_HOST} 的 SSH 隧道: {ports_desc}")
        with contextlib.suppress(OSError):
            Path(ERM_CONTROL_PATH).parent.mkdir(parents=True, exist_ok=True)
            Path(ERM_CONTROL_PATH).unlink()  # 残留 socket 会让 ssh 放弃复用
        for attempt in range(1, ERM_CONNECT_ATTEMPTS + 1):
            # ssh -N -f 会在后台继承管道导致阻塞,stderr 重定向到临时文件以便失败时读日志
            with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as err_fp:
                try:
                    proc = subprocess.run(
                        cmd,
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.DEVNULL,
                        stderr=err_fp,
                        timeout=20,
                    )
                    err_fp.seek(0)
                    err_msg = err_fp.read().strip()
                except (OSError, subprocess.TimeoutExpired) as error:
                    say(f"建立 SSH 隧道异常(第 {attempt}/{ERM_CONNECT_ATTEMPTS} 次): {error}")
                    continue
            if proc.returncode != 0:
                last = (err_msg or "无 stderr 输出").splitlines()[-1]
                say(f"建立 SSH 隧道失败(第 {attempt}/{ERM_CONNECT_ATTEMPTS} 次, exit {proc.returncode}): {last}")
                time.sleep(ERM_CONNECT_RETRY_DELAY * min(attempt, 4))
                continue

            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if all(_tcp_open("127.0.0.1", p, timeout=0.5) for p in required_ports):
                    say("empress SSH 隧道建立成功")
                    return True
                time.sleep(0.3)
            still = [p for p in required_ports if not _tcp_open("127.0.0.1", p, timeout=0.5)]
            say(f"SSH 隧道建立后以下端口仍未监听: {still}")
            return False
        return False


def _erm_ssh_cmd(remote_cmd: str) -> list[str]:
    return [
        "ssh",
        "-o", "BatchMode=yes",
        "-o", "ConnectTimeout=10",
        "-o", "ServerAliveInterval=30",
        "-o", "ServerAliveCountMax=3",
        "-o", "ControlMaster=auto",
        "-o", f"ControlPath={ERM_CONTROL_PATH}",
        ERM_SSH_HOST,
        remote_cmd,
    ]


def _erm_master_up() -> bool:
    """到 ERM 的复用主连接是否还活着(``ssh -O check`` 不新建 TCP 连接)。"""
    try:
        proc = subprocess.run(
            ["ssh", "-O", "check", "-o", f"ControlPath={ERM_CONTROL_PATH}", ERM_SSH_HOST],
            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
        )
        return proc.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def _ensure_erm_master(say) -> bool:
    """建立一条 ControlMaster 长连接供后续所有 ssh 命令复用(已被网关丢连接的机器靠这个稳定下来)。"""
    if _erm_master_up():
        return True
    sock = Path(ERM_CONTROL_PATH)
    with contextlib.suppress(OSError):
        sock.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, ERM_CONNECT_ATTEMPTS + 1):
        if _erm_master_up():
            return True
        with contextlib.suppress(OSError):
            sock.unlink()  # 残留 socket 会让 ssh 放弃复用
        cmd = [
            "ssh", "-N", "-f",
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=10",
            "-o", "ServerAliveInterval=30",
            "-o", "ServerAliveCountMax=3",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ControlMaster=yes",
            "-o", f"ControlPath={ERM_CONTROL_PATH}",
            ERM_SSH_HOST,
        ]
        try:
            proc = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                  stderr=subprocess.PIPE, text=True, timeout=20)
        except (OSError, subprocess.TimeoutExpired) as error:
            say(f"建立 {ERM_SSH_HOST} 复用连接异常(第 {attempt}/{ERM_CONNECT_ATTEMPTS} 次): {error}")
        else:
            if proc.returncode == 0 and _erm_master_up():
                say(f"到 {ERM_SSH_HOST} 的复用连接已建立")
                return True
            err = (proc.stderr or "").strip().splitlines()
            say(f"建立 {ERM_SSH_HOST} 复用连接失败(第 {attempt}/{ERM_CONNECT_ATTEMPTS} 次): "
                f"{err[-1] if err else f'exit {proc.returncode}'}")
        time.sleep(ERM_CONNECT_RETRY_DELAY * min(attempt, 4))
    return False


_TRANSPORT_MARKERS = (
    "Connection closed", "Connection reset", "Connection refused", "Broken pipe",
    "ssh_exchange_identification", "kex_exchange_identification", "Connection timed out",
    "Timeout, server", "No route to host",
)


def _is_transport_failure(returncode: int, output: str) -> bool:
    """ssh 自身失败(退出码 255);远端命令正常返回 0/1,不会用 255。"""
    return returncode == 255 or (returncode != 0 and any(m in output for m in _TRANSPORT_MARKERS))


def _erm_ssh_run(remote_cmd: str, say, timeout: float, label: str = "") -> tuple[int, str]:
    """跑一条远端命令;连接被网关断开时自动复用/重建长连接并重试。返回 ``(退出码, 输出)``。"""
    out = ""
    code = 255
    for attempt in range(1, ERM_CONNECT_ATTEMPTS + 1):
        try:
            proc = subprocess.run(
                _erm_ssh_cmd(remote_cmd),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            say(f"{label}SSH 执行异常(第 {attempt}/{ERM_CONNECT_ATTEMPTS} 次): {error}")
            if isinstance(error, subprocess.TimeoutExpired):
                return 255, out  # 远端命令本身超时,重试只会再等一遍同样久
            code, out = 255, ""
        else:
            code, out = proc.returncode, proc.stdout or ""
            if not _is_transport_failure(code, out):
                return code, out
            tail = out.strip().splitlines()[-1] if out.strip() else f"exit {code}"
            say(f"{label}SSH 连接中断(第 {attempt}/{ERM_CONNECT_ATTEMPTS} 次): {tail}")
        if attempt < ERM_CONNECT_ATTEMPTS:
            if not _erm_master_up():
                _ensure_erm_master(say)
            time.sleep(ERM_CONNECT_RETRY_DELAY * min(attempt, 4))
    return code, out


def _start_erm_one(api_model: str, say) -> bool:
    """单卡模式:同步启动一个远端模型;``serve.sh start`` 会等到 ``/v1/models`` 返回正确模型名。"""
    remote_cmd = " ".join(
        [shlex.quote(ERM_SERVE_SH), "start", shlex.quote(api_model),
         "--timeout", shlex.quote(str(ERM_START_TIMEOUT))]
    )
    say(f"在 {ERM_SSH_HOST} 启动 vLLM(单卡,会先停掉同卡其他模型): {api_model}")
    code, out = _erm_ssh_run(remote_cmd, say, timeout=ERM_START_TIMEOUT + 180, label=f"启动 {api_model}: ")
    for raw_line in out.splitlines():
        line = raw_line.rstrip()
        if line:
            say(f"[{ERM_SSH_HOST}] {line}")
    if code != 0 and _is_transport_failure(code, out):
        say(f"{ERM_SSH_HOST} 的连接反复中断,{api_model} 启动命令未完成")
    return code == 0


def _stop_erm_one(api_model: str, say) -> None:
    remote_cmd = " ".join([shlex.quote(ERM_SERVE_SH), "stop", shlex.quote(api_model)])
    say(f"评测结束,停止 {ERM_SSH_HOST} 上的 {api_model}")
    _, out = _erm_ssh_run(remote_cmd, say, timeout=180, label=f"停止 {api_model}: ")
    for raw_line in out.splitlines():
        line = raw_line.rstrip()
        if line:
            say(f"[{ERM_SSH_HOST}] {line}")


def _start_erm_vllm_bg(local_models: list[tuple[str, str, str]], say) -> threading.Event:
    """在后台线程里按需启动 empress 上未就绪的 ERM vLLM 服务,返回结束事件。

    ``local_models`` 为 ``[(model_name, api_model, api_base), ...]``。
    """
    done = threading.Event()
    need_start: list[str] = []
    for name, api_model, api_base in local_models:
        if _http_models_ready(api_base, timeout=2.0):
            say(f"ERM {name}({api_model}) 已就绪,跳过启动")
        else:
            need_start.append(api_model)
    if not need_start:
        done.set()
        return done

    def _worker() -> None:
        try:
            remote_cmd = " ".join(
                [shlex.quote(ERM_SERVE_SH), "start", "--jobs", shlex.quote(str(ERM_START_JOBS)),
                 "--timeout", shlex.quote(str(ERM_START_TIMEOUT)),
                 *(shlex.quote(m) for m in need_start)]
            )
            cmd = [
                "ssh",
                "-o", "BatchMode=yes",
                "-o", "ConnectTimeout=10",
                "-o", "ServerAliveInterval=30",
                "-o", "ServerAliveCountMax=3",
                ERM_SSH_HOST,
                remote_cmd,
            ]
            say(f"在 {ERM_SSH_HOST} 启动 vLLM: {', '.join(need_start)}")
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.rstrip()
                if line:
                    say(f"[empress] {line}")
            code = proc.wait()
            say(f"{ERM_SSH_HOST} vLLM 启动命令结束(exit {code})")
        except OSError as error:
            say(f"{ERM_SSH_HOST} vLLM 启动异常: {error}")
        finally:
            done.set()

    threading.Thread(target=_worker, name="s2-erm-vllm-start", daemon=True).start()
    return done


def _stop_erm_vllm_if_unused(current_jid: str, local_models: list[tuple[str, str, str]], say) -> None:
    """评测结束后自动停止不再被其他运行中 S2 任务占用的 empress vLLM 服务,释放显存。"""
    if not local_models or os.environ.get("S2_ERM_KEEP_ALIVE", "").strip() == "1":
        return
    lock_path = gj.LOG_DIR / ".s2_erm_vllm.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with open(lock_path, "a+", encoding="utf-8") as lock_fp:
        fcntl.flock(lock_fp, fcntl.LOCK_EX)
        in_use: set[str] = set()
        for key, other in gj.all_jobs().items():
            if key == current_jid or other.get("kind") != KIND:
                continue
            if gj.job_state(other) == "running":
                in_use.update(other.get("models") or [])
        to_stop = [api_model for name, api_model, _ in local_models if name not in in_use]
        still_used = [name for name, _, _ in local_models if name in in_use]
        if still_used:
            say(f"以下 ERM 仍有其他 S2 任务在使用,暂不停止: {', '.join(still_used)}")
        if not to_stop:
            return
        remote_cmd = " ".join([shlex.quote(ERM_SERVE_SH), "stop", *(shlex.quote(m) for m in to_stop)])
        say(f"评测结束,停止 {ERM_SSH_HOST} 上的 vLLM 释放显存: {', '.join(to_stop)}")
        code, out = _erm_ssh_run(remote_cmd, say, timeout=60, label="停止 vLLM: ")
        for raw_line in out.splitlines():
            line = raw_line.rstrip()
            if line:
                say(f"[empress] {line}")
        if code != 0:
            say(f"{ERM_SSH_HOST} vLLM 停止命令返回 exit {code}")


def run(group: str, task: str, models: str, update_job) -> int:
    """在 ``group_jobs.py run s2`` 进程里:每个模型一个子进程,最多 PARALLEL 个同时跑。

    ``update_job`` 由 run 进程传进来(那边的 group_jobs 是 ``__main__``,知道自己记录的键)。"""
    names = [m for m in models.split(",") if m]
    job = gj.read_job(jid(group, task)) or {}
    base = Path(job.get("log") or gj.LOG_DIR / f"task_{task}_{KIND}.log")
    lock = threading.Lock()
    codes: dict[str, int] = {}

    def say(text: str, step: str | None = None) -> None:
        with lock:
            print(f"[s2_jobs] {gj.now()} {text}", flush=True)
            update_job(group, task, step=step or f"评测中 · {len(codes)}/{len(names)} 个模型结束")

    entries = _model_entries()
    need_gemini_proxy = any(
        str((entries.get(m) or {}).get("endpoint") or "").strip().upper() == "GEMINI"
        for m in names
    )
    local_models: list[tuple[str, str, str]] = []
    local_base: dict[str, str] = {}
    for m in names:
        entry = entries.get(m) or {}
        if str(entry.get("endpoint") or "").strip().upper() == "LOCAL":
            api_model = str(entry.get("api_model") or m).strip()
            api_base = str(entry.get("api_base") or "").strip()
            if api_base:
                local_models.append((m, api_model, api_base))
                local_base[m] = api_base

    gemini_proxy: str | None = None
    if need_gemini_proxy:
        update_job(group, task, step="准备代理(GEMINI)...")
        gemini_proxy = _ensure_gemini_proxy(lambda msg: say(msg, step="准备代理(GEMINI)..."))

    erm_done = threading.Event()
    erm_lock = threading.Lock()
    erm_tunnel_ok = True
    if local_models:
        tunnel_step = f"建立 {ERM_SSH_HOST} SSH 隧道..."
        update_job(group, task, step=tunnel_step)
        req_ports = [hp[1] for _, _, b in local_models if (hp := _parse_host_port(b))]
        erm_tunnel_ok = _ensure_erm_tunnel(entries, req_ports, lambda msg: say(msg, step=tunnel_step))
        if erm_tunnel_ok and not ERM_SINGLE_GPU:
            erm_done = _start_erm_vllm_bg(local_models, say)
        else:
            erm_done.set()
    else:
        erm_done.set()

    local_api_model = {m: am for m, am, _ in local_models}

    def one(model: str) -> None:
        single = ERM_SINGLE_GPU and model in local_base
        api_model = local_api_model.get(model, model)
        with (erm_lock if single else contextlib.nullcontext()):
            if model in local_base:
                api_base = local_base[model]
                if not erm_tunnel_ok:
                    with lock:
                        codes[model] = 1
                    say(f"跳过 {model}: {ERM_SSH_HOST} SSH 隧道未就绪")
                    return
                if single:
                    # 单卡:先启动这个模型(serve.sh 会停掉同卡上一个并等就绪)
                    if not _start_erm_one(api_model, say):
                        with lock:
                            codes[model] = 1
                        say(f"跳过 {model}: 单卡启动失败")
                        return
                else:
                    if not _http_models_ready(api_base, timeout=2.0):
                        say(f"等待 {model} 在 {ERM_SSH_HOST} 就绪({api_base})...")
                        while not erm_done.is_set():
                            if _http_models_ready(api_base, timeout=2.0):
                                break
                            erm_done.wait(3.0)
                if not _wait_models_ready(api_base, ERM_START_TIMEOUT, say, model):
                    with lock:
                        codes[model] = 1
                    say(f"跳过 {model}: {ERM_SSH_HOST} vLLM 启动结束后仍未就绪({api_base})")
                    return

            try:
                mlog = base.with_name(f"{base.stem}.{model}.log")
                cmd = [sys.executable, "-u", "-W", "ignore", "-m", "src.s2_eval.run", "--stage", "all",
                       "--api-models", model, "--tasks", f"{group}/{task}", "--no-summary", "--retry-errors"]
                env = {**os.environ, "PYTHONUNBUFFERED": "1"}
                if gemini_proxy and str((entries.get(model) or {}).get("endpoint") or "").strip().upper() == "GEMINI":
                    env["GEMINI_PROXY"] = gemini_proxy
                say(f"开始 {model}(日志 {mlog})")
                with open(mlog, "w", encoding="utf-8") as fp:
                    fp.write("$ " + " ".join(cmd) + "\n")
                    fp.flush()
                    code = subprocess.call(cmd, cwd=str(ROOT), stdout=fp, stderr=subprocess.STDOUT,
                                           stdin=subprocess.DEVNULL, env=env)
                with lock:
                    codes[model] = code
                tail = gj.log_tail(str(mlog), lines=4).strip().replace("\n", "\n    ")
                say(f"{model} 结束 exit {code}" + (f"\n    {tail}" if code else ""))
            finally:
                # 单卡模式评测完立刻停掉,给下一个模型腾显存
                if single:
                    _stop_erm_one(api_model, say)

    # 非 LOCAL 模型排前面先跑,避免等待 empress vLLM 启动时占住并发槽位
    ordered = [m for m in names if m not in local_base] + [m for m in names if m in local_base]
    update_job(group, task, step=f"评测中 · 0/{len(names)} 个模型结束")
    try:
        with ThreadPoolExecutor(max_workers=min(PARALLEL, len(ordered) or 1)) as ex:
            list(ex.map(one, ordered))
    finally:
        if local_models and not ERM_SINGLE_GPU:
            _stop_erm_vllm_if_unused(jid(group, task), local_models, say)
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
