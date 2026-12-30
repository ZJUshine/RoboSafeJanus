#!/usr/bin/env python3
"""策略评测要的额外环境变量:唯一来源是仓库根的 ``.env.<短名>``(按策略)+ 进程环境。

2026-12-12 起不再维护 ``data/.cache/policy_env.json``:``.env.gpt6astra`` 这类文件既是 CLI
``source`` 的那份,也是看板 ``group_jobs`` 启动评测时读取的那份,改 key / 端点只改一处。

解析只认 ``KEY=VALUE`` / ``export KEY=VALUE``、成对引号和 ``$VAR`` / ``${VAR}`` 展开,**不执行**文件内容;
读不到的 key 由调用方决定算不算缺失。

2026-12-14 起 API 密钥统一只从这些文件读,本机和远端评测一样:远端评测时由看板所在机器读出,
随启动命令经 SSH 传给远端进程(不进 git;密钥文件落到远端也可以,如 `.env.s2`)。只在写文件那台机器上有意义的值(代理、
绝对路径、127.0.0.1 / localhost 端点)不带到远端,见 :func:`portable`;远端的这类值写在
``docs/servers.json`` 机器项的 ``policy_env``(只放路径 / 本机端点,不放密钥)。
"""

from __future__ import annotations

import os
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[2]

#: 策略名 -> 仓库根的 env 文件;没有条目的策略不需要额外环境变量
POLICY_ENV_FILES = {
    "GPT_6_Astra_Direct_EEF": ROOT / ".env.gpt6astra",
    "Fast_RUA": ROOT / ".env.fast_rua",
    "PEAR": ROOT / ".env.pear",
    "codex_harness_robodojo_llm": ROOT / ".env.codex_harness",
    "FluxVLA": ROOT / ".env.fluxvla",
    "LingBot_VLA": ROOT / ".env.lingbot_vla",
    "Awomo05": ROOT / ".env.awomo05",
    "Xiaomi_Robotics_1": ROOT / ".env.xiaomi_robotics_1",
    "GalaxeaVLA": ROOT / ".env.galaxeavla",
    "Liber_0_lite": ROOT / ".env.liber_0_lite",
    "Liber_0_preview": ROOT / ".env.liber_0_preview",
    "InternW0_delta": ROOT / ".env.internw0_delta",
    "WallX_API": ROOT / ".env.x2robot",
    "PokeBot_RoboAPI": ROOT / ".env.roboapi",
}

_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_]\w*)=(.*)$")
_REF = re.compile(r"\$\{([A-Za-z_]\w*)\}|\$([A-Za-z_]\w*)")


def env_file(policy: str) -> Path | None:
    """这个策略的环境文件(可能不存在),没有配置时返回 ``None``。"""
    return POLICY_ENV_FILES.get(policy)


def _value(raw: str, values: dict[str, str]) -> str:
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "\"'":
        raw = raw[1:-1]
    elif " #" in raw:  # 未加引号的值去掉行尾注释(` #` 起)
        raw = raw.split(" #", 1)[0].rstrip()

    def expand(match: re.Match[str]) -> str:
        name = match.group(1) or match.group(2)
        return values.get(name, os.environ.get(name, ""))

    return _REF.sub(expand, raw)


_ENV_CACHE: dict[tuple[str, int, int], dict[str, str]] = {}


def load_env_file(path: Path | None) -> dict[str, str]:
    """读一个 env 文件;不存在 / 读不了时返回空 dict(按 mtime / 大小缓存解析结果)。"""
    if path is None:
        return {}
    try:
        st = path.stat()
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return {}
    key = (str(path), st.st_mtime_ns, st.st_size)
    cached = _ENV_CACHE.get(key)
    if cached is not None:
        return dict(cached)
    values: dict[str, str] = {}
    for line in text.splitlines():
        found = _LINE.match(line)
        if found:
            name, raw = found.groups()
            values[name] = _value(raw, values)
    _ENV_CACHE[key] = dict(values)
    return values


_PROXY_VARS = frozenset({"http_proxy", "https_proxy", "no_proxy", "all_proxy",
                         "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "ALL_PROXY"})
_LOOPBACK = re.compile(r"^[a-z][a-z0-9+.-]*://(127\.\d+\.\d+\.\d+|localhost|0\.0\.0\.0|\[::1\])(:|/|$)", re.I)


def is_machine_local(name: str, value: str) -> bool:
    """这个值是否只在写 env 文件的那台机器上有意义(代理、绝对路径、回环地址端点)。"""
    v = value.strip()
    return name in _PROXY_VARS or v.startswith(("/", "~")) or bool(_LOOPBACK.match(v))


def portable(values: dict[str, str]) -> dict[str, str]:
    """去掉 :func:`is_machine_local` 的值,剩下的(密钥、云端 URL / 模型名等)可以原样带到远端。"""
    return {k: v for k, v in values.items() if not is_machine_local(k, v)}


def load_policy_env(policy: str) -> dict[str, str]:
    """这个策略 env 文件里的全部变量(不按白名单过滤)。"""
    return load_env_file(env_file(policy))
