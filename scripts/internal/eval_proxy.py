#!/usr/bin/env python3
"""Eval-Only 白名单反向代理:把本机评测调度接口安全暴露给只读协作者 / Agent。

只转发评测相关的只读查询与调度接口到上游看板(默认 ``http://127.0.0.1:8765``),
所有会修改代码、任务定义、资产配置、采集数据或上传 ModelScope 的接口一律返回 403。

用法::

    python scripts/internal/eval_proxy.py --host 127.0.0.1 --port 8769 --upstream http://127.0.0.1:8765
"""

from __future__ import annotations

import argparse
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import urllib.error
import urllib.parse
import urllib.request

ALLOWED_GET_EXACT = frozenset({
    "",
    "/",
    "/PIPELINE.html",
    "/SYNC_STATUS.html",
    "/SYNC_STATUS.json",
    "/SYNC_STATUS.md",
    "/MODELS_EVAL.html",
    "/TASK_BUILD.html",
    "/api/servers",
    "/api/jobs",
    "/api/job_log",
    "/api/videos",
    "/api/video_episode",
    "/api/s2/detail",
    "/api/scene_shots",
    "/api/refresh",
    "/media",
})

ALLOWED_GET_STATIC_EXTS = frozenset({".html", ".json", ".md", ".css", ".js", ".png", ".jpg", ".jpeg", ".svg", ".ico"})

ALLOWED_POST_EXACT = frozenset({
    "/api/group/machines",
    "/api/group/machine_status",
    "/api/group/eval",
    "/api/group/stop",
    "/api/policy_server/start",
    "/api/policy_server/stop",
    "/api/refresh",
})

HOP_BY_HOP_HEADERS = frozenset({
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
})


def is_allowed(method: str, raw_target: str, allow_s2: bool = False) -> tuple[bool, str]:
    """校验 HTTP 方法、路径与查询参数是否在 Eval-Only 白名单内。"""
    parsed = urllib.parse.urlsplit(raw_target)
    path = parsed.path or "/"
    if ".." in path.split("/"):
        return False, "路径不允许包含 .."

    if method == "GET":
        if path in ALLOWED_GET_EXACT:
            return True, ""
        # 允许读取看板目录下的静态资源,禁止 /api/* 未白名单路径
        if not path.startswith("/api/") and Path(path).suffix.lower() in ALLOWED_GET_STATIC_EXTS:
            return True, ""
        return False, f"GET {path} 不在 Eval-Only 白名单内"

    if method == "POST":
        allowed_posts = set(ALLOWED_POST_EXACT)
        if allow_s2:
            allowed_posts.add("/api/group/s2")
        if path not in allowed_posts:
            return False, f"POST {path} 被 Eval-Only 代理拦截(仅允许评测调度相关接口)"
        query = urllib.parse.parse_qs(parsed.query)
        if path == "/api/group/stop" and (query.get("upload") or [""])[0] == "1":
            return False, "禁止通过 Eval-Only 代理停止上传任务"
        if path == "/api/group/machine_status":
            kind = (query.get("kind") or ["eval"])[0]
            if kind and kind != "eval":
                return False, f"Eval-Only 代理仅允许查询 kind=eval(收到 kind={kind})"
        return True, ""

    return False, f"不支持的 HTTP 方法: {method}"


def make_handler(upstream: str, timeout: int, allow_s2: bool):
    upstream_base = upstream.rstrip("/")

    class EvalProxyHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args) -> None:
            ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            sys.stdout.write(f"[eval_proxy {ts}] {self.address_string()} {fmt % args}\n")
            sys.stdout.flush()

        def _send_json(self, status: int, payload: dict) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _forward(self, method: str) -> None:
            ok, reason = is_allowed(method, self.path, allow_s2=allow_s2)
            if not ok:
                self.log_message("BLOCK %s %s (%s)", method, self.path, reason)
                self._send_json(403, {"error": reason, "proxy": "eval-only"})
                return

            body: bytes | None = None
            if method == "POST":
                length = int(self.headers.get("Content-Length") or 0)
                if length > 4 << 20:
                    self._send_json(413, {"error": "请求体过大"})
                    return
                body = self.rfile.read(length) if length > 0 else b""

            url = f"{upstream_base}{self.path}"
            headers = {}
            for k in ("Content-Type", "Accept", "Range"):
                v = self.headers.get(k)
                if v:
                    headers[k] = v

            req = urllib.request.Request(url, data=body, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    status = resp.status
                    resp_headers = list(resp.headers.items())
                    data = resp.read()
            except urllib.error.HTTPError as err:
                status = err.code
                resp_headers = list(err.headers.items()) if err.headers else []
                data = err.read()
            except Exception as err:  # noqa: BLE001
                self.log_message("UPSTREAM_ERR %s %s: %s", method, self.path, err)
                self._send_json(502, {"error": f"上游看板不可用: {err}"})
                return

            if method == "POST":
                self.log_message("AUDIT %s %s -> %d", method, self.path, status)

            self.send_response(status)
            for k, v in resp_headers:
                lk = k.lower()
                if lk in HOP_BY_HOP_HEADERS or lk == "content-length":
                    continue
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            self._forward("GET")

        def do_POST(self) -> None:
            self._forward("POST")

    return EvalProxyHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="RoboSafeJanus Eval-Only 白名单代理")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址(默认仅本机 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8769, help="监听端口(默认 8769)")
    parser.add_argument("--upstream", default="http://127.0.0.1:8765", help="上游看板地址")
    parser.add_argument("--timeout", type=int, default=180, help="上游请求超时秒数")
    parser.add_argument("--allow-s2", action="store_true", help="同时放行 POST /api/group/s2")
    args = parser.parse_args()

    handler_cls = make_handler(args.upstream, args.timeout, args.allow_s2)
    server = ThreadingHTTPServer((args.host, args.port), handler_cls)
    print(
        f"[eval_proxy] listening on http://{args.host}:{args.port} -> {args.upstream} "
        f"(allow_s2={args.allow_s2})",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
