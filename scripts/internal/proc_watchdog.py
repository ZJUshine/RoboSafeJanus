#!/usr/bin/env python3
"""给 Isaac 子进程加看门狗:卡死就立刻杀掉它(连同 ffmpeg 等后代),让外层脚本开新进程续跑。

    python -u scripts/internal/proc_watchdog.py --progress REGEX [--idle S] [--first-idle S]
        [--fatal REGEX] [--fatal-grace S] [--timeout S] [--label NAME] -- <cmd> [args...]

子进程的 stdout/stderr 合并后原样转发到本进程 stdout(日志内容不变),同时按 ``\\r`` / ``\\n`` 切段检查:

- ``--progress``:进度行(采集 ``[collect] ``、评测 ``step: ``)。出第一条进度前最多等 ``--first-idle`` 秒
  (Isaac 启动、首次编 shader),之后两条进度之间最多 ``--idle`` 秒,超过就判定卡死。
  Kit 卡住时会每 2 分钟刷 zenity 之类的行,所以只认进度行,不认任意输出。
- ``--fatal``:致命报错(RTX descriptor set 耗尽、显存不足、设备丢失)。出现后 ``--fatal-grace`` 秒内
  没有新的进度行就判定卡死;期间又有进度就当没发生。
- ``--fatal-now``:出现就**立刻**杀掉(不等进度,退出码 125)。给"继续跑下去产出的数据一定不能用"的报错用——
  典型是 NGX(DLSS)建不起来:``Failed to create NGX context``,之后渲染图像发糊、偏色,采集 / 评测的数据全废
  (2026-11-24/25 的教训,见 ``scripts/internal/check_ngx.py``)。
- ``--timeout``:整个子进程的总时长上限(取代外层的 ``timeout`` 命令)。

判定卡死后给子进程及其全部后代发 SIGTERM,20 秒后 SIGKILL(卡死的 Isaac 常常不理 SIGTERM),退出码 124
(和 ``timeout`` 一致)。

外部停止:子进程和本进程在同一个进程组,看板 / 终端对进程组发的信号(INT → TERM → KILL)照旧直接到达
Isaac,和没有看门狗时一样。本进程收到 INT / TERM / HUP 时不马上退出,继续转发日志、等子进程收尾(TERM / HUP
另外转发给子进程,以防信号只发给了本进程;INT 不转发,免得 Isaac 收到两次、打断 ``simulation_app.close()``),
INT 后 25 秒、TERM / HUP 后 10 秒子进程还在就 SIGKILL;子进程结束后本进程以同一个信号结束,外层 bash 才会
跟着停,而不是当成普通失败再开一个进程。启动时就被忽略的信号(后台 ``cmd &`` 启动时的 SIGINT)保持忽略。
子进程正常结束时原样返回它的退出码。
"""

from __future__ import annotations

import argparse
import os
import re
import signal
import subprocess
import sys
import threading
import time

KILLED_RC = 124
FATAL_NOW_RC = 125  # --fatal-now 命中:立刻杀掉,产物不能用,调用方不要重试
TERM_GRACE_S = 20  # 卡死时 SIGTERM 之后等多久再 SIGKILL
STOP_GRACE_S = {signal.SIGINT: 25, signal.SIGTERM: 10, signal.SIGHUP: 10}  # 外部停止后等多久再 SIGKILL
DEFAULT_FATAL = (
    r"Unable to allocate descriptor sets"
    r"|ERROR_OUT_OF_DEVICE_MEMORY"
    r"|VK_ERROR_DEVICE_LOST"
)


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--progress", required=True, help="进度行的正则")
    parser.add_argument("--idle", type=float, default=600, help="两条进度行之间最多多少秒")
    parser.add_argument("--first-idle", type=float, default=1200, help="启动到第一条进度行最多多少秒")
    parser.add_argument("--fatal", default=DEFAULT_FATAL, help="致命报错的正则;空字符串表示不检查")
    parser.add_argument("--fatal-now", default="",
                        help="出现就立刻杀掉(退出码 125)的报错正则;空字符串表示不检查")
    parser.add_argument("--fatal-grace", type=float, default=120, help="致命报错后多少秒内没有进度就杀")
    parser.add_argument("--timeout", type=float, default=0, help="总时长上限(秒),0 表示不限")
    parser.add_argument("--label", default="watchdog", help="日志前缀")
    parser.add_argument("cmd", nargs=argparse.REMAINDER, help="-- 之后的子进程命令")
    args = parser.parse_args(argv)
    if args.cmd and args.cmd[0] == "--":
        args.cmd = args.cmd[1:]
    if not args.cmd:
        parser.error("missing command after --")
    return args


def process_tree(root: int) -> list[int]:
    """``root`` 及其全部后代的 pid(读 /proc;没有 /proc 时只返回 ``root``)。"""
    children: dict[int, list[int]] = {}
    try:
        entries = os.listdir("/proc")
    except OSError:
        return [root]
    for entry in entries:
        if not entry.isdigit():
            continue
        try:
            with open(f"/proc/{entry}/stat", "rb") as fp:
                stat = fp.read()
        except OSError:
            continue
        # comm 可能含空格和括号,ppid 在最后一个 ')' 之后的第二个字段
        fields = stat[stat.rfind(b")") + 2 :].split()
        if len(fields) > 1:
            children.setdefault(int(fields[1]), []).append(int(entry))
    tree, stack = [], [root]
    while stack:
        pid = stack.pop()
        tree.append(pid)
        stack.extend(children.get(pid, []))
    return tree


class Watchdog:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.progress_re = re.compile(args.progress.encode())
        self.fatal_re = re.compile(args.fatal.encode()) if args.fatal else None
        self.fatal_now_re = re.compile(args.fatal_now.encode()) if args.fatal_now else None
        self.fatal_now_line: str | None = None  # 第一次命中 --fatal-now 的那段输出
        self.lock = threading.Lock()
        self.start = time.monotonic()
        self.last_progress: float | None = None
        self.fatal_at: float | None = None
        self.fatal_line = ""
        self.proc: subprocess.Popen | None = None
        self.stop_signal = 0  # 第一次收到的外部停止信号
        self.stop_deadline: float | None = None  # 到这个时间子进程还在就 SIGKILL

    def log(self, msg: str) -> None:
        try:
            sys.stdout.buffer.write(f"[{self.args.label}] {time.strftime('%Y-%m-%d %H:%M:%S')} {msg}\n".encode())
            sys.stdout.buffer.flush()
        except OSError:
            pass

    def scan(self, segment: bytes) -> None:
        now = time.monotonic()
        with self.lock:
            if self.fatal_now_re is not None and self.fatal_now_line is None and self.fatal_now_re.search(segment):
                self.fatal_now_line = segment.decode(errors="replace").strip()[-200:]
            if self.progress_re.search(segment):
                self.last_progress = now
                self.fatal_at = None
            elif self.fatal_re is not None and self.fatal_at is None and self.fatal_re.search(segment):
                self.fatal_at = now
                self.fatal_line = segment.decode(errors="replace").strip()[-200:]

    def pump(self) -> None:
        """原样转发子进程输出,按 ``\\r`` / ``\\n`` 切段检查进度和致命报错。

        评测的 ``step: x / y`` 用 ``end="\\r"`` 原地刷新、不换行,所以不能按行读。"""
        assert self.proc is not None and self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        out = sys.stdout.buffer
        pending = b""
        while True:
            try:
                chunk = os.read(fd, 65536)
            except InterruptedError:
                continue
            if not chunk:
                break
            try:
                out.write(chunk)
                out.flush()
            except OSError:
                pass  # 读日志的一方没了也要继续看着子进程
            *segments, pending = re.split(rb"[\r\n]", pending + chunk)
            pending = pending[-65536:]
            for segment in segments:
                if segment:
                    self.scan(segment)
        if pending:
            self.scan(pending)

    def verdict(self) -> str | None:
        """卡死的原因;没卡死返回 None。"""
        now = time.monotonic()
        with self.lock:
            if self.args.timeout and now - self.start > self.args.timeout:
                return f"exceeded total timeout {self.args.timeout:.0f}s"
            if self.fatal_at is not None and now - self.fatal_at > self.args.fatal_grace:
                return f"fatal error and no progress for {self.args.fatal_grace:.0f}s: {self.fatal_line}"
            if self.last_progress is None:
                if now - self.start > self.args.first_idle:
                    return f"no progress line within {self.args.first_idle:.0f}s of start"
            elif now - self.last_progress > self.args.idle:
                return f"no progress line for {self.args.idle:.0f}s"
        return None

    def signal_tree(self, sig: int, pids: list[int] | None = None) -> list[int]:
        """给子进程及其后代发信号,返回发到的 pid。"""
        assert self.proc is not None
        pids = pids if pids is not None else process_tree(self.proc.pid)
        for pid in pids:
            try:
                os.kill(pid, sig)
            except (ProcessLookupError, PermissionError):
                pass
        return pids

    def kill_tree(self) -> None:
        """卡死时:SIGTERM 子进程树,TERM_GRACE_S 秒内没退就 SIGKILL;再 SIGKILL 一次收掉剩下的后代。"""
        assert self.proc is not None
        pids = self.signal_tree(signal.SIGTERM)  # 先记下整棵树:子进程退了以后后代会被过继,就找不到了
        deadline = time.monotonic() + TERM_GRACE_S
        while self.proc.poll() is None and time.monotonic() < deadline:
            time.sleep(0.2)
        if self.proc.poll() is None:
            pids = sorted(set(pids) | set(process_tree(self.proc.pid)))
        self.signal_tree(signal.SIGKILL, pids)
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass

    def on_signal(self, signum, _frame) -> None:
        """外部停止:记下信号和 SIGKILL 的期限,主循环继续转发日志、等子进程收尾。"""
        if not self.stop_signal:
            self.stop_signal = signum
            self.log(f"received {signal.Signals(signum).name}; waiting for the child to exit")
        deadline = time.monotonic() + STOP_GRACE_S.get(signum, 10)
        self.stop_deadline = deadline if self.stop_deadline is None else min(self.stop_deadline, deadline)
        if self.proc is not None and signum != signal.SIGINT:
            self.signal_tree(signum, [self.proc.pid])

    def run(self) -> int:
        for sig in STOP_GRACE_S:
            if signal.getsignal(sig) != signal.SIG_IGN:
                signal.signal(sig, self.on_signal)
        try:
            self.proc = subprocess.Popen(self.args.cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        except OSError as error:
            self.log(f"could not start {self.args.cmd[0]}: {error}")
            return 127
        reader = threading.Thread(target=self.pump, daemon=True)
        reader.start()
        killed = False
        while self.proc.poll() is None:
            if self.stop_deadline is not None:
                if not killed and time.monotonic() > self.stop_deadline:
                    self.log(f"child still alive after {signal.Signals(self.stop_signal).name}; SIGKILL")
                    self.signal_tree(signal.SIGKILL)
                    killed = True
            else:
                with self.lock:
                    fatal_now = self.fatal_now_line
                if fatal_now is not None:
                    self.log(f"hit --fatal-now, killing pid {self.proc.pid} and its descendants: {fatal_now}")
                    self.kill_tree()
                    reader.join(timeout=5)
                    return FATAL_NOW_RC
                reason = self.verdict()
                if reason:
                    self.log(f"child looks hung ({reason}); killing pid {self.proc.pid} and its descendants")
                    self.kill_tree()
                    reader.join(timeout=5)
                    return KILLED_RC
            time.sleep(0.5)
        reader.join(timeout=10)
        if self.stop_signal:
            # 以同一个信号结束自己:外层 bash 看到子进程是被信号杀的才会跟着停(SIGINT 尤其如此)
            sys.stdout.flush()
            signal.signal(self.stop_signal, signal.SIG_DFL)
            os.kill(os.getpid(), self.stop_signal)
            return 128 + self.stop_signal
        return self.proc.returncode if self.proc.returncode >= 0 else 128 - self.proc.returncode


def main() -> int:
    return Watchdog(parse_args(sys.argv[1:])).run()


if __name__ == "__main__":
    sys.exit(main())
