#!/usr/bin/env python3
"""检查本机的 ``libnvidia-ngx``(DLSS 用的 NGX 库)是否可用,评估 / 采集前先跑一次。

背景(2026-11-24/25):AutoDL 镜像里各驱动版本的 nvidia 库都是 **0 字节占位**,只把 cuda / ml / optix /
rtcore 等挂进容器,没挂 NGX。Isaac 启动时打印::

    [Error] [carb.graphics-vulkan.plugin] Failed to create NGX context.

之后 ``DEFAULT_RENDER_CONFIG`` 里的 ``antialiasing_mode: DLAA`` 和 DL denoiser 全部失效 → 渲染出来的
图像发糊、颗粒噪点、阴影/曝光不对(实测同 seed 与正常机器像素差 4.5–8.0,正常是 0.35–0.73)。采到的数据
和评测出来的轨迹都带着这个问题,所以**开跑前就挡掉**。

修法见 memory ``project-autodl-312-ngx-fix``:下载同版本 ``NVIDIA-Linux-x86_64-<驱动版本>.run``,
``--extract-only`` 只取 ``libnvidia-ngx.so.<驱动版本>``,``install -m0755`` 到库目录,
``ln -sfn`` 改 ``libnvidia-ngx.so.1``,再 ``ldconfig``。

用法::

    python scripts/internal/check_ngx.py            # 有问题时打印原因并以 1 退出
    python scripts/internal/check_ngx.py --quiet     # 正常时不打印

退出码: ``0`` 正常;``1`` 有问题(已打印原因和修法);``2`` 判断不了(找不到库,不阻断)。

环境变量 ``ROBOSAFEJANUS_ALLOW_NGX_FAIL=1`` 由调用方自己处理(见 ``scripts/eval_policy.sh`` /
``scripts/collect_data.sh``),本脚本只管判断。
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

LIB_DIRS = (
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib64",
    "/usr/lib",
    "/usr/local/nvidia/lib64",
)
# AutoDL 的占位文件是 0 字节;真库 4–6 MB。用一个宽松的下限区分它们。
MIN_SIZE = 1_000_000
FIX_HINT = (
    "修法:下载同版本 NVIDIA-Linux-x86_64-<驱动版本>.run → `sh <run> --extract-only` → 只取 "
    "libnvidia-ngx.so.<驱动版本> → `install -m0755` 到上面的库目录 → `ln -sfn libnvidia-ngx.so.<版本> "
    "libnvidia-ngx.so.1` → `ldconfig`(参照 memory project-autodl-312-ngx-fix)"
)


def driver_version() -> str | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=15,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for line in out.stdout.splitlines():
        line = line.strip()
        if re.fullmatch(r"\d+\.\d+(\.\d+)?", line):
            return line
    return None


def find_lib(lib_dirs: tuple[str, ...]) -> tuple[str, str, int] | None:
    """``(so.1 路径, 实际目标路径, 目标大小)``;找不到 ``None``。"""
    for d in lib_dirs:
        link = os.path.join(d, "libnvidia-ngx.so.1")
        if not os.path.exists(link) and not os.path.islink(link):
            continue
        target = os.path.realpath(link)
        try:
            size = os.stat(target).st_size
        except OSError:
            size = 0
        return link, target, size
    return None


def version_in_name(path: str) -> str | None:
    m = re.search(r"libnvidia-ngx\.so\.(\d+\.\d+(?:\.\d+)?)", os.path.basename(path))
    return m.group(1) if m else None


def in_ldconfig(name: str) -> bool:
    try:
        out = subprocess.run(["ldconfig", "-p"], capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return True  # 判断不了就别拦
    return name in out.stdout


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quiet", action="store_true", help="正常时不打印")
    ap.add_argument("--lib-dir", action="append", default=None,
                    help="在哪个目录里找(可多次;默认是常见库目录,测试时可指向临时目录)")
    args = ap.parse_args(argv)

    lib_dirs = tuple(args.lib_dir) if args.lib_dir else LIB_DIRS
    found = find_lib(lib_dirs)
    if found is None:
        # 找不到库文件:可能装了别的驱动布局(容器 / 非 Debian 系),不阻断,只提示
        print("[check_ngx] 警告:没找到 libnvidia-ngx.so.1,无法判断 NGX 是否可用(不阻断)", file=sys.stderr)
        return 2

    link, target, size = found
    problems: list[str] = []
    if size < MIN_SIZE:
        problems.append(f"{link} -> {target} 只有 {size} 字节(占位文件,不是真库)")
    drv = driver_version()
    libver = version_in_name(target)
    if drv and libver and drv != libver:
        problems.append(f"库版本 {libver} 和驱动版本 {drv} 不一致(库:{target})")
    if not problems and not in_ldconfig("libnvidia-ngx.so.1"):
        problems.append(f"{link} 存在但 ldconfig 里没有(加载器可能找不到),跑一次 `ldconfig`")

    if problems:
        print("[check_ngx] ❌ NGX(DLSS)不可用,Isaac 会报 'Failed to create NGX context',"
              "渲染图像会糊、偏色,采到的数据和评测结果都不能用:", file=sys.stderr)
        for p in problems:
            print(f"[check_ngx]   - {p}", file=sys.stderr)
        print(f"[check_ngx] {FIX_HINT}", file=sys.stderr)
        return 1

    if not args.quiet:
        print(f"[check_ngx] ✅ NGX 可用:{link} -> {target}({size} 字节,驱动 {drv or '未知'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
