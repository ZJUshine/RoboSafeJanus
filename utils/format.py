"""共享的显示格式化助手。"""


def human_bytes(
    value: float,
    *,
    base: int = 1024,
    digits: int = 1,
    max_unit: str = "TB",
    int_bytes: bool = False,
) -> str:
    """把字节数格式化成 ``"12.3 MB"`` 这样的字符串。

    ``base`` 控制 1000 / 1024 进制,``digits`` 控制小数位,``max_unit`` 限制最大单位,
    ``int_bytes`` 时 B 单位不带小数。
    """
    units = ("B", "KB", "MB", "GB", "TB")
    units = units[: units.index(max_unit) + 1]
    value = float(value)
    for unit in units:
        if value < base or unit == units[-1]:
            if unit == "B" and int_bytes:
                return f"{int(value)} B"
            return f"{value:.{digits}f} {unit}"
        value /= base
    return f"{value:.{digits}f} {units[-1]}"
