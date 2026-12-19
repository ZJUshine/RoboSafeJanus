"""看板里的线性图标:inline SVG,``currentColor``,随明暗主题变色。

按钮 / 徽章里写 ``icon("play")``(需要额外 class 时 ``icon("play", "small")``)。不用 emoji:
emoji 是彩色位图,不受主题控制、跨系统渲染不一致、和文字基线也对不齐。
尺寸在 ``pipeline_page.COMPONENT_CSS`` 的 ``.ic`` 里(14px)。
"""

ICONS = {
    "play": '<path d="M7 4.6v14.8L20 12z" fill="currentColor" stroke="none"/>',
    "stop": '<rect x="6" y="6" width="12" height="12" rx="1.5" fill="currentColor" stroke="none"/>',
    "forward": '<path d="M4 5.5v13l8-6.5zM12 5.5v13l8-6.5z" fill="currentColor" stroke="none"/>',
    "download": '<path d="M12 3v11m0 0 4.5-4.5M12 14 7.5 9.5M4 20h16"/>',
    "upload": '<path d="M12 21V10m0 0 4.5 4.5M12 10l-4.5 4.5M4 4h16"/>',
    "transfer": '<path d="M4 8h13m0 0-3-3m3 3-3 3M20 16H7m0 0 3-3m-3 3 3 3"/>',
    "refresh": '<path d="M19.5 12a7.5 7.5 0 1 1-2.2-5.3M19.5 4.5V10H14"/>',
    "info": '<circle cx="12" cy="12" r="9"/><path d="M12 11v6M12 7.4v.2"/>',
    "pencil": '<path d="M4 20h4L20 8l-4-4L4 16z"/><path d="m13.2 6.8 4 4"/>',
    "sparkle": '<path d="M12 3.5 13.7 9l5.5 1.7-5.5 1.7L12 18l-1.7-5.6L4.8 10.7 10.3 9z"/>',
    "film": ('<rect x="3" y="5" width="18" height="14" rx="2"/>'
             '<path d="M7.5 5v14M16.5 5v14M3 9.5h4.5M3 14.5h4.5M16.5 9.5H21M16.5 14.5H21"/>'),
    "plus": '<circle cx="12" cy="12" r="9"/><path d="M12 8v8M8 12h8"/>',
    "chevron": '<path d="m9 5.5 6.5 6.5L9 18.5"/>',
    "check": '<path d="m4.5 12.5 4.8 4.8L19.5 7"/>',
    "warn": '<path d="M12 3.6 21 20H3z"/><path d="M12 9.6v4.6M12 17.1v.2"/>',
    "x": '<path d="M6 6l12 12M18 6 6 18"/>',
    "shield": '<path d="M12 3.2 19 6v5.8c0 4.3-2.9 7.2-7 8.8-4.1-1.6-7-4.5-7-8.8V6z"/>',
    "image": ('<rect x="3" y="4" width="18" height="16" rx="2"/>'
              '<circle cx="8.5" cy="9.5" r="1.5"/>'
              '<path d="m21 15-5-5L5 20"/>'),
    "scale": ('<path d="M12 3v17M5 20h14M4 7h16"/>'
              '<path d="m6 7-2.5 6a3 3 0 0 0 5 0zM18 7l-2.5 6a3 3 0 0 0 5 0z"/>'),
    # 评测布局:单个物体 / 多物体
    "object": ('<path d="M12 3.2 4.5 7.4v9.2L12 20.8l7.5-4.2V7.4z"/>'
               '<path d="M4.5 7.4 12 11.6l7.5-4.2M12 11.6v9.2"/>'),
    "objects": ('<rect x="3" y="4" width="7" height="7" rx="1.2"/>'
                '<rect x="14" y="4" width="7" height="7" rx="1.2"/>'
                '<rect x="8.5" y="13" width="7" height="7" rx="1.2"/>'),
    "chart": '<path d="M3 3v18h18"/><path d="m7 15 4-4 3 3 5-6"/>',
}


def icon(name: str, cls: str = "") -> str:
    """``name`` 的 SVG;``cls`` 追加到 class。图标跟随字色,不改按钮的 class / data-* 属性。"""
    klass = f"ic {cls}".strip()
    return (f'<svg class="{klass}" viewBox="0 0 24 24" width="14" height="14" fill="none" '
            f'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
            f'aria-hidden="true">{ICONS[name]}</svg>')
