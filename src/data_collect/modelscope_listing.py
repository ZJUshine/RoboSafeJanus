"""ModelScope 仓库递归列文件:按子目录拆开列,绕开服务端"从仓库根目录递归列"不返回的问题。

2026-11-22 起 ``HubApi.list_repo_files(..., recursive=True)`` 对三个仓库都读超时(超时设到 400 s
也不返回),而带 ``Root=<子目录>`` 的递归列不到 1 s。所以先非递归列到 ``depth`` 层,再对每个
最深一层的目录并行递归列。返回值和 ``HubApi.list_repo_files`` 一样是 ``FileInfo`` 列表(含目录项)。
"""

from concurrent.futures import ThreadPoolExecutor
import fnmatch


def force_ipv4() -> None:
    """ModelScope 文件 CDN 有 A/AAAA 双栈,本机 IPv6 路由丢包严重,固定走 IPv4。"""
    import socket

    import urllib3.util.connection as urllib3_connection

    urllib3_connection.allowed_gai_family = lambda: socket.AF_INET


def matches(name: str, patterns) -> bool:
    """``name`` 命中 ``patterns`` 里任一 glob。"""
    return any(fnmatch.fnmatch(name, pattern) for pattern in patterns)


def _normalize(item):
    from modelscope_hub.types import FileInfo

    # 与 modelscope_hub.api.HubApi.list_repo_files 的字段映射一致
    return FileInfo.from_dict({
        "path": item.get("Path") or item.get("path") or item.get("Name") or "",
        "size": int(item.get("Size") or item.get("size") or 0),
        "blob_id": item.get("BlobId") or item.get("blob_id") or item.get("Sha256"),
        "sha256": item.get("Sha256") or item.get("sha256"),
        "type": item.get("Type") or item.get("type") or "blob",
        "last_modified": item.get("CommittedDate") or item.get("last_modified"),
        "lfs": item.get("Lfs") or item.get("lfs"),
    })


def _ls_non_recursive(legacy, repo_id, kind, revision, root):
    """非递归列一个目录。dataset 仓库用 ``repo/tree`` 翻页列全,避免 ``legacy.list_repo_files(recursive=False)`` 只取第 1 页(100 条)截断。"""
    if str(kind).lower() == "dataset":
        all_files = []
        page_number = 1
        page_size = 200
        while True:
            params = {
                "Revision": revision,
                "Recursive": "False",
                "PageNumber": page_number,
                "PageSize": page_size,
            }
            if root and root != "/":
                params["Root"] = root
            resp = legacy._request_repo_tree(
                f"datasets/{repo_id}/repo/tree",
                params,
                repo_id=repo_id,
                authorized=getattr(legacy, "_tree_reads_ok", False),
            )
            data = legacy._json_data(resp)
            if isinstance(data, list):
                files = data
            elif isinstance(data, dict):
                files = data.get("Files") or data.get("files") or []
            else:
                files = []
            all_files.extend(files)
            if len(files) < page_size:
                break
            page_number += 1
        return all_files
    return legacy.list_repo_files(repo_id, kind, revision=revision, recursive=False, root=root)


def list_repo_files(api, repo_id, repo_type, revision=None, depth=2, workers=16, max_split=4, top=None):
    """``repo_id`` 的全部文件(``FileInfo``,含目录项)。``depth`` 层以内逐层非递归列,其下按目录递归列。

    2026-11-23 起服务端递归列也慢(约 20 文件/秒),大目录(LeRobot v21 的单任务 800+ 文件)读超时。
    所以某个目录递归列失败时,改成非递归列它、再对它的子目录递归列,最多往下拆 ``max_split`` 层。
    """
    legacy = api.legacy
    kind = str(api._normalize_repo_type(repo_type))
    revision = revision or "master"

    def ls(root, recursive):
        if not recursive:
            return _ls_non_recursive(legacy, repo_id, kind, revision, root)
        return legacy.list_repo_files(repo_id, kind, revision=revision, recursive=True, root=root)

    def ls_recursive(root):
        try:
            return root, ls(root, True), None
        except Exception as error:  # noqa: BLE001 - split the directory and retry below
            return root, None, error

    def subdirs(listing):
        return [item["Path"] for item in listing if item.get("Type") == "tree"]

    items, level = [], [None]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(depth):
            dirs = []
            for listing in pool.map(lambda root: ls(root, False), level):
                if i == 0 and top:
                    listing = [item for item in listing if item.get("Path") == top]
                items.extend(listing)
                dirs.extend(subdirs(listing))
            level = dirs
            if not level:
                break
        for split in range(max_split + 1):
            failed = []
            for root, listing, error in pool.map(ls_recursive, level):
                if listing is None:
                    failed.append((root, error))
                else:
                    items.extend(listing)
            if not failed:
                break
            if split == max_split:
                raise failed[0][1]
            level = []
            for listing in pool.map(lambda root: ls(root, False), [root for root, _ in failed]):
                items.extend(listing)
                level.extend(subdirs(listing))
    unique = {}
    for item in items:
        info = _normalize(item)
        unique[info.path] = info
    return list(unique.values())


def list_repo_tree(api, repo_id, repo_type, depth, revision=None, workers=16, top=None):
    """``repo_id`` 前 ``depth`` 层的条目(``FileInfo``,目录和文件都有),全部用非递归列。

    只想知道"哪些任务文件夹在远端"时用它:不碰下面成千上万个文件,每层一轮并行请求、每个不到 1 s。
    """
    legacy = api.legacy
    kind = str(api._normalize_repo_type(repo_type))
    revision = revision or "master"

    def ls(root):
        return _ls_non_recursive(legacy, repo_id, kind, revision, root)

    items, level = [], [None]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(depth):
            dirs = []
            for listing in pool.map(ls, level):
                if i == 0 and top:
                    listing = [item for item in listing if item.get("Path") == top]
                items.extend(listing)
                dirs.extend(item["Path"] for item in listing if item.get("Type") == "tree")
            level = dirs
            if not level:
                break
    return [_normalize(item) for item in items]
