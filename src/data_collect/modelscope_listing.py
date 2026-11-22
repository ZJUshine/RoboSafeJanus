"""ModelScope 仓库递归列文件:按子目录拆开列,绕开服务端"从仓库根目录递归列"不返回的问题。

2026-11-22 起 ``HubApi.list_repo_files(..., recursive=True)`` 对三个仓库都读超时(超时设到 400 s
也不返回),而带 ``Root=<子目录>`` 的递归列不到 1 s。所以先非递归列到 ``depth`` 层,再对每个
最深一层的目录并行递归列。返回值和 ``HubApi.list_repo_files`` 一样是 ``FileInfo`` 列表(含目录项)。
"""

from concurrent.futures import ThreadPoolExecutor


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


def list_repo_files(api, repo_id, repo_type, revision=None, depth=2, workers=8):
    """``repo_id`` 的全部文件(``FileInfo``,含目录项)。``depth`` 层以内逐层非递归列,其下按目录递归列。"""
    legacy = api.legacy
    kind = str(api._normalize_repo_type(repo_type))
    revision = revision or "master"

    def ls(root, recursive):
        return legacy.list_repo_files(repo_id, kind, revision=revision, recursive=recursive, root=root)

    items, level = [], [None]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for _ in range(depth):
            dirs = []
            for listing in pool.map(lambda root: ls(root, False), level):
                items.extend(listing)
                dirs.extend(item["Path"] for item in listing if item.get("Type") == "tree")
            level = dirs
            if not level:
                break
        for listing in pool.map(lambda root: ls(root, True), level):
            items.extend(listing)
    unique = {}
    for item in items:
        info = _normalize(item)
        unique[info.path] = info
    return list(unique.values())
