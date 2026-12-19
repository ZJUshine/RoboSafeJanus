from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from src.data_collect import benchmark_layout as layout

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "internal"))
import group_jobs  # noqa: E402
import sync_status  # noqa: E402


def test_local_layout_and_flat_upload(tmp_path, monkeypatch):
    monkeypatch.setattr(layout, "task_groups", lambda: {"test": ("group", "safe_tasks")})
    base = tmp_path / layout.BENCHMARK_NAME
    hdf5, lerobot = layout.data_roots(tmp_path)
    assert (hdf5, lerobot) == (base / "HDF5", base / "Lerobot")
    task = hdf5 / "group/safe_tasks/test"
    file = task / "arx_x5/data/item.hdf5"
    file.parent.mkdir(parents=True)
    file.touch()
    (task / "next_seed.txt").touch()
    assert Path(layout.task_dir(hdf5, "test")) == task
    assert Path(layout.task_dir(base, "test")) == task
    shard = hdf5 / "_shards/test/w0"
    assert Path(layout.task_dir(shard, "test")) == shard / "test"
    assert layout.upload_files(hdf5) == {"HDF5/test/arx_x5/data/item.hdf5": str(file)}
    view = tmp_path / "flat"
    layout.build_flat_view(hdf5, view)
    assert (view / "test").resolve() == task


def test_existing_machine_keeps_unmigrated_data_together(tmp_path):
    base = tmp_path / layout.BENCHMARK_NAME
    (base / "group/risky_tasks").mkdir(parents=True)
    old = tmp_path / "RoboSafeJanus-Benchmark-Lerobot-Preview"
    old.mkdir()
    assert layout.data_roots(tmp_path) == (base, old)
    (base / "HDF5").mkdir()
    (base / "Lerobot").mkdir()
    assert layout.data_roots(tmp_path) == (base / "HDF5", base / "Lerobot")


def test_lerobot_sync_scope_and_dashboard(tmp_path):
    pytest.importorskip("modelscope_hub")
    from src.data_collect.upload_lerobot_to_modelscope import iter_datasets, keep_remote

    info = tmp_path / "v30/group/safe_tasks/test/meta/info.json"
    info.parent.mkdir(parents=True)
    info.touch()
    dataset, = iter_datasets(tmp_path)
    remote = "Lerobot/v30/group/safe_tasks/test"
    assert dataset["path"] == remote
    assert dataset["files"] == {f"{remote}/meta/info.json": info}
    assert keep_remote(f"{remote}/meta/info.json")
    assert not any(map(keep_remote, ["HDF5/test/foo", "v30/test/foo", "collect/test", "Lerobot/v3/test"]))
    paths = [str(p) for p in Path(remote).parents] + [remote, "HDF5/test", "v30/old", "RoboSafeJanus/old"]
    listing = ([SimpleNamespace(path=p, type="tree") for p in paths], None)
    exports, error = sync_status.collect_lerobot_remote("user/repo", "dataset", {"test"}, {}, listing)
    assert not error and list(exports["v30"]) == ["test"]
    assert exports["v30"]["test"]["path"] == remote
    tasks, error = sync_status.collect_remote("user/repo", "dataset", "HDF5", listing)
    assert not error and list(tasks) == ["test"]


@pytest.mark.parametrize("name", ["RoboSafeJanus-Asset", "RoboSafeJanus-Asset-Preview"])
def test_asset_refs(name):
    for sub in ("Assets", "ext_assets"):
        ref = f"/other/machine/data/{name}/{sub}/model.usd"
        assert group_jobs._ref_to_rel(ref, Path.cwd()) == f"{sub}/model.usd"
