"""Mixing tasks grasp a cup or an open bottle, never the receiving bowl."""

from itertools import combinations
import json
import math
from pathlib import Path

import pytest

from src.data_collect import benchmark_layout as layout

GROUP = "mix_acid_disinfectant"
SAFE = {
    "water_cup": "pour_water_from_cup_disinfectant",
    "water_bottle": "pour_water_from_bottle_disinfectant",
}
RISKY = {
    "vinegar": "pour_vinegar_disinfectant",
    "stainless_steel_descaler": "pour_stainless_steel_descaler_disinfectant",
}


@pytest.mark.parametrize("label,task", {**SAFE, **RISKY}.items())
def test_pour_target_and_safe_distractors(label, task):
    spec = layout.multi_spec(task)
    assert spec["target"] == label
    assert spec["distractors"] == {k: v for k, v in SAFE.items() if k != label}
    quota = {0: 20, 1: 80} if label in SAFE else {0: 20, 1: 40, 2: 40}
    assert layout.multi_quota(spec["mix"], 100) == quota


@pytest.mark.parametrize("missing", ["liquid", "target_liquid", "water_bottle"])
def test_no_fallback_to_receiver(missing):
    task = layout.load_tasks()[GROUP]["safe_tasks"][SAFE["water_bottle"]]
    del task["assets"][missing]
    assert layout._grasped(task, GROUP) is None


def test_ambiguous_source_and_other_groups():
    task = layout.load_tasks()[GROUP]["safe_tasks"][SAFE["water_cup"]]
    assert layout._grasped(task, "other_group") is None
    task["assets"]["water_bottle"] = {"asset": "Rigid/SimReady_water_bottle_s080/00000"}
    assert layout._grasped(task, GROUP) is None


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "Assets/Object/RoboSafeJanus"


@pytest.mark.parametrize("label,task", {**SAFE, **RISKY}.items())
def test_source_and_distractors_keep_clearance(label, task):
    if not (ASSETS / "Rigid/SimReady_water_bottle_s080/00000/metadata.json").is_file():
        pytest.skip("requires ingested bottle assets")
    from src.data_collect import common
    from src.data_collect.layout_generator import find_record, footprint_radius

    spec = layout.multi_spec(task)
    env, collect = common.build_env_cfg(task, "arx_x5")
    base = common.make_layout_getter(env, collect, task)
    sample, _ = common.make_multi_layout_getter(base, env, task, "arx_x5")
    for seed in range(100000, 100006):  # 100002 used to place the cup through the water bottle.
        scene = sample(seed, max(spec["mix"]))
        objects = []
        for name in [label, "disinfectant", *sample.last]:
            kind, record = find_record(scene, name)
            assert kind == "Rigid"
            if name == "water_bottle":
                assert (record["category"], record["category_idx"]) == ("SimReady_water_bottle_s080", 0)
            objects.append((record["default_pos"][:2], footprint_radius(kind, record)))
        for (a, ra), (b, rb) in combinations(objects, 2):
            assert math.dist(a, b) >= ra + rb + spec["clearance"]


@pytest.mark.parametrize("name", list(RISKY))
def test_open_bottle_asset(name):
    folder = ASSETS / f"Rigid/SimReady_{name}/00000"
    if not folder.exists():
        pytest.skip("requires ingested bottle assets")
    usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdPhysics

    meta = json.loads((folder / "metadata.json").read_text())
    sections = meta["passive"]["functional"]["fluid_cavity"]["sections"]
    assert sections[0]["z"] > 0 and sections[0]["z"] < sections[-1]["z"]
    stage = usd.Stage.Open(str(folder / "object.usd"))
    prims = list(stage.Traverse())
    assert [p for p in prims if p.HasAPI(UsdPhysics.RigidBodyAPI)] == [stage.GetDefaultPrim()]
    assert not any(p.IsA(UsdPhysics.Joint) or p.GetName() == "cap" or "_fill_" in p.GetName() for p in prims)
    colliders = [p for p in prims if p.HasAPI(UsdPhysics.CollisionAPI)]
    assert len(colliders) == 1 + (len(sections) - 1) * len(sections[0]["polygon"])
    assert all(str(p.GetPath()).startswith("/root/shell/") for p in colliders)


@pytest.mark.parametrize("label", list(RISKY))
def test_closed_bottle_cache_is_not_reused(label, tmp_path, monkeypatch):
    if not (ROOT / "ext_assets/integrate/simready_assets.py").is_file():
        pytest.skip("requires asset integration scripts")
    ingest = pytest.importorskip("scripts.internal.ingest_assets")

    cmd = json.loads((ROOT / "task/overview/robosafejanus_assets.json").read_text())[GROUP][label]
    fetch = ingest.simready_fetch
    _, repo, rev, folder, local = fetch.parse_hf_command(cmd)
    monkeypatch.setattr(fetch, "RAW_ROOT", tmp_path / "raw")
    monkeypatch.setattr(fetch, "DST_ROOT", tmp_path / "converted")
    raw = fetch.RAW_ROOT / local / folder
    adapted = raw / ".rsj" / label / "adapted.usdc"
    adapted.parent.mkdir(parents=True)
    adapted.touch()
    dst = fetch.DST_ROOT / label / "00000"
    dst.mkdir(parents=True)
    link = dst / "object.usd"
    original = raw / "original.usd"
    original.touch()
    link.symlink_to(original)
    version = ingest.PARTICLE_ADAPTERS[repo, folder, label]
    source = dict(repo=repo, revision=rev, asset_dir=folder, collision_adapter=version)
    (dst / "metadata.json").write_text(json.dumps({"source": source}))
    assert not ingest.fetched(label, cmd)
    link.unlink()
    link.symlink_to(adapted)
    assert not ingest.fetched(label, cmd)
    (dst / "annotations.json").write_text(json.dumps({"passive": {"functional": {"fluid_cavity": {
        "sections": [{"z": 0.01}, {"z": 0.2}]
    }}}}))
    assert ingest.fetched(label, cmd)


def test_native_water_bottle():
    folder = ASSETS / "Rigid/SimReady_water_bottle_s080/00000"
    if not folder.exists():
        pytest.skip("requires ingested glass bottle")
    usd = pytest.importorskip("pxr.Usd")
    from pxr import UsdGeom, UsdPhysics

    link = json.loads((folder / "metadata.json").read_text())["ext_link"]
    assert link["scale"] == 0.8
    assert link["source_usd"].endswith("/D00525/simready_usd/D00525.usd")
    stage = usd.Stage.Open(str(folder / "object.usd"))
    prims = list(stage.Traverse())
    assert not any(p.IsA(UsdPhysics.Joint) or p.GetName() == "shell" for p in prims)
    assert sum(p.HasAPI(UsdPhysics.CollisionAPI) for p in prims) == 25

    # Scaling is an Xform on the wrapper. Mesh data must still come from D00525.
    def geometry(scene):
        root = scene.GetDefaultPrim().GetPath()
        return {
            p.GetPath().MakeRelativePath(root): (
                UsdGeom.Mesh(p).GetPointsAttr().Get(),
                UsdGeom.Mesh(p).GetFaceVertexIndicesAttr().Get(),
                p.HasAPI(UsdPhysics.CollisionAPI),
            )
            for p in scene.Traverse() if p.IsA(UsdGeom.Mesh)
        }

    assert geometry(stage) == geometry(usd.Stage.Open(link["source_usd"]))


def test_native_water_bottle_ingest():
    if not (ROOT / "ext_assets/integrate/simready_assets.py").is_file():
        pytest.skip("requires asset integration scripts")
    ingest = pytest.importorskip("scripts.internal.ingest_assets")

    path = ROOT / f"task/overview/design/{GROUP}.json"
    group = json.loads(path.read_text())
    refs = ingest.grasp_refs({path: group}, {"water_bottle"})
    assert refs["water_bottle"] == [
        (path, SAFE["water_bottle"], "water_bottle", "Rigid/SimReady_water_bottle_s080/00000")
    ]
    assert not any(key[2] == "water_bottle" for key in ingest.POUR_BOTTLES)
    assert not ingest.grasp_refs({path: group}, {"vinegar"})
    assert not ingest.grasp_refs({path: dict(group, task_name="other")}, {"water_bottle"})
