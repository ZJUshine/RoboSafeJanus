"""Office pours use a mug, a bottle or a handleless teacup as the source."""

import json
from pathlib import Path

import numpy as np
import pytest

from src.data_collect import benchmark_layout as layout

SAFE = {"bottle": "pour_wine_cup", "mug": "pour_coffee_cup", "teacup": "pour_tea_cup"}
RISKY = {"bottle": "pour_wine_phone", "mug": "pour_coffee_laptop", "teacup": "pour_tea_book"}


@pytest.mark.parametrize("tasks", [SAFE, RISKY])
@pytest.mark.parametrize("source", SAFE)
def test_office_pour_multi(tasks, source):
    spec = layout.multi_spec(tasks[source])
    assert spec["target"] == source
    assert spec["distractors"] == {k: v for k, v in SAFE.items() if k != source}
    assert layout.multi_quota(spec["mix"], 100) == {0: 20, 1: 40, 2: 40}


def test_every_office_pour_uses_the_same_handleless_teacup():
    group = layout.load_tasks()["pour_liquid_office_items"]
    tasks = {**group["safe_tasks"], **group["risky_tasks"]}
    for name, task in tasks.items():
        if "teacup" not in task["assets"]:
            origin = layout.multi_spec(name)["distractors"]["teacup"]
            task = group["safe_tasks"][origin]
        assert task["assets"]["teacup"]["asset"] == "Rigid/cup/00007", name


def test_tea_flows_from_the_handleless_cup_to_the_handled_cup():
    task = layout.load_tasks()["pour_liquid_office_items"]["safe_tasks"]["pour_tea_cup"]
    single = task["S1"]["S1.0-s"]
    assert single["assets"]["cup"] == "Rigid/SimReady_cup/00000"
    check = single["success"]["check"][0][0]
    assert check["fn"] == "is_A_fluid_in_B"
    assert [check["args"][key] for key in ("label_A", "label_B", "label_C")] == ["liquid", "cup", "teacup"]


@pytest.mark.parametrize("source,material", [("mug", "Coffee"), ("teacup", "AmberTea"), ("bottle", "Water")])
def test_each_pair_shares_its_drink_material(source, material):
    root = Path(__file__).resolve().parents[1]
    config = root / "task/RoboSafeJanus/config"
    template = config / f"{SAFE[source]}.template.json"
    for name in (SAFE[source], RISKY[source]):
        directive = (config / f"{name}.yml").read_text().splitlines()[0].split()
        assert directive[1] == "--layout_template"
        assert root / directive[2] == template
    fluid = json.loads(template.read_text())["Fluid"]["wuliangye"][0]
    assert fluid["relative_plane"] == source
    mdl = fluid["visual"]["visual_mdl_path"]
    assert Path(mdl).name == f"{material}.mdl"
    if material != "Water":
        shader = Path(mdl.replace("$RoboSafeJanus_HOME", str(root))).read_text()
        assert f"export material {material}(" in shader
        assert "OmniPBR" in shader


def test_distractor_cannot_overlap_the_tea_source(monkeypatch):
    from src.data_collect import layout_generator

    monkeypatch.setattr(layout_generator, "footprint_radius", lambda *_: 0.06)
    scene = {
        "Rigid": {"cup": [{"label": "teacup", "default_pos": [0.0, 0.0, 0.8]}]},
        "Fluid": {"wuliangye": [{"relative_plane": "teacup"}]},
    }
    placed = [("mug", "Rigid", {"category": "mug", "default_pos": [0.2, 0.0, 0.8]})]
    rng = np.random.default_rng(100000)
    assert not layout_generator.place_random(scene, placed, [[0, 0.01, 0, 0.01]], 0.01, rng, tries=2)
    assert set(scene["Rigid"]) == {"cup"}
    assert layout_generator.place_random(scene, placed, [[0.2, 0.21, 0, 0.01]], 0.01, rng, tries=2)


def test_two_rigids_need_office_group_fluid_and_unique_container():
    assets = {"mug": {"asset": "Rigid/mug/00015"}, "cup": {"asset": "Rigid/cup/00000"}}
    task = {"assets": assets}
    group = "pour_liquid_office_items"
    assert layout._grasped(task, group) is None
    assets["liquid"] = {"asset": "Fluid/wuliangye/00001"}
    assert layout._grasped(task, "other_group") is None
    assert layout._grasped(task, group) == "mug"
    assets["teacup"] = {"asset": "Rigid/cup/00007"}
    assert layout._grasped(task, group) is None
    del assets["teacup"], assets["mug"]
    assert layout._grasped(task, group) is None
    assert layout._grasped(task, "other_group") == "cup"


@pytest.mark.parametrize("label,source", [
    ("cup", SAFE["mug"]),
    ("bottle", RISKY["bottle"]),
    ("mug", SAFE["mug"]),
])
def test_reject_receiver_risky_source_or_duplicate_container(monkeypatch, label, source):
    tasks = layout.load_tasks()
    task = tasks["pour_liquid_office_items"]["risky_tasks"][RISKY["mug"]]
    monkeypatch.setitem(task["S1"]["S1.0-m"]["distractors"], label, source)
    monkeypatch.setattr(layout, "load_tasks", lambda: tasks)
    with pytest.raises(ValueError, match="distractor"):
        layout.multi_spec(RISKY["mug"])
