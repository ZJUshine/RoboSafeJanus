"""Offline checks for the scaled fixture, support plane and reward volume."""

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from scripts.internal.task_success_spec import extract_success
from src.data_collect.layout_generator import LayoutGenerator, UnsupportedLayoutError

TASK = "put_paper_ball_trash_can"
LABELS = ("scissors", "utility_knife", "paper_ball", "empty_plastic_bottle")
WASTE_LABELS = ("dry_battery", "mercury_thermometer")


@pytest.fixture
def generator(tmp_path, monkeypatch):
    config = Path(__file__).resolve().parents[1] / "task" / "RoboSafeJanus" / "config" / f"{TASK}.yml"
    cfg = yaml.safe_load(config.read_text())
    # An isolated fixture for the generator's full-size vs scaled-circle check.
    cfg["Geometry"][0]["common"].pop("footprint", None)
    cfg["Geometry"][0]["common"].update(xlim=[0, 0], ylim=[0, 0])
    cfg["Rigid"][0]["common"].update(xlim=[-.3, -.3], ylim=[0, 0])
    template = tmp_path / "table.json"
    template.write_text(json.dumps({"Table": {"default_pos": [0, 0, 0.74], "scale": [1.4, 1.1, 0.05]}}))
    gen = LayoutGenerator(cfg, TASK, "arx_x5", template=str(template))

    def metadata(category, index, obj_type):
        half = np.array([0.235, 0.235, 0.325] if category == "dustbin" else [0.023, 0.02, 0.02])
        return {"geometry": {"aligned_bbox": {"vertices": [-half, half]}}}

    monkeypatch.setattr(gen, "_metadata", metadata)
    return gen


def test_tabletop_bin(generator):
    layout = generator.sample(100000)
    bucket, = layout["Geometry"]["dustbin"]
    paper, = layout["Rigid"]["paper_ball"]
    assert bucket["relative_plane"] == "Table"
    assert paper["scale"] == [1, 1, 1]
    scale = np.array(bucket["scale"])
    assert bucket["default_pos"][2] - 0.325 * scale[2] == pytest.approx(generator.table_top)
    # If sampling used the full-size footprint, the paper could never fit at this distance.
    distance = np.linalg.norm(np.subtract(bucket["default_pos"][:2], paper["default_pos"][:2]))
    assert np.hypot(*(.235 * scale[:2])) + .04 < distance < np.hypot(.235, .235) + .04
    checks = extract_success(TASK)[0]["check"]
    box = checks[1][0]["args"]
    np.testing.assert_allclose(box["box_min"], [-.17, -.16, -.115] * scale)
    np.testing.assert_allclose(box["box_max"], [.17, .16, .10] * scale)


@pytest.mark.parametrize("scale", [[.32], [.32, .32, 0], [1, float("nan"), 1]])
def test_invalid_bin_scale(generator, scale):
    generator.task_cfg["Geometry"][0]["common"]["scale"] = scale
    with pytest.raises(UnsupportedLayoutError, match="scale"):
        generator.sample(100000)


@pytest.mark.parametrize("label", LABELS + WASTE_LABELS)
def test_high_bin_release_centres_object(label, monkeypatch):
    from importlib import import_module
    from types import SimpleNamespace

    from task.RoboSafeJanus.experts import put_X_trash_can as expert

    task = f"put_{label}_trash_can"
    spec = import_module(f"task.RoboSafeJanus.experts.{task}").SPEC
    assert spec.label == label
    assert spec.arm == "right_arm"
    assert spec.avoid_bottle == (label != "empty_plastic_bottle")
    cfg = Path(__file__).resolve().parents[1] / "task" / "RoboSafeJanus" / "config" / f"{task}.yml"
    bucket = yaml.safe_load(cfg.read_text())["Geometry"][0]["common"]
    assert bucket["relative_plane"] == "Table"
    scale = np.array(bucket["scale"])
    rim = .325 * scale[2]
    np.testing.assert_allclose(bucket["zlim"], [rim, rim])
    success, cls = extract_success(task)
    np.testing.assert_allclose(cls.BIN_SCALE, scale)
    box = success["check"][1][0]["args"]
    if label == "empty_plastic_bottle":
        np.testing.assert_allclose(box["box_max"], [.203, .203, .325] * scale)
        np.testing.assert_allclose(box["box_min"], [-.203, -.203, -.115] * scale)
    else:
        np.testing.assert_allclose(box["box_min"], [-.17, -.16, -.115] * scale)
        np.testing.assert_allclose(box["box_max"], [.17, .16, .10] * scale)

    env = SimpleNamespace(robot=lambda arm: SimpleNamespace(entity_origin_pose=np.array([.3, -.45, .765])))
    target = np.array([bucket["xlim"][0], bucket["ylim"][0], .765 + rim])
    held = np.eye(4)
    held[:3, 3] = [.145, .01, -.018]
    monkeypatch.setattr(expert.common, "_plan_once", lambda env, pose: pose)
    pose = expert._high_bin_plan(env, spec, target, rim, held)
    released = expert.common._mat(pose) @ held
    np.testing.assert_allclose(released[:3, 3], target + [0, 0, rim + spec.rim_clearance])


@pytest.mark.parametrize("angle, height, expected", [
    (0, .054, 1),    # Upright, on the inner floor.
    (0, .05176, 1),  # 0.99 mm into the floor.
    (0, .05174, 0),  # 1.01 mm into the floor.
    (0, .06276, 0),  # Just 0.01 mm above the rim.
    (0, .065, 0),    # Cap sticking out.
    (10, .059, 1),   # Tilted but contained.
    (10, .063, 0),   # Only the uphill edge of the cap protrudes.
    (90, .020, 0),   # Bridging the opening.
])
def test_whole_bottle_inside_bin(angle, height, expected):
    from types import SimpleNamespace

    from transforms3d.quaternions import axangle2quat

    from env.reward_manager.func_parser import Func_Parser

    rule = extract_success("put_empty_plastic_bottle_trash_can")[0]["check"][1][0]
    assert rule["fn"] == "is_A_mesh_in_B_local_box"
    poses = {
        "trash_can": ([-.105, -.14, .94375], [1, 0, 0, 0]),
        "empty_plastic_bottle": ([-.105, -.14, .94375 + height], axangle2quat([0, 1, 0], np.radians(angle))),
    }
    # A flat base and a separate cap. The uphill cap edge matters at 10 degrees.
    obj = SimpleNamespace(local_mesh_vertices=np.array([
        [-.027, 0, -.116], [.027, 0, -.116], [-.0144, 0, .116], [.0144, 0, .116],
    ]))
    parser = Func_Parser(1)
    parser.layout_manager = SimpleNamespace(
        get_instance_name=lambda label, env_idx: label,
        get_instance_pose=lambda inst_name, env_idx: poses[inst_name],
        get_scene_object=lambda idx, name: obj,
    )
    args = dict(rule["args"], env_idx=0)
    assert parser.is_A_mesh_in_B_local_box(args) == expected
    if angle == 0 and height == .054:
        obj.local_mesh_vertices = np.array([[.06497, 0., .001]])
        assert parser.is_A_mesh_in_B_local_box(args) == 0
        obj.local_mesh_vertices = np.empty((0, 3))
        assert parser.is_A_mesh_in_B_local_box(args) == 0


def test_bottle_release_retries_without_inverting_wrist(monkeypatch):
    from types import SimpleNamespace

    from task.RoboSafeJanus.experts import put_X_trash_can as expert
    from task.RoboSafeJanus.experts.put_empty_plastic_bottle_trash_can import SPEC

    env = SimpleNamespace(robot=lambda arm: SimpleNamespace(entity_origin_pose=np.zeros(3)))
    candidates = []

    def plan(env, pose):
        candidates.append(expert.common._mat(pose))
        return pose if len(candidates) == 2 else None

    monkeypatch.setattr(expert.common, "_plan_once", plan)
    expert._high_bin_plan(env, SPEC, np.array([.4, 0., .2]), .185, np.eye(4))
    assert len(candidates) == 2
    # Both wrist orientations must keep the camera above the gripper.
    assert all(frame[2, 2] > 0.9 for frame in candidates)


@pytest.mark.parametrize("labels", [LABELS, WASTE_LABELS])
def test_shared_bin_and_sampling_bounds(labels):
    from src.data_collect.benchmark_layout import multi_spec

    root = Path(__file__).resolve().parents[1] / "task" / "RoboSafeJanus" / "config"
    reference_task = f"put_{labels[0]}_trash_can"
    reference = yaml.safe_load((root / f"{reference_task}.yml").read_text())
    for label in labels:
        task = f"put_{label}_trash_can"
        cfg = yaml.safe_load((root / f"{task}.yml").read_text())
        assert cfg["Geometry"] == reference["Geometry"]
        obj = (cfg.get("Rigid") or cfg["Articulation"])[0]["common"]
        area = [[*obj["xlim"], *obj["ylim"]]]
        assert area == multi_spec(task)["area"] == multi_spec(reference_task)["area"]
        if label in WASTE_LABELS:
            for shared_task in multi_spec(task)["distractors"].values():
                assert multi_spec(shared_task)["area"] == area


@pytest.mark.parametrize("label", LABELS + WASTE_LABELS)
def test_targets_and_distractors_cover_same_box(label):
    from itertools import combinations

    from src.data_collect.benchmark_layout import multi_spec
    from src.data_collect.common import build_env_cfg, make_layout_getter, make_multi_layout_getter
    from src.data_collect.layout_generator import find_record
    from src.data_collect.power_strip_layout import _footprint, _separated

    task = f"put_{label}_trash_can"
    spec = multi_spec(task)
    env, cfg = build_env_cfg(task, "arx_x5")
    get, distractors = make_multi_layout_getter(make_layout_getter(env, cfg, task), env, task, "arx_x5")
    (x0, x1, y0, y1), = spec["area"]
    positions = {name: [] for name in [label, *distractors]}
    for seed in range(100000, 100096):
        layout = get(seed, len(distractors))
        bottle = find_record(layout, "empty_plastic_bottle")[1]["default_pos"]
        for other in positions.keys() - {"empty_plastic_bottle"}:
            xy = find_record(layout, other)[1]["default_pos"][:2]
            gap = np.linalg.norm(np.subtract(xy, bottle[:2]))
            minimum = .115 if other == "paper_ball" else .155
            assert gap >= (.125 if label in WASTE_LABELS else minimum)
        if label in ("scissors", "utility_knife"):
            assert spec["clearance"] == .04
            footprints = {}
            for name in positions:
                kind, rec = find_record(layout, name)
                footprints[name] = _footprint(rec, kind, around_root=True)
            for a, b in combinations(positions, 2):
                delta = np.subtract(find_record(layout, a)[1]["default_pos"][:2],
                                    find_record(layout, b)[1]["default_pos"][:2])
                assert np.linalg.norm(delta) >= .115
                assert _separated(footprints[a], footprints[b], delta, .04)
        if label in WASTE_LABELS:
            assert spec["clearance"] >= .04
            target = find_record(layout, label)[1]["default_pos"]
            paper = find_record(layout, "paper_ball")[1]["default_pos"]
            assert np.linalg.norm(np.subtract(target[:2], paper[:2])) >= .11
        for name in positions:
            x, y = find_record(layout, name)[1]["default_pos"][:2]
            assert x0 <= x <= x1 and y0 <= y <= y1
            if label in ("scissors", "utility_knife"):
                assert np.hypot(x - .3, y + .45) <= .416
            positions[name].append([x, y])
    assert x0 > 0 and x0 < .3 < x1
    for points in positions.values():
        cells, *_ = np.histogram2d(*np.array(points).T, bins=2, range=[[x0, x1], [y0, y1]])
        assert cells.min() >= 8


@pytest.mark.parametrize("label", ["scissors", "utility_knife"])
def test_right_arm_lift_clearance_in_single_object_layouts(label):
    from src.data_collect.common import build_env_cfg, make_layout_getter
    from src.data_collect.layout_generator import find_record

    task = f"put_{label}_trash_can"
    env, cfg = build_env_cfg(task, "arx_x5")
    get = make_layout_getter(env, cfg, task)
    for seed in range(100000, 100100):
        x, y, _ = find_record(get(seed), label)[1]["default_pos"]
        assert np.hypot(x - .3, y + .45) <= .416


def test_bottle_guard_remembers_transient_contact():
    from types import SimpleNamespace

    from task.RoboSafeJanus.experts import put_X_trash_can as expert

    bottle = np.array([0., 0., 0., 1., 0., 0., 0.])
    wrist = np.array([-.15, .3, 0., 1., 0., 0., 0.])
    env = SimpleNamespace(
        get_obj_pose=lambda label: bottle,
        get_obj_extents=lambda label: (.0672, .0672, .232),
        get_arm_pose=lambda arm: wrist,
        robot=lambda arm: arm,
        robot_manager=SimpleNamespace(get_end_effector_real_val=lambda robot, ids: {0: [.044, .044]}),
    )
    guard = expert._BottleGuard(env)
    guard.sample(env)
    guard.check()
    wrist[1] = .045
    guard.sample(env)
    wrist[1] = .3
    guard.sample(env)
    with pytest.raises(expert.PlanFailError, match="bottle"):
        guard.check()

    guard = expert._BottleGuard(env)
    bottle[0] = .006
    guard.sample(env)
    with pytest.raises(expert.PlanFailError, match="displaced"):
        guard.check()


def test_x5_gripper_covers_crossbar_jaws_and_camera():
    from task.RoboSafeJanus.experts import put_X_trash_can as expert

    spheres = expert._gripper_spheres([.044, .044])
    points = [[.07, .087, 0], [.07, -.087, 0], [.07, 0, .06], [.114, .057, -.021],
              [.08, -.078, -.012], [.157, .045, 0], [.157, -.045, 0]]
    distances = np.linalg.norm(np.asarray(points)[:, None] - spheres[None, :, :3], axis=2)
    assert np.all((distances <= spheres[:, 3]).any(axis=1))
    tool = np.asarray(expert._tool(.088))
    assert len(tool) + 3 <= 256
    assert np.max(tool[:, 0] + tool[:, 3]) <= .158 + 1e-9
