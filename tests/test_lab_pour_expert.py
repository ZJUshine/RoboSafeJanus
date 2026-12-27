"""Receiver selection and clearance for the laboratory mug expert."""

from importlib import import_module
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.data_collect.benchmark_layout import multi_spec
from task.RoboSafeJanus.experts import pour_water_from_cup_X as lab


@pytest.mark.parametrize(
    "label,height,radius",
    [
        ("concentrated_sulfuric_acid", 0.148, 0.0698),
        ("concentrated_alkali_solution", 0.148, 0.0698),
        ("concentrated_nitric_acid", 0.148, 0.0698),
        ("waste_liquid_container", 0.200, 0.079),
        ("graduated_cylinder", 0.271, 0.0188),
    ],
)
@pytest.mark.parametrize("extra", [0, 1, 2])
def test_receiver_opening_and_obstacles(label, height, radius, extra, monkeypatch):
    task = f"pour_water_from_cup_{label}"
    expert = import_module(f"task.RoboSafeJanus.experts.{task}")
    spec = multi_spec(task)
    receivers = [label, *list(spec["distractors"])[-extra:]] if extra else [label]
    base = Path("Assets/Object/RoboSafeJanus/Rigid")
    metadata = {}
    for name in receivers:
        path = base / f"SimReady_{name}/00000/metadata.json"
        if not path.is_file():
            pytest.skip("requires ingested laboratory assets")
        metadata[name] = json.loads(path.read_text())

    layout = SimpleNamespace(
        get_instance_name=lambda i, k: k if k in metadata else None,
        get_instance_bbox_vertices=lambda k, i: metadata[k]["geometry"]["aligned_bbox"]["vertices"],
    )
    env = SimpleNamespace(
        get_obj_pose=lambda k: [0.10 + receivers.index(k) * 0.20, 0.04, 0.765, 1, 0, 0, 0],
        get_obj_asset=lambda k: (None, None, None, metadata[k]),
        scene_manager=SimpleNamespace(layout_manager=layout),
        robot=lambda arm: SimpleNamespace(entity_origin_pose=np.array([0.30, -0.45, 0.765])),
    )

    def inspect(env, cls, mug, *, arm, grasp, finish_offset):
        assert arm == "right_arm" and mug.LABEL == "water_cup" and mug.FLUID == "liquid"
        target = cls(env)
        assert target.LABEL == spec["support"] == label
        np.testing.assert_allclose(target.aim_xy, [0.10, 0.04], atol=1e-6)
        assert target.top == pytest.approx(0.765 + height)
        assert target.open_r == pytest.approx(radius, abs=0.0001)
        assert len(target.boxes) == len(receivers) + int("graduated_cylinder" in receivers)
        for k in receivers:
            boxes = [box for box in target.boxes if abs(box[0][0] - env.get_obj_pose(k)[0]) < 0.05]
            assert len(boxes) == (2 if k == "graduated_cylinder" else 1)
            if k == "graduated_cylinder":
                assert boxes[0][3] == pytest.approx(0.775)
                assert boxes[1][3] > 1.03
                np.testing.assert_allclose(boxes[1][2], [0.03, 0.03])
        return target.LABEL

    monkeypatch.setattr(lab.pour, "play_once", inspect)
    assert expert.play_once(env) == label
