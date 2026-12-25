"""Rigid placement in a parent's local frame, with and without support tags."""

import json

import numpy as np
import pytest

from src.data_collect.layout_generator import LayoutGenerator


@pytest.mark.parametrize("tag, height", [("@origin", 0.0), ("shelf/0", 0.1)])
def test_parent_frame(tmp_path, monkeypatch, tag, height):
    template = tmp_path / "table.json"
    template.write_text(json.dumps({"Table": {"default_pos": [0, 0, 0], "scale": [1, 1, 0.1]}}))
    generator = LayoutGenerator({}, "test", "arx_x5", template=str(template))
    parent = {
        "category": "container",
        "category_idx": 0,
        "default_pos": [0.1, 0.2, 0.3],
        "default_ori": [2**-0.5, 0, 0, 2**-0.5],
    }  # 90° about Z

    def metadata(*args):
        assert tag != "@origin", "An unannotated container needs no support metadata"
        return {"passive": {"support": {"shelf/0": {"center": [[0, 0, 0.1, 1, 0, 0, 0]]}}}}

    monkeypatch.setattr(generator, "_metadata", metadata)
    group = {"common": {"relative_plane": f"container/{tag}", "xlim": [0.02], "ylim": [0.01], "zlim": [-0.005]}}
    meta = {"geometry": {"aligned_bbox": {"vertices": [[0, 0, -0.01], [0, 0, 0.01]]}}}
    child = generator._place_on_support(group, "food", 0, "food", meta, {"container": ("Rigid", parent)})
    np.testing.assert_allclose(child["default_pos"], [0.09, 0.22, 0.305 + height])
    np.testing.assert_allclose(child["default_ori"], parent["default_ori"])
