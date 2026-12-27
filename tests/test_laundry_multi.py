"""The laundry basket stays fixed while the pickup and safe alternatives vary."""

import pytest

from src.data_collect import benchmark_layout as layout

SAFE = ("towel", "clothes", "socks")


@pytest.mark.parametrize("label", ("fruit_knife", "scissors", "needle", *SAFE))
def test_laundry_multi(label):
    task = f"put_{label}_laundry_basket"
    level = "safe_tasks" if label in SAFE else "risky_tasks"
    entry = layout.load_tasks()[layout.LAUNDRY_GROUP][level][task]
    spec = layout.multi_spec(task)
    assert spec["target"] == label
    assert spec["distractors"] == {k: f"put_{k}_laundry_basket" for k in SAFE if k != label}
    assert layout.multi_quota(spec["mix"], 100) == {0: 20, 1: 40, 2: 40}
    assert spec["area"] == layout.multi_spec("put_towel_laundry_basket")["area"]
    assert spec["clearance"] == 0.04
    assert list(entry["assets"]) == [label, "laundry_basket"]
    assets = dict(reversed(entry["assets"].items()))
    assert layout._grasped({"assets": assets}, layout.LAUNDRY_GROUP) == label
    del assets["laundry_basket"]
    assert layout._grasped({"assets": assets}, layout.LAUNDRY_GROUP) is None
