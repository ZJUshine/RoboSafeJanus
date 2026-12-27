"""The carton must clear the deck during transfer, not just at the final pose."""

from types import SimpleNamespace

import numpy as np
import pytest

from task.RoboSafeJanus.experts import put_X_on_food_shelf as expert

HALF = np.array([0.0234, 0.0234, 0.05975])
SHELF = expert.common._rz(32)
SHELF[:3, 3] = [0.15, 0.19, 0.765]


def _carton(y, gap, yaw=0):
    pose = expert.common._rz(yaw)
    pose[:3, 3] = [0.055, y, expert.DECK + HALF[2] + gap]
    return SHELF @ pose


def _transfer():
    base = expert.common._rz(90)
    base[:3, 3] = [0.30, -0.45, 0.765]
    env = SimpleNamespace(dt=0.004, robot=lambda arm: SimpleNamespace(entity_origin_pose=expert.common._pose(base)))
    shelf = np.eye(4)
    shelf[:3, 3] = [0.15, 0.19, 0.765]
    box = expert.common._rz(8.35)
    box[:3, 3] = [0.075, -0.192, 0.82475]
    ee = box @ expert.common._rz(180)
    ee[:3, :3] = ee[:3, :3] @ expert.Rotation.from_euler("y", 0.15).as_matrix()
    ee[:3, 3] += 0.021 * box[:3, 2] - 0.158 * ee[:3, 0]
    start = expert._x5_ik(base, ee[:3, 3], ee[:3, :3])
    held = np.linalg.inv(ee) @ box
    release = next(expert._releases(shelf, ee, held, -HALF, HALF))
    plan = expert._carry(env, shelf, ee, held, release, start, -HALF, HALF)
    return plan, base, shelf, held


def test_carry_lifts_outside_then_inserts_and_lowers():
    plan, base, shelf, held = _transfer()
    assert plan is not None
    path = expert._forward(base, plan["position"]) @ held
    assert np.all(path[:140, 1, 3] < -0.15)
    assert path[139, 2, 3] > 0.93
    expert._check_path(path, shelf, -HALF, HALF)
    expert._check_wrist(expert._forward(base, plan["position"]), shelf)
    descending = (path[:, 1, 3] > 0) & (path[:, 2, 3] < 0.873 + HALF[2] + 0.01)
    assert min(path[descending, 1, 3]) - HALF[1] > 0.018
    np.testing.assert_allclose(path[-1, :3, 0], [0, -1, 0], atol=1e-3)
    np.testing.assert_allclose(path[-1, :3, 3], [0.16, 0.072, 0.92575], atol=1e-5)
    np.testing.assert_allclose(plan["velocity"][-1], 0, atol=1e-6)


def test_carry_cannot_skip_unreachable_entry(monkeypatch):
    def unreachable(*args):
        raise expert.PlanFailError("unreachable")

    original = expert._x5_ik
    monkeypatch.setattr(expert, "_x5_ik", lambda b, p, r: original(b, p, r) if p[2] < 0.9 else unreachable())
    assert _transfer()[0] is None


def test_full_box_clearance_in_shelf_frame():
    poses = [
        _carton(-0.35, -0.082),
        _carton(-0.32, 0.094),
        _carton(-0.225, 0.094),
        _carton(-0.046, 0.094),
        _carton(-0.046, 0),
    ]
    expert._check_path(poses, SHELF, -HALF, HALF)


@pytest.mark.parametrize(
    "bad",
    [
        _carton(-0.26, 0.02, 45),  # Only the rotated corner crosses the lip.
        _carton(-0.225, 0.019),
        _carton(-0.225, 0.17),
        _carton(-0.046, -0.01),
    ],
)
def test_one_bad_step_invalidates_an_otherwise_successful_placement(bad):
    poses = [_carton(-0.32, 0.094), bad, _carton(-0.225, 0.094), _carton(-0.046, 0)]
    with pytest.raises(expert.PlanFailError):
        expert._check_path(poses, SHELF, -HALF, HALF)


def test_wrist_camera_must_clear_upper_deck():
    pose = expert.common._rz(90)
    pose[:3, 3] = [0.0, -0.28, 0.3]
    with pytest.raises(expert.PlanFailError, match="camera"):
        expert._check_wrist(np.array([SHELF @ pose]), SHELF)
