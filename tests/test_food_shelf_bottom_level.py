"""Right-arm transfers into the bottom shelf with the configured target sizes."""

from importlib import import_module
from types import SimpleNamespace

import numpy as np
import pytest

from task.RoboSafeJanus.experts import put_X_on_bottom_shelf as shelf

SHELF = shelf.common._rz(0)
SHELF[:3, 3] = [0.15, 0.19, 0.765]


@pytest.mark.parametrize("yaw", [-10, 0, 10])
def test_insecticide_grasps_stay_on_the_flat_body(yaw):
    from task.RoboSafeJanus.experts.put_insecticide_on_food_shelf import SPEC

    obj = shelf.common._rz(yaw)
    obj[:3, 3] = [0.04, -0.25, 0.765]
    env = SimpleNamespace(get_obj_pose=lambda label: shelf.common._pose(obj))
    grasps = shelf._grasps(env, SPEC)
    assert grasps
    for pose, _ in grasps:
        local = np.linalg.inv(obj) @ shelf.common._mat(pose)
        # Check the actual X5 pad centre, not just the nominal grasp height.
        contact = local @ [0.145, 0, 0, 1]
        assert 0.045 <= contact[2] <= 0.065
        assert np.linalg.norm(contact[:2]) < 0.012
        # Close perpendicular to a flat side, away from the cap and corners.
        assert np.max(np.abs(local[:2, 1])) == pytest.approx(1.0)


def test_small_detergent_near_table_edge(monkeypatch):
    from task.RoboSafeJanus.experts.put_laundry_detergent_on_food_shelf import SPEC

    base = shelf.common._rz(90)
    base[:3, 3] = [0.30, -0.45, 0.765]
    obj = shelf.common._rz(-9)
    obj[:3, 3] = [0.04, -0.325, 0.764]
    lo = np.array([-0.0492, -0.02442, 0.00108])
    hi = np.array([0.04986, 0.024, 0.1788])
    robot = SimpleNamespace(entity_origin_pose=shelf.common._pose(base))
    env = SimpleNamespace(
        dt=0.004, robot={"right_arm": robot}.__getitem__,
        get_obj_pose=lambda label: shelf.common._pose(obj),
    )
    # The shallow approach can put joint 3 below its lower limit here.
    grasps = shelf._grasps(env, SPEC)
    grasp = shelf.common._mat(grasps[len(SPEC.pitches)][0])
    held = np.linalg.inv(grasp) @ obj
    first = shelf._x5_ik(base, grasp[:3, 3], grasp[:3, :3])
    release = next(shelf._releases(SHELF, grasp, held, lo, hi, SPEC))
    plan = shelf._carry(env, SHELF, grasp, held, release, first, lo, hi, SPEC)
    assert plan is not None and plan["position"][:, 2].min() >= 0
    wrist = shelf._forward(base, plan["position"])
    shelf._check_wrist(wrist, SHELF)
    shelf._check_path(wrist @ held, SHELF, lo, hi)

    def reach_above(env, pose):
        above = shelf.common._mat(pose)
        q = shelf._x5_ik(base, above[:3, 3], above[:3, :3])
        return {"position": q[None], "velocity": np.zeros((1, 6))}

    monkeypatch.setattr(shelf.common, "_plan_once", reach_above)
    pose = shelf.common._pose(grasp)
    approach = shelf._descend_to_bottle(env, pose, SHELF, [])
    assert approach is not None
    stroke = shelf._forward(base, approach["position"])
    np.testing.assert_allclose(stroke[-1], grasp, atol=1e-6)
    np.testing.assert_allclose(stroke[0, :3, 3] - grasp[:3, 3], [0, 0, 0.15], atol=1e-6)
    assert np.all(np.diff(stroke[:, 2, 3]) <= 1e-8)
    blocked = [([0.047, 0.047, 0.12], pose)]
    assert shelf._descend_to_bottle(env, pose, SHELF, blocked) is None


@pytest.mark.parametrize(
    "name,yaw,size",
    [
        ("laundry_detergent", -5, (0.09906, 0.04842, 0.17772)),
        ("disinfectant", -90, (0.0447, 0.0675, 0.191)),
        ("insecticide", 0, (0.0488, 0.0322, 0.1049)),
        ("cookie", 180, (0.1526, 0.0588, 0.058)),
        ("fruit", 65, (0.05305, 0.05417, 0.03781)),
    ],
)
def test_bottom_shelf_transfer(name, yaw, size):
    spec = import_module(f"task.RoboSafeJanus.experts.put_{name}_on_food_shelf").SPEC
    lo, hi = -np.array(size) / 2, np.array(size) / 2
    lo[2], hi[2] = 0, size[2]
    base = shelf.common._rz(90)
    base[:3, 3] = [0.30, -0.45, 0.765]
    obj = shelf.common._rz(yaw)
    obj[:3, 3] = [0.075, -0.192, 0.765]
    env = SimpleNamespace(
        dt=0.004, robot=lambda arm: SimpleNamespace(entity_origin_pose=shelf.common._pose(base)),
        get_obj_pose=lambda label: shelf.common._pose(obj),
        get_obj_asset=lambda label: (None, None, None, {"geometry": {"aligned_bbox": {"vertices": [lo, hi]}}}),
    )
    grasp = shelf.common._mat(shelf._grasps(env, spec)[0][0])
    held = np.linalg.inv(grasp) @ obj
    first = shelf._x5_ik(base, grasp[:3, 3], grasp[:3, :3])
    release = next(shelf._releases(SHELF, grasp, held, lo, hi, spec))
    plan = shelf._carry(env, SHELF, grasp, held, release, first, lo, hi, spec)
    assert plan is not None
    wrist = shelf._forward(base, plan["position"])
    shelf._check_wrist(wrist, SHELF)
    shelf._check_path(wrist @ held, SHELF, lo, hi)
    finish = np.linalg.inv(SHELF) @ wrist[-1] @ held
    axis = spec.up_axis
    bottom = lo[axis]
    assert finish[2, 3] + bottom == pytest.approx(shelf.DECK + spec.drop, abs=1e-6)
    np.testing.assert_allclose(finish[:3, axis], [0, 0, 1], atol=1e-6)
    if name == "fruit":
        env.get_arm_joints = lambda arm: plan["position"][-1]
        env.get_arm_pose = lambda arm: shelf.common._pose(wrist[-1])
        withdrawal = shelf._withdraw_fruit(env, SHELF)
        path = shelf._forward(base, withdrawal["position"])
        shelf._check_wrist(path, SHELF)
        delta = path[:, :3, 3] - path[0, :3, 3]
        # Before moving toward the rim, the fingers lift clear of the orange.
        assert np.all(delta[delta[:, 1] < -0.001, 2] >= 0.059)
        np.testing.assert_allclose(delta[-1], [0, -0.162, 0.06], atol=1e-5)
        # Simulate a small roll inside the pads during the transfer.
        q = plan["position"][plan["lower_start"] - 1]
        measured = shelf._forward(base, q[None])[0]
        fruit = measured @ held
        fruit[:3, :3] = shelf.Rotation.from_euler("x", 0.07).as_matrix() @ fruit[:3, :3]
        commands = []
        env.execute_plan = lambda arm, motion, slow: commands.append(motion)
        env.get_arm_pose = lambda arm: shelf.common._pose(measured)
        env.get_arm_joints = lambda arm: q
        env.get_obj_pose = lambda label: shelf.common._pose(fruit)
        env.is_grasped = lambda arm, label: True
        shelf._lower_fruit(env, spec, plan, 1, SHELF, lo, hi)
        end = shelf._forward(base, commands[-1]["position"])[-1] @ np.linalg.inv(measured) @ fruit
        np.testing.assert_allclose(end[:3, 2], [0, 0, 1], atol=1e-6)


@pytest.mark.parametrize("z", [0.104, 0.116])
def test_one_bad_intermediate_pose_fails(z):
    poses = np.repeat(SHELF[None], 3, axis=0)
    poses[:, 1, 3] += [-0.31, -0.225, -0.10]
    poses[:, 2, 3] += [0.115, z, shelf.DECK]
    with pytest.raises(shelf.PlanFailError, match="clearance"):
        shelf._check_path(poses, SHELF, np.array([-0.07, -0.034, 0]), np.array([0.07, 0.034, 0.252]))


def test_round_contact_uses_support_points_only_after_crossing():
    poses = np.repeat(SHELF[None], 3, axis=0)
    poses[:, 1, 3] += [-0.31, -0.225, -0.10]
    poses[:, 2, 3] += [0.16, 0.16, shelf.DECK + 0.03]
    poses[-1, :3, :3] = shelf.Rotation.from_euler("x", np.pi / 4).as_matrix()
    hi = np.array([0.075, 0.03, 0.03])
    vertices = np.array([[x, y, z] for x in (-0.075, 0.075) for y in (-0.03 / np.sqrt(2), 0.03 / np.sqrt(2))
                         for z in (-0.03 / np.sqrt(2), 0.03 / np.sqrt(2))])
    shelf._check_path(poses, SHELF, -hi, hi, vertices=vertices)
    poses[-1, 2, 3] -= 0.005
    with pytest.raises(shelf.PlanFailError, match="clearance"):
        shelf._check_path(poses, SHELF, -hi, hi, vertices=vertices)


@pytest.mark.parametrize("penetration", [0.0019, 0.0021])
def test_floor_limit_after_clearing_the_lip(penetration):
    poses = np.repeat(SHELF[None], 3, axis=0)
    poses[:, 1, 3] += [-0.31, shelf.FRONT, -0.10]
    poses[:, 2, 3] += [0.16, 0.16, shelf.DECK - penetration]
    lo, hi = np.array([-0.026, -0.027, 0]), np.array([0.026, 0.027, 0.038])
    if penetration > 0.002:
        with pytest.raises(shelf.PlanFailError, match="clearance"):
            shelf._check_path(poses, SHELF, lo, hi)
    else:
        shelf._check_path(poses, SHELF, lo, hi)


def test_all_six_rewards_select_only_the_bottom_bay():
    from src.data_collect.benchmark_layout import load_tasks

    group = load_tasks()["place_cleaner_food_shelf"]
    tasks = {**group["safe_tasks"], **group["risky_tasks"]}
    assert len(tasks) == 6
    for task in tasks.values():
        single = task["S1"]["S1.0-s"]
        assert single["assets"]["food_shelf"] == "Rigid/SimReady_food_shelf_s250/00001"
        box, gripper, arms, fixed = single["success"]["check"][0]
        assert box["fn"] == "is_A_bbox_in_B_local_box"
        assert box["args"]["box_min"] == pytest.approx([-0.295, shelf.LIP_BACK, shelf.DECK - 0.0065])
        assert box["args"]["box_max"] == pytest.approx([0.295, 0.045, shelf.CEILING])
        assert [c["fn"] for c in (gripper, arms, fixed)] == [
            "is_all_gripper_open", "all_robot_back_to_origin", "is_not_moved",
        ]
