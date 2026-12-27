"""Terminal checks for liquid retained on the soil of D00378."""

from types import SimpleNamespace

import numpy as np
import pytest
from transforms3d.euler import euler2quat

from env.reward_manager.reward_manager import RewardManager
from scripts.internal.task_success_spec import run_reward_calls

SOURCES = {
    "pour_water_from_cup_plant": "water_cup",
    "pour_cleaner_plant": "stainless_steel_descaler",
    "pour_disinfectant_plant": "isopropyl_alcohol",
    "pour_nutrient_solution_plant": "nutrient_solution",
}


@pytest.fixture(params=SOURCES)
def scene(request):
    source = SOURCES[request.param]
    # Turn and translate the plant so a world-frame box cannot pass these tests.
    poses = {
        "potted_plant": ([0.2, -0.3, 0.75], euler2quat(0, 0, np.pi / 2)),
        source: ([0.5, -0.3, 0.9], [1, 0, 0, 0]),
    }
    points = np.tile([0.2, -0.3, 0.905], (100, 1))
    velocity = np.zeros_like(points)
    water = SimpleNamespace(
        get_env_particle_positions=lambda: points,
        point_instancer=SimpleNamespace(GetVelocitiesAttr=lambda: SimpleNamespace(Get=lambda: velocity)),
    )
    manager = RewardManager(1)
    manager.func_parser.env = SimpleNamespace(success=[True])
    manager.func_parser.layout_manager = SimpleNamespace(
        get_instance_bbox_vertices=lambda inst_name, env_idx: [[-0.04] * 3, [0.04] * 3],
        get_instance_name=lambda label, env_idx: label,
        get_scene_object=lambda inst_name, env_idx: water,
        get_instance_pose=lambda inst_name, env_idx: poses[inst_name],
    )
    recorder, cls = run_reward_calls(request.param)
    assert cls.LABEL == source
    assert not recorder.stages and len(recorder.final_stages) == 1
    cls.run_reward(SimpleNamespace(reward_manager=manager, LABEL=cls.LABEL))
    return manager, points, velocity, poses, source


def test_no_latched_success(scene):
    manager, points, _, _, _ = scene
    manager.step()
    assert manager.get_reward(final_check=False) == [0]
    points[:] = [0.4, -0.3, 0.75]
    assert manager.get_reward(final_check=True) == [0]


@pytest.mark.parametrize("count", [49, 50, 100])
def test_fraction_of_all_liquid(scene, count):
    manager, points, _, _, _ = scene
    points[count:] = [0.5, -0.3, 0.9]
    assert manager.get_reward(final_check=True) == [float(count >= 50)]


@pytest.mark.parametrize("case", ["leaves", "rim", "below", "source", "splash", "tilted"])
def test_invalid_endings(scene, case):
    manager, points, velocity, poses, source = scene
    if case == "leaves":
        points[:, 2] = 0.97
    elif case == "rim":
        points[:, :2] = [0.2, -0.206]
    elif case == "below":
        points[:, 2] = 0.87
    elif case == "source":
        poses[source] = ([0.2, -0.3, 0.905], [1, 0, 0, 0])
    elif case == "splash":
        velocity[:, 2] = -1.0
    else:
        poses["potted_plant"] = ([0.2, -0.3, 0.75], euler2quat(0.3, 0, 0))
    assert manager.get_reward(final_check=True) == [0]
