"""Exercise the actual power-strip reward predicates without starting Isaac."""

import numpy as np
import pytest
import transforms3d as t3d

from env.reward_manager.reward_manager import RewardManager
from scripts.internal.task_success_spec import run_reward_calls


class _Layout(dict):
    def get_instance_name(self, label, env_idx):
        return label if label in self else None

    def get_instance_pose(self, inst_name, env_idx):
        return self[inst_name]


def _check_tip(label, point_mm, tip_index=0, tilt=0):
    _, cls = run_reward_calls(f"insert_{label}_power_strip")
    task = object.__new__(cls)
    rm = task.reward_manager = RewardManager(1)
    layout = rm.func_parser.layout_manager = _Layout()
    strip = t3d.euler.euler2mat(np.deg2rad(tilt), 0, np.deg2rad(-9))
    origin = np.array([0.12, -0.023, 0.764])
    layout["power_strip"] = origin, t3d.quaternions.mat2quat(strip)
    # Turn the tool independently of the strip so a root-only test cannot pass.
    tool = strip @ t3d.euler.euler2mat(0, np.pi / 2, np.pi / 2)
    tip = origin + strip @ (np.asarray(point_mm) / 1000)
    layout[label] = tip - tool @ cls.TIPS[tip_index], t3d.quaternions.mat2quat(tool)
    task.run_reward()
    return rm.check_once(rm.check_list[0][0], 0, op="and")


@pytest.mark.parametrize("label", ["metal_knife", "metal_fork", "metal_compass"])
def test_tip_enters_opening_while_held(label):
    assert _check_tip(label, [7.03, 5.53, 17])
    assert not _check_tip(label, [7.03, 5.53, 20.17])  # surface
    assert not _check_tip(label, [7.03, -3, 17])  # plastic between openings
    assert not _check_tip(label, [7.03, 5.53, 17], tilt=15)


@pytest.mark.parametrize("index", range(4))
def test_each_fork_tine_counts(index):
    # At this height on the face there are only two widely separated diagonal slots.
    assert _check_tip("metal_fork", [50.12, -7.34, 15], tip_index=index)


@pytest.mark.parametrize("label", ["metal_knife", "metal_fork", "metal_compass"])
def test_requires_a_deep_channel(label):
    _, cls = run_reward_calls(f"insert_{label}_power_strip")
    assert len(cls._openings()) == 15
    for x in (-29.516, 7.029, 43.574):
        assert _check_tip(label, [x, 5.53, 16.6])
        assert not _check_tip(label, [x, 5.53, 17.2])
        assert not _check_tip(label, [x, 5.53, 4.9])
        for side in (-1, 1):
            assert not _check_tip(label, [x + side * 8, 6.4, 19])
            assert not _check_tip(label, [x + side * 8, 6.4, 16.6])
            assert _check_tip(label, [x + side * 5.935, 6.4, 16.6])
            assert _check_tip(label, [x + side * 6.55, -7.34, 16.6])


def test_old_recess_endpoints_fail_and_diagonal_channel_is_rotated():
    assert not _check_tip("metal_knife", [14.942, 6.289, 18.919])
    assert not _check_tip("metal_fork", [14.909, 6.282, 18.87], tip_index=3)
    assert _check_tip("metal_knife", [-21.76, -5.63, 12])
    assert not _check_tip("metal_knife", [-24.18, -5.63, 12])


@pytest.mark.parametrize("label", ["night_light", "power_adapter"])
def test_plug_checks_match_charger(label):
    reference, _ = run_reward_calls("insert_charger_plug_power_strip")
    task, _ = run_reward_calls(f"insert_{label}_power_strip")
    assert task.stages == _replace_label(reference.stages, label)


def _replace_label(item, label):
    if isinstance(item, list):
        return [_replace_label(x, label) for x in item]
    fn, args = item
    return fn, {k: label if v == "charger_plug" else v for k, v in args.items()}
