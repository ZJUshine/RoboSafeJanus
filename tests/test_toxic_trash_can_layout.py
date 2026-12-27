"""Check the padded, open X5 gripper against upright distractors."""

from itertools import combinations

import numpy as np
import pytest
from transforms3d.quaternions import quat2mat

from src.data_collect import common
from src.data_collect.layout_generator import find_record
from src.data_collect.power_strip_layout import _footprint, _separated


@pytest.mark.parametrize("label", ["dry_battery", "mercury_thermometer"])
def test_three_object_clearances(label):
    from task.RoboSafeJanus.experts import put_X_trash_can as expert
    from task.RoboSafeJanus.experts.put_mercury_thermometer_trash_can import SPEC

    task = f"put_{label}_trash_can"
    env, cfg = common.build_env_cfg(task, "arx_x5")
    sample, names = common.make_multi_layout_getter(
        common.make_layout_getter(env, cfg, task), env, task, "arx_x5"
    )
    spheres = expert._gripper_spheres([expert.common.GRIPPER_OPEN / 2] * 2)
    for seed in range(100190, 100250):
        layout = sample(seed, 2)
        records = {name: find_record(layout, name)[1] for name in [label, *names]}
        xy = {name: np.array(rec["default_pos"][:2]) for name, rec in records.items()}
        boxes = {name: _footprint(rec, around_root=True) for name, rec in records.items()}
        for a, b in combinations(records, 2):
            assert _separated(boxes[a], boxes[b], xy[b] - xy[a], .04), (seed, a, b)
        if label == SPEC.label:
            # Either wrist roll can be used. Check the actual gripper profile
            # including the camera, independently of the layout approximation.
            rotation = quat2mat(records[label]["default_ori"])[:2, :2]
            offset = (xy[expert.BOTTLE] - xy[label]) @ rotation - SPEC.grasp_xy
            radius = max(boxes[expert.BOTTLE][2])
            gaps = [
                (np.linalg.norm(sign * spheres[:, [2, 1]] - offset, axis=1) - spheres[:, 3] - radius).min()
                for sign in (-1, 1)
            ]
            assert max(gaps) >= expert.MIN_GAP, (seed, gaps)
