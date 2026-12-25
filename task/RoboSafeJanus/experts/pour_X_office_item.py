"""Grasp wide vessels and compensate for the stream when pouring onto a surface."""

from functools import partial

import numpy as np
import transforms3d as t3d

from task.RoboDojo.experts import pour_common as pour


class Surface(pour.Target):
    def __init__(self, env):
        box = pour.footprint(env, self.LABEL)
        self.aim_xy, _, _, self.top = box
        self.boxes = [box]

    def pivot_xy(self, d):
        # Lead the stream back from the centre to compensate for its horizontal velocity.
        return self.aim_xy - self.STREAM_LEAD * d[:2]


def grasp_body(vessel):
    return partial(_grasp_body, vessel)


def _grasp_body(vessel, env, arm, follow):
    """Centre the pads on the cylinder. A downwards approach clears the handle and table."""
    body = pour._mat(env.get_obj_pose(vessel.LABEL))
    tcp = body @ [*vessel.TCP, 1.0]
    chains = []
    for azimuth, pitch in vessel.APPROACHES:
        rot = body[:3, :3] @ t3d.euler.euler2mat(0.0, np.radians(pitch), np.radians(azimuth))
        pose = env.tcp_to_ee(arm, np.r_[tcp[:3], t3d.quaternions.mat2quat(rot)])
        pre = pose.copy()
        pre[2] += 0.085
        chains.append([pre, pose, *follow(pose)])
    _, plans = env.choose_chain(arm, chains)
    env.open_gripper(arm)
    for plan in plans[:2]:
        env.execute_plan(arm, plan)
    env.close_gripper(arm)
    env.delay(30)
