"""Bottle pours through the small opening of the yellow rinsing cup."""

from types import SimpleNamespace

import numpy as np
import transforms3d as t3d

from task.RoboSafeJanus.experts import pour_common as pour
from task.RoboSafeJanus.experts.pour_milk_cup import MilkCup


class Rinse(MilkCup):
    LABEL = "wash_cup"
    MOUTH_ABOVE = 0.045
    POUR_TIME = 3.8
    STREAM_LEAD = 0.010
    YAW_BIAS = 0.0

    def __init__(self, env):
        # cup/00006 is axisymmetric. The drinking mug's handle and rim
        # correction do not apply to this cup.
        pour.Target.__init__(self, env)
        self.open_r = 0.0336
        self.yaw = self.YAW_BIAS + 60.0 * (0.060 - self.aim_xy[0])
        self.boxes = [pour.footprint(env, self.LABEL)]

    def pivot_xy(self, d):
        return self.aim_xy - self.STREAM_LEAD * d[:2]


def _approaches(env, vessel, obstacles):
    """Screen the open fingers and wrist over the vertical descent."""
    if not obstacles:
        return vessel.APPROACHES
    boxes = [
        *pour.GRIPPER_BOXES[:2],
        ((0.075, -0.082, -0.031), (0.098, 0.082, 0.031)),
        ((0.098, -0.068, -0.018), (0.127, 0.068, 0.018)),
        ((0.127, -0.058, -0.011), (0.158, 0.058, 0.011)),
        ((0.047, -0.045, 0.030), (0.088, 0.045, 0.072)),
    ]
    points = np.concatenate([pour._box_points(lo, hi) for lo, hi in boxes])
    points[:, 0] -= env.robot("right_arm").gripper_bias
    body = pour._mat(env.get_obj_pose(vessel.LABEL))
    tcp = (body @ [*vessel.TCP, 1.0])[:3]
    clear = []
    for yaw, pitch in vessel.APPROACHES:
        rot = body[:3, :3] @ t3d.euler.euler2mat(0, np.radians(pitch), np.radians(yaw))
        world = points @ rot.T + tcp
        for centre, axes, half, top in obstacles:
            xy = world[world[:, 2] <= top + 0.006, :2]
            if np.any(np.all(np.abs((xy - centre) @ axes) < half + 0.006, axis=1)):
                break
        else:
            clear.append((yaw, pitch))
    if not clear:
        raise pour.PlanFailError(f"No clear descent to {vessel.LABEL}")
    return tuple(clear)


def play_once(env, vessel, cup, finish_height):
    obstacles = [
        pour.footprint(env, label)
        for label in ("water_cup", "mouthwash")
        if label != vessel.LABEL and env.scene_manager.layout_manager.get_instance_name(0, label) is not None
    ]
    source_y = env.get_obj_pose(vessel.LABEL)[1]

    class Receiver(cup):
        def __init__(self, env):
            super().__init__(env)
            self.boxes.extend(obstacles)

    class Pick(vessel):
        APPROACHES = _approaches(env, vessel, obstacles)

        @classmethod
        def carry_pose(cls, env, arm, bottle0, b_T_ee, target):
            # Lift vertically past the containers on the way to the cup.
            top = max([target.top, *(b[3] for b in obstacles if b[0][1] > source_y)])
            return super().carry_pose(env, arm, bottle0, b_T_ee, SimpleNamespace(top=top))

    return pour.play_once(
        env, Receiver, Pick, arm="right_arm", grasp=Pick.grasp, finish_offset=(0.075, -0.025, finish_height)
    )
