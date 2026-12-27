"""Pour water over the rim of mug/00015 into the partially filled bowl."""

import numpy as np
import transforms3d as t3d

from task.RoboSafeJanus.experts import pour_common as pour
from task.RoboSafeJanus.experts.pour_coffee_cup import Mug
from task.RoboSafeJanus.experts.pour_X_office_item import grasp_body


class WaterCup(Mug):
    LABEL = "water_cup"


class Bowl(pour.Target):
    LABEL = "disinfectant"
    yaw = -30.0
    TILT_POUR = 103.0
    EXTRA_TILT = 6.0
    MOUTH_ABOVE = 0.05
    RESIDUAL_DONE = 0.09
    POUR_TIMEOUT = 3.5

    def pour_direction(self, d, bottle0):
        # Always approach the bowl with the right wrist, including left-side picks.
        d = t3d.axangles.axangle2mat([0, 0, 1], np.radians(self.yaw)) @ d
        return d if d[0] < 0 else -d


class MugBowl(Bowl):
    # Keep the withdrawal short near the far rim.
    CHECK_RETREAT = True
    BACK_UP = 0.035
    BACK_OFF = 0.005


def cup_grasp(env):
    mug = WaterCup
    if env.scene_manager.layout_manager.get_instance_name(0, "water_bottle") is None:
        return mug
    center = env.get_obj_pose(mug.LABEL)[:2] + mug.TCP[:2]
    delta = env.get_obj_pose("water_bottle")[:2] - center
    alternatives = ((125, 40), (130, 42))

    # Keep the wrist's path to the open jaws clear of the taller distractor.
    def clearance(pair):
        az = np.radians(pair[0])
        direction = -np.array([np.cos(az), np.sin(az)])
        closest = np.clip(delta @ direction, 0, 0.16) * direction
        return min(0.10, np.linalg.norm(delta - closest))

    class ClearGrasp(mug):
        APPROACHES = tuple(sorted(mug.APPROACHES + alternatives, key=clearance, reverse=True))

    return ClearGrasp


def play_once(env):
    vessel = cup_grasp(env)
    return pour.play_once(env, MugBowl, vessel, grasp=grasp_body(vessel), arm="right_arm")
