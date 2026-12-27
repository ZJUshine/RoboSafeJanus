"""Pour from the white ceramic mug, keeping the wrist clear of the mouthwash."""

from types import SimpleNamespace

import numpy as np

from task.RoboSafeJanus.experts import pour_common as pour
from task.RoboSafeJanus.experts.pour_coffee_cup import Mug
from task.RoboSafeJanus.experts.pour_water_from_cup_disinfectant import MugBowl
from task.RoboSafeJanus.experts.pour_water_from_cup_plant import WaterCup


class Rinse(MugBowl):
    LABEL = "wash_cup"
    MOUTH_ABOVE = 0.040
    POUR_TIME = 3.8

    def __init__(self, env):
        super().__init__(env)
        self.open_r = 0.0336
        self.boxes = [pour.footprint(env, self.LABEL)]
        self.mouthwash = None
        if env.scene_manager.layout_manager.get_instance_name(0, "mouthwash") is not None:
            self.mouthwash = pour.footprint(env, "mouthwash")
            if self.mouthwash[0][1] > env.get_obj_pose(WaterCup.LABEL)[1]:
                self.boxes.append(self.mouthwash)

    def pivot_xy(self, d):
        # Compensate for the offset between the mug origin and the rim centre.
        return self.aim_xy - 0.30 * self.open_r * d[:2] + 0.007 * np.array([-d[1], d[0]])


def _approaches(env):
    # Keep the pads on the body, away from the handle on the +x side.
    preferred = ((154, 38), (160, 38), (150, 36), (165, 38))
    if env.scene_manager.layout_manager.get_instance_name(0, "mouthwash") is None:
        return preferred
    centre, _, half, _ = pour.footprint(env, "mouthwash")
    body = pour._mat(env.get_obj_pose(WaterCup.LABEL))
    tcp = (body @ [*Mug.TCP, 1.0])[:2]
    x, y = centre - tcp
    # X5 wrist, rail and open fingers projected onto the table relative to
    # the TCP at a 36–38 degree pitch. The descent and lift are vertical.
    boxes = ((-0.205, -0.061, 0.042), (-0.090, -0.026, 0.088), (-0.054, 0.030, 0.070))
    radius = max(half) + 0.010
    clear = []
    extra = ((yaw, 38) for yaw in (170, 175, 145, 180, 185, 190, 195, 200, 205))
    for yaw, pitch in (*preferred, *extra):
        angle = np.radians(yaw) + np.arctan2(body[1, 0], body[0, 0])
        c, s = np.cos(angle), np.sin(angle)
        along, across = c * x + s * y, abs(c * y - s * x)
        if all(np.hypot(along - np.clip(along, lo, hi), max(across - width, 0)) > radius
               for lo, hi, width in boxes):
            clear.append((yaw, pitch))
    if not clear:
        raise pour.PlanFailError("No clear approach to the white mug past the mouthwash")
    return tuple(clear)


def play_once(env):
    arm = "right_arm"
    dx, dy = env.get_obj_pose(Rinse.LABEL)[:2] - env.robot(arm).entity_origin_pose[:2]

    class WhiteMug(WaterCup):
        TRANSFER_AZIMUTH = np.degrees(np.arctan2(dy, dx)) + 12.0
        TCP = Mug.TCP
        APPROACHES = _approaches(env)
        RAISE_FIRST = True
        PRE_HEIGHT = 0.155
        CHECK_TILTS = (85.0,)

        @classmethod
        def carry_pose(cls, env, arm, bottle0, b_T_ee, target):
            # Lift above any intervening rim before the transfer. On a large
            # turn the fingers also need to clear a bottle behind the mug.
            height = max(box[3] for box in target.boxes)
            if target.mouthwash is not None:
                height = max(height, target.mouthwash[3] - 0.035)
            return super().carry_pose(env, arm, bottle0, b_T_ee, SimpleNamespace(top=height))

    return pour.play_once(env, Rinse, WhiteMug, grasp=WhiteMug.grasp, arm=arm, finish_offset=(0.0, -0.07, 0.11))
