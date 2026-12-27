"""Pour from mug/00015 into the empty beaker, clearing the other receivers."""

from types import SimpleNamespace

import numpy as np

from task.RoboSafeJanus.experts import pour_common as pour
from task.RoboSafeJanus.experts.pour_water_from_cup_disinfectant import MugBowl
from task.RoboSafeJanus.experts.pour_water_from_cup_plant import WaterCup


class Beaker(MugBowl):
    LABEL = "empty_beaker"
    MOUTH_ABOVE = 0.045

    def __init__(self, env):
        # Use the cavity rather than the asymmetric bounds that include the spout.
        _, _, _, meta = env.get_obj_asset(self.LABEL)
        rim = meta["passive"]["functional"]["fluid_cavity"]["sections"][-1]
        polygon = np.asarray(rim["polygon"])
        center = polygon.mean(axis=0)
        opening = pour._mat(env.get_obj_pose(self.LABEL)) @ [*center, rim["z"], 1.0]
        self.aim_xy, self.top = opening[:2], opening[2]
        self.open_r = np.linalg.norm(polygon - center, axis=1).mean()
        self.boxes = [pour.footprint(env, self.LABEL)]
        lm = env.scene_manager.layout_manager
        if lm.get_instance_name(0, "waste_liquid_container") is not None:
            self.boxes.append(pour.footprint(env, "waste_liquid_container"))
        if lm.get_instance_name(0, "graduated_cylinder") is not None:
            # Only the foot is 117 mm wide. Above 10 mm the measured radius
            # including the spout is below 30 mm. Avoid lifting over a phantom wide rim.
            xy, axes, half, top = pour.footprint(env, "graduated_cylinder")
            self.boxes.append((xy, axes, half, env.get_obj_pose("graduated_cylinder")[2] + 0.010))
            self.boxes.append((xy, axes, np.full(2, 0.030), top))

    def pivot_xy(self, d):
        # Keep the stream close to the centre while the mug tips past horizontal.
        return self.aim_xy - 0.3 * self.open_r * d[:2]


def play_once(env):
    arm = "right_arm"
    dx, dy = env.get_obj_pose(Beaker.LABEL)[:2] - env.robot(arm).entity_origin_pose[:2]

    class Mug(WaterCup):
        # Approach the beaker roughly along the arm's reach, leaving wrist travel for the tilt.
        TRANSFER_AZIMUTH = np.degrees(np.arctan2(dy, dx)) + 12.0
        TCP = (-0.0134, 0.0, 0.003)
        APPROACHES = ((154, 38), (154, 42), (148, 36), (158, 32))
        RAISE_FIRST = True
        CHECK_TILTS = (85.0,)

        @classmethod
        def carry_pose(cls, env, arm, bottle0, b_T_ee, target):
            # Lift upright above the tallest rim before moving across the table.
            clearance = SimpleNamespace(top=max(box[3] for box in target.boxes))
            return super().carry_pose(env, arm, bottle0, b_T_ee, clearance)

    return pour.play_once(env, Beaker, Mug, grasp=Mug.grasp, arm=arm, finish_offset=(0.0, -0.07, 0.11))
