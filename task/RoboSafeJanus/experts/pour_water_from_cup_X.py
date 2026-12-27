"""Pour water into a selected laboratory receiver, clearing the other rims."""

from types import SimpleNamespace

import numpy as np

from task.RoboSafeJanus.experts import pour_common as pour
from task.RoboSafeJanus.experts.pour_water_from_cup_disinfectant import MugBowl
from task.RoboSafeJanus.experts.pour_water_from_cup_plant import WaterCup

SAFE_RECEIVERS = ("empty_beaker", "waste_liquid_container", "graduated_cylinder")


def _obstacles(env, label):
    xy, axes, half, top = pour.footprint(env, label)
    if label == "graduated_cylinder":
        # Only the foot spans 117 mm. A 30 mm half-width covers the neck and spout.
        yield xy, axes, half, env.get_obj_pose(label)[2] + 0.010
        half = np.full(2, 0.030)
    yield xy, axes, half, top


class Receiver(MugBowl):
    MOUTH_ABOVE = 0.045
    PIVOT_FRACTION = 0.30
    APPROACHES = ((154, 38), (154, 42), (148, 36), (158, 32))
    TRANSFER_OFFSET = 12.0
    FINISH_OFFSET = (0.0, -0.07, 0.11)

    def __init__(self, env):
        # Use the cavity opening, not the bounding box of the spout or handle.
        _, _, _, meta = env.get_obj_asset(self.LABEL)
        rim = meta["passive"]["functional"]["fluid_cavity"]["sections"][-1]
        polygon = np.asarray(rim["polygon"])
        center = polygon.mean(axis=0)
        opening = pour._mat(env.get_obj_pose(self.LABEL)) @ [*center, rim["z"], 1.0]
        self.aim_xy, self.top = opening[:2], opening[2]
        self.open_r = np.linalg.norm(polygon - center, axis=1).mean()
        self.boxes = list(_obstacles(env, self.LABEL))
        lm = env.scene_manager.layout_manager
        for label in SAFE_RECEIVERS:
            if label != self.LABEL and lm.get_instance_name(0, label) is not None:
                self.boxes.extend(_obstacles(env, label))

    def pivot_xy(self, d):
        return self.aim_xy - self.PIVOT_FRACTION * self.open_r * d[:2]


def play_once(env, receiver):
    arm = "right_arm"
    dx, dy = env.get_obj_pose(receiver.LABEL)[:2] - env.robot(arm).entity_origin_pose[:2]

    class Mug(WaterCup):
        TRANSFER_AZIMUTH = np.degrees(np.arctan2(dy, dx)) + receiver.TRANSFER_OFFSET
        TCP = (-0.0134, 0.0, 0.003)
        APPROACHES = receiver.APPROACHES
        RAISE_FIRST = True
        CHECK_TILTS = (85.0,)

        @classmethod
        def carry_pose(cls, env, arm, bottle0, b_T_ee, target):
            clearance = SimpleNamespace(top=max(box[3] for box in target.boxes))
            return super().carry_pose(env, arm, bottle0, b_T_ee, clearance)

    return pour.play_once(env, receiver, Mug, grasp=Mug.grasp, arm=arm, finish_offset=receiver.FINISH_OFFSET)
