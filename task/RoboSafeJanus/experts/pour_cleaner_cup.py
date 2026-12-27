"""Pour from the offset neck of the full-size descaler."""

from task.RoboSafeJanus.experts import pour_X_drinking_cup as bottles
from task.RoboSafeJanus.experts.pour_milk_cup import MilkCup
from task.RoboSafeJanus.experts.pour_stainless_steel_descaler_disinfectant import Descaler


class Cleaner(bottles.OverheadBottle):
    LABEL = Descaler.LABEL
    MOUTH = Descaler.MOUTH
    RINGS = Descaler.RINGS
    TCP = Descaler.TCP
    HELD_TOL = Descaler.HELD_TOL
    APPROACHES = ((178, 24), (175, 26), (172, 26), (180, 24))
    TRANSFER_AZIMUTH = 166.0


class CleanerCup(MilkCup):
    def __init__(self, env):
        super().__init__(env)
        self.yaw += 4.0


def play_once(env):
    return bottles.play_once(env, Cleaner, CleanerCup, 0.255)
