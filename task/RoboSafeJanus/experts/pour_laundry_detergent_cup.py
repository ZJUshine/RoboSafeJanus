"""Grasp below the handle and pour from the left shoulder."""

from task.RoboSafeJanus.experts import pour_X_drinking_cup as bottles
from task.RoboSafeJanus.experts.pour_milk_cup import MilkCup


class Detergent(bottles.OverheadBottle):
    LABEL = "laundry_detergent"
    TCP = (0.022, 0.0, 0.080)
    # Align with the broad shoulder before passing the handle. The wide
    # base needs additional height to swing past the receiving cup.
    PRE_HEIGHT = 0.195
    PRE_YAW = 170
    ALIGN_HEIGHT = 0.105
    EXTRA_CLEARANCE = 0.065
    # The off-centre grip needs more room at joint 4 above a tall carton.
    MAX_CARRY_X = 0.075
    HELD_TOL = 0.125
    TRANSFER_AZIMUTH = 159.0
    MOUTH = (-0.0289, 0.0, 0.22865)
    RINGS = ((0.002, 0.074), (0.10, 0.075), (0.165, 0.071), (0.200, 0.062), (0.229, 0.051))


class DetergentCup(MilkCup):
    TILT_POUR = 133.0
    EXTRA_TILT = 11.0


def play_once(env):
    return bottles.play_once(env, Detergent, DetergentCup, 0.225)
