"""Pour from the narrow uncapped isopropyl alcohol bottle."""

from task.RoboSafeJanus.experts import pour_X_drinking_cup as bottles
from task.RoboSafeJanus.experts.pour_disinfectant_plant import Alcohol
from task.RoboSafeJanus.experts.pour_milk_cup import MilkCup


class Disinfectant(bottles.Bottle):
    LABEL = Alcohol.LABEL
    TCP = Alcohol.TCP
    HELD_TOL = Alcohol.HELD_TOL
    APPROACHES = Alcohol.APPROACHES
    RINGS = Alcohol.RINGS
    PRE_HEIGHT = Alcohol.PRE_HEIGHT
    MOUTH = (0.0, 0.0, 0.188)
    TRANSFER_AZIMUTH = 166.0


class DisinfectantCup(MilkCup):
    MOUTH_ABOVE = 0.058
    TILT_POUR = 122.0
    EXTRA_TILT = 10.0


def play_once(env):
    return bottles.play_once(env, Disinfectant, DisinfectantCup, 0.19)
