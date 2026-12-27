"""Grasp the cylindrical body below the shoulder of the short water bottle."""

from task.RoboSafeJanus.experts import pour_X_disinfectant as bottles


class WaterBottle(bottles.Bottle):
    LABEL = "water_bottle"
    TCP = (0.0, 0.0, 0.065)
    SIDE_CLEARANCE = 0.075
    HELD_TOL = 0.09
    RINGS = ((0.0, 0.035), (0.09, 0.035), (0.11, 0.026), (0.142, 0.026))
    APPROACHES = ((150, 30), (145, 25), (137, 22), (155, 33), (140, 34), (150, 34))
    TILT_START = 50.0


class Bowl(bottles.BottleBowl):
    yaw = -42.0
    EXTRA_TILT = 5.0


def play_once(env):
    return bottles.play_once(env, WaterBottle, Bowl)
