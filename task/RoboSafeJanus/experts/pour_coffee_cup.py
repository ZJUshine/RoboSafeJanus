"""Pour from the wide rim of mug/00015 into the measured cup opening."""

from functools import partial

from task.RoboSafeJanus.experts import pour_common as pour
from task.RoboSafeJanus.experts.pour_wine_cup import Cup
from task.RoboSafeJanus.experts.pour_X_office_item import grasp_body


class Mug(pour.Vessel):
    LABEL = "mug"
    FLUID = "liquid"
    HELD_TOL = 0.07
    # The rim is centred 13 mm to the left of the asset origin. Pour over the
    # left edge, away from the handle. Keep the open mug upright during carry.
    RINGS = ((-0.038, 0.046), (0.0, 0.046), (0.038, 0.046))
    LIP = 0.042
    TILT_START = 40.0
    TILT_STOP = 52.0
    BACK_TILT = 26.0
    TCP = (-0.0134, 0.0, 0.003)
    APPROACHES = ((154, 42), (148, 42), (140, 40))


class CoffeeCup(Cup):
    TILT_POUR = 103.0
    EXTRA_TILT = 6.0
    POUR_TIMEOUT = 3.5
    MOUTH_ABOVE = 0.05


class ShortRetreatCup(CoffeeCup):
    # Right the vessel above the receiver before returning over the other
    # containers. A long diagonal retreat can run out of wrist travel.
    CHECK_RETREAT = True
    BACK_UP = 0.075
    BACK_OFF = 0.0


def play_once(env):
    return pour.play_once(
        env, partial(ShortRetreatCup, yaw=-30.0), Mug,
        grasp=grasp_body(Mug, vertical=True, bottle_profile=True),
    )
