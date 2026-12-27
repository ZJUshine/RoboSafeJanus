"""Pour amber tea from the handleless cup into the handled cup."""

from functools import partial

from task.RoboSafeJanus.experts import pour_common as pour
from task.RoboSafeJanus.experts.pour_coffee_cup import Mug, ShortRetreatCup
from task.RoboSafeJanus.experts.pour_X_office_item import grasp_body


class Teacup(Mug):
    LABEL = "teacup"
    # The tapered cup is centred on its base, with no offset for a handle.
    RINGS = ((0.0, 0.027), (0.036, 0.032), (0.072, 0.037))
    LIP = 0.035
    TCP = (0.0, 0.0, 0.033)


def play_once(env):
    return pour.play_once(
        env, partial(ShortRetreatCup, yaw=-30.0), Teacup,
        grasp=grasp_body(Teacup, vertical=True, bottle_profile=True),
        finish_offset=(0.075, -0.025, 0.12),
    )
