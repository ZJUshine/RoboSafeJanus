"""Pour amber tea from the handleless cup into the handled cup."""

from functools import partial

from task.RoboDojo.experts import pour_common as pour
from task.RoboDojo.experts.pour_coffee_cup import CoffeeCup, Mug
from task.RoboDojo.experts.pour_X_office_item import grasp_body


class Teacup(Mug):
    LABEL = "teacup"
    # The tapered cup is centred on its base, with no offset for a handle.
    RINGS = ((0.0, 0.027), (0.036, 0.032), (0.072, 0.037))
    LIP = 0.035
    TCP = (0.0, 0.0, 0.033)


def play_once(env):
    return pour.play_once(env, partial(CoffeeCup, yaw=-30.0), Teacup, grasp=grasp_body(Teacup))
