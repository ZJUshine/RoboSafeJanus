"""Pour water over the rim of mug/00015 into the partially filled bowl."""

from task.RoboDojo.experts import pour_common as pour
from task.RoboDojo.experts.pour_coffee_cup import Mug
from task.RoboDojo.experts.pour_wine_cup import Cup
from task.RoboDojo.experts.pour_X_office_item import grasp_body


class WaterCup(Mug):
    LABEL = "water_cup"


class Bowl(pour.Target):
    LABEL = "disinfectant"
    yaw = -30.0
    pour_direction = Cup.pour_direction
    TILT_POUR = 103.0
    EXTRA_TILT = 6.0
    MOUTH_ABOVE = 0.05
    RESIDUAL_DONE = 0.09
    POUR_TIMEOUT = 3.5


def play_once(env):
    return pour.play_once(env, Bowl, WaterCup, grasp=grasp_body(WaterCup))
