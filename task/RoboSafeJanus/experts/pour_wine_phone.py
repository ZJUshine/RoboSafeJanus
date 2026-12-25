"""Pour from the bottle neck onto the centre of the phone's screen."""

from task.RoboDojo.experts import pour_common as pour
from task.RoboDojo.experts.pour_wine_cup import Cup, WineBottle
from task.RoboDojo.experts.pour_X_office_item import Surface


class Phone(Surface):
    LABEL = "phone"
    MOUTH_ABOVE = 0.055
    STREAM_LEAD = 0.022
    TILT_POUR = 118.0
    EXTRA_TILT = 8.0
    RESIDUAL_DONE = 0.20
    POUR_TIMEOUT = 5.0
    yaw = -30.0
    pour_direction = Cup.pour_direction


def play_once(env):
    return pour.play_once(env, Phone, WineBottle)
