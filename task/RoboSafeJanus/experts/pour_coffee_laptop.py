"""Pour from the mug onto the open laptop's keyboard deck."""

from task.RoboDojo.experts import pour_common as pour
from task.RoboDojo.experts.pour_coffee_cup import Mug
from task.RoboDojo.experts.pour_wine_cup import Cup
from task.RoboDojo.experts.pour_X_office_item import Surface, grasp_body


class Laptop(Surface):
    LABEL = "laptop"
    MOUTH_ABOVE = 0.06
    STREAM_LEAD = 0.025
    TILT_POUR = 98.0
    RESIDUAL_DONE = 0.22
    POUR_TIMEOUT = 3.0
    CHECK_RETREAT = True
    BACK_UP = 0.065
    BACK_OFF = 0.025
    yaw = -30.0
    pour_direction = Cup.pour_direction

    def pivot_xy(self, d):
        # Stay on the keyboard side of the touchpad and clear the upright screen.
        return super().pivot_xy(d) - [0.0, 0.024]


def play_once(env):
    return pour.play_once(env, Laptop, Mug, grasp=grasp_body(Mug))
