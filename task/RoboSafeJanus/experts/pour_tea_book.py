"""Pour amber tea from the handleless cup onto the open pages."""

from task.RoboSafeJanus.experts import pour_common as pour
from task.RoboSafeJanus.experts.pour_tea_cup import Teacup
from task.RoboSafeJanus.experts.pour_wine_cup import Cup
from task.RoboSafeJanus.experts.pour_X_office_item import Surface, grasp_body


class Book(Surface):
    LABEL = "book"
    MOUTH_ABOVE = 0.050
    STREAM_LEAD = 0.023
    TILT_POUR = 98.0
    RESIDUAL_DONE = 0.22
    CHECK_RETREAT = True
    POUR_TIMEOUT = 3.0
    BACK_UP = 0.045
    BACK_OFF = 0.0
    yaw = -30.0
    pour_direction = Cup.pour_direction

    def pivot_xy(self, d):
        # Keep the wrist away from full extension over the far edge of the pages.
        return super().pivot_xy(d) + [0.025, -0.038]


def play_once(env):
    # Right the cup near the front of the book. Returning across the full
    # sampling area can sweep the cup through a bottle neck.
    return pour.play_once(
        env, Book, Teacup, grasp=grasp_body(Teacup, vertical=True, bottle_profile=True),
        finish_offset=(0.045, -0.065, 0.12),
    )
