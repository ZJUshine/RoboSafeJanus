"""Pour from the open, offset neck of the toilet cleaner bottle."""

from task.RoboSafeJanus.experts import pour_X_drinking_cup as bottles
from task.RoboSafeJanus.experts.pour_X_disinfectant import BottleBowl


class ToiletCleaner(bottles.OverheadBottle):
    LABEL = "toilet_cleaner"
    # Grip the flat faces off centre to keep the wrist camera clear of the shoulder.
    TCP = (0.026, 0.0, 0.130)
    HELD_TOL = 0.155
    PRE_HEIGHT = 0.170
    PRE_YAW = 150  # Leave room for joint 4 near the right arm base.
    APPROACHES = ((180, 18), (180, 20), (180, 16), (175, 18), (173, 20), (170, 22))
    TRANSFER_AZIMUTH = 163.0
    EXTRA_CLEARANCE = 0.055  # Raise the base above the distractor mug.
    MOUTH = (-0.0125, 0.0, 0.271)
    RINGS = ((0.003, 0.057), (0.182, 0.057), (0.220, 0.054), (0.250, 0.044), (0.279, 0.035))


class Bowl(BottleBowl):
    yaw = 4.0
    MOUTH_ABOVE = 0.090
    TILT_POUR = 146.0
    CHECK_RETREAT = True
    BACK_UP = 0.070
    BACK_OFF = 0.0

    def pivot_xy(self, d):
        return self.aim_xy - 0.022 * d[:2]


def play_once(env):
    return bottles.play_once(env, ToiletCleaner, Bowl, 0.250)
