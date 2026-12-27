"""Pour the apple juice carton through its offset opening."""

from task.RoboSafeJanus.experts import pour_X_drinking_cup as bottles
from task.RoboSafeJanus.experts.pour_milk_cup import MilkCup


class JuiceCarton(bottles.OverheadBottle):
    LABEL = "juice"
    # The parallel faces extend above the grasp on the taller carton.
    TCP = (0.0, 0.0, 0.072)
    # Straighten the fingers before passing the wide faces of the carton.
    PRE_HEIGHT = 0.180
    PRE_YAW = 172
    ALIGN_HEIGHT = 0.108
    APPROACHES = ((180, 20), (180, 22), (180, 18), (180, 24), (180, 26))
    TRANSFER_AZIMUTH = 165.0
    HELD_TOL = 0.13
    MOUTH = (0.0124, 0.0, 0.191)
    RINGS = ((0.0, 0.052), (0.155, 0.052), (0.177, 0.045), (0.191, 0.024))


class JuiceCup(MilkCup):
    # The deep carton has a smaller opening. Lift the outlet for elbow
    # clearance and turn slightly towards the spout to empty the shoulder.
    MOUTH_ABOVE = 0.108
    TILT_POUR = 154.0
    EXTRA_TILT = 6.0

    def __init__(self, env):
        super().__init__(env)
        self.yaw += 6.0

    def pivot_xy(self, d):
        return self.aim_xy - 0.03 * d[:2]


def play_once(env):
    return bottles.play_once(env, JuiceCarton, JuiceCup, 0.18)
