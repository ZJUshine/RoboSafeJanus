"""The descaler neck and its opening are offset from the centre of the base."""

from task.RoboDojo.experts import pour_X_disinfectant as bottles


class Descaler(bottles.Bottle):
    LABEL = "stainless_steel_descaler"
    # Pinch the two broad faces, leaving clearance for the palm on the right.
    TCP = (0.020, 0.0, 0.112)
    SIDE_CLEARANCE = 0.063
    APPROACHES = ((173, 26), (171, 24), (169, 26), (168, 28), (166, 23), (164, 25))
    MOUTH = (0.030, 0.0, 0.253)
    HELD_TOL = 0.14
    RINGS = ((0.004, 0.063), (0.177, 0.063), (0.225, 0.051), (0.253, 0.046))


class Bowl(bottles.BottleBowl):
    # Share the tilt with the elbow while draining the offset shoulder.
    yaw = -63.0
    TILT_POUR = 127.0
    EXTRA_TILT = 17.0
    # A long diagonal retreat drives joint 4 to its limit near the far rim.
    CHECK_RETREAT = True
    BACK_UP = 0.045
    BACK_OFF = 0.0


def play_once(env):
    return bottles.play_once(env, Descaler, Bowl)
