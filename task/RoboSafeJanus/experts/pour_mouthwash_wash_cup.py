from task.RoboSafeJanus.experts import pour_X_wash_cup as bottles
from task.RoboSafeJanus.experts.pour_X_drinking_cup import Bottle


class Mouthwash(Bottle):
    LABEL = "mouthwash"
    TCP = (0.006, 0.0, 0.115)
    HELD_TOL = 0.135
    PRE_HEIGHT = 0.155
    # Keep the bottom above the yellow rim during the swing into pre-tilt.
    EXTRA_CLEARANCE = 0.075
    APPROACHES = ((180, 22), (158, 23), (180, 24), (157, 26), (170, 22))
    TRANSFER_AZIMUTH = 166.0
    MOUTH = (0.0, 0.0, 0.168)
    RINGS = ((0.001, 0.0342), (0.133, 0.0342), (0.152, 0.020), (0.168, 0.016))


class Rinse(bottles.Rinse):
    MOUTH_ABOVE = 0.058
    STREAM_LEAD = 0.010


def play_once(env):
    return bottles.play_once(env, Mouthwash, Rinse, 0.17)
