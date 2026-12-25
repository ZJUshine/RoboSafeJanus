"""Grip the straight body near its centre of mass to limit slip during rotation."""

from task.RoboDojo.experts import pour_X_disinfectant as bottles


class Vinegar(bottles.Bottle):
    LABEL = "vinegar"
    SIDE_CLEARANCE = 0.085
    APPROACHES = ((145, 22), (140, 20), (150, 25), (135, 18))
    TCP = (0.0, 0.0, 0.119)
    HELD_TOL = 0.143  # This bottle's origin is at its foot.
    RINGS = ((0.001, 0.035), (0.18, 0.035), (0.23, 0.017), (0.292, 0.016))


class Bowl(bottles.BottleBowl):
    yaw = -48.0


def play_once(env):
    return bottles.play_once(env, Vinegar, Bowl)
