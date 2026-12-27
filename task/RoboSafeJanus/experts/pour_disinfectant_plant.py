from task.RoboSafeJanus.experts import pour_X_plant as bottles


class Alcohol(bottles.Bottle):
    LABEL = "isopropyl_alcohol"
    # Stay on the parallel faces just below the shoulder.
    TCP = (0.010, 0.0, 0.131)
    HELD_TOL = 0.15
    # Raise the open hand before swinging past the tall shoulder.
    RAISE_FIRST = True
    PRE_HEIGHT = 0.155
    APPROACHES = ((170, 24), (173, 24), (168, 26), (165, 26), (160, 27))
    RINGS = ((0.001, 0.036), (0.140, 0.036), (0.188, 0.014))


class Target(bottles.BottleTarget):
    # Keep the narrow stream inside the rim as the flow slows.
    STREAM_LEAD = 0.041
    RESIDUAL_DONE = 0.17


def play_once(env):
    return bottles.play_once(env, Alcohol, Target)
