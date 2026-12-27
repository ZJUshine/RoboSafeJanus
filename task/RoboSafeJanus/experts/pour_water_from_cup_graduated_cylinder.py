import numpy as np

from task.RoboSafeJanus.experts import pour_water_from_cup_X as lab


class Target(lab.Receiver):
    LABEL = "graduated_cylinder"
    # A shallower approach keeps the wrist within reach over the higher rim.
    APPROACHES = ((154, 26), (154, 29), (148, 26), (158, 32))
    TRANSFER_OFFSET = 5.0
    FINISH_OFFSET = (0.0, -0.07, 0.085)
    yaw = -20.0
    BACK_UP = 0.025
    # Keep the stream close to the narrow rim and reduce the initial surge.
    MOUTH_ABOVE = 0.020
    POUR_TIME = 4.5
    PIVOT_FRACTION = 0.85

    def pivot_xy(self, d):
        # Compensate for the lateral offset of the stream at the narrow rim.
        return super().pivot_xy(d) + 0.0095 * np.array([-d[1], d[0]])


def play_once(env):
    return lab.play_once(env, Target)
