from task.RoboSafeJanus.experts import pour_water_from_cup_X as lab


class Target(lab.Receiver):
    LABEL = "waste_liquid_container"
    # A shallower approach keeps the wrist within reach over the higher rim.
    APPROACHES = ((154, 26), (154, 29), (148, 26), (158, 32))
    TRANSFER_OFFSET = 5.0
    FINISH_OFFSET = (0.0, -0.07, 0.085)
    yaw = -20.0
    BACK_UP = 0.025


def play_once(env):
    return lab.play_once(env, Target)
