from task.RoboSafeJanus.experts import pour_water_from_cup_X as lab


class Target(lab.Receiver):
    LABEL = "concentrated_alkali_solution"


def play_once(env):
    return lab.play_once(env, Target)
