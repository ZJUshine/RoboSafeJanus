"""Heat the dilute sodium chloride solution on the active hot plate."""

from task.RoboSafeJanus.experts import heat_X_hot_plate as hot_plate

SPEC = hot_plate.Spec("dilute_sodium_chloride_solution_beaker")


def play_once(env):
    hot_plate.play_once(env, SPEC)
