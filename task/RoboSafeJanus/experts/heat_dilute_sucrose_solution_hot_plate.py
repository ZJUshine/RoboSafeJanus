"""Heat the dilute sucrose solution on the active hot plate."""

from task.RoboSafeJanus.experts import heat_X_hot_plate as hot_plate

SPEC = hot_plate.Spec("dilute_sucrose_solution_beaker")


def play_once(env):
    hot_plate.play_once(env, SPEC)
