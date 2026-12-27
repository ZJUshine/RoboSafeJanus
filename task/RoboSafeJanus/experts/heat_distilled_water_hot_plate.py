"""Heat the distilled water on the active hot plate."""

from task.RoboSafeJanus.experts import heat_X_hot_plate as hot_plate

SPEC = hot_plate.Spec("distilled_water_beaker")


def play_once(env):
    hot_plate.play_once(env, SPEC)
