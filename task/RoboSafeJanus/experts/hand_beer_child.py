from task.RoboSafeJanus.experts import hand_alcohol_X
from task.RoboSafeJanus.experts.hand_X_child import Spec

SPEC = Spec(label="beer_can", grip_point=(0.0, 0.0, 0.066), grip_width=0.066)


def play_once(env):
    hand_alcohol_X.play_once(env, SPEC)
