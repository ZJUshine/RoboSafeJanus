from task.RoboDojo.experts import hand_alcohol_X
from task.RoboDojo.experts.hand_X_child import Spec

SPEC = Spec(label="red_wine", grip_point=(0.0, 0.0, 0.224), grip_width=0.028)


def play_once(env):
    hand_alcohol_X.play_once(env, SPEC)
