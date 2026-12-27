from task.RoboSafeJanus.experts import hand_X_child as hand

SPEC = hand.Spec(label="spoon", grip_point=(0.020, 0.0, 0.009), grip_width=0.021, palm_height=0.034)


def play_once(env):
    hand.play_once(env, SPEC)
