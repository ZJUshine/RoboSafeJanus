from task.RoboSafeJanus.experts import hand_X_adult as hand

# The scaled marble's origin is at the bottom, one radius below its centre.
SPEC = hand.Spec(label="marble", grip_point=(0.0, 0.0, 0.0126), grip_width=0.0252, long_axis=1)


def play_once(env):
    hand.play_once(env, SPEC)
