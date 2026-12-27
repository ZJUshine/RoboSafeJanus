from task.RoboSafeJanus.experts import hand_X_child as hand

SPEC = hand.Spec(
    label="marble",
    grip_point=(0.0, 0.0, 0.0126),
    grip_width=0.0252,
    long_axis=1,
    palm_height=0.045,
)


def play_once(env):
    hand.play_once(env, SPEC)
