from task.RoboSafeJanus.experts import hand_X_child as hand

# Close across the two outer sides of the ring on its narrower axis.
SPEC = hand.Spec(
    label="teether",
    grip_point=(0.0, 0.0, 0.0115),
    grip_width=0.064,
    long_axis=1,
    tcp_height=0.017,
    palm_height=0.038,
)


def play_once(env):
    hand.play_once(env, SPEC)
