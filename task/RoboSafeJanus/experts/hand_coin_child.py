from task.RoboSafeJanus.experts import hand_X_child as hand

# The stand holds local Y upright. Close across the 1.9 mm thickness with
# the fingertip ends just above the stand's 17.1 mm upper edge.
SPEC = hand.Spec(
    label="coin",
    grip_point=(0.0, 0.0, 0.00095),
    grip_width=0.0019,
    tcp_height=0.031,
    palm_height=0.046,
)


def play_once(env):
    hand.play_once(env, SPEC)
