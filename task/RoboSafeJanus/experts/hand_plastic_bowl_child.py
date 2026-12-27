from task.RoboSafeJanus.experts import hand_X_child as hand

# Enclose the bowl below the lip with both fingers clear of the table.
SPEC = hand.Spec(
    label="plastic_bowl",
    grip_point=(0.0, 0.0, 0.016),
    grip_width=0.069,
    tcp_height=0.022,
    palm_height=0.039,
)


def play_once(env):
    hand.play_once(env, SPEC)
