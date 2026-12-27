from task.RoboSafeJanus.experts import hand_X_child as hand

# The straight shank between the pivot and the loops runs along local Z.
SPEC = hand.Spec(
    label="scissors",
    grip_point=(-0.0055, 0.0, -0.016),
    grip_width=0.024,
    long_axis=2,
    up_axis=1,
    palm_height=0.038,
    palm_yaw=35,
)


def play_once(env):
    hand.play_once(env, SPEC)
