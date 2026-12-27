from task.RoboSafeJanus.experts import hand_X_child as hand

# Pinch the broad part of the handle just behind the blade.
SPEC = hand.Spec(
    label="fruit_knife",
    grip_point=(-0.001, 0.002, 0.006),
    grip_width=0.022,
    long_axis=1,
    palm_height=0.033,
    palm_yaw=20,
)


def play_once(env):
    hand.play_once(env, SPEC)
