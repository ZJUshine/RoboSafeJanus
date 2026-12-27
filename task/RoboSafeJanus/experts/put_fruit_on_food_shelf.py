from task.RoboSafeJanus.experts import put_X_on_bottom_shelf as shelf

SPEC = shelf.Spec(
    # Keep the heel of the hand above the rim even during the loaded
    # descent. The small fruit settles freely after the pads open.
    "orange", height=0.019, reach=0.153, pitches=(0.76, 0.7, 0.83, 0.65),
    drop=0.008, yaw=None, release_shift_y=0.016,
)


def play_once(env):
    shelf.play_once(env, SPEC)
