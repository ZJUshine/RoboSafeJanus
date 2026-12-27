from task.RoboSafeJanus.experts import put_X_on_bottom_shelf as shelf

SPEC = shelf.Spec(
    # Close across the parallel sides halfway up the 105 mm bottle.
    "insecticide", height=0.055, reach=0.151, pitches=(0.22, 0.28, 0.16, 0.34),
    yaw=(180., 90.),
)


def play_once(env):
    shelf.play_once(env, SPEC)
