from task.RoboSafeJanus.experts import put_X_on_bottom_shelf as shelf

SPEC = shelf.Spec(
    "disinfectant", height=0.095, reach=0.153, pitches=(0.15, 0.2, 0.1), yaw=270
)


def play_once(env):
    shelf.play_once(env, SPEC)
