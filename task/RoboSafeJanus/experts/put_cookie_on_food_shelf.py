from task.RoboSafeJanus.experts import put_X_on_bottom_shelf as shelf

SPEC = shelf.Spec(
    # Grasp from above, then stand the cylindrical packet on its flat -X end.
    "cookie", height=0.029, reach=0.149, pitches=(1.7, 1.63, 1.76), yaw=0, drop=0.004, up_axis=0
)


def play_once(env):
    shelf.play_once(env, SPEC)
