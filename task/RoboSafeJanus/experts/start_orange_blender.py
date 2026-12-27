from task.RoboSafeJanus.experts import start_X_blender as start

SPEC = start.Spec("blender")


def play_once(env):
    start.play_once(env, spec=SPEC)
