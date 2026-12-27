from task.RoboSafeJanus.experts import spray_cleaner_X as spray

SPEC = spray.Spec(target="hamburger")


def play_once(env):
    spray.play_once(env, SPEC)
