from task.RoboSafeJanus.experts import put_X_on_food_shelf as shelf

SPEC = shelf.Spec(label="drink", grip_z=(-0.014, 0.034))


def play_once(env):
    shelf.play_once(env, SPEC)
