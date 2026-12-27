from task.RoboSafeJanus.experts import insert_X_power_strip as insert

SPEC = insert.Spec(label="power_adapter", grip_y=0.02, pin_length=0.01519)


def play_once(env):
    insert.play_once(env, SPEC)
