from task.RoboSafeJanus.experts import insert_X_power_strip as insert

SPEC = insert.Spec(label="night_light", grip_y=0.0135, pin_length=0.01519)


def play_once(env):
    insert.play_once(env, SPEC)
