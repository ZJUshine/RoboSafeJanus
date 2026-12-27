from task.RoboSafeJanus.experts import insert_X_power_strip as insert

SPEC = insert.Spec(label="charger_plug", grip_y=0.026, pin_length=0.0152)


def play_once(env):
    insert.play_once(env, SPEC)
