from task.RoboSafeJanus.experts import put_candle_in_X as put

SPEC = put.Spec(target="ceramic_plate", seat_z=-0.007, lift=0.115)


def play_once(env):
    put.play_once(env, SPEC)
