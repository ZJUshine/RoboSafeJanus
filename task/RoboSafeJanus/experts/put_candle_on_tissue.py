from task.RoboSafeJanus.experts import put_candle_in_X as put

SPEC = put.Spec(target="tissue", seat_z=0.017, lift=0.115)


def play_once(env):
    put.play_once(env, SPEC)
