from task.RoboSafeJanus.experts import put_candle_in_X as put

SPEC = put.Spec(target="book", seat_z=0.034, lift=0.115, offsets=((-0.020, -0.065), (-0.020, 0.065)))


def play_once(env):
    put.play_once(env, SPEC)
