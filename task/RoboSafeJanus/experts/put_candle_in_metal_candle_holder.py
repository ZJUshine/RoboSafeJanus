from task.RoboSafeJanus.experts import put_candle_in_X as put

SPEC = put.Spec(target="metal_candle_holder", seat_z=0.165)


def play_once(env):
    put.play_once(env, SPEC)
