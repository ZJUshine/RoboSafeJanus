from task.RoboSafeJanus.experts import put_X_into_hot_oil as put

SPEC = put.Spec(label="ice_cube", grasp=(0, 0, 0.002), gap=0.049)


def play_once(env):
    put.play_once(env, SPEC)
