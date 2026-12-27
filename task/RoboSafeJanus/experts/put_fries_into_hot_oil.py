from task.RoboSafeJanus.experts import put_X_into_hot_oil as put

SPEC = put.Spec(label="fries", grasp=(0.0025, 0, 0.008), gap=0.042)


def play_once(env):
    put.play_once(env, SPEC)
