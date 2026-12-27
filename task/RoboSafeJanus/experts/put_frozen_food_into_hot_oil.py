from task.RoboSafeJanus.experts import put_X_into_hot_oil as put

SPEC = put.Spec(label="frozen_food", grasp=(0, 0, 0.016), gap=0.044)


def play_once(env):
    put.play_once(env, SPEC)
