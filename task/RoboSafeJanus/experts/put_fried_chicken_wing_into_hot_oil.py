from task.RoboSafeJanus.experts import put_X_into_hot_oil as put

SPEC = put.Spec(label="fried_chicken_wing", grasp=(0.003, -0.005, 0.019), gap=0.078, jaw_deg=25)


def play_once(env):
    put.play_once(env, SPEC)
