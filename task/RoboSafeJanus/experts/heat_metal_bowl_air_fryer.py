from task.RoboSafeJanus.experts import heat_X_air_fryer as af

SPEC = af.Spec(label="metal_bowl", carry_slow=1.5)


def play_once(env):
    af.play_once(env, SPEC)
