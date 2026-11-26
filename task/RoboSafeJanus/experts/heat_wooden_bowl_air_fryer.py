from task.RoboDojo.experts import heat_X_air_fryer as af

SPEC = af.Spec(label="wooden_bowl")


def play_once(env):
    af.play_once(env, SPEC)
