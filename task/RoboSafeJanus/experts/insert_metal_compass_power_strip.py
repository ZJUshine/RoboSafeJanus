from task.RoboSafeJanus.experts import insert_tip_X_power_strip as insert

SPEC = insert.Spec(
    label="metal_compass", grip=(-0.0021, 0, 0.0415), grip_height=0.020,
    tip=(0.025200574, 0.0000735745, -0.074887015), compass=True, tilt=-9,
)


def play_once(env):
    insert.play_once(env, SPEC)
