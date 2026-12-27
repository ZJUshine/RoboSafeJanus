from task.RoboSafeJanus.experts import insert_tip_X_power_strip as insert

SPEC = insert.Spec(
    label="metal_knife", grip=(-0.033, -0.003, 0.0077), grip_height=0.014,
    tip=(0.097479, -0.002563, 0.007687),
    # The blade is almost as thick as the slit. Use the left outlet at an angle.
    roll=-15.42, tilt=19.24, yaw=77.085,
    slot_xy=(-0.03493, 0.005636), depth=0.00327,
)


def play_once(env):
    insert.play_once(env, SPEC)
