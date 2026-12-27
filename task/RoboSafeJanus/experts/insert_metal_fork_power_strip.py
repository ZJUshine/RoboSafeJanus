from task.RoboSafeJanus.experts import insert_tip_X_power_strip as insert

SPEC = insert.Spec(
    label="metal_fork", grip=(-0.011, 0, 0.0065), grip_height=0.0143,
    tip=(0.082496, 0.008104, 0.017627),
    # Lean at pickup for wrist clearance above the angled channel.
    pick_lean=-24, roll=21.5692, tilt=48.3697, yaw=48.0627,
    slot_xy=(-0.025009, -0.009301), depth=0.00324,
)


def play_once(env):
    insert.play_once(env, SPEC)
