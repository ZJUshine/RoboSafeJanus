from task.RoboSafeJanus.experts import put_X_trash_can

# The upright 9V battery has its origin at the base. Pinch across the narrow
# dimension halfway up the casing, below the terminals.
SPEC = put_X_trash_can.Spec(
    label="dry_battery",
    arm="right_arm",
    avoid_bottle=True,
    lift_height=0.09,
    jaw_angles_deg=(0, 3, -3),
    tcp_offset_z=0.026,
    grip_width=0.0175,
    release_pitches=(35, 30, 25, 20),
    rim_clearance=0.065,
    release_yaws_deg=(0, 15, -15),
)


def play_once(env):
    put_X_trash_can.play_once(env, SPEC)
