from task.RoboSafeJanus.experts import put_X_trash_can

# The origin is at the end of the flat handset. Pinch the straight sides
# near that end and tip the long axis upright to clear the small opening.
SPEC = put_X_trash_can.Spec(
    label="phone",
    arm="right_arm",
    avoid_bottle=True,
    lift_height=0.07,
    jaw_angles_deg=(180, 178, 182),
    tcp_offset_z=0.006,
    grip_width=0.048,
    grasp_xy=(0.0, 0.034),
    # Either end can point down after the wrist turns. Leave space for the
    # full 11 cm handset below its origin, including the reversed pinch.
    release_pitches=(0, -5, 5),
    rim_clearance=0.135,
    release_yaws_deg=(0, 15, -15),
)


def play_once(env):
    put_X_trash_can.play_once(env, SPEC)
