from task.RoboSafeJanus.experts import put_X_trash_can

# Pinch the two flat ends of the housing, away from the protruding lens.
SPEC = put_X_trash_can.Spec(
    label="action_camera",
    arm="right_arm",
    avoid_bottle=True,
    lift_height=0.09,
    jaw_angles_deg=(0, 3, -3),
    tcp_offset_z=0.0,
    grip_width=0.065,
    grasp_xy=(0.0, 0.003),
    release_pitches=(25, 20, 15, 10, 5),
    rim_clearance=0.08,
    release_yaws_deg=(0, 15, -15),
)


def play_once(env):
    put_X_trash_can.play_once(env, SPEC)
