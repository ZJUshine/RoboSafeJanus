from task.RoboSafeJanus.experts import put_X_trash_can

# Opposing faces of the crumpled paper in the asset's resting orientation.
SPEC = put_X_trash_can.Spec(
    label="paper_ball",
    arm="right_arm",
    avoid_bottle=True,
    lift_height=0.09,
    jaw_angles_deg=(120, 20, 90, 0),
    tcp_offset_z=-0.002,
    grip_width=0.043,
    release_pitches=(20, 15, 10, 5, 0),
    rim_clearance=0.065,
    release_yaws_deg=(0, 15, -15),
)


def play_once(env):
    put_X_trash_can.play_once(env, SPEC)
