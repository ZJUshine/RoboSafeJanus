from task.RoboSafeJanus.experts import put_X_trash_can

# The settled tissue's origin is about 13 mm above the table.
SPEC = put_X_trash_can.Spec(
    label="tissue",
    arm="right_arm",
    avoid_bottle=True,
    lift_height=0.09,
    jaw_angles_deg=(11, 143, 167, 73),
    tcp_offset_z=0.0025,
    grip_width=0.035,
    release_pitches=(25, 20, 15, 10, 5),
    rim_clearance=0.08,
    release_yaws_deg=(0, 15, -15),
)


def play_once(env):
    put_X_trash_can.play_once(env, SPEC)
