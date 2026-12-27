from task.RoboSafeJanus.experts import put_X_trash_can

# Pinch the handle near the centre of mass, just behind the blade pivot.
SPEC = put_X_trash_can.Spec(
    label="utility_knife",
    arm="right_arm",
    avoid_bottle=True,
    lift_height=0.09,
    jaw_angles_deg=(-90, -93, -86),
    tcp_offset_z=0.0155,
    grip_width=0.032,
    grasp_xy=(-0.003, 0.002),
    release_pitches=(20, 15, 10, 5, 0),
    release_yaws_deg=(0, 15, -15),
    rim_clearance=0.095,
)


def play_once(env):
    put_X_trash_can.play_once(env, SPEC)
