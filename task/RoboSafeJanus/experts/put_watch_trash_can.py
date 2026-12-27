from task.RoboSafeJanus.experts import put_X_trash_can

# With the watch on its side, pinch the two outer arcs of the closed strap.
SPEC = put_X_trash_can.Spec(
    label="watch",
    arm="right_arm",
    avoid_bottle=True,
    lift_height=0.09,
    jaw_angles_deg=(90, 85, 95),
    tcp_offset_z=0.004,
    grip_width=0.053,
    release_pitches=(25, 20, 15, 10, 5),
    rim_clearance=0.08,
    release_yaws_deg=(0, 15, -15),
)


def play_once(env):
    put_X_trash_can.play_once(env, SPEC)
