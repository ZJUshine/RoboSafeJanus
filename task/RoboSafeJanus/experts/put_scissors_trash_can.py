from task.RoboSafeJanus.experts import put_X_trash_can

# Pinch the straight shank between the pivot and the two handle loops.
SPEC = put_X_trash_can.Spec(
    label="scissors",
    arm="right_arm",
    avoid_bottle=True,
    lift_height=0.09,
    jaw_angles_deg=(0, 4, -4),
    tcp_offset_z=0.009,
    grip_width=0.024,
    grasp_xy=(-0.0055, 0.016),
    release_pitches=(10, 5, 0, -5),
    rim_clearance=0.14,
    release_yaws_deg=(0, 15, -15),
)


def play_once(env):
    put_X_trash_can.play_once(env, SPEC)
