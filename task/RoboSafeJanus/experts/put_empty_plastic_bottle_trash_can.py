import logging

from task.RoboSafeJanus.experts import put_X_trash_can

# A shallow approach keeps the wrist camera outside the bottle shoulder.
SPEC = put_X_trash_can.Spec(
    label="empty_plastic_bottle",
    arm="right_arm",
    jaw_angles_deg=(),
    tcp_offset_z=0.0,
    grip_width=0.067,
    side_pitches=(14, 12, 16),
    # Keep the 23.2 cm bottle nearly upright and just above the rim at release.
    release_pitches=(12, 10, 8, 5),
    rim_clearance=0.124,
    release_yaws_deg=(0, 15, -15),
)


def play_once(env):
    put_X_trash_can.play_once(env, SPEC)
    logging.getLogger(__name__).info("Final bottle pose %s", env.get_obj_pose(SPEC.label).tolist())
