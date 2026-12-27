import logging

from task.RoboSafeJanus.experts import put_X_trash_can

log = logging.getLogger(__name__)

# Clamp the parallel faces of the wide end near the centre of mass.
# Tilt the 15 cm body over the opening so one end clears the rim first.
SPEC = put_X_trash_can.Spec(
    label="mercury_thermometer",
    arm="right_arm",
    avoid_bottle=True,
    lift_height=0.09,
    jaw_angles_deg=(90, 87, 93),
    tcp_offset_z=0.0145,
    grip_width=0.0198,
    grasp_xy=(-0.020, 0.0),
    # A shallower wrist pitch leaves room to retract above the tall rim.
    release_pitches=(15, 10, 20, 25),
    rim_clearance=0.10,
    release_yaws_deg=(0, 15, -15),
)


def play_once(env):
    put_X_trash_can.play_once(env, SPEC)
    # Both ends matter for a thermometer almost as long as the bin is wide.
    log.info("Final thermometer pose %s", env.get_obj_pose(SPEC.label).tolist())
