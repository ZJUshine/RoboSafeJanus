"""The descaler neck and its opening are offset from the centre of the base."""

from task.RoboSafeJanus.experts import pour_X_disinfectant as bottles


class Descaler(bottles.TallBottle):
    LABEL = "stainless_steel_descaler"
    # Grip the broad faces below the shoulder, leaving space for the palm.
    TCP = (0.020, 0.0, 0.112)
    SIDE_CLEARANCE = 0.063
    APPROACHES = ((173, 26), (171, 24), (169, 26), (168, 28), (166, 23), (164, 25), (170, 34), (166, 34))
    BACK_TILT = 65.0  # Move away from the bowl before straightening the bottle.
    MOUTH = (0.030, 0.0, 0.253)
    HELD_TOL = 0.14
    RINGS = ((0.004, 0.063), (0.177, 0.063), (0.225, 0.051), (0.253, 0.046))


class HighApproach(Descaler):
    # Keep the open fingers above the obstacle until close to the broad faces.
    SIDE_CLEARANCE = 0.023
    PRE_LIFT = 0.075


class Bowl(bottles.BottleBowl):
    # Share the tilt with the elbow while draining the offset shoulder.
    yaw = -63.0
    TILT_POUR = 127.0
    EXTRA_TILT = 17.0
    # A long diagonal retreat drives joint 4 to its limit near the far rim.
    CHECK_RETREAT = True
    BACK_UP = 0.0
    BACK_OFF = 0.0
    FINISH_OFFSET = (-0.015, -0.19, 0.31)


def descaler_grasp(env):
    x, y = env.get_obj_pose(Descaler.LABEL)[:2]
    for label in ("water_bottle", "water_cup"):
        if env.scene_manager.layout_manager.get_instance_name(0, label) is None:
            continue
        ox, oy = env.get_obj_pose(label)[:2]
        # Only the space swept by the approaching jaws and palm matters.
        if 0 < ox - x < 0.21 and abs(oy - y) < 0.105:
            return HighApproach
    return Descaler


def play_once(env):
    return bottles.play_once(env, descaler_grasp(env), Bowl)
