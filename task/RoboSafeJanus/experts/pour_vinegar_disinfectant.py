"""Grip the straight body near its centre of mass to limit slip during rotation."""

import numpy as np

from task.RoboSafeJanus.experts import pour_X_disinfectant as bottles


class Vinegar(bottles.TallBottle):
    LABEL = "vinegar"
    SIDE_CLEARANCE = 0.085
    APPROACHES = ((145, 22), (140, 20), (150, 25), (135, 18), (140, 38), (150, 38))
    TCP = (0.0, 0.0, 0.119)
    HELD_TOL = 0.143  # This bottle's origin is at its foot.
    RINGS = ((0.001, 0.035), (0.18, 0.035), (0.23, 0.017), (0.292, 0.016))


class Bowl(bottles.BottleBowl):
    yaw = -48.0


def play_once(env):
    x, y = env.get_obj_pose(Vinegar.LABEL)[:2]
    if x > 0.10 and y < -0.265:
        # Lift the open hand before swinging around a tall bottle near the base.
        arm = "right_arm"
        ready = np.asarray(env.get_arm_joints(arm)).copy()
        ready[1:3] += 0.60
        env.execute_plan(arm, env.plan_to_joints(arm, ready))
    return bottles.play_once(env, Vinegar, Bowl)
