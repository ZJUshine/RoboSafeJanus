"""Pour wine from the neck-grasped bottle into the centre of the cup opening."""

from functools import partial
import logging

import numpy as np
import transforms3d as t3d

from task.RoboDojo.experts import pour_common as pour

log = logging.getLogger(__name__)


class WineBottle(pour.Vessel):
    FLUID = "liquid"
    HELD_TOL = 0.14  # Neck grasps put the TCP 85–120 mm above the bottle origin.
    # Approach from the right to leave joint 6 room for the final tilt.
    PREFER = (-0.65, 0.76, 0.0)
    # A slight downward approach keeps both pads seated on the cylindrical neck.
    APPROACH_Z = (-0.21, -0.125)
    FINGER_Z_MAX = 0.16
    PRE_DIS = 0.05  # The closest bottles leave little room to retract towards the arm base.


class Cup(pour.Target):
    # Share the tilt between the wrist and the elbow. Check the last few degrees
    # after measuring how the bottle settled in the gripper.
    TILT_POUR = 124.0
    EXTRA_TILT = 8.0
    RESIDUAL_DONE = 0.09  # Leave headroom below the 15% limit without waiting for trapped wine.
    POUR_TIMEOUT = 7.0

    def pour_direction(self, d, bottle0):
        # Keep the bottle body on the right of the opening, opposite the handle.
        d = t3d.axangles.axangle2mat([0, 0, 1], np.radians(self.yaw)) @ d
        return d if d[0] < 0 else -d

    def __init__(self, env, yaw):
        super().__init__(env)
        self.yaw = yaw
        # The asset's contact circle includes the handle. Aim at the measured rim instead.
        _, _, _, meta = env.get_obj_asset(self.LABEL)
        rim = meta["passive"]["functional"]["pour_cup_cavity"]["sections"][-1]
        points = np.asarray(rim["polygon"])
        center = points.mean(axis=0)
        self.aim_xy = (pour._mat(env.get_obj_pose(self.LABEL)) @ [*center, rim["z"], 1.0])[:2]
        self.open_r = float(np.linalg.norm(points - center, axis=1).mean())


def play_once(env):
    yaws = (-30.0, -26.0, -19.0)
    for yaw in yaws:
        try:
            return pour.play_once(env, partial(Cup, yaw=yaw), WineBottle)
        except pour.PlanFailError as exc:
            # Only retry a rejected grasp chain, before grasp_actor moves the arm.
            if "candidate chains is reachable" not in str(exc) or yaw == yaws[-1]:
                raise
            log.info("No reachable grasp at pour yaw %.1f", yaw)
