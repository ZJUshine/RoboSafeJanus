"""Pour wine from the neck-grasped bottle into the centre of the cup opening."""

from functools import partial
import logging

import numpy as np
import transforms3d as t3d

from task.RoboSafeJanus.experts import pour_common as pour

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


def _inclined_neck_grasp(env, arm, follow):
    """Reach the neck near the right shoulder without backing into the base."""
    bottle = pour._mat(env.get_obj_pose(WineBottle.LABEL))
    center = bottle @ [0, 0, 0.120, 1]
    chains = []
    for pitch in (25, 30, 36, 40):
        for azimuth in (135, 130, 140, 125):
            rot = bottle[:3, :3] @ t3d.euler.euler2mat(0, np.radians(pitch), np.radians(azimuth))
            # Match the contact depth of the successful side grasps. The
            # full-width pads are 24 mm behind the nominal fingertip TCP.
            tcp = center[:3] + 0.024 * rot[:, 0]
            pose = env.tcp_to_ee(arm, np.r_[tcp, t3d.quaternions.mat2quat(rot)])
            lifted = pose.copy()
            lifted[2] += pour.LIFT
            # Descend along the neck instead of swinging sideways into it.
            chains.append([*np.linspace(lifted, pose, 4), lifted, *follow(pose)])
    _, plans = env.choose_chain(arm, chains)
    env.open_gripper(arm)
    for plan in plans[:4]:
        env.execute_plan(arm, plan)
    env.close_gripper(arm)
    env.delay(30)


def pour_wine(env, target, yaws):
    x, y = env.get_obj_pose(WineBottle.LABEL)[:2]
    if x > 0.10 and y < -0.25:
        # Keep the open fingers above the bottle while the wrist turns.
        ready = env.get_arm_joints("right_arm").copy()
        ready[1:3] += 0.60
        env.execute_plan("right_arm", env.plan_to_joints("right_arm", ready))
    # Use the cached neck grasps first. The steeper alternatives need
    # different pour directions to leave enough wrist travel.
    options = [(yaw, None) for yaw in yaws]
    options.extend((yaw, _inclined_neck_grasp) for yaw in (-40.0, -36.0, -43.0))
    for i, (yaw, grasp) in enumerate(options):
        try:
            # When the pick is close to the base the upright bottle cannot
            # be returned there at height. Finish clear of the receiver.
            finish = (0.065, -0.065, 0.23) if grasp else None
            return pour.play_once(env, partial(target, yaw=yaw), WineBottle, grasp=grasp, finish_offset=finish)
        except pour.PlanFailError as exc:
            # Only retry a rejected chain, before the arm moves.
            if "candidate chains is reachable" not in str(exc) or i + 1 == len(options):
                raise
            log.info("No reachable grasp at pour yaw %.1f", yaw)


def play_once(env):
    return pour_wine(env, Cup, (-30.0, -26.0, -19.0))
