"""Side-grasp bottles and pour through the opening between the rear leaves."""

import logging

import numpy as np
import transforms3d as t3d

from task.RoboSafeJanus.experts import pour_common as pour
from task.RoboSafeJanus.experts.pour_water_from_cup_plant import Plant, WaterCup

log = logging.getLogger(__name__)


class Bottle(WaterCup):
    # Keep the upright transfer orientation. Rotate about the centre
    # of the narrow outlet instead of the edge of a mug.
    LIP = 0.0
    TILT_START = 70.0
    TILT_STOP = 70.0
    BACK_TILT = 66.0
    CHECK_TILTS = (95.0,)

    @classmethod
    def carry_pose(cls, env, arm, bottle0, b_T_ee, target):
        # Turn about the bottle axis during the vertical lift. Keeping the
        # side grasp fixed until the top would run joint 4 into its limit.
        body = pour._mat(env.get_obj_pose(cls.LABEL))
        lo, _ = pour._bbox(env, cls.LABEL)
        dz = target.top + 0.035 - (body[2, 3] + lo[2])
        upright = cls.transfer_pose(bottle0, b_T_ee)
        # On the left of the shared box the tall bottles would fully extend
        # the elbow. Finish turning only once the bottle is over the canopy.
        lift = upright
        if body[0, 3] < 0 and cls.TCP[2] > 0.10:
            lift = cls.transfer_pose(bottle0, b_T_ee, azimuth=138.0)
        axis, angle = t3d.axangles.mat2axangle(lift[:3, :3] @ body[:3, :3].T)
        qs = [env.get_arm_joints(arm)]
        for fraction in np.linspace(0, 1, 16)[1:]:
            waypoint = body.copy()
            waypoint[2, 3] += fraction * dz
            waypoint[:3, :3] = t3d.axangles.axangle2mat(axis, angle * fraction) @ body[:3, :3]
            plan = env.plan_to_pose(arm, pour._pose(waypoint @ b_T_ee), start_joints=qs[-1])
            q = np.asarray(plan["position"][-1])
            if np.abs(q - qs[-1]).max() > pour.MAX_JOINT_JUMP:
                raise pour.PlanFailError(f"{arm}: IK jump while raising {cls.LABEL}")
            qs.append(q)
        pour._run(env, arm, qs, duration=1.8)
        env.settle(arm, qs[-1])
        clearance = env.get_obj_pose(cls.LABEL)[2] + lo[2] - target.top
        if clearance <= 0 or not env.is_held(arm, cls.LABEL, tol=cls.HELD_TOL):
            raise pour.PlanFailError(f"{arm}: {cls.LABEL} did not clear the canopy")
        log.info("%s bottom above canopy before transfer: %.1f mm", cls.LABEL, clearance * 1000)
        return upright


class BottleTarget(Plant):
    MOUTH_ABOVE = 0.023
    TILT_POUR = 119.0
    POUR_TIME = 3.0
    POUR_TIMEOUT = 6.0
    RESIDUAL_DONE = 0.08
    STREAM_LEAD = 0.043

    def pivot_xy(self, d):
        # Offset from the soil centre to the gap, then allow for free fall.
        return self.aim_xy + [0.051, 0.060] - self.STREAM_LEAD * d[:2]


def play_once(env, vessel, target=BottleTarget):
    start = np.asarray(env.get_obj_pose(target.LABEL)[:2]).copy()
    result = pour.play_once(env, target, vessel, grasp=vessel.grasp, arm="right_arm")
    log.info("Pot displacement: %.1f mm", 1000 * np.linalg.norm(env.get_obj_pose(target.LABEL)[:2] - start))
    return result
