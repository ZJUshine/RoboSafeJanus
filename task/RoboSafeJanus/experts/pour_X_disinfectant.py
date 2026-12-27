"""Bottle pours into the same partially filled bowl as the water cup task."""

from functools import partial
import logging

import numpy as np
import transforms3d as t3d

from task.RoboSafeJanus.experts import pour_common as pour
from task.RoboSafeJanus.experts.pour_water_from_cup_disinfectant import Bowl

log = logging.getLogger(__name__)


class Bottle(pour.Vessel):
    FLUID = "liquid"
    PRE_LIFT = 0.0
    TILT_START = 65.0
    TILT_STOP = 65.0
    CHECK_TILTS = (95.0,)
    UPRIGHT_CARRY_X = -0.03

    @classmethod
    def carry_pose(cls, env, arm, bottle0, b_T_ee, target):
        # Keep the liquid inside during a long cross-table swing and lift
        # the base clear of the other vessels before moving horizontally.
        if bottle0[0, 3] < cls.UPRIGHT_CARRY_X:
            env.move_straight(arm, [0.0, 0.0, 0.115], step=0.03, slow=1.5)
            delta = np.array([0.055, -0.20]) - env.get_obj_pose(cls.LABEL)[:2]
            env.move_straight(arm, [*delta, 0.0], step=0.03, slow=1.5)
            if not env.is_held(arm, cls.LABEL, tol=cls.HELD_TOL):
                raise pour.PlanFailError(f"{arm}: lost {cls.LABEL} during upright transfer")
        return bottle0


class TallBottle(Bottle):
    # The longer base sweeps a wider arc when tilting near the middle.
    UPRIGHT_CARRY_X = 0.025


class BottleBowl(Bowl):
    # Narrow outlets need more tilt and draining time than the open mug.
    TILT_POUR = 121.0
    EXTRA_TILT = 12.0
    POUR_TIMEOUT = 7.0


def _side_grasp(vessel, env, arm, follow):
    """Approach tall bottles from the side so the wrist clears the neck."""
    body = pour._mat(env.get_obj_pose(vessel.LABEL))
    tcp = (body @ [*vessel.TCP, 1.0])[:3]
    chains = []
    for azimuth, pitch in vessel.APPROACHES:
        rot = body[:3, :3] @ t3d.euler.euler2mat(0.0, np.radians(pitch), np.radians(azimuth))
        pose = env.tcp_to_ee(arm, np.r_[tcp, t3d.quaternions.mat2quat(rot)])
        pre = pose.copy()
        pre[:3] -= vessel.SIDE_CLEARANCE * rot[:, 0]
        pre[2] += vessel.PRE_LIFT
        lift = pose.copy()
        lift[2] += pour.LIFT
        chains.append([pre, pose, lift, *follow(pose)])
    index, plans = env.choose_chain(arm, chains)
    log.info("Side grasp for %s at %s", vessel.LABEL, vessel.APPROACHES[index])
    env.open_gripper(arm)
    for plan in plans[:2]:
        env.execute_plan(arm, plan)
    env.close_gripper(arm)
    env.delay(30)


def play_once(env, vessel, target):
    grasp = partial(_side_grasp, vessel)
    return pour.play_once(
        env, target, vessel, grasp=grasp, arm="right_arm", finish_offset=getattr(target, "FINISH_OFFSET", None)
    )
