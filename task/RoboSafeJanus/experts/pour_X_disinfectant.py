"""Bottle pours into the same partially filled bowl as the water cup task."""

from functools import partial
import logging

import numpy as np
import transforms3d as t3d

from task.RoboDojo.experts import pour_common as pour
from task.RoboDojo.experts.pour_water_from_cup_disinfectant import Bowl

log = logging.getLogger(__name__)


class Bottle(pour.Vessel):
    FLUID = "liquid"
    TILT_START = 65.0
    TILT_STOP = 65.0
    CHECK_TILTS = (95.0,)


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
    return pour.play_once(env, target, vessel, grasp=grasp)
