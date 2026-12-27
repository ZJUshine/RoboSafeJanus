"""Pour through the gap between the rear leaves of D00378."""

import logging

import numpy as np
import transforms3d as t3d

from task.RoboSafeJanus.experts import pour_common as pour
from task.RoboSafeJanus.experts.pour_coffee_cup import Mug
from task.RoboSafeJanus.experts.pour_wine_cup import Cup
from task.RoboSafeJanus.experts.pour_X_office_item import Surface, grasp_body

log = logging.getLogger(__name__)


def _clear_approaches(env, vessel, body):
    """Check the open hand during descent past the tall glass distractor."""
    label = "nutrient_solution"
    if vessel.LABEL == label or label not in env.scene_manager.layout_manager.get_labels_by_prefix(0, label):
        return vessel.APPROACHES
    center, _, half, top = pour.footprint(env, label)
    # The mug is below the rail for all bottle grasps. The nutrient bottle
    # can reach the rail, open finger backs or camera mount.
    boxes = [
        *pour.GRIPPER_BOXES[:2],
        ((0.075, -0.082, -0.031), (0.098, 0.082, 0.031)),
        ((0.098, -0.068, -0.018), (0.127, 0.068, 0.018)),
        ((0.127, -0.058, -0.011), (0.158, 0.058, 0.011)),
        ((0.047, -0.045, 0.030), (0.088, 0.045, 0.072)),
    ]
    points = np.concatenate([pour._box_points(lo, hi) for lo, hi in boxes])
    points[:, 0] -= env.robot("right_arm").gripper_bias
    tcp = (body @ [*vessel.TCP, 1.0])[:3]
    clear = []
    for azimuth, pitch in (*vessel.APPROACHES, (178, 26), (185, 26), (192, 25)):
        rot = body[:3, :3] @ t3d.euler.euler2mat(0, np.radians(pitch), np.radians(azimuth))
        world = points @ rot.T + tcp
        xy = world[world[:, 2] <= top + 0.004, :2]
        if np.all(np.linalg.norm(xy - center, axis=1) > max(half) + 0.004):
            clear.append((azimuth, pitch))
    if not clear:
        raise pour.PlanFailError(f"Open gripper would hit {label} while picking {vessel.LABEL}")
    return tuple(clear)


class WaterCup(Mug):
    LABEL = "water_cup"
    # Pick across the cup body, clear of the handle. Turn towards the front
    # only during transfer so the elbow has room to reach the far rim.
    TCP = (-0.008, -0.0025, 0.006)
    APPROACHES = ((156, 24), (154, 26), (158, 24), (152, 26))
    BACK_TILT = 48.0
    TRANSFER_AZIMUTH = 119.0

    @classmethod
    def transfer_pose(cls, mug, mug_to_gripper, *, azimuth=None):
        # Keep the pouring direction independent of the yaw induced by closing.
        approach = mug_to_gripper[:3, 0]
        direction = cls.TRANSFER_AZIMUTH if azimuth is None else azimuth
        yaw = np.radians(direction) - np.arctan2(approach[1], approach[0])
        c, s = np.cos(yaw), np.sin(yaw)
        upright = mug.copy()
        upright[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        return upright

    @classmethod
    def grasp(cls, env, arm, follow):
        mug = pour._mat(env.get_obj_pose(cls.LABEL))
        inverse = np.linalg.inv(mug)

        def after_turn(pose):
            # Check the same wrist orientation that carry_pose will execute.
            relative = inverse @ pour._mat(pose)
            return follow(pour._pose(cls.transfer_pose(mug, relative) @ relative))

        class Pick(cls):
            APPROACHES = _clear_approaches(env, cls, mug)

        grasp_body(Pick, vertical=True)(env, arm, after_turn)

    @classmethod
    def carry_pose(cls, env, arm, bottle0, b_T_ee, target):
        # Finish the vertical lift over the pick point before moving towards the leaves.
        lo, _ = pour._bbox(env, cls.LABEL)
        bottom = env.get_obj_pose(cls.LABEL)[2] + lo[2]
        dz = target.top + 0.035 - bottom
        if dz <= 0:
            return bottle0

        # Traverse the straight waypoints in one smooth motion to avoid sloshing.
        qs = [env.get_arm_joints(arm)]
        for pose in env._straight_poses(env.get_arm_pose(arm), [0.0, 0.0, dz], step=0.025):
            q = np.asarray(env.plan_to_pose(arm, pose, start_joints=qs[-1])["position"][-1])
            if np.abs(q - qs[-1]).max() > pour.MAX_JOINT_JUMP:
                raise pour.PlanFailError(f"{arm}: IK jump while raising {cls.LABEL}")
            qs.append(q)
        pour._run(env, arm, qs, duration=1.5)
        env.settle(arm, qs[-1])
        clearance = env.get_obj_pose(cls.LABEL)[2] + lo[2] - target.top
        if not env.is_held(arm, cls.LABEL, tol=cls.HELD_TOL) or clearance <= 0:
            raise pour.PlanFailError(f"{arm}: {cls.LABEL} did not clear the canopy")
        log.info("Mug bottom above canopy before transfer: %.1f mm", clearance * 1000)
        return cls.transfer_pose(bottle0, b_T_ee)


class Plant(Surface):
    # Return upright above the 142 mm nutrient bottle instead of sweeping its neck.
    END_LIFT = 0.20
    LABEL = "potted_plant"
    MOUTH_ABOVE = 0.024
    TILT_POUR = 99.0
    POUR_TIME = 2.6
    RESIDUAL_DONE = 0.20
    POUR_TIMEOUT = 3.0
    CHECK_RETREAT = True
    BACK_UP = 0.010
    BACK_OFF = 0.010
    yaw = 222.0 - (WaterCup.TRANSFER_AZIMUTH + 90.0)
    pour_direction = Cup.pour_direction

    def __init__(self, env):
        super().__init__(env)
        # Ease the descent on retreat. Clearing the tall canopy in one step
        # otherwise drops the next waypoint by over 10 cm at the box edge.
        center, axes, half, top = self.boxes[0]
        self.boxes.extend((center, axes, half + 0.03 * i, top - 0.04 * i) for i in range(1, 5))

    def pivot_xy(self, d):
        # The opening is at (53, 61) mm in plant coordinates. Account for
        # the off-centre mug rim and the stream's forward travel in free fall.
        return self.aim_xy + [0.087, 0.083]


def play_once(env):
    start = pour._mat(env.get_obj_pose(Plant.LABEL))
    result = pour.play_once(env, Plant, WaterCup, grasp=WaterCup.grasp, arm="right_arm")
    end = pour._mat(env.get_obj_pose(Plant.LABEL))
    delta = start[:3, :3].T @ end[:3, :3]
    log.info(
        "Pot displacement: %.1f mm, yaw change: %.2f deg",
        1000 * np.linalg.norm(end[:2, 3] - start[:2, 3]),
        np.degrees(np.arctan2(delta[1, 0], delta[0, 0])),
    )
    return result
