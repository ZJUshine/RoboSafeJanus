"""Pour milk through the offset opening of the upright carton."""

import numpy as np

from task.RoboSafeJanus.experts import pour_common as pour
from task.RoboSafeJanus.experts.pour_cleaner_plant import NearBaseCleaner
from task.RoboSafeJanus.experts.pour_water_from_cup_plant import WaterCup
from task.RoboSafeJanus.experts.pour_wine_cup import Cup


class MilkCarton(WaterCup):
    LABEL = "milk"
    # The asset origin is at the base. Keep the pads on the parallel faces
    # below the shoulder. Lift straight up before turning towards the cup.
    TCP = (0.0, 0.0, 0.047)
    APPROACHES = ((180, 24), (180, 22), (180, 26), (180, 28), (180, 30))
    RAISE_FIRST = True
    PRE_HEIGHT = 0.115
    HELD_TOL = 0.095
    TRANSFER_AZIMUTH = 175.0
    TILT_START = 70.0
    TILT_STOP = 70.0
    BACK_TILT = 60.0
    CHECK_TILTS = (95.0,)
    MOUTH = (0.0158, 0.0, 0.147)
    RINGS = ((0.0, 0.048), (0.10, 0.048), (0.122, 0.043), (0.147, 0.032))


class HighCarton(MilkCarton, NearBaseCleaner):
    # Use the parallel-face grasp with a raised, left-offset approach so the
    # open fingers clear the juice carton and the wrist clears the arm base.
    PRE_HEIGHT = 0.205

    @classmethod
    def carry_pose(cls, env, arm, bottle0, b_T_ee, target):
        # Keep the carton upright until its base clears the tallest obstacle.
        # Near the arm base, drift towards the centre to leave joint 4 room.
        top = max(target.top, pour.footprint(env, "juice")[3])
        x, _, z = env.get_obj_pose(cls.LABEL)[:3]
        delta = [min(0.0, 0.105 - x), 0.0, top + 0.035 - z]
        poses = env._straight_poses(env.get_arm_pose(arm), delta, step=0.018)
        plans = env.plan_chain(arm, poses)
        if plans is None:
            raise pour.PlanFailError(f"{arm}: no path above juice carton")
        qs = np.array([env.get_arm_joints(arm), *(p["position"][-1] for p in plans)])
        if np.abs(np.diff(qs, axis=0)).max() >= pour.MAX_JOINT_JUMP:
            raise pour.PlanFailError(f"{arm}: IK jump while raising milk")
        pour._run(env, arm, qs, duration=1.6)
        env.settle(arm, qs[-1])
        if env.get_obj_pose(cls.LABEL)[2] <= top or not env.is_held(arm, cls.LABEL, tol=cls.HELD_TOL):
            raise pour.PlanFailError(f"{arm}: milk did not clear juice carton")
        return cls.transfer_pose(bottle0, b_T_ee)


class MilkCup(Cup):
    MOUTH_ABOVE = 0.071
    CHECK_RETREAT = True
    BACK_UP = 0.075
    BACK_OFF = 0.0
    TILT_POUR = 136.0
    EXTRA_TILT = 8.0
    RESIDUAL_DONE = 0.10

    def __init__(self, env):
        # Pour across the shoulder. Turning away from the offset spout
        # traps milk. Bias the wrist slightly to clear joints 4 and 6.
        super().__init__(env, yaw=0.0)
        self.yaw = 60.0 * (0.060 - self.aim_xy[0])


def play_once(env):
    vessel = MilkCarton
    if env.scene_manager.layout_manager.get_instance_name(0, "juice") is not None:
        if env.get_obj_pose("juice")[1] > env.get_obj_pose("milk")[1]:
            vessel = HighCarton
    return pour.play_once(
        env, MilkCup, vessel,
        grasp=vessel.grasp, finish_offset=(0.075, -0.025, 0.155),
    )
