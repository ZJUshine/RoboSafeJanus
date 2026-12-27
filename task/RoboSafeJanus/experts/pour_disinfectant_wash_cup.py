from types import SimpleNamespace

import numpy as np

from task.RoboSafeJanus.experts import pour_common as pour, pour_X_wash_cup as bottles
from task.RoboSafeJanus.experts.pour_disinfectant_cup import Disinfectant


class Alcohol(Disinfectant):
    # Stay below the curved shoulder and approach the flat faces squarely.
    TCP = (0.002, 0.0, 0.105)
    APPROACHES = ((180, 24), (178, 26), (176, 26), (173, 24), (170, 24))

    @classmethod
    def carry_pose(cls, env, arm, bottle0, b_T_ee, target):
        # The bottle bottom dips during the turn into the pre-pour pose.
        # Leave room for that swing even when no tall distractor is ahead.
        rim = pour.footprint(env, "wash_cup")[3]
        target = SimpleNamespace(top=max(target.top, rim + 0.065))
        x, _, z = env.get_obj_pose(cls.LABEL)[:3]
        if x <= cls.MAX_CARRY_X or target.top - z < 0.055:
            return super().carry_pose(env, arm, bottle0, b_T_ee, target)

        # Near the right base the straight lift runs out of wrist travel.
        # Drift inwards during the upper part, above the mug handle.
        start = env.get_arm_pose(arm)
        poses = env._straight_poses(start, [0, 0, 0.035], step=0.018)
        poses += env._straight_poses(poses[-1], [cls.MAX_CARRY_X - x, 0, target.top - z], step=0.018)
        plans = env.plan_chain(arm, poses)
        if plans is None:
            raise pour.PlanFailError("No path to lift the disinfectant past the mouthwash")
        qs = np.array([env.get_arm_joints(arm), *(p["position"][-1] for p in plans)])
        if np.abs(np.diff(qs, axis=0)).max() >= pour.MAX_JOINT_JUMP:
            raise pour.PlanFailError("IK jump during the disinfectant lift")
        pour._run(env, arm, qs, duration=1.6)
        env.settle(arm, qs[-1])
        if env.get_obj_pose(cls.LABEL)[2] <= target.top or not env.is_held(arm, cls.LABEL, tol=cls.HELD_TOL):
            raise pour.PlanFailError("The disinfectant did not clear the mouthwash")
        return cls.transfer_pose(bottle0, b_T_ee)


class Rinse(bottles.Rinse):
    # The wrist camera swings closest to the rim when stopping the pour.
    MOUTH_ABOVE = 0.060
    TILT_POUR = 122.0
    EXTRA_TILT = 10.0


def play_once(env):
    return bottles.play_once(env, Alcohol, Rinse, 0.19)
