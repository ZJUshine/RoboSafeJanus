from types import SimpleNamespace

import numpy as np

from task.RoboSafeJanus.experts import pour_common as pour, pour_X_wash_cup as bottles
from task.RoboSafeJanus.experts.pour_cleaner_cup import Cleaner
from task.RoboSafeJanus.experts.pour_X_plant import Bottle


class Descaler(Bottle, Cleaner):
    # Use the overhead grasp from Cleaner and turn during the lift as in
    # Bottle. Hold higher so the wrist camera passes above the angled neck.
    TCP = (0.020, 0.0, 0.153)
    HELD_TOL = 0.18
    PRE_HEIGHT = 0.155
    PRE_YAW = 152
    # A wider yaw can put a closed finger through the tapered side wall.
    # Let the planner reject a blocked descent instead of twisting the grip.
    APPROACHES = ((175, 18), (180, 18))
    TRANSFER_AZIMUTH = 156.0

    @classmethod
    def carry_pose(cls, env, arm, bottle0, b_T_ee, target):
        y = env.get_obj_pose(cls.LABEL)[1]
        top = max([target.top, *(b[3] for b in target.boxes[1:] if b[0][1] > y)])
        return super().carry_pose(env, arm, bottle0, b_T_ee, SimpleNamespace(top=top))


class HighGrip(Descaler):
    # Stay on the flat wall, with the open fingers above the distractor's shoulder.
    TCP = (0.020, 0.0, 0.170)
    APPROACHES = ((180, 18),)


class Rinse(bottles.Rinse):
    YAW_BIAS = 4.0
    MOUTH_ABOVE = 0.065

    def __init__(self, env):
        super().__init__(env)
        for label in ("water_cup", "mouthwash"):
            if env.scene_manager.layout_manager.get_instance_name(0, label) is not None:
                self.boxes.append(pour.footprint(env, label))


def play_once(env):
    target = Rinse(env)
    obstacles = target.boxes[1:]
    vessel = Descaler
    try:
        approaches = bottles._approaches(env, vessel, obstacles)
    except pour.PlanFailError:
        if env.scene_manager.layout_manager.get_instance_name(0, "mouthwash") is None:
            raise
        # Bound the two sections of SimReady_mouthwash_s080 separately for
        # descent only. Keep the full obstacle for lifting and pouring.
        center, axes, half, top = obstacles[-1]
        shoulder = center, axes, half, top - 0.023
        neck = center, axes, np.full(2, 0.023), top
        vessel = HighGrip
        approaches = bottles._approaches(env, vessel, [*obstacles[:-1], shoulder, neck])

    class Pick(vessel):
        APPROACHES = approaches

    return pour.play_once(
        env, lambda _: target, Pick, arm="right_arm", grasp=Pick.grasp, finish_offset=(0.075, -0.025, 0.255)
    )
