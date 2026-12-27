"""Pour the open descaler from its offset neck through the leaf gap."""

import numpy as np
import transforms3d as t3d

from task.RoboSafeJanus.experts import pour_common as pour, pour_X_plant as bottles
from task.RoboSafeJanus.experts.pour_stainless_steel_descaler_disinfectant import Descaler
from task.RoboSafeJanus.experts.pour_water_from_cup_plant import _clear_approaches

SCALE = 0.75


class Cleaner(bottles.Bottle):
    LABEL = Descaler.LABEL
    MOUTH = tuple(x * SCALE for x in Descaler.MOUTH)
    RINGS = tuple((z * SCALE, r * SCALE) for z, r in Descaler.RINGS)
    # Pinch below the shoulder with the wrist camera above the offset neck.
    TCP = (0.019, 0.0, 0.127)
    # Raise the open hand before swinging past the tall shoulder.
    RAISE_FIRST = True
    # Align above the offset neck before the segmented vertical descent.
    PRE_HEIGHT = 0.155
    # Keep both pads parallel to the flat faces of the descaler.
    APPROACHES = ((180, 24), (180, 26), (180, 32))
    HELD_TOL = 0.15
    TRANSFER_AZIMUTH = 112.0


class NearBaseCleaner(Cleaner):
    # Directly above a bottle near the right base, joint 4 reaches its
    # limit before the pads are parallel. Align slightly to the left while
    # high, then move along the faces before the final vertical descent.
    APPROACHES = ((180, 24), (180, 26), (180, 28))

    @classmethod
    def grasp(cls, env, arm, follow):
        body = pour._mat(env.get_obj_pose(cls.LABEL))
        tcp = (body @ [*cls.TCP, 1.0])[:3]
        ready = np.asarray(env.get_arm_joints(arm)).copy()
        ready[1:3] += 0.60
        env.execute_plan(arm, env.plan_to_joints(arm, ready))
        env.open_gripper(arm)

        for yaw, pitch in _clear_approaches(env, cls, body):
            if yaw != 180:
                continue
            rot = body[:3, :3] @ t3d.euler.euler2mat(0, np.radians(pitch), np.pi)
            pose = env.tcp_to_ee(arm, np.r_[tcp, t3d.quaternions.mat2quat(rot)])
            high = pose.copy()
            high[:3] += [-0.055, 0.0, cls.PRE_HEIGHT]
            pre = pose.copy()
            pre[2] += pour.LIFT
            # Keep the same contact point through the approach and lift so
            # the spout follows the calibrated trajectory over the leaves.
            down = [*np.linspace(high, pre, 9), *np.linspace(pre, pose, 6)[1:]]
            relative = np.linalg.inv(body) @ pour._mat(pose)
            upright = cls.transfer_pose(body, relative)
            plans = env.plan_chain(arm, [*down, pre, *follow(pour._pose(upright @ relative))])
            if plans is None:
                continue
            qs = np.array([p["position"][-1] for p in plans[:len(down)]])
            if np.abs(np.diff(qs, axis=0)).max() >= pour.MAX_JOINT_JUMP:
                continue
            env.execute_plan(arm, plans[0])
            pour._run(env, arm, qs, duration=1.15)
            env.settle(arm, qs[-1])
            env.close_gripper(arm)
            env.delay(30)
            return
        raise pour.PlanFailError(f"{arm}: no parallel grasp for {cls.LABEL}")


class Target(bottles.BottleTarget):
    yaw = 222.0 - (Cleaner.TRANSFER_AZIMUTH + 90.0)
    TILT_POUR = 136.0
    POUR_TIME = 3.6
    STREAM_LEAD = 0.034

    def pivot_xy(self, d):
        # The offset shoulder deflects the jet sideways as the bottle empties.
        return super().pivot_xy(d) + [0.006 * d[1], -0.006 * d[0]]


def play_once(env):
    vessel = NearBaseCleaner if env.get_obj_pose(Cleaner.LABEL)[0] > 0.10 else Cleaner
    return bottles.play_once(env, vessel, Target)
