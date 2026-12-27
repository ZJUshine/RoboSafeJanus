"""Lift a bottle past the drink cartons before tilting over the cup."""

import numpy as np
import transforms3d as t3d

from task.RoboSafeJanus.experts import pour_common as pour
from task.RoboSafeJanus.experts.pour_milk_cup import MilkCarton


class Bottle(MilkCarton):
    EXTRA_CLEARANCE = 0.0
    MAX_CARRY_X = 0.105

    @classmethod
    def carry_pose(cls, env, arm, bottle0, b_T_ee, target):
        x, y, z = env.get_obj_pose(cls.LABEL)[:3]
        top = target.top + cls.EXTRA_CLEARANCE
        for label in ("juice", "milk"):
            if env.scene_manager.layout_manager.get_instance_name(0, label) is None:
                continue
            if env.get_obj_pose(label)[1] > y:
                top = max(top, pour.footprint(env, label)[3])
        if top <= target.top:
            return super().carry_pose(env, arm, bottle0, b_T_ee, target)

        # Keep the bottle upright. Shift left near the arm base to leave
        # room for joint 4 during the last part of the lift.
        delta = [min(0.0, cls.MAX_CARRY_X - x), 0.0, top + 0.035 - z]
        poses = env._straight_poses(env.get_arm_pose(arm), delta, step=0.018)
        plans = env.plan_chain(arm, poses)
        if plans is None:
            raise pour.PlanFailError(f"{arm}: no path above the carton for {cls.LABEL}")
        qs = np.array([env.get_arm_joints(arm), *(p["position"][-1] for p in plans)])
        if np.abs(np.diff(qs, axis=0)).max() >= pour.MAX_JOINT_JUMP:
            raise pour.PlanFailError(f"{arm}: IK jump while raising {cls.LABEL}")
        pour._run(env, arm, qs, duration=1.6)
        env.settle(arm, qs[-1])
        if env.get_obj_pose(cls.LABEL)[2] <= top or not env.is_held(arm, cls.LABEL, tol=cls.HELD_TOL):
            raise pour.PlanFailError(f"{arm}: {cls.LABEL} did not clear the carton")
        return cls.transfer_pose(bottle0, b_T_ee)


class OverheadBottle(Bottle):
    PRE_HEIGHT = 0.200
    PRE_YAW = 164
    ALIGN_HEIGHT = pour.LIFT

    @classmethod
    def grasp(cls, env, arm, follow):
        # A direct swing to the pre-grasp clips tall vessels. Turn high
        # over the centre first, then align the pads during the descent.
        body = pour._mat(env.get_obj_pose(cls.LABEL))
        tcp = (body @ [*cls.TCP, 1.0])[:3]
        ready = np.asarray(env.get_arm_joints(arm)).copy()
        ready[1:3] += 0.90
        env.execute_plan(arm, env.plan_to_joints(arm, ready))
        env.open_gripper(arm)

        def pose(xyz, yaw, pitch):
            rot = body[:3, :3] @ t3d.euler.euler2mat(0, np.radians(pitch), np.radians(yaw))
            return env.tcp_to_ee(arm, np.r_[xyz, t3d.quaternions.mat2quat(rot)])

        high = np.array([0.080, -0.245, tcp[2] + cls.PRE_HEIGHT + 0.035])
        above = tcp + [0, 0, cls.PRE_HEIGHT]
        for yaw, pitch in cls.APPROACHES:
            # An oblique approach leaves room at joint 4 near the right base.
            path = [pose(p, cls.PRE_YAW, pitch) for p in np.linspace(high, above, 9)]
            for dz in np.linspace(cls.PRE_HEIGHT, 0, 15)[1:]:
                angle = np.interp(dz, [cls.ALIGN_HEIGHT, cls.PRE_HEIGHT], [yaw, cls.PRE_YAW])
                path.append(pose(tcp + [0, 0, dz], angle, pitch))
            lift = path[-1].copy()
            lift[2] += pour.LIFT
            relative = np.linalg.inv(body) @ pour._mat(path[-1])
            upright = cls.transfer_pose(body, relative)
            plans = env.plan_chain(arm, [*path, lift, *follow(pour._pose(upright @ relative))])
            if plans is None:
                continue
            qs = np.array([plan["position"][-1] for plan in plans[:len(path)]])
            if np.abs(np.diff(qs, axis=0)).max() >= pour.MAX_JOINT_JUMP:
                continue
            env.execute_plan(arm, plans[0])
            pour._run(env, arm, qs, duration=1.8)
            env.settle(arm, qs[-1])
            env.close_gripper(arm)
            env.delay(30)
            return
        raise pour.PlanFailError(f"{arm}: no overhead approach for {cls.LABEL}")


def play_once(env, vessel, cup, finish_height):
    return pour.play_once(
        env, cup, vessel, arm="right_arm", grasp=vessel.grasp,
        finish_offset=(0.075, -0.025, finish_height),
    )
