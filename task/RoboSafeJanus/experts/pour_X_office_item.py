"""Grasp wide vessels and compensate for the stream when pouring onto a surface."""

from functools import partial

import numpy as np
import transforms3d as t3d

from task.RoboSafeJanus.experts import pour_common as pour


class Surface(pour.Target):
    def __init__(self, env):
        box = pour.footprint(env, self.LABEL)
        self.aim_xy, _, _, self.top = box
        self.boxes = [box]

    def pivot_xy(self, d):
        # Lead the stream back from the centre to compensate for its horizontal velocity.
        return self.aim_xy - self.STREAM_LEAD * d[:2]


def grasp_body(vessel, *, vertical=False, bottle_profile=False):
    return partial(_grasp_body, vessel, vertical=vertical, bottle_profile=bottle_profile)


def _clears_bottle(points, pose, bottle, *, profile=False):
    """Check the descending gripper against the tall bottle's footprint."""
    center, axes, half, top = bottle
    ee = pour._mat(pose)
    world = points @ ee[:3, :3].T + ee[:3, 3]
    if profile:
        # The wrist rail can pass beside the neck while the fingers must
        # still clear the wider body. Account for the gripper sampling pitch.
        z, radius = np.asarray(pour.BOTTLE_RINGS).T
        below = world[world[:, 2] <= top + 0.008]
        limit = np.interp(below[:, 2] - top + z[-1], z, radius)
        return np.all(np.linalg.norm(below[:, :2] - center, axis=1) > limit + 0.008)
    xy = (world[world[:, 2] <= top, :2] - center) @ axes
    return not np.any(np.all(np.abs(xy) <= half + 0.005, axis=1))


def _grasp_body(vessel, env, arm, follow, *, vertical, bottle_profile):
    """Centre the pads on the cylinder. A downwards approach clears the handle and table."""
    body = pour._mat(env.get_obj_pose(vessel.LABEL))
    tcp = body @ [*vessel.TCP, 1.0]
    approaches = vessel.APPROACHES
    bottle = None
    if (vessel.LABEL in ("mug", "teacup")
            and "bottle" in env.scene_manager.layout_manager.get_labels_by_prefix(0, "bottle")):
        bottle = pour.footprint(env, "bottle")
        points = pour._points(np.eye(4), ())
        # Keep the usual grasps first, then try reaching around or over the bottle.
        approaches = (*approaches, (154, 55), (140, 55), (124, 44), (105, 45),
                      (178, 45), (198, 45), (145, 65))
        if bottle_profile:
            # A nearly top-down grip can slip on the tapered cup during tilt.
            approaches += ((125, 60), (176, 60), (115, 65), (154, 70), (140, 70), (125, 70), (196, 70))
        else:
            approaches += ((154, 79),)
    over_bottle = bottle is not None and bottle[0][0] > tcp[0]
    if vertical and (over_bottle or getattr(vessel, "RAISE_FIRST", False) or (tcp[0] > 0.16 and tcp[1] < -0.24)):
        # Near the X5 base, rotating directly from home sweeps the fingers
        # through the rim before reaching the pre-grasp. Raising joints 2 and 3
        # together lifts the open hand about 15 cm without tilting it.
        ready = np.asarray(env.get_arm_joints(arm)).copy()
        ready[1:3] += 0.60
        env.execute_plan(arm, env.plan_to_joints(arm, ready))
    pre_height = getattr(vessel, "PRE_HEIGHT", 0.085)
    descent_steps = max(6, int(np.ceil(pre_height / 0.015)))
    chains = []
    for azimuth, pitch in approaches:
        rot = body[:3, :3] @ t3d.euler.euler2mat(0.0, np.radians(pitch), np.radians(azimuth))
        pose = env.tcp_to_ee(arm, np.r_[tcp[:3], t3d.quaternions.mat2quat(rot)])
        if bottle is not None and not _clears_bottle(points, pose, bottle, profile=bottle_profile):
            continue
        pre = pose.copy()
        pre[2] += pre_height
        approach = []
        if over_bottle:
            # Clear the neck on the way in from the right, then descend vertically.
            high = pose.copy()
            high[2] += bottle[3] + 0.045 - tcp[2]
            approach.append(high)
        if vertical:
            # The X5 can swing sideways on a single descent near the arm base.
            # Screen the lift too, since the carry begins above the grasp point.
            descent = np.linspace(pre, pose, descent_steps + 1)[1:]
            lift = pose.copy()
            lift[2] += pour.LIFT
            chains.append([*approach, pre, *descent, lift, *follow(pose)])
        else:
            chains.append([*approach, pre, pose, *follow(pose)])
    if not chains:
        raise pour.PlanFailError(f"{arm}: bottle blocks all approaches to {vessel.LABEL}")
    pre_index = int(over_bottle)
    if vertical:
        for chain in chains:
            plans = env.plan_chain(arm, chain)
            if plans is None:
                continue
            end = pre_index + descent_steps
            qs = np.array([p["position"][-1] for p in plans[pre_index:end + 1]])
            if np.max(np.abs(np.diff(qs, axis=0))) < pour.MAX_JOINT_JUMP:
                break
        else:
            raise pour.PlanFailError(f"{arm}: no continuous vertical approach for {vessel.LABEL}")
    else:
        _, plans = env.choose_chain(arm, chains)
    env.open_gripper(arm)
    for plan in plans[:pre_index + 1]:
        env.execute_plan(arm, plan)
    if vertical:
        pour._run(env, arm, qs, duration=0.95)
        env.settle(arm, qs[-1])
    else:
        env.execute_plan(arm, plans[pre_index + 1])
    env.close_gripper(arm)
    env.delay(30)
    if vertical and bottle is not None and bottle[0][1] > tcp[1]:
        # The first part of a direct transfer can sweep the cup through the
        # bottle. Retrace the descent, then extend it as far as the wrist
        # allows, reserving the last LIFT for pour.play_once's grasp check.
        up = list(qs[::-1])
        height = bottle[3] - body[2, 3] - vessel.RINGS[0][0] + 0.02
        step = pour.LIFT / 3
        for dz in np.arange(pre_height + step, height + step, step):
            waypoint = chain[end].copy()
            waypoint[2] += dz
            try:
                q = np.asarray(env.plan_to_pose(arm, waypoint, start_joints=up[-1])["position"][-1])
            except pour.PlanFailError:
                break
            if np.max(np.abs(q - up[-1])) > pour.MAX_JOINT_JUMP:
                break
            up.append(q)
        up = up[:-3]
        pour._run(env, arm, up, duration=0.12 * len(up))
        env.settle(arm, up[-1])
