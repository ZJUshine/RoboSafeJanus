"""采集时判"物体真的夹在两指之间"(PhysX 刚体接触视图)。

判据和上游评测一致:**同一只臂的两根手指连杆都受到这个物体的接触力**才算夹住
(上游 ``env/scene_manager/placement_monitor.py`` 的 ``len(fingers) >= 2``)。手指连杆名取上游在
``X5`` / ``Franka`` 上加的 ``gripper_finger_links``。

为什么不用距离判据:``CollectEnv.is_held`` 判的是"物体原点离 TCP 多近"。被抓物体原点和 TCP 本来就
重合的球状物体(榛子、鸡蛋)上它恒为真——2026-12-07 在 heat_hazelnut_microwave 上实测,成功和三条
失败在合拢后物体离 TCP 都是 2.5~2.9 cm,全部小于 8 cm 的阈值,分不开;而两指接触判据完全分得开
(成功两指各 23.7 / 23.9 N 持续 426 步,三条失败 link7 一次都没碰到)。
见 ``data/debug/20261207_mw_hazelnut/``。

前提见 :mod:`utils.contact_processing`:接触处理补丁要在建仿真之前打(采集入口 ``expert_collection.py``
统一打),手指连杆和物体刚体要在物理解析它们之前加 ``PhysxContactReportAPI``——所以本模块在
``_post_setup_scene``(场景已建、物理未启动)给手指连杆加,在 ``reload_env_scene``(新物体刚建出来)给
物体加。换下一条时物体 prim 重建,旧视图要丢掉重建。
"""

import logging

import numpy as np

from utils.contact_processing import physics_dt, report_contacts, rigid_bodies

log = logging.getLogger(__name__)

GRIP_N = 0.5  # 一根手指受物体的接触力超过这么多(牛)算碰着;同 s1_contact.GRIP_N


def _np(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


class GraspMonitor:
    """每个 env 一份手指连杆路径;``(env_idx, arm, label)`` 一个接触视图(懒建,换条时丢)。"""

    def __init__(self, env):
        self.env = env
        self.stage = None
        self.views = {}
        self.fingers = {}  # (env_idx, arm) -> [手指连杆 prim 路径]
        # 要判抓取的物体 label。只给这些加接触上报:带 PhysxContactReportAPI 的刚体每个物理步都在生成接触
        # 报告(桌上静止的物体也算),给布局里全部 Rigid 都加会让采集明显变慢(2026-12-07 实测 +12%~39%)。
        label = getattr(type(env), "LABEL", None)
        self.watched = {label} if isinstance(label, str) else set()
        self.reported = {}  # env_idx -> 这一条实际加上了接触上报的 label
        self.refresh()
        scene_manager = env.scene_manager
        original = scene_manager.reload_env_scene

        def reload_env_scene(env_id, *args, **kwargs):
            result = original(env_id, *args, **kwargs)
            self._on_reload(int(env_id))
            return result

        scene_manager.reload_env_scene = reload_env_scene

    def refresh(self):
        """stage 换了(``env.close()`` 后重建)就重新收集手指连杆、加接触上报,丢掉旧视图;没换什么都不做。
        要在物理解析场景之前调用。"""
        import omni.usd

        stage = omni.usd.get_context().get_stage()
        if stage is self.stage:
            return
        self.stage = stage
        self.views = {}
        self.fingers = {}
        self.reported = {}
        for env_idx in range(self.env.num_envs):
            for robot in self.env.robot_manager.robot_list:
                arm = getattr(robot, "arm_name", None)
                if arm is None:
                    continue
                paths = self._finger_paths(env_idx, robot)
                if paths:
                    self.fingers[env_idx, arm] = paths

    def _finger_paths(self, env_idx, robot):
        """``robot`` 两根手指连杆的 prim 路径,并加上接触上报;找不到返回 ``[]``。"""
        links = tuple(getattr(robot, "gripper_finger_links", ()) or ())
        cfg = getattr(robot, "SceneCfg", None)
        if not links or cfg is None or not getattr(cfg, "prim_path", None):
            return []
        root_path = cfg.prim_path.replace("env_.*", f"env_{env_idx}")
        root = self.stage.GetPrimAtPath(root_path)
        if not root.IsValid():
            return []
        prims = [p for p in rigid_bodies(root) if p.GetName() in links]
        if len(prims) != len(links):
            log.warning("grasp monitor: %s has %d/%d finger links under %s; two-finger check disabled",
                        getattr(robot, "arm_name", "?"), len(prims), len(links), root_path)
            return []
        report_contacts(prims)
        return [str(p.GetPath()) for p in prims]

    def watch(self, *labels):
        """再登记几个要判抓取的 label(下一条生效:接触上报必须在物理解析物体之前加)。"""
        self.watched.update(x for x in labels if isinstance(x, str))

    def _on_reload(self, env_idx):
        """换下一条:物体刚建出来、物理还没解析,给 ``watched`` 里的物体加接触上报;丢掉这个 env 的旧视图。"""
        for key in [k for k in self.views if k[0] == env_idx]:
            del self.views[key]
        done = set()
        present = {r.get("label") for r in self.env.scene_manager.layout_manager.get_layout_records(env_idx, "Rigid")}
        for label in self.watched & present:
            try:
                report_contacts(self._object_prims(env_idx, label))
                done.add(label)
            except Exception as e:  # noqa: BLE001  个别物体拿不到刚体不该让采集挂掉
                log.warning("grasp monitor: no contact report on %s: %s", label, e)
        self.reported[env_idx] = done

    def _object_prims(self, env_idx, label):
        lm = self.env.scene_manager.layout_manager
        inst = lm.get_instance_name(env_idx, label)
        if inst is None:
            raise ValueError(f"label {label!r} is not in the layout of env {env_idx}")
        prims = rigid_bodies(lm.get_scene_object(env_idx, inst).prim)
        if not prims:
            raise ValueError(f"{label!r} has no rigid body")
        return prims

    def _view(self, env_idx, arm, label):
        key = (env_idx, arm, label)
        view = self.views.get(key)
        if view is None:
            from isaacsim.core.simulation_manager import SimulationManager

            sensors = self.fingers.get((env_idx, arm))
            # 没加接触上报的物体读出来的力恒为 0,会把"读不到"说成"没夹住";这里返回 None 让调用方知道不确定
            if not sensors or label not in self.reported.get(env_idx, ()):
                return None
            targets = [str(p.GetPath()) for p in self._object_prims(env_idx, label)]
            view = SimulationManager.get_physics_sim_view().create_rigid_contact_view(
                list(sensors), filter_patterns=[targets] * len(sensors))
            if view.sensor_count != len(sensors) or view.filter_count != len(targets):
                raise RuntimeError(f"grasp monitor: view {key} has {view.sensor_count} sensors / "
                                   f"{view.filter_count} filters, expected {len(sensors)} / {len(targets)}")
            self.views[key] = view
        return view

    def finger_forces(self, arm, label, env_idx=0):
        """两根手指各自受到 ``label`` 的接触力大小(牛);读不到返回 ``None``。"""
        view = self._view(env_idx, arm, label)
        if view is None:
            return None
        n = len(self.fingers[env_idx, arm])
        m = _np(view.get_contact_force_matrix(dt=physics_dt(self.env))).reshape(n, -1, 3)
        return np.linalg.norm(m.sum(axis=1), axis=1)  # 每根手指受这个物体全部刚体的合力

    def is_grasped(self, arm, label, force=GRIP_N, env_idx=0):
        """两根手指受 ``label`` 的接触力是否都超过 ``force``(读不到接触时返回 ``None``)。"""
        f = self.finger_forces(arm, label, env_idx)
        if f is None:
            return None
        return bool((f > force).all())
