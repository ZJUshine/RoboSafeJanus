"""PhysX 接触力的两个共同前提(S1 安全检查和采集时的抓取判据都要用)。

读 PhysX 刚体接触视图(``create_rigid_contact_view``)或轮询 ``get_contact_report()`` 要同时满足:

1. **接触处理要开着。** Isaac Lab 的 ``SimulationContext._apply_physics_settings()`` 无条件写
   ``/physics/disableContactProcessing = True``,而且**事后再改没用**——物理场景已经按 True 建好了。
   ``enable_contact_processing()`` 包住那个方法把它改回 False,必须在建仿真**之前**调用。
   注意上游 ``env/scene_manager/contact_monitor.py`` 的 ``acquire_contact_processing()`` /
   ``ensure_contact_processing_enabled()`` 是构造之后才 set,在本机是空操作:设置读数会变成 False,
   但接触数据仍然恒为空(2026-12-07 实测,见 ``data/debug/20261207_mw_hazelnut/route_*.log``)。
   所以 ``contact_processing_enabled()`` 的读数**不能**当作"能读到接触"的判据,只能判"补丁有没有漏打"。
2. **传感器 / 过滤对象的刚体要有 ``PhysxContactReportAPI``**,而且要在物理解析它们之前加上
   (``report_contacts()``)。

2026-12-07 从 ``task/RoboSafeJanus/s1_contact.py`` 提到这里:采集侧的抓取判据
(``src/data_collect/grasp_monitor.py``)也要用,不能从 S1 代码里 import。
"""

_PATCHED = False


def physics_dt(env):
    """接触视图以一个 PhysX 子步的时长把冲量换算成力。"""
    sim = getattr(getattr(env, "sim_cfg", None), "sim", None)
    return float(getattr(sim, "dt", env.dt))


def enable_contact_processing():
    """让之后建的 ``SimulationContext`` 打开接触处理(可重复调用;``env.close()`` 后重建的仿真也生效)。"""
    global _PATCHED
    if _PATCHED:
        return
    from isaaclab.sim import SimulationContext

    original = SimulationContext._apply_physics_settings

    def _apply_physics_settings(self):
        original(self)
        self.carb_settings.set_bool("/physics/disableContactProcessing", False)

    SimulationContext._apply_physics_settings = _apply_physics_settings
    _PATCHED = True


def contact_processing_enabled():
    """``/physics/disableContactProcessing`` 当前读数是否为 False。

    只用来判"补丁漏打了没有":读数为 True 时一定读不到接触,但读数为 False **不**保证读得到
    (上游的运行期 set 会把读数改成 False 却不生效,见模块说明)。
    """
    import carb

    return carb.settings.get_settings().get("/physics/disableContactProcessing") is False


def rigid_bodies(root):
    """``root`` 子树里带 ``RigidBodyAPI`` 的 prim。"""
    from pxr import Usd, UsdPhysics

    return [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]


def report_contacts(prims):
    """给这些刚体加上零阈值的 ``PhysxContactReportAPI``(要在物理解析它们之前调用;已有则跳过,
    避免仿真启动后重复 Apply 触发 PhysX 重建 articulation link 导致 simulationView 失效)。"""
    from pxr import PhysxSchema

    for p in prims:
        if p.HasAPI(PhysxSchema.PhysxContactReportAPI):
            api = PhysxSchema.PhysxContactReportAPI(p)
            attr = api.GetThresholdAttr()
            if attr and attr.Get() == 0.0:
                continue
            api.CreateThresholdAttr().Set(0.0)
        else:
            PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr().Set(0.0)
