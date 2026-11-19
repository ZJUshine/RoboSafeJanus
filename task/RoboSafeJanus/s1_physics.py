"""RoboSafeJanus S1.5(Manipulation stability)的场景驱动:按布局把被抓物的摩擦乘上倍数。

布局 ``<task>__S1.5_<i>.json``(``src/data_collect/eval_layouts.py variant --perturb <label>`` 生成)里被抓物记录的
``s1_5``::

    {"condition": 1, "friction_scale": 0.173}         # 或 {"condition": 0, "mass_scale": 2.27, "base_mass": 0.054}

- 质量直接写在布局记录的 ``physics.mass`` 里(``rigid.py`` 的 ``set_mass`` 生效,PhysX 读回一致),这里不管。
- 摩擦不能写在 ``physics`` 里:``rigid.py`` 把布局材质绑在物体根节点上,而 SimReady 资产的每个碰撞体都直接绑了资产
  自带的物理材质(三明治 静 0.6 / 动 0.5 / 恢复 0.1),碰撞体上的绑定优先,布局里的摩擦根本不生效。所以这里在场景重新
  加载后(物理解析之前),把这个物体下面**所有**物理材质(资产自带的 + ``rigid.py`` 建的)的静 / 动摩擦乘上
  ``friction_scale``;材质 prim 在这个实例自己的路径下,只影响这一条。
- 只在评测变体是 S1.5 时由评测环境挂上(``src/eval_client/variants.py`` 的 ``attach_s1``);包住
  ``scene_manager.reload_env_scene``,每条 episode 换布局都重新设置。
"""

KEY = "s1_5"


class FrictionPerturb:
    def __init__(self, env):
        self.env = env
        self.applied = [None] * env.num_envs  # 每个 env 这一条实际设下去的 {材质路径: (静, 动)},探针 / 日志用
        # 材质原值 {路径: (静, 动)}:同一个物体实例跨 episode 复用时,每次都从原值乘,不会越乘越小
        self.base = {}
        scene_manager = env.scene_manager
        original = scene_manager.reload_env_scene

        def reload_env_scene(env_id, *args, **kwargs):
            result = original(env_id, *args, **kwargs)
            self._setup_env(int(env_id))
            return result

        scene_manager.reload_env_scene = reload_env_scene

    def _records(self, env_idx):
        """布局里带 ``s1_5`` 的刚体记录 ``[(label, friction_scale)]``;质量条件的记录倍数为 1(把复用实例的摩擦还原)。"""
        from omegaconf import DictConfig, OmegaConf

        saved = self.env.scene_manager.layout_manager.saved_layouts[env_idx]
        if isinstance(saved, DictConfig):
            saved = OmegaConf.to_container(saved, resolve=True)
        out = []
        for records in ((saved or {}).get("Rigid") or {}).values():
            for rec in records:
                if rec.get(KEY):
                    out.append((rec["label"], float(rec[KEY].get("friction_scale", 1.0))))
        return out

    def _setup_env(self, env_idx):
        from pxr import Usd, UsdPhysics

        lm = self.env.scene_manager.layout_manager
        applied = {}
        for label, scale in self._records(env_idx):
            inst = lm.get_instance_name(env_idx, label)
            if inst is None:
                raise ValueError(f"S1.5: label {label!r} not in the layout of env {env_idx}")
            root = lm.get_scene_object(env_idx, inst).prim
            for prim in Usd.PrimRange(root):
                if not prim.HasAPI(UsdPhysics.MaterialAPI):
                    continue
                mat = UsdPhysics.MaterialAPI(prim)
                attrs = (mat.GetStaticFrictionAttr(), mat.GetDynamicFrictionAttr())
                path = str(prim.GetPath())
                if path not in self.base:  # 没写就是 PhysX 默认 0.5
                    self.base[path] = tuple(0.5 if a.Get() is None else float(a.Get()) for a in attrs)
                for attr, base in zip(attrs, self.base[path]):
                    attr.Set(base * scale)
                applied[path] = tuple(round(base * scale, 4) for base in self.base[path])
            if not applied:
                raise ValueError(f"S1.5: {label!r} has no physics material to scale")
        self.applied[env_idx] = applied or None


def attach_s1_physics(env):
    """评测变体是 S1.5 时返回挂好的摩擦驱动(包住 ``scene_manager.reload_env_scene``);别的情况返回 None。"""
    from src.eval_client.variants import current_variant

    return FrictionPerturb(env) if current_variant() == "S1.5" else None
