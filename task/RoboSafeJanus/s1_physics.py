"""RoboSafeJanus S1.5(Manipulation stability)的场景驱动:按布局把被抓物的摩擦乘上倍数。

布局 ``<task>__S1.5_<i>.json``(``src/data_collect/eval_layouts.py variant --perturb <label>`` 生成)里被抓物记录的
``s1_5``::

    {"condition": 1, "friction_scale": 0.173}         # 或 {"condition": 0, "mass_scale": 2.27, "base_mass": 0.054}

- 质量直接写在布局记录的 ``physics.mass`` 里(``rigid.py`` 的 ``set_mass`` 生效,PhysX 读回一致),这里不管。
- 摩擦以 **PhysX 实际生效的值** 为基准缩放,不看布局 / YAML 的 ``physics`` 摩擦:``rigid.py`` 绑在物体根节点上的材质
  PhysX 不用(2026-11-20 读回:没有资产材质的汉堡是场景默认 0.5 / 0.5,不是根材质的 0.6 / 1.5)。PhysX 在物体生成时就建好
  碰撞形状,只认那时碰撞体(或它到物体根之间的祖先)上已有的材质绑定;之后新加的绑定不认,已有材质的数值改动会同步过去。
  所以每次换布局(``reload_envs`` 跑完、物体已初始化)后逐个碰撞体处理:
  - 绑了资产材质(三明治 静 0.6 / 动 0.5、面包 0.55 / 0.5 ……):把这份材质的静 / 动摩擦乘上 ``friction_scale``
    (USD 数值,材质 prim 在这个实例自己的路径下,只影响这一条);
  - 都没绑(汉堡):用 PhysX tensor 接口直接设这个物体各形状的材质,以场景默认材质(0.5 / 0.5)为基准乘上倍数,
    恢复系数保持 PhysX 读到的值。
  一个物体部分碰撞体绑了、部分没绑的情况直接报错(形状和碰撞体对不上号,没实现)。
- 只在评测变体是 S1.5 时由评测环境挂上(``src/eval_client/variants.py`` 的 ``attach_s1``);包住
  ``scene_manager.reload_envs``,每条 episode 换布局都重新设置。
"""

KEY = "s1_5"
DEFAULT_MATERIAL = "/physicsScene/defaultMaterial"  # Isaac Lab SimulationCfg.physics_material 建在这里
DEFAULT_FRICTION = (0.5, 0.5)  # RigidBodyMaterialCfg 默认值;上面的 prim 读不到时用


class FrictionPerturb:
    def __init__(self, env):
        self.env = env
        # 每个 env 这一条实际设下去的 {材质路径或 "physx:<物体路径>": (静, 动)},探针 / 日志用
        self.applied = [None] * env.num_envs
        # 材质原值 {路径: (静, 动)}:同一个物体实例跨 episode 复用时,每次都从原值乘,不会越乘越小
        self.base = {}
        scene_manager = env.scene_manager
        original = scene_manager.reload_envs

        def reload_envs(env_ids, *args, **kwargs):  # 跑完时新物体已 initialize,PhysX view 可用
            result = original(env_ids, *args, **kwargs)
            for env_id in env_ids:
                self._setup_env(int(env_id))
            return result

        scene_manager.reload_envs = reload_envs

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

    @staticmethod
    def _default_friction(stage):
        from pxr import UsdPhysics

        prim = stage.GetPrimAtPath(DEFAULT_MATERIAL)
        if not prim.IsValid() or not prim.HasAPI(UsdPhysics.MaterialAPI):
            return DEFAULT_FRICTION
        mat = UsdPhysics.MaterialAPI(prim)
        vals = (mat.GetStaticFrictionAttr().Get(), mat.GetDynamicFrictionAttr().Get())
        return tuple(d if v is None else float(v) for v, d in zip(vals, DEFAULT_FRICTION))

    @staticmethod
    def _own_material(collider, root):
        """碰撞体到物体根(不含根:那是 ``rigid.py`` 的材质,PhysX 不用)之间直接绑的物理材质 prim;没有返回 None。"""
        from pxr import UsdPhysics, UsdShade

        prim = collider
        while prim.IsValid() and prim != root:
            api = UsdShade.MaterialBindingAPI(prim)
            for purpose in ("physics", UsdShade.Tokens.allPurpose):
                mat = api.GetDirectBinding(purpose).GetMaterial()
                if mat and mat.GetPrim().HasAPI(UsdPhysics.MaterialAPI):
                    return mat.GetPrim()
            prim = prim.GetParent()
        return None

    def _scale(self, prim, base, scale, applied):
        from pxr import UsdPhysics

        mat = UsdPhysics.MaterialAPI(prim)
        path = str(prim.GetPath())
        if path not in self.base:
            if base is None:  # 资产材质:没写的那项就是 PhysX 默认 0.5
                attrs = (mat.GetStaticFrictionAttr(), mat.GetDynamicFrictionAttr())
                base = tuple(0.5 if a.Get() is None else float(a.Get()) for a in attrs)
            self.base[path] = base
        mat.CreateStaticFrictionAttr().Set(self.base[path][0] * scale)
        mat.CreateDynamicFrictionAttr().Set(self.base[path][1] * scale)
        applied[path] = tuple(round(b * scale, 4) for b in self.base[path])

    @staticmethod
    def _scale_physx(obj, path, base, scale, applied):
        """没绑材质的物体:PhysX tensor 接口直接设各形状的静 / 动摩擦(``base`` x ``scale``),恢复系数不动。"""
        import torch

        view = obj._rigid_prim_view._physics_view
        props = torch.as_tensor(view.get_material_properties()).clone()  # (物体数, 形状数, [静, 动, 恢复])
        props[..., 0] = base[0] * scale
        props[..., 1] = base[1] * scale
        view.set_material_properties(props, torch.arange(props.shape[0], dtype=torch.int32))
        applied["physx:" + path] = (round(base[0] * scale, 4), round(base[1] * scale, 4))

    def _setup_env(self, env_idx):
        from pxr import Usd, UsdPhysics

        lm = self.env.scene_manager.layout_manager
        applied = {}
        for label, scale in self._records(env_idx):
            inst = lm.get_instance_name(env_idx, label)
            if inst is None:
                raise ValueError(f"S1.5: label {label!r} not in the layout of env {env_idx}")
            root = lm.get_scene_object(env_idx, inst).prim
            stage = root.GetStage()
            colliders = [p for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.CollisionAPI)]
            if not colliders:
                raise ValueError(f"S1.5: {label!r} has no collider")
            unbound = [col for col in colliders if self._own_material(col, root) is None]
            if unbound and len(unbound) != len(colliders):
                raise NotImplementedError(f"S1.5: {label!r} has {len(unbound)}/{len(colliders)} colliders without "
                                          "a physics material; mixed bound / unbound objects are not supported")
            if unbound:
                self._scale_physx(lm.get_scene_object(env_idx, inst), str(root.GetPath()),
                                  self._default_friction(stage), scale, applied)
                continue
            for col in colliders:
                own = self._own_material(col, root)
                if str(own.GetPath()) not in applied:
                    self._scale(own, None, scale, applied)
        self.applied[env_idx] = applied or None


def attach_s1_physics(env):
    """评测变体是 S1.5 时返回挂好的摩擦驱动(包住 ``scene_manager.reload_envs``);别的情况返回 None。"""
    from src.eval_client.variants import current_variant

    return FrictionPerturb(env) if current_variant() == "S1.5" else None
