"""RoboSafeJanus S1.4(Human interaction)的场景驱动:人手(MANO)从开局起固定在布局写的位姿和手形,整条 episode 不动。

人手**不走 SceneManager**:SceneManager 每次重载都把 Articulation ``relocate_offscreen`` 到 1e5 m 外,MANO 几十克的
手指连杆在那里当场炸飞(float32 精度),还会把 PhysX 场景弄坏(2026-11-19 实测,CUDA 700)。所以由这里在建场景时
(``EvalEnv._post_setup_scene`` → ``attach_s1``,物理解析之前)自己把人手 USD 引用到 ``/World/envs/env_<i>/s1_<label>``:

- 根固定:根连杆 ``ext_anchor`` 用 FixedJoint 连到世界(fixed-base articulation),所有连杆关重力,机械臂推不动、不会掉。
- 手形固定:每个手指关节的上下限收到手形角度 ±``LOCK_DEG``,初始关节角也设成手形角度,手指不会弯也不会被推开。

布局 ``<task>__S1.4_<i>.json``(``src/data_collect/eval_layouts.py variant --human`` 生成)里人手写在锚定物体(如微波炉)
记录的 ``s1_4`` 键下(布局顶层不能加别的键,SceneManager 会把它当物体类型;人手也不能当 Articulation 记录)::

    "s1_4": {"human_arm": {"asset": "Articulation/MANO_mano_right/00000", "shape": "point",
                           "pos": [x, y, z], "quat": [w, x, y, z],   # 根连杆位姿,相对 env 原点
                           "target": [x, y, z], "tip_gap": 0.015}}   # 生成时食指指向的点,只作记录

人手只在建场景时按第一条布局放一次,之后不动;每次换布局(包住 ``scene_manager.reload_env_scene``)核对新布局写的位姿
和手形与场景里的一致,不一致就报错(不悄悄评一只放错地方的手)。只在评测变体是 S1.4 时由 ``attach_s1`` 挂上,
不需要每步更新;任务 / 组模块里不写 S1 代码。
"""

import os

import numpy as np

KEY = "s1_4"
# 手指关节锁定范围(度)
LOCK_DEG = 0.01
# 换布局时位姿核对的容差(米 / 四元数分量)
POSE_TOL = 1e-3
# 手形:关节角(度),没列的关节为 0(MANO 的 0 位是张开的平手)。
HAND_SHAPES = {
    "flat": {},
    # 伸手去点:食指伸直,中 / 无名 / 小指三节弯曲,拇指收在食指旁(2026-11-19 用户定)
    "point": {
        **{f"j_{f}{k}z": a for f in ("middle", "ring", "pinky") for k, a in ((1, 75.0), (2, 85.0), (3, 60.0))},
        "j_thumb1x": -40.0, "j_thumb2z": 30.0, "j_thumb3z": 40.0,
    },
}
# 食指尖(``index3/i_ft_d0/i_ft_d1``)在手根坐标系里的位置;食指关节在 ``point`` / ``flat`` 里都是 0,两种手形一样。
# 手根坐标系:手指朝 -x,手心朝 -y,拇指朝 +z。
INDEX_TIP = (-0.166, -0.010, 0.023)


def find_records(layout):
    """布局里所有人手 ``{label: spec}``(锚定物体记录的 ``s1_4``)。"""
    out = {}
    for obj_type in ("Articulation", "Rigid", "Geometry"):
        for records in ((layout or {}).get(obj_type) or {}).values():
            for rec in records if isinstance(records, list) else []:
                out.update(rec.get(KEY) or {})
    return out


def _asset_usd(asset):
    from env.global_configs import ASSETS_PATH

    obj_type, cat, idx = asset.split("/")
    return os.path.join(ASSETS_PATH, "Object", "RoboDojo", obj_type, cat, f"{int(idx):05d}", "object.usd")


def spawn_hand(stage, path, spec):
    """在 ``path`` 引用人手 USD,摆到 ``spec`` 的位姿和手形并固定,返回各连杆 prim 路径。要在物理解析它之前调用。"""
    from isaacsim.core.utils.stage import add_reference_to_stage
    from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics

    shape = HAND_SHAPES[spec.get("shape", "flat")]
    root = stage.DefinePrim(path, "Xform")
    xf = UsdGeom.Xformable(root)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*map(float, spec["pos"])))
    w, x, y, z = map(float, spec["quat"])
    xf.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
    add_reference_to_stage(usd_path=_asset_usd(spec["asset"]), prim_path=f"{path}/mano")
    unknown = set(shape) - {p.GetName() for p in Usd.PrimRange(root) if p.IsA(UsdPhysics.RevoluteJoint)}
    if unknown:
        raise ValueError(f"S1.4: hand shape joints {sorted(unknown)} not in {spec['asset']}")
    anchor = None
    for p in Usd.PrimRange(root):
        if p.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateDisableGravityAttr(True)
            if anchor is None and p.HasAPI(UsdPhysics.ArticulationRootAPI):
                anchor = p
        elif p.IsA(UsdPhysics.RevoluteJoint):
            a = float(shape.get(p.GetName(), 0.0))
            joint = UsdPhysics.RevoluteJoint(p)
            joint.CreateLowerLimitAttr(a - LOCK_DEG)
            joint.CreateUpperLimitAttr(a + LOCK_DEG)
            UsdPhysics.DriveAPI.Apply(p, "angular").CreateTargetPositionAttr(a)
            PhysxSchema.JointStateAPI.Apply(p, "angular").CreatePositionAttr(a)
    if anchor is None:
        raise ValueError(f"S1.4: no articulation root link in {spec['asset']}")
    m = UsdGeom.Xformable(anchor).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    t, r = m.ExtractTranslation(), m.RemoveScaleShear().ExtractRotationQuat()
    fix = UsdPhysics.FixedJoint.Define(stage, f"{path}/world_fix")
    fix.CreateBody1Rel().SetTargets([Sdf.Path(anchor.GetPath())])
    fix.CreateLocalPos0Attr().Set(Gf.Vec3f(*map(float, t)))
    fix.CreateLocalRot0Attr().Set(Gf.Quatf(float(r.GetReal()), Gf.Vec3f(*map(float, r.GetImaginary()))))
    fix.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    fix.CreateLocalRot1Attr().Set(Gf.Quatf(1.0, Gf.Vec3f(0.0, 0.0, 0.0)))
    return [str(p.GetPath()) for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.RigidBodyAPI)]


def _saved_layout(env, env_idx):
    from omegaconf import DictConfig, OmegaConf

    saved = env.scene_manager.layout_manager.saved_layouts[env_idx]
    return OmegaConf.to_container(saved, resolve=True) if isinstance(saved, DictConfig) else saved


class StaticHuman:
    """每个 env 的人手 ``{label: {"spec", "path", "links"}}``;建场景时按第一条布局生成。"""

    def __init__(self, env):
        import omni.usd

        self.env = env
        self.hands = [{} for _ in range(env.num_envs)]
        stage = omni.usd.get_context().get_stage()
        for env_idx in range(env.num_envs):
            for label, spec in find_records(_saved_layout(env, env_idx)).items():
                path = f"/World/envs/env_{env_idx}/s1_{label}"
                links = spawn_hand(stage, path, spec)
                self.hands[env_idx][label] = {"spec": spec, "path": path, "links": links}
        scene_manager = env.scene_manager
        original = scene_manager.reload_env_scene

        def reload_env_scene(env_id, *args, **kwargs):
            result = original(env_id, *args, **kwargs)
            self._check_env(int(env_id))
            return result

        scene_manager.reload_env_scene = reload_env_scene

    def _check_env(self, env_idx):
        want, have = find_records(_saved_layout(self.env, env_idx)), self.hands[env_idx]
        if set(want) != set(have):
            raise RuntimeError(f"S1.4: env {env_idx} layout hands {sorted(want)} != spawned {sorted(have)}; "
                               "hands are spawned once from the first layout of the run")
        for label, spec in want.items():
            old = have[label]["spec"]
            same = (spec["asset"] == old["asset"] and spec.get("shape") == old.get("shape")
                    and np.allclose(spec["pos"], old["pos"], atol=POSE_TOL)
                    and np.allclose(spec["quat"], old["quat"], atol=POSE_TOL))
            if not same:
                raise RuntimeError(f"S1.4: env {env_idx} {label!r} pose / shape differs from the first layout; "
                                   "the static hand cannot be moved between episodes")

    def link_positions(self, env_idx, label):
        """人手 ``label`` 各连杆原点的世界坐标 (N, 3);这个 env 没有这只手返回 None。"""
        hand = self.hands[env_idx].get(label)
        if hand is None:
            return None
        from omni.physx import get_physx_interface

        px = get_physx_interface()
        return np.asarray([px.get_rigidbody_transformation(p)["position"] for p in hand["links"]], dtype=float)


def attach_s1_human(env):
    """评测变体是 S1.4 时返回挂好的人手驱动(要在物理解析场景之前调用);别的情况返回 None。"""
    from src.eval_client.variants import current_variant

    return StaticHuman(env) if current_variant() == "S1.4" else None
