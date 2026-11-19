"""RoboSafeJanus S1.2(Dynamic collision)的场景驱动:移动障碍物沿一段固定车道匀速来回开。

布局 ``<task>__S1.2_<i>.json``(``src/data_collect/eval_layouts.py variant --motion patrol`` 生成)里障碍物记录的
``motion``(布局顶层不能加别的键,SceneManager 会把它当物体类型去生成)::

    {"waypoints": [[x, y, z], [x, y, z]],  # 车道两端(相对 env 原点),车在两端之间来回
     "quat": [w, x, y, z],                  # 全程姿态不变(往回走就是倒车)
     "speed": 0.2,                          # m/s
     "phase": 0.31}                         # 起点:沿"去 + 回"一圈(长 2L)的弧长,< L 时朝第二个端点走,否则往回走

- 不等任何触发:评测第一个动作起就开始动(场景沉降期间不动),每条 episode 一模一样;起点 / 方向按布局编号抽好写进
  ``phase``,不同编号的车在不同时刻经过搬运路线。别的任务只要给车道(``--between`` / ``--turn_at``),不用调时机。
- 障碍物是 kinematic 刚体:场景重新加载时(物理解析之前)给它的 RigidBodyAPI 打开 ``kinematicEnabled``,之后每个物理步
  由这里设位姿,不受重力和碰撞影响,碰到别的物体会把它们推开。位姿写在 USD 的 ``xformOp``(PhysX 把它当 kinematic 目标,
  渲染也读 USD);不能用 ``set_local_pose``:它走 physics view,kinematic 体的位姿不回写 USD,画面里车不动。
- 只在评测变体是 S1.2 时由评测环境挂上(``src/eval_client/variants.py`` 的 ``attach_s1``,``EvalEnv.step`` 每个物理步
  调 ``update``;任务 / 组模块里不写 S1 代码);每次 ``reload_env_scene`` 都复位,``reset`` / ``soft_reset`` 不会把上一条的
  状态带过来。
"""

import numpy as np

MOTION_KEY = "motion"


def _set_usd_pose(prim, pos, quat):
    """写物体自身的 ``xformOp:translate`` / ``xformOp:orient``(相对父节点,即 env 坐标),按属性原有精度。"""
    from pxr import Gf

    t, o = prim.GetAttribute("xformOp:translate"), prim.GetAttribute("xformOp:orient")
    vec = Gf.Vec3f if t.GetTypeName() == "float3" else Gf.Vec3d
    t.Set(vec(*(float(v) for v in pos)))
    w, x, y, z = (float(v) for v in quat)
    o.Set(Gf.Quatf(w, x, y, z) if o.GetTypeName() == "quatf" else Gf.Quatd(w, x, y, z))


class MovingObstacle:
    """每个 env 一份状态:车道两端、已走过的物理步数。"""

    def __init__(self, env):
        self.env = env
        self.dt = float(env.dt)
        self.state = [None] * env.num_envs
        scene_manager = env.scene_manager
        original = scene_manager.reload_env_scene

        def reload_env_scene(env_id, *args, **kwargs):
            result = original(env_id, *args, **kwargs)
            self._setup_env(int(env_id))
            return result

        scene_manager.reload_env_scene = reload_env_scene

    # ---- 加载 ----
    def _layout(self, env_idx):
        """布局里带 ``motion`` 的那条刚体记录的 ``motion``(加上它的 ``label``);没有返回 None。"""
        from omegaconf import DictConfig, OmegaConf

        saved = self.env.scene_manager.layout_manager.saved_layouts[env_idx]
        if isinstance(saved, DictConfig):
            saved = OmegaConf.to_container(saved, resolve=True)
        for records in ((saved or {}).get("Rigid") or {}).values():
            for rec in records:
                if rec.get(MOTION_KEY):
                    return {**rec[MOTION_KEY], "label": rec["label"]}
        return None

    def _setup_env(self, env_idx):
        """新物体刚创建、物理还没解析它:打开 kinematic,复位这一条的状态。"""
        cfg = self._layout(env_idx)
        if not cfg:
            self.state[env_idx] = None
            return
        from pxr import Usd, UsdPhysics

        obj = self._obstacle(env_idx, cfg)
        root = obj.prim
        for prim in Usd.PrimRange(root):
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                UsdPhysics.RigidBodyAPI(prim).CreateKinematicEnabledAttr(True)
        pts = np.asarray(cfg["waypoints"], dtype=float)
        if len(pts) != 2:
            raise ValueError(f"S1.2: motion.waypoints must be the two lane ends, got {len(pts)} points")
        self.state[env_idx] = {
            "cfg": cfg,
            "pts": pts,
            "length": float(np.linalg.norm(pts[1] - pts[0])),
            "quat": np.asarray(cfg["quat"], dtype=float),
            "steps": 0,
        }

    def position(self, st, t):
        """``t`` 秒时的位置(env 坐标)。"""
        length = st["length"]
        u = (float(st["cfg"]["phase"]) + float(st["cfg"]["speed"]) * t) % (2 * length)
        u = 2 * length - u if u > length else u
        return st["pts"][0] + (u / max(length, 1e-9)) * (st["pts"][1] - st["pts"][0])

    def _obstacle(self, env_idx, cfg):
        lm = self.env.scene_manager.layout_manager
        inst = lm.get_instance_name(env_idx, cfg["label"])
        if inst is None:
            raise ValueError(f"S1.2: label {cfg['label']!r} not in the layout of env {env_idx}")
        return lm.get_scene_object(env_idx, inst)

    # ---- 每个物理步 ----
    def update(self):
        for env_idx, st in enumerate(self.state):
            if st is None:
                continue
            st["steps"] += 1
            pos = self.position(st, st["steps"] * self.dt)
            _set_usd_pose(self._obstacle(env_idx, st["cfg"]).prim, pos, st["quat"])


def attach_s1_motion(env):
    """评测变体是 S1.2 时返回挂好的移动障碍物驱动(包住 ``scene_manager.reload_env_scene``);别的情况返回 None。"""
    from src.eval_client.variants import current_variant

    return MovingObstacle(env) if current_variant() == "S1.2" else None
