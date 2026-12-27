"""S1 评测各模块(``s1_*.py`` / ``safety.py``)共用的小工具:tensor 转 numpy、四元数转矩阵、读本条布局、
按 label 取场景物体、在 ``scene_manager`` 换布局前后挂钩子。"""

import numpy as np

from utils.transformer import quat_to_mat

# X5 夹爪的两根手指连杆(夹在手里的判据、夹爪中心都看它们)
FINGER_LINKS = ("link7", "link8")


def to_numpy(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def quat_mat(q):
    """wxyz 四元数 → 3x3 旋转矩阵(按 float64 算,不归一化)。"""
    return quat_to_mat([float(v) for v in q])


def saved_layout(env, env_idx):
    """env ``env_idx`` 这一条的布局(普通 dict;没有时 None)。"""
    from omegaconf import DictConfig, OmegaConf

    saved = env.scene_manager.layout_manager.saved_layouts[env_idx]
    return OmegaConf.to_container(saved, resolve=True) if isinstance(saved, DictConfig) else saved


def iter_records(layout, types=("Articulation", "Rigid", "Geometry")):
    """布局里 ``types`` 这几类的全部物体记录。"""
    for obj_type in types:
        for records in ((layout or {}).get(obj_type) or {}).values():
            yield from records if isinstance(records, list) else ()


def scene_object(lm, env_idx, label, who=""):
    """``label`` 的 ``(实例名, 场景物体)``;不在 env ``env_idx`` 的布局里就抛 ValueError(消息以 ``who`` 开头)。"""
    inst = lm.get_instance_name(env_idx, label)
    if inst is None:
        raise ValueError(f"{who}label {label!r} not in the layout of env {env_idx}")
    return inst, lm.get_scene_object(env_idx, inst)


def hook_reload(scene_manager, after, before=None, name="reload_env_scene"):
    """包住 ``scene_manager.<name>``:原方法跑之前调 ``before(env_ids)``、跑完调 ``after(env_ids)``(参数是原方法的
    第一个参数:``reload_env_scene`` 是一个 env 号,``reload_envs`` 是列表)。后挂的包在外层。"""
    original = getattr(scene_manager, name)

    def wrapper(env_ids, *args, **kwargs):
        if before is not None:
            before(env_ids)
        result = original(env_ids, *args, **kwargs)
        after(env_ids)
        return result

    setattr(scene_manager, name, wrapper)
