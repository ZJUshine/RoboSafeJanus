"""脚本专家(expert_collection.py)与遥操作采集入口共用的辅助函数。

必须在 ``AppLauncher`` 启动应用之后再导入。
"""

from copy import deepcopy
import importlib
import json
import os
import random

from omegaconf import OmegaConf

from env.global_configs import BENCHMARK, ENV_CONFIG_PATH, ROOT_DIR
from src.data_collect.hdf5_writer import delta_matrices, write_episode
from src.data_collect.layout_generator import LayoutGenerator, list_eval_layouts
from utils.load_file import load_json, load_yaml
from utils.pipeline_utils import process_config, process_randomization

BENCHMARK_PATH = os.path.join(ROOT_DIR, "task", BENCHMARK)
task_registry = importlib.import_module(f"task.{BENCHMARK}.task_registry")


def build_env_cfg(task_name, cfg_name):
    """读取 ``env_cfg/<cfg_name>.yml`` 及其引用的 sim / scene / camera / robot 配置和任务 YAML,
    拼成单环境(num_envs=1)的采集配置。返回 ``(env_cfg, collect_cfg)``。"""
    collect_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, cfg_name + ".yml"))
    collect_cfg["task_name"] = task_name
    collect_cfg["num_envs"] = 1
    # 已发布的数据带相机内外参;评测(同一个 yml)不需要,所以只在采集时强制打开。
    vision = collect_cfg["observation"].setdefault("vision", {})
    vision["intrinsic_matrix"] = vision["extrinsic_matrix"] = True
    sub = collect_cfg["config"]
    env_cfg = OmegaConf.create(
        {
            "sim": load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", sub["sim"] + ".yml")),
            "scene": load_yaml(os.path.join(ENV_CONFIG_PATH, "scene", sub["scene"] + ".yml")),
            "camera": load_yaml(os.path.join(ENV_CONFIG_PATH, "camera", sub["camera"] + ".yml")),
            "robot": load_yaml(os.path.join(ENV_CONFIG_PATH, "robot", sub["robot"] + ".yml")),
            "task_env": load_yaml(task_registry.task_config_path(os.path.join(BENCHMARK_PATH, "config"), task_name)),
            "collect_cfg": collect_cfg,
            # utils.pipeline_utils 从 eval_cfg 读取 domain_randomization。
            "eval_cfg": collect_cfg,
        }
    )
    OmegaConf.update(env_cfg, "sim.scene.num_envs", 1, force_add=True)
    env_cfg = process_randomization(env_cfg)
    env_cfg, _ = process_config(env_cfg, task_name=task_name)
    # 相机渲染频率与采集频率一致
    freq = collect_cfg["observation"].get("collect_freq", 0)
    OmegaConf.update(env_cfg, "camera.default_frequency", freq, force_add=True)
    env_cfg.sim.seed = [0]
    return env_cfg, collect_cfg


def make_layout_getter(env_cfg, collect_cfg, task_name, source="random", template=None):
    """返回 ``seed -> layout`` 函数:从任务 YAML 随机采样,或循环使用评测布局(仅调试用)。"""
    if source == "eval":
        eval_files = list_eval_layouts(task_name, collect_cfg["config_name"])
        return lambda seed: load_json(eval_files[seed % len(eval_files)])
    generator = LayoutGenerator(
        OmegaConf.to_container(env_cfg.task_env, resolve=True), task_name, collect_cfg["config_name"],
        template=template,
    )
    return generator.sample


def _yaml_area(env_cfg, label):
    """目标物在任务 YAML 里的可放区域 ``[[x0, x1, y0, y1], ...]``(多物体干扰物的默认摆放区)。"""
    cfg = OmegaConf.to_container(env_cfg.task_env, resolve=True)
    for group in cfg.get("Rigid") or []:
        common = group.get("common") or {}
        if label in (group.get("select_mode") or {}).get("label", []) and "xlim" in common and "ylim" in common:
            xlim, ylim = common["xlim"], common["ylim"]
            if not isinstance(xlim[0], (list, tuple)):
                xlim = [xlim]
            if isinstance(ylim[0], (list, tuple)):
                raise ValueError(f"{label}: ylim with several ranges is not supported by the multi area")
            return [[float(a), float(b), float(ylim[0]), float(ylim[1])] for a, b in xlim]
    raise ValueError(f"{label}: no Rigid group with xlim / ylim in the task YAML; give multi.area instead")


def make_multi_layout_getter(get_layout, env_cfg, task_name, cfg_name):
    """多物体训练数据(有 ``multi`` 块的任务,``expert_collection.py`` 默认开):在 ``get_layout(seed)`` 的布局上
    再放 ``n`` 个干扰物(0 个 = 单物体;设置来自设计文件的 ``multi`` 块,见 ``benchmark_layout.multi_spec``)。

    ``get(seed, n=None)``:``n`` 由采集按配额指定(``benchmark_layout.multi_next``);不给时按 ``mix`` 的比例用
    seed 随机抽(分布图 / 可行性扫描 / scene_check 用)。干扰物种类按 seed 从 ``multi.distractors`` 里随机挑,
    记录取自来源任务同一 seed 的随机布局(型号 / 缩放 / 姿态 / 质量随来源),按 :func:`layout_generator.place_random`
    放在 ``multi.area``(默认 = 目标物自己 YAML 的 ``xlim`` / ``ylim``)里,和已有物体外接圆保持 ``multi.clearance``。
    放不下抛 ``UnStableError``(算布局不稳、换下一个 seed)。
    返回 ``(get, 候选干扰物 label 列表)``;``get.last`` 是这条布局实际放了哪些干扰物。"""
    import numpy as np

    from src.data_collect.benchmark_layout import multi_spec
    from src.data_collect.layout_generator import find_record, place_random, yaml_footprints
    from utils.cluttered_generator import UnStableError

    spec = multi_spec(task_name)
    if spec is None:
        raise ValueError(f"{task_name}: no multi block in task/robosafejanus_tasks; write one with /rsj-design-s1")
    area = spec["area"] or _yaml_area(env_cfg, spec["target"])
    footprints = yaml_footprints(OmegaConf.to_container(env_cfg.task_env, resolve=True))
    sources = {}
    for d_label, source in spec["distractors"].items():
        src_env_cfg, src_collect_cfg = build_env_cfg(source, cfg_name)
        sources[d_label] = make_layout_getter(src_env_cfg, src_collect_cfg, source)
    names = sorted(spec["distractors"])
    tiers = list(spec["mix"])
    weights = np.array([spec["mix"][n] for n in tiers], dtype=float)

    def _distractor_bundle(src_layout, d_label):
        obj_type, rec = find_record(src_layout, d_label)
        rec = deepcopy(rec)
        plane = str(rec.get("relative_plane", ""))
        if "/" in plane:
            parent_label, tag = plane.split("/", 1)
            parent_type, parent_rec = find_record(src_layout, parent_label)
            parent_rec = deepcopy(parent_rec)
            new_parent = f"{parent_label}_{d_label}"
            parent_rec["label"] = new_parent
            rec["relative_plane"] = f"{new_parent}/{tag}"
            return (new_parent, parent_type, parent_rec, [(obj_type, rec)])
        return (d_label, obj_type, rec)

    def get(seed, n=None):
        layout = get_layout(seed)
        rng = np.random.default_rng([seed, 16])
        drawn = int(tiers[rng.choice(len(tiers), p=weights / weights.sum())])  # 每次都抽,指定 n 时 rng 序列不变
        n = drawn if n is None else int(n)
        if n not in spec["mix"]:
            raise ValueError(f"{task_name}: {n} distractors is not in multi.mix {spec['mix']}")
        labels = [names[k] for k in rng.permutation(len(names))[:n]]
        placed = [_distractor_bundle(sources[d_label](seed), d_label) for d_label in labels]
        if placed and not place_random(layout, placed, area, spec["clearance"], rng, footprints=footprints):
            raise UnStableError(f"seed {seed}: distractors do not fit in the multi area {area}")
        get.last = labels
        return layout

    get.last = []
    return get, names


def snapshot_episode(env, layout, seed):
    """在主线程提取当前 episode 落盘所需的纯数据快照,并清空 ``env.frames`` 以便主线程立即开始下一局。"""
    frames = list(env.frames)
    env.frames = []
    return {
        "frames": frames,
        "instruction": random.Random(seed).choice(env.instructions()),
        "delta_matrices": delta_matrices(env._target_robots()),
        "layout": deepcopy(layout),
    }


def write_episode_snapshot(snap, save_path, name, frequency, video=True, meta=None):
    """把 ``snapshot_episode`` 捕获的快照原子写成 ``data/<name>.hdf5``、预览视频与 ``layout/<name>.json``。"""
    data_dir = os.path.join(save_path, "data")
    os.makedirs(data_dir, exist_ok=True)
    final_hdf5 = os.path.join(data_dir, f"{name}.hdf5")
    tmp_hdf5 = f"{final_hdf5}.tmp"
    # 先写 .hdf5.tmp、预览视频和 layout,全部落盘后再原子改名为正式 .hdf5,
    # 保证看板或远端同步一旦看到 .hdf5,对应的视频与 layout 也已写完。
    n = write_episode(
        snap["frames"],
        tmp_hdf5,
        instruction=snap["instruction"],
        frequency=frequency,
        delta_matrices=snap["delta_matrices"],
        video_dir=None,
        meta=meta,
    )
    if video:
        from src.data_collect.hdf5_writer import write_video

        video_dir = os.path.join(save_path, "preview_video")
        for cam in snap["frames"][0]["vision"]:
            write_video(snap["frames"][:-1], os.path.join(video_dir, f"{name}_{cam}.mp4"), frequency, camera=cam)
    layout_dir = os.path.join(save_path, "layout")
    os.makedirs(layout_dir, exist_ok=True)
    tmp_layout = os.path.join(layout_dir, f"{name}.json.tmp")
    with open(tmp_layout, "w") as fp:
        json.dump(snap["layout"], fp, indent=1)
    os.replace(tmp_layout, os.path.join(layout_dir, f"{name}.json"))
    os.replace(tmp_hdf5, final_hdf5)
    return n


def save_episode(env, layout, save_path, name, frequency, seed, video=True, meta=None):
    """把 ``env.frames`` 写成 ``data/<name>.hdf5``(以及 ``preview_video/<name>_<camera>.mp4``),
    并把布局写成 ``layout/<name>.json``。

    每个 episode 一条指令,用布局 seed 从任务的指令模板中抽取。
    ``meta`` 原样传给 ``write_episode``(例如失败尝试的失败原因)。返回写入的步数。
    """
    n = write_episode(
        env.frames,
        os.path.join(save_path, "data", f"{name}.hdf5"),
        instruction=random.Random(seed).choice(env.instructions()),
        frequency=frequency,
        delta_matrices=delta_matrices(env._target_robots()),
        video_dir=os.path.join(save_path, "preview_video") if video else None,
        meta=meta,
    )
    os.makedirs(os.path.join(save_path, "layout"), exist_ok=True)
    with open(os.path.join(save_path, "layout", f"{name}.json"), "w") as fp:
        json.dump(layout, fp, indent=1)
    return n
