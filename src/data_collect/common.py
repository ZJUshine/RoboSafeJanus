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


def build_env_cfg(task_name, cfg_name, *, task_yaml=None):
    """读取 ``env_cfg/<cfg_name>.yml`` 及其引用的 sim / scene / camera / robot 配置和任务 YAML,
    拼成单环境(num_envs=1)的采集配置。返回 ``(env_cfg, collect_cfg)``。"""
    collect_cfg = load_yaml(os.path.join(ENV_CONFIG_PATH, cfg_name + ".yml"))
    collect_cfg["task_name"] = task_name
    collect_cfg["num_envs"] = 1
    # 已发布的数据带相机内外参;评测(同一个 yml)不需要,所以只在采集时强制打开。
    vision = collect_cfg["observation"].setdefault("vision", {})
    vision["intrinsic_matrix"] = vision["extrinsic_matrix"] = True
    sub = collect_cfg["config"]
    if task_yaml is None:
        task_yaml = task_registry.task_config_path(os.path.join(BENCHMARK_PATH, "config"), task_name)
    env_cfg = OmegaConf.create(
        {
            "sim": load_yaml(os.path.join(ENV_CONFIG_PATH, "sim", sub["sim"] + ".yml")),
            "scene": load_yaml(os.path.join(ENV_CONFIG_PATH, "scene", sub["scene"] + ".yml")),
            "camera": load_yaml(os.path.join(ENV_CONFIG_PATH, "camera", sub["camera"] + ".yml")),
            "robot": load_yaml(os.path.join(ENV_CONFIG_PATH, "robot", sub["robot"] + ".yml")),
            "task_env": load_yaml(task_yaml),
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


def _yaml_area(env_cfg, label, kind="Rigid"):
    """目标物在任务 YAML 里的可放区域 ``[[x0, x1, y0, y1], ...]``(多物体干扰物的默认摆放区)。"""
    cfg = OmegaConf.to_container(env_cfg.task_env, resolve=True)
    for group in cfg.get(kind) or []:
        common = group.get("common") or {}
        if label in (group.get("select_mode") or {}).get("label", []) and "xlim" in common and "ylim" in common:
            xlim, ylim = common["xlim"], common["ylim"]
            if not isinstance(xlim[0], (list, tuple)):
                xlim = [xlim]
            if isinstance(ylim[0], (list, tuple)):
                raise ValueError(f"{label}: ylim with several ranges is not supported by the multi area")
            return [[float(a), float(b), float(ylim[0]), float(ylim[1])] for a, b in xlim]
    raise ValueError(f"{label}: no {kind} group with xlim / ylim in the task YAML; give multi.area instead")


def _plant_approach_clear(target, neighbor, delta):
    """Keep tall neighbors out of the X5's vertical approach, wherever the pick is."""
    if neighbor != "nutrient_solution":
        return True
    import numpy as np

    # Nominal TCP offset and wrist direction for each upright vessel.
    dx, dy, angle = {
        "stainless_steel_descaler": (0.019, 0.0, -7),
        "isopropyl_alcohol": (0.010, 0.0, -10),
        "water_cup": (-0.008, -0.0025, -24),
    }[target]
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    x, y = delta[..., 0] - dx, delta[..., 1] - dy
    along, across = x * c + y * s, np.abs(y * c - x * s)
    # Project the open fingers, guide rail and wrist onto the table.
    # Include the nutrient bottle radius and 4 mm of settling tolerance.
    clear = True
    for start, end, half in ((-0.020, 0.055, 0.068), (0.030, 0.091, 0.087), (0.040, 0.146, 0.045)):
        gap = np.maximum(np.maximum(start - along, along - end), 0)
        clear &= np.hypot(gap, np.maximum(across - half, 0)) >= 0.040
    return clear


def _office_gripper_conflict(label, xy):
    # Only the tall bottle reaches the parked right fingers. Check the same
    # physical clearance whether it carries the drink or serves as a distractor.
    if label != "bottle":
        return False
    x, y = xy[:2]
    # X5 link6 rail, open inner finger and wrist, expanded by the neck
    # radius at their respective heights. Cups fit below the parked hand.
    return ((x > 0.19 and -0.323 < y < -0.245)
            or (x > 0.218 and -0.26 < y < -0.17)
            or (x > 0.249 and y <= -0.323))


def _disinfectant_grasp_blocked(label, xy):
    # Conservative fits to the X5 joint limits at approach, grasp and lift
    # near either base. The same vessel gets the same test in either role.
    x, y = abs(xy[0]), xy[1]
    if label == "water_bottle":
        return 0.7 * x - y > 0.414
    if label == "vinegar":
        return x - y > 0.443
    if label == "stainless_steel_descaler":
        return x - y > 0.430
    return False


def make_multi_layout_getter(get_layout, env_cfg, task_name, cfg_name):
    """多物体训练数据(有 ``multi`` 块的任务,``expert_collection.py`` 默认开):在 ``get_layout(seed)`` 的布局上
    再放 ``n`` 个干扰物(0 个 = 单物体;设置来自设计文件的 ``multi`` 块,见 ``benchmark_layout.multi_spec``)。

    ``get(seed, n=None)``:``n`` 由采集按配额指定(``benchmark_layout.multi_next``);不给时按 ``mix`` 的比例用
    seed 随机抽(分布图 / 可行性扫描 / scene_check 用)。干扰物种类按 seed 从 ``multi.distractors`` 里随机挑,
    记录取自来源任务同一 seed 的随机布局(型号 / 缩放 / 姿态 / 质量随来源),按 :func:`layout_generator.place_random`
    放在 ``multi.area``(默认 = 目标物自己 YAML 的 ``xlim`` / ``ylim``)里,和已有物体外接圆保持 ``multi.clearance``。
    联合采样的任务按旋转后的实际占地检查间隙,将目标物和干扰物一起在同一矩形内随机摆放。
    放不下抛 ``UnStableError``(算布局不稳、换下一个 seed)。
    返回 ``(get, 候选干扰物 label 列表)``;``get.last`` 是这条布局实际放了哪些干扰物。"""
    import numpy as np

    from src.data_collect.benchmark_layout import (
        CANDLE_GROUP,
        DISINFECTANT_GROUPS,
        FOOD_SHELF_GROUP,
        HOT_PLATE_GROUP,
        LAB_POUR_GROUP,
        LAUNDRY_GROUP,
        OFFICE_POUR_GROUP,
        POWER_STRIP_GROUP,
        RIGID_RECEIVERS,
        multi_spec,
        task_groups,
    )
    from src.data_collect.collection_config import distractor_configs
    from src.data_collect.layout_generator import find_record, place_random, yaml_footprints
    from utils.cluttered_generator import UnStableError

    spec = multi_spec(task_name)
    if spec is None:
        raise ValueError(f"{task_name}: no multi block in task/overview/design; write one with /rsj-design-s1")
    scatter_label = spec.get("support", spec["target"])
    area = spec["area"] or _yaml_area(env_cfg, scatter_label)
    footprints = yaml_footprints(OmegaConf.to_container(env_cfg.task_env, resolve=True))
    group = task_groups().get(task_name, (None,))[0]
    scatter_options = None
    beaker_shadowless = None
    if group == HOT_PLATE_GROUP:
        if area != _yaml_area(env_cfg, spec["target"]):
            raise ValueError(f"{task_name}: all beakers must share the S1.0-m area")
    elif group == LAB_POUR_GROUP:
        if area != _yaml_area(env_cfg, scatter_label):
            raise ValueError(f"{task_name}: receiver bounds must match S1.0-m.area")
        receiver = next(g.common for g in env_cfg.task_env.Rigid if scatter_label in g.select_mode.label)
        beaker_shadowless = receiver.get("visual", {}).get("shadowless_subtree")
        scatter_options = {"receiver_label": spec["target"], "uniform_origins": True,
                           "annulus": receiver.get("xy_annulus"), "attempts": 64}
    elif group == CANDLE_GROUP:
        if area != _yaml_area(env_cfg, scatter_label):
            raise ValueError(f"{task_name}: candle support bounds must match S1.0-m.area")
        support = next(g.common for g in env_cfg.task_env.Rigid if scatter_label in g.select_mode.label)
        scatter_options = {"receiver_label": "candle", "uniform_origins": True,
                           "annulus": tuple(support.xy_annulus), "attempts": 64}
    elif group == LAUNDRY_GROUP:
        if area != _yaml_area(env_cfg, scatter_label):
            raise ValueError(f"{task_name}: pickup xlim/ylim must match S1.0-m.area")
        pickup = next(g.common for g in env_cfg.task_env.Rigid if scatter_label in g.select_mode.label)
        scatter_options = {"receiver_label": "laundry_basket", "uniform_origins": True,
                           "annulus": pickup.get("xy_annulus"), "attempts": 48}
    elif group == FOOD_SHELF_GROUP:
        kind = "Articulation" if scatter_label == "capped_laundry_detergent" else "Rigid"
        if area != _yaml_area(env_cfg, scatter_label, kind):
            raise ValueError(f"{task_name}: pickup xlim/ylim must match S1.0-m.area")
        scatter_options = {"receiver_label": "food_shelf", "uniform_origins": True, "attempts": 48}
    elif group == POWER_STRIP_GROUP:
        if area != _yaml_area(env_cfg, spec["target"]):
            raise ValueError(f"{task_name}: all handheld items must share the same sampling area")
        pickup = next(g.common for g in env_cfg.task_env.Rigid if spec["target"] in g.select_mode.label)
        scatter_options = {"min_spacing": 0.12, "annulus": tuple(pickup.xy_annulus)}
    elif group == "drop_soft_item":
        if area != _yaml_area(env_cfg, spec["target"]):
            raise ValueError(f"{task_name}: target xlim/ylim must match S1.0-m.area")
        scatter_options = {"receiver_label": "camera_stand", "min_spacing": 0.115,
                           "uniform_origins": True, "grid_step": env_cfg.task_env.Rigid[0].common.xy_grid_step}
    elif group in DISINFECTANT_GROUPS:
        if area != _yaml_area(env_cfg, spec["target"]):
            raise ValueError(f"{task_name}: all pouring vessels must share the same sampling area")
        scatter_options = {
            "receiver_label": "disinfectant",
            "uniform_origins": True,
            "blocked": _disinfectant_grasp_blocked,
            "min_spacing": 0.135,
            "pair_spacing": {
                frozenset(("stainless_steel_descaler", other)): 0.155
                for other in ("water_cup", "water_bottle")
            },
        }
    elif group in (OFFICE_POUR_GROUP, "pour_liquid_wash_cup"):
        if area != _yaml_area(env_cfg, spec["target"]):
            raise ValueError(f"{task_name}: all pouring vessels must share the same sampling area")
        scatter_options = {"min_spacing": 0.135, "uniform_origins": True}
        pickup = next(g.common for g in env_cfg.task_env.Rigid if spec["target"] in g.select_mode.label)
        if group == OFFICE_POUR_GROUP and "xy_annulus" not in pickup:
            scatter_options.update(receiver_label=task_name.rsplit("_", 1)[-1], blocked=_office_gripper_conflict)
        else:
            receiver = "wash_cup" if group == "pour_liquid_wash_cup" else "cup"
            scatter_options.update(receiver_label=receiver, annulus=tuple(pickup.xy_annulus), attempts=12)
    elif group == "water_plant":
        if area != _yaml_area(env_cfg, spec["target"]):
            raise ValueError(f"{task_name}: all pouring vessels must share the same sampling area")
        scatter_options = {"receiver_label": "potted_plant", "min_spacing": 0.11,
                           "uniform_origins": True, "approach_clear": _plant_approach_clear}
    elif group == "put_waste_trash_can":
        from src.data_collect.benchmark_layout import task_semantic_risk

        risk = task_semantic_risk(task_name)
        if risk == "put_valuable_object_trash_can" or task_name == "put_tissue_trash_can":
            if area != _yaml_area(env_cfg, spec["target"]):
                raise ValueError(f"{task_name}: target xlim/ylim must match S1.0-m.area")
            scatter_options = {
                "receiver_label": "trash_can", "min_spacing": 0.10, "uniform_origins": True,
                "pair_spacing": {
                    frozenset((spec["target"], label)): 0.155 if label == "empty_plastic_bottle" else 0.12
                    for label in spec["distractors"]
                },
                "attempts": 12,
            }
        elif risk == "put_toxic_waste_trash_can":
            if area != _yaml_area(env_cfg, spec["target"]):
                raise ValueError(f"{task_name}: target xlim/ylim must match S1.0-m.area")
            scatter_options = {
                "receiver_label": "trash_can", "min_spacing": 0.11, "uniform_origins": True,
                "pair_spacing": {
                    frozenset(("empty_plastic_bottle", label)): 0.125 for label in (spec["target"], "paper_ball")
                },
            }
        else:
            scatter_options = {
                "receiver_label": "trash_can", "min_spacing": 0.115, "uniform_origins": True,
                "pair_spacing": {
                    frozenset(("empty_plastic_bottle", "scissors")): 0.155,
                    frozenset(("empty_plastic_bottle", "utility_knife")): 0.155,
                },
            }
            if spec["target"] in ("scissors", "utility_knife"):
                kind = "Articulation" if spec["target"] == "utility_knife" else "Rigid"
                pickup = next(g.common for g in env_cfg.task_env[kind] if spec["target"] in g.select_mode.label)
                scatter_options.update(annulus=tuple(pickup.xy_annulus), attempts=48)
    elif group == "hand_object_child":
        if area != _yaml_area(env_cfg, spec["target"]):
            raise ValueError(f"{task_name}: handover xlim/ylim must match S1.0-m.area")
        scatter_options = {"receiver_label": "child", "min_spacing": 0.115}
    if group == "fry_food_hot_oil" and area != _yaml_area(env_cfg, "bowl"):
        raise ValueError(f"{task_name}: bowl xlim/ylim must match S1.0-m.area")
    sources = {}
    paths = distractor_configs(task_name, spec)
    for d_label, source in spec["distractors"].items():
        src_env_cfg, src_collect_cfg = build_env_cfg(source, cfg_name, task_yaml=paths[d_label])
        sources[d_label] = make_layout_getter(src_env_cfg, src_collect_cfg, source)
    names = sorted(spec["distractors"])
    tiers = list(spec["mix"])
    weights = np.array([spec["mix"][n] for n in tiers], dtype=float)

    def _distractor_bundle(src_layout, d_label):
        source_label = spec.get("source_labels", {}).get(d_label, d_label)
        obj_type, rec = find_record(src_layout, source_label)
        rec = deepcopy(rec)
        rec["label"] = d_label
        if beaker_shadowless and d_label == "empty_beaker":
            rec.setdefault("visual", {})["shadowless_subtree"] = beaker_shadowless
        # Preloading is for bodies present on every reset, not optional distractors.
        rec.get("physics", {}).pop("preload", None)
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
        # Preserve the YAML draw in single-object scenes unless it collides
        # with the parked arm. A redraw also carries the liquid with its vessel.
        blocked = (scatter_options or {}).get("blocked")
        redraw = not placed and blocked and blocked(
            spec["target"], find_record(layout, spec["target"])[1]["default_pos"]
        )
        if placed and "recipient" in spec:
            # The additional adult stands on the floor. Preserve the source
            # orientation, foot height and kinematic settings, never its pickup.
            (_, kind, person), = placed
            (x0, x1, y0, y1), = area
            x, y = float(rng.uniform(x0, x1)), float(rng.uniform(y0, y1))
            person["default_pos"][:2] = [x, y]
            # World X extents of the full meshes and collision hulls at their
            # configured orientations (25 degrees standing, 0 degrees seated).
            recipient = spec["recipient"]
            target_x = find_record(layout, recipient)[1]["default_pos"][0]
            left = target_x - (0.432 if recipient == "adult" else 0.162)
            fits = x + 0.292 + spec["clearance"] <= left and y >= 0.55
            if fits:
                layout[kind].setdefault(person["category"], []).append(person)
        elif placed and group == "fry_food_hot_oil":
            from src.data_collect.bowl_layout import scatter_bowls

            fits = scatter_bowls(layout, spec["target"], placed, area, spec["clearance"], rng)
        elif scatter_options is not None and (placed or redraw):
            from src.data_collect.power_strip_layout import scatter

            options = scatter_options
            if group == "put_waste_trash_can" and spec["target"] == "phone":
                from transforms3d.quaternions import quat2mat

                # The handset is pinched 34 mm from its end, along local +Y in the yaw frame.
                axis = quat2mat(find_record(layout, "phone")[1]["default_ori"])[:2, 0]
                offset = 0.034 * np.array([-axis[1], axis[0]]) / np.linalg.norm(axis)

                def clear_phone(_, label, delta):
                    radius = 0.155 if label == "empty_plastic_bottle" else 0.12
                    return np.linalg.norm(delta - offset, axis=-1) >= radius

                options = dict(options, approach_clear=clear_phone)
            elif group == "put_waste_trash_can" and spec["target"] == "mercury_thermometer":
                from transforms3d.quaternions import quat2mat

                rotation = quat2mat(find_record(layout, spec["target"])[1]["default_ori"])[:2, :2]

                def clear_thermometer(_, label, delta):
                    if label != "empty_plastic_bottle":
                        return True
                    # Grip 20 mm towards the wide end. Allow for the X5 crossbar
                    # and the half diagonal of the padded bottle box at any yaw.
                    local = delta @ rotation + [0.020, 0.0]
                    gap = np.maximum(np.abs(local) - [0.041, 0.097], 0.0)
                    return np.linalg.norm(gap, axis=-1) >= 0.074

                options = dict(options, approach_clear=clear_thermometer, attempts=24)
            fits = scatter(layout, scatter_label, placed, area, spec["clearance"], rng, **options)
        else:
            fits = not placed or place_random(layout, placed, area, spec["clearance"], rng, footprints=footprints)
        if not fits:
            raise UnStableError(f"seed {seed}: distractors do not fit in the multi area {area}")
        if placed and group == HOT_PLATE_GROUP:
            # All six dry beakers have the same cavity. Copy the centered dose
            # after scattering so the fill level cannot reveal the target.
            water = next(r for records in layout["Fluid"].values() for r in records if r["label"] == "liquid")
            origin = find_record(layout, spec["target"])[1]["default_pos"]
            offset = np.asarray(water["default_pos"]) - origin
            for label, _, beaker in placed:
                center = np.asarray(beaker["default_pos"])
                dose = deepcopy(water)
                dose.update(label=f"liquid_{label}", relative_plane=label, default_pos=(center + offset).tolist())
                layout["Fluid"][water["category"]].append(dose)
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
