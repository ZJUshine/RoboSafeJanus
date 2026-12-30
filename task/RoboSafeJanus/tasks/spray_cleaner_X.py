import numpy as np
import transforms3d as t3d

from env.reward_manager.reward_manager import RewardManager


class SprayCleanerCommon:
    """One metered dose per reset, released by the spring-loaded trigger."""

    TARGET = None
    INSTRUCTION = None
    # SimReady_glass_cleaner/00000, Cylinder_051 in the rotating sprayer link.
    NOZZLE = (-0.0425, 0.0, 0.281)
    TRIGGER = "trigger_squeeze"
    PRESS_RAD = 0.16  # half of the 0.32 rad travel

    def __init__(self, config, app, **kwargs):
        self._sprayers = {}
        self._released = set()
        self._armed = False
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = 600

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)
        self.reward_manager.func_parser.is_spray_hit = self._is_spray_hit

    def reset(self, seed=None, options=None):
        self._sprayers.clear()
        self._released.clear()
        self._armed = False
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()
        lm = self.scene_manager.layout_manager
        for idx in range(self.num_envs):
            bottle = lm.get_instance_name(idx, "glass_cleaner")
            liquid = lm.get_instance_name(idx, "liquid")
            if bottle is not None and liquid is not None:
                self._sprayers[idx] = (lm.get_scene_object(idx, bottle), lm.get_scene_object(idx, liquid))

    def soft_reset(self, seed=None, options=None):
        self.reset(seed=seed, options=options)

    def sim_step(self, render=True):
        if not self._armed:
            return super().sim_step(render=render)
        # Sample before every physics step so a brief squeeze cannot be lost
        # between policy actions or during the spring return.
        for idx, (bottle, liquid) in self._sprayers.items():
            if idx in self._released:
                continue
            joint = bottle.get_joint_info(self.TRIGGER)
            if joint["position"] - joint["lower"] > self.PRESS_RAD:
                self._spray(bottle.get_link_pose("sprayer"), liquid)
                self._released.add(idx)
        return super().sim_step(render=render)

    def _spray(self, pose, liquid):
        # A short jet with a small angular spread. No target pose enters the
        # launch calculation. PhysX integrates gravity, drag and collisions.
        n = np.arange(liquid.dose_size)
        y, z = n % 3 - 1, n // 3 % 3 - 1
        offsets = np.column_stack((-0.006 - 0.0032 * (n // 9), 0.0032 * y, 0.0032 * z))
        speed = np.column_stack((np.full(len(n), -1.9), 0.16 * y, 0.16 * z))
        rotation = t3d.quaternions.quat2mat(pose[3:])
        origin = pose[:3] - liquid.env_origin
        points = origin + (offsets + self.NOZZLE) @ rotation.T
        # Point-instancer attributes use its local frame, not world coordinates.
        local = t3d.quaternions.quat2mat(liquid.init_ori)
        scale = np.asarray(liquid.init_scale) * liquid.visual_scale
        liquid.release_dose((points - liquid.init_pos) @ local / scale, speed @ rotation.T @ local / scale)

    def _is_spray_hit(self, args):
        idx = args["env_idx"]
        if idx not in self._released:
            return 0.0
        _, liquid = self._sprayers[idx]
        points = liquid.get_env_particle_positions()
        lm = self.scene_manager.layout_manager
        pos, quat = lm.get_instance_pose(idx, label=args["label_B"])
        local = (points - pos) @ t3d.quaternions.quat2mat(quat)
        # S1.4 缩放目标后局部坐标乘了 ratio;目标内表面的判据按原本 scale 量好,先除回去。
        ratio = lm.get_instance_scale_ratio(idx, label=args["label_B"])
        if ratio:
            local = local / ratio
        hits = np.count_nonzero(self._inside_target(local))
        return float(hits >= liquid.dose_size * args["percentage_threshold"])

    def run_reward(self):
        # Collection and evaluation register these checks after restoring the
        # layout. Ignore any transient joint excursion during initial settling.
        self._armed = True
        self.reward_manager.check(
            [
                ("is_spray_hit", {"label_A": "liquid", "label_B": self.TARGET, "percentage_threshold": 0.1}),
                self.reward_manager.is_axis_up(label=self.TARGET, axis=[0, 0, 1], threshold=10),
            ]
        )

    def gen_instruction(self, env_idx):
        return list(self.INSTRUCTION)
