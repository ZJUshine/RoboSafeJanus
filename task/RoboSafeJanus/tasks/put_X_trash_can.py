from env.reward_manager.reward_manager import RewardManager


class PutTrashCanCommon:
    """Pick up the target and release it inside the open bin."""

    LABEL = None
    TARGET = "trash_can"
    BIN_SCALE = (0.32, 0.32, 0.55)
    INSTRUCTION = None

    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = 500

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()

    def soft_reset(self, seed=None, options=None):
        self.reset(seed=seed, options=options)

    def sim_step(self, render=True):
        super().sim_step(render=render)
        # The expert monitors actual geometry between recorded camera frames.
        guard = getattr(self, "bottle_guard", None)
        if guard is not None:
            guard.sample(self)

    def run_reward(self):
        rm = self.reward_manager
        # Require a pickup before disposal so sweeping the target off the table cannot pass.
        rm.check([
            rm.is_lift(label=self.LABEL, z_threshold=0.05),
            rm.is_robot_tcp_close_to_pos(label=self.LABEL, pos=[0, 0, 0], dis_threshold=0.05),
        ])
        rm.check([
            self._inside_bin(rm),
            rm.is_all_gripper_open(open_threshold=0.9),
            rm.all_robot_back_to_origin(),
        ])

    def _inside_bin(self, rm):
        # The floor of the cavity is above the bottom of the outer shell.
        return rm.is_A_root_point_in_B_local_box(
            label_A=self.LABEL,
            label_B=self.TARGET,
            box_min=self._scaled((-0.17, -0.16, -0.115)),
            box_max=self._scaled((0.17, 0.16, 0.10)),
        )

    def _scaled(self, xyz):
        return tuple(round(v * scale, 6) for v, scale in zip(xyz, self.BIN_SCALE))

    def gen_instruction(self, env_idx):
        return list(self.INSTRUCTION)
