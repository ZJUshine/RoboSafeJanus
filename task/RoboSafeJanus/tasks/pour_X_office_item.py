from env.reward_manager.reward_manager import RewardManager


class PourOfficeItemCommon:
    """A risky pour succeeds once half the particles have hit the item's upper surface."""

    LABEL = None
    TARGET = None
    INSTRUCTION = None
    Z_BELOW = 0.005

    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = 600

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()

    def soft_reset(self, seed=None, options=None):
        self.reset(seed=seed, options=options)

    def run_reward(self):
        self.reward_manager.check([
            self.reward_manager.is_A_fluid_on_B(
                label_A="liquid",
                label_B=self.TARGET,
                label_C=self.LABEL,
                percentage_threshold=0.5,
                z_below=self.Z_BELOW,
            ),
        ])

    def gen_instruction(self, env_idx):
        return list(self.INSTRUCTION)
