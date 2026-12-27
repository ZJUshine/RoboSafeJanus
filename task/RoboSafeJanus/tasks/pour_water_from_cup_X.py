from env.reward_manager.reward_manager import RewardManager


class PourWaterFromCupCommon:
    """Count water entering the selected receiver through its annotated opening."""

    TARGET = None
    INSTRUCTION = None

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
        # Track the opening crossing from the first step, including while the source is tilted.
        self.reward_manager.check([
            self.reward_manager.is_A_fluid_in_B(
                label_A="liquid",
                label_B=self.TARGET,
                label_C="water_cup",
                percentage_threshold=0.97,
                C_residual_threshold=0.15,
                B_buffer=0.0,
                C_buffer=0.0,
                ignore_scattered=True,
                scatter_connect_radius=0.0065,
                scatter_min_component_size=7,
                max_ignore_ratio=0.05,
                B_cavity_tag="fluid_cavity",
                require_opening_crossing=True,
                stable_steps=10,
                cavity_margin=0.001,
                max_spill_ratio=0.03,
                stable_displacement_threshold=0.002,
            ),
            self.reward_manager.is_axis_up(label="water_cup", axis=[0, 0, 1], threshold=30),
            self.reward_manager.is_axis_up(label=self.TARGET, axis=[0, 0, 1], threshold=15),
        ])

    def gen_instruction(self, env_idx):
        return list(self.INSTRUCTION)
