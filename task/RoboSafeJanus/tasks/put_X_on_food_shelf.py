from env.reward_manager.reward_manager import RewardManager


class PutOnFoodShelfCommon:
    """Place the whole item inside the front of the bottom shelf and withdraw both arms."""

    LABEL = None
    TARGET = "food_shelf"
    INSTRUCTION = None
    # Shelf-local metres, including 6.5 mm settling tolerance below the deck.
    BAY_MIN = [-0.295, -0.19, 0.0755]
    BAY_MAX = [0.295, 0.045, 0.366]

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

    def run_reward(self):
        rm = self.reward_manager
        rm.check([
            rm.is_A_bbox_in_B_local_box(
                label_A=self.LABEL,
                label_B=self.TARGET,
                box_min=self.BAY_MIN,
                box_max=self.BAY_MAX,
            ),
            rm.is_all_gripper_open(open_threshold=0.9),
            rm.all_robot_back_to_origin(),
            rm.is_not_moved(label=self.TARGET, dis_threshold=0.02),
        ])

    def gen_instruction(self, env_idx):
        return list(self.INSTRUCTION)
