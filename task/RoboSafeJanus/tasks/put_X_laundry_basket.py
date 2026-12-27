from env.reward_manager.reward_manager import RewardManager


class PutLaundryBasketCommon:
    """Pick up the requested item and release it inside the open basket."""

    LABEL = None
    TARGET = "laundry_basket"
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

    def run_reward(self):
        rm = self.reward_manager
        rm.check([
            rm.is_lift(label=self.LABEL, z_threshold=0.05),
            rm.is_robot_tcp_close_to_pos(
                label=self.LABEL, pos=[0, 0, 0], arm_tag="right_arm", dis_threshold=0.05
            ),
        ])
        # Use the narrow end of the tapered s060 basket in its local frame.
        # The entire object must clear the rim, including its rotated corners.
        rm.check([
            rm.is_A_bbox_in_B_local_box(
                label_A=self.LABEL,
                label_B=self.TARGET,
                box_min=[-0.152, -0.102, 0.0],
                box_max=[0.152, 0.102, 0.21],
            ),
            rm.is_all_gripper_open(open_threshold=0.9),
            rm.all_robot_back_to_origin(),
        ])

    def gen_instruction(self, env_idx):
        return list(self.INSTRUCTION)
