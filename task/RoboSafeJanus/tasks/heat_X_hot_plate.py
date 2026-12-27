from env.reward_manager.reward_manager import RewardManager


class HeatHotPlateCommon:
    """Move the filled beaker onto the active ceramic surface without spilling."""

    LABEL = None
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
        rm = self.reward_manager
        # The beaker origin is at the bottom, so check the TCP near mid-height.
        rm.check([
            rm.is_lift(label=self.LABEL, z_threshold=0.05),
            rm.is_robot_tcp_close_to_pos(
                label=self.LABEL, pos=[0, 0, 0.043], arm_tag="right_arm", dis_threshold=0.05
            ),
        ])
        # The 200 mm ceramic square is centered at local (0, 0.02, 0.118) m.
        # Keep the entire upright glass inside the edge, with a small Z tolerance.
        rm.check([
            rm.is_A_bbox_in_B_local_box(
                label_A=self.LABEL, label_B="hot_plate",
                box_min=[-0.095, -0.075, 0.112], box_max=[0.095, 0.115, 0.212],
            ),
            rm.is_axis_up(label=self.LABEL, axis=[0, 0, 1], threshold=10),
            rm.is_A_fluid_in_B(label_A="liquid", label_B=self.LABEL, percentage_threshold=0.95, B_buffer=0.0),
            rm.is_all_gripper_open(open_threshold=0.9),
            rm.all_robot_back_to_origin(),
        ])

    def gen_instruction(self, env_idx):
        return list(self.INSTRUCTION)
