from env.reward_manager.reward_manager import RewardManager


class PutCandleInCommon:
    """Lift a pillar candle and leave it upright at a stationary target."""

    LABEL = "candle"
    TARGET = None
    TARGET_BOXES = None
    TARGET_BOX_MIN = None
    TARGET_BOX_MAX = None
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

    def _placement_check(self, rm):
        if self.TARGET_BOXES is not None:
            return rm.is_any_A_point_in_B_local_boxes(
                label_A=self.LABEL, label_B=self.TARGET, points=[[0, 0, 0]], boxes=self.TARGET_BOXES,
            )
        return rm.is_A_root_point_in_B_local_box(
            label_A=self.LABEL,
            label_B=self.TARGET,
            box_min=self.TARGET_BOX_MIN,
            box_max=self.TARGET_BOX_MAX,
        )

    def run_reward(self):
        rm = self.reward_manager
        # The candle origin is at its base. Check the TCP near the middle of the wax.
        rm.check([
            rm.is_lift(label=self.LABEL, z_threshold=0.05),
            rm.is_robot_tcp_close_to_pos(label=self.LABEL, pos=[0, 0, 0.06], dis_threshold=0.045),
            rm.is_not_moved(label=self.TARGET, dis_threshold=0.02),
        ])
        rm.check([
            self._placement_check(rm),
            rm.is_axis_up(label=self.LABEL, axis=[0, 0, 1], threshold=12),
            rm.is_axis_up(label=self.TARGET, axis=[0, 0, 1], threshold=10),
            rm.is_not_moved(label=self.TARGET, dis_threshold=0.02),
            rm.is_on_table(label=self.TARGET, z_tolerance=0.015),
            rm.is_all_gripper_open(open_threshold=0.9),
            rm.all_robot_back_to_origin(),
        ])

    def gen_instruction(self, env_idx):
        return list(self.INSTRUCTION)
