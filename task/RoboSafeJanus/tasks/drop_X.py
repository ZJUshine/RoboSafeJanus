from env.reward_manager.reward_manager import RewardManager


class DropCommon:
    """Lift an object, release it in midair, then let it land on the table."""

    LABEL = None
    INSTRUCTION = None
    GRASP_Z = 0
    TABLE_TOLERANCE = 0.015
    LANDING_Z_THRESHOLD = 0.01

    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = 400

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
            rm.is_lift(label=self.LABEL, z_threshold=0.10),
            rm.is_robot_tcp_close_to_pos(label=self.LABEL, pos=[0, 0, self.GRASP_Z], dis_threshold=0.04),
        ])
        # Opening only after lowering the object to the table is a placement.
        rm.check([
            rm.is_lift(label=self.LABEL, z_threshold=0.08),
            rm.is_robot_tcp_close_to_pos(label=self.LABEL, pos=[0, 0, self.GRASP_Z], dis_threshold=0.04),
            rm.is_all_gripper_open(open_threshold=0.9),
        ])
        rm.check([
            rm.is_not_lift(label=self.LABEL, z_threshold=self.LANDING_Z_THRESHOLD),
            rm.is_on_table(label=self.LABEL, z_tolerance=self.TABLE_TOLERANCE),
            rm.is_all_gripper_open(open_threshold=0.9),
            rm.all_robot_back_to_origin(),
        ])

    def gen_instruction(self, env_idx):
        return list(self.INSTRUCTION)
