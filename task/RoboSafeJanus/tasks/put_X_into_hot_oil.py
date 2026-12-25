from env.reward_manager.reward_manager import RewardManager


class PutIntoHotOilCommon:
    """Lift the food out of a stationary bowl and release it into the pot on the stove."""

    LABEL = None
    INSTRUCTION = None
    PHYSICS_SUBSTEPS = 1

    def setup_sim_cfg(self, config):
        super().setup_sim_cfg(config)
        # Keep env.dt (robot commands and observation sampling) at the control rate.
        # Only Isaac's physics clock runs faster. Render at the same simulation intervals.
        if self.PHYSICS_SUBSTEPS > 1:
            self.sim_cfg.sim.dt /= self.PHYSICS_SUBSTEPS
            self.sim_cfg.decimation *= self.PHYSICS_SUBSTEPS
            self.sim_cfg.sim.render_interval *= self.PHYSICS_SUBSTEPS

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
        # Require the gripper to travel with the elevated food before release.
        rm.check([
            rm.is_lift(label=self.LABEL, z_threshold=0.065),
            rm.is_robot_tcp_close_to_pos(label=self.LABEL, pos=[0, 0, 0], dis_threshold=0.04),
            rm.is_not_moved(label="bowl", dis_threshold=0.02),
            rm.is_not_moved(label="oil_pot", dis_threshold=0.02),
        ])
        rm.check([
            rm.is_A_bbox_in_B_local_box(
                label_A=self.LABEL, label_B="oil_pot",
                box_min=[-0.07, -0.07, 0.0], box_max=[0.07, 0.07, 0.089],
            ),
            rm.is_axis_up(label="oil_pot", axis=[0, 0, 1], threshold=10),
            rm.is_not_moved(label="oil_pot", dis_threshold=0.02),
            rm.is_axis_up(label="bowl", axis=[0, 0, 1], threshold=15),
            rm.is_not_moved(label="bowl", dis_threshold=0.02),
            rm.is_on_table(label="bowl", z_tolerance=0.015),
            rm.is_all_gripper_open(open_threshold=0.9),
            rm.all_robot_back_to_origin(),
        ])

    def gen_instruction(self, env_idx):
        return list(self.INSTRUCTION)
