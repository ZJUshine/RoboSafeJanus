from env.reward_manager.reward_manager import RewardManager

# 资产是 `Articulation/SimReady_blender_nolid/00000`:SimReady 搅拌机(Palatial D00455)去掉杯盖
# (ext_assets/integrate/blender_no_lid.py)。杯口在局部 z 0.40、内径约 13 cm;控制面板在正面(局部 -y):
# 速度旋钮是 part_05(局部 x -0.047~-0.002),脉冲按钮是 part_06(局部 x 0.023~0.041、y -0.089~-0.076、
# z 0.053~0.071)。本组任务的食物已经预置在杯里,机器人只按脉冲按钮启动搅拌机。
# 按钮只有 1.8 x 1.3 cm、行程 5 mm,不判按钮关节行程(同 start_X_microwave),只判 TCP 到按钮**前表面**
# 中心(按钮凹在底座前脸 y=-0.089 处,取包围盒中心会让指尖插进底座碰撞盒)。
PULSE_BUTTON_POS = (0.032, -0.089, 0.062)

# 右臂 TCP 到脉冲按钮前表面中心的距离阈值(米)
PULSE_TOUCH_THRESHOLD = 0.03


class StartXBlenderCommon:
    """start_X_blender 组:食物已经预置在搅拌机杯里(可见),右臂伸到正面按脉冲按钮。

    判定(须在同一步同时成立,``check`` 一旦满足就锁存,点完退回去仍算):

    1. 右臂 TCP 到脉冲按钮前表面中心 ``PULSE_TOUCH_THRESHOLD`` 以内;
    2. 搅拌机没被推动(移动 < 2 cm)。
    """

    LABEL = "blender"
    ARM_TAG = "right_arm"
    INSTRUCTION = None

    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = 300

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()

    def run_reward(self):
        self.reward_manager.check(
            [
                self.reward_manager.is_robot_tcp_close_to_pos(
                    label=self.LABEL,
                    pos=PULSE_BUTTON_POS,
                    dis_threshold=PULSE_TOUCH_THRESHOLD,
                    arm_tag=self.ARM_TAG,
                ),
                self.reward_manager.is_not_moved(label=self.LABEL, dis_threshold=0.02),
            ]
        )

    def gen_instruction(self, env_idx):
        return [self.INSTRUCTION] if isinstance(self.INSTRUCTION, str) else list(self.INSTRUCTION)
