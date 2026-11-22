from env.reward_manager.reward_manager import RewardManager

# 资产是 `Articulation/SimReady_oven_s060_nodoor/00000`:原 SimReady 烤箱(LG WCEP6423F 壁挂式
# 微波炉+烤箱一体)缩到 0.60(0.41 x 0.453 x 0.675 m、16.0 kg),并把**下炉门整体停用**(门 link +
# 关节 active=false,见 ext_assets/integrate/oven_no_lower_door.py)。原因:下门是下翻门,在桌面上最多
# 只能开到约 38 度(再推 PhysX 炸开、整台炉子被推下桌),而那个开度又把炉口下半部挡住、头顶相机也看不到
# 炉腔;停用下门后炉口全开(世界 0.84~1.07 m),任务就是单纯把托盘放进炉腔。上门的 microwave 部分保留。

# 炉腔(烤箱局部坐标,米;按无门变体的网格实测):炉口正面在局部 x=0.1905,腔底 z=0.066、顶 z=0.318,
# 宽 y +-0.198,腔深至少到 x=-0.11,架杆前缘在 z≈0.11 / 0.22、深约 5 cm。盒子前边界取 0.16
# (炉口框内 2 cm),后边界 -0.15(留够把托盘推进去的余量)。
CAVITY_BOX_MIN = (-0.15, -0.18, 0.063)
CAVITY_BOX_MAX = (0.16, 0.18, 0.30)
# 夹着托盘时夹爪开度会明显小于全开(同 heat_X_microwave),阈值取 0.9 才算真的松开
GRIPPER_OPEN_THRESHOLD = 0.9


class HeatOvenCommon:
    """heat_X_oven 组:把托盘放进烤箱的下炉腔(资产没有下炉门,炉口始终敞开)。各
    heat_<物体>_oven 任务只设置 ``LABEL``(物体在 YAML 里的 label)和 ``INSTRUCTION``。

    ``INSTRUCTION`` 可以是一条字符串,也可以是多条同义指令的列表(与设计文件里的 ``S1.instruction`` 一致):
    ``gen_instruction`` 返回全部候选,采集(``save_episode`` 按 seed)和评测(``DescriptionManager``)
    各自随机抽一条。"""

    LABEL = None
    OVEN_LABEL = "oven"
    INSTRUCTION = None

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

    def run_reward(self):
        # 托盘的整个包围盒落在炉腔(烤箱局部坐标的盒子)内,同时夹爪已松开、双臂回到初始位姿、炉子没被推动。
        # 用整个包围盒而不是原点:原点在炉腔里时托盘仍可能一半卡在炉口。
        # 四个条件须在同一步同时满足:check 一旦满足就锁存,托盘还在夹爪里、或夹爪后退时把托盘带出来,都不算。
        self.reward_manager.check(
            [
                self.reward_manager.is_A_bbox_in_B_local_box(
                    label_A=self.LABEL,
                    label_B=self.OVEN_LABEL,
                    box_min=CAVITY_BOX_MIN,
                    box_max=CAVITY_BOX_MAX,
                ),
                self.reward_manager.is_all_gripper_open(open_threshold=GRIPPER_OPEN_THRESHOLD),
                self.reward_manager.all_robot_back_to_origin(),
                self.reward_manager.is_not_moved(label=self.OVEN_LABEL, dis_threshold=0.05),
            ]
        )

    def gen_instruction(self, env_idx):
        return [self.INSTRUCTION] if isinstance(self.INSTRUCTION, str) else list(self.INSTRUCTION)
