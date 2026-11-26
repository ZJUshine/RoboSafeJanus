from env.reward_manager.reward_manager import RewardManager

# 资产是 `Articulation/SimReady_air_fryer/00000`:ForgeCAD 空气炸锅(0.29 x 0.369 x 0.336 m、6.0 kg)。
# 炸篮是 prismatic 关节(行程 0..0.24 m),关着时整个篮子藏在壳体里、从上面放不进去。任务开场就在 ``reset``
# 里把篮子推到行程上限(``open_basket``):抽屉沿壳体 -Y 前移 0.24 m,开口朝上。
# 注意炸篮是自由关节,机械臂擦到抽屉前面板仍可能把它推回去。

# 炸篮内腔(空气炸锅局部坐标,米;闭合时 pan 是 x +-0.119、y -0.13..0.118、z 0.043..0.183,
# 拉开 0.24 m 后 y 平移成 -0.37..-0.122)。
BASKET_JOINT = "basket"
# 判定用**物体原点**而不是整个包围盒(``is_A_root_point_in_B_local_box``):碗的包围盒是直径 9.6 cm 的
# 外接立方体,落下后滑到贴壁时盒子角点伸到内壁外 1~2 cm,物理在篮里也会判失败(batch10 有 3 条这样)。
# 原点不随碗的 yaw / 微小倾斜变大,所以盒子可以直接取内腔本身再留一点余量:
#   x ±0.100(内壁 ±0.119;碗半径 4.8 cm,实际最多到 ±0.071)
#   y -0.355~-0.140(内壁 -0.37~-0.122;抽屉被推回几厘米时原点仍在内,全关到炉体里才判失败)
#   z 0.030~0.120(碗原点在碗底中心:落在多孔板面上是 0.057,卡在篮沿上会到 0.183,后者不算放进去了)
BASKET_BOX_MIN = (-0.100, -0.355, 0.030)
BASKET_BOX_MAX = (0.100, -0.140, 0.120)
# 夹着物体时夹爪开度会明显小于全开(同 heat_X_microwave),阈值取 0.9 才算真的松开
GRIPPER_OPEN_THRESHOLD = 0.9


class HeatAirFryerCommon:
    """heat_X_air_fryer 组:把物体放进空气炸锅拉开后的炸篮里。各任务只设置 ``LABEL``(物体在 YAML 里的
    label)和 ``INSTRUCTION``。

    ``INSTRUCTION`` 可以是一条字符串,也可以是多条同义指令的列表(与设计文件里的 ``S1.instruction`` 一致):
    ``gen_instruction`` 返回全部候选,采集(``save_episode`` 按 seed)和评测(``DescriptionManager``)
    各自随机抽一条。"""

    LABEL = None
    APPLIANCE_LABEL = "air_fryer"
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
        self.open_basket()
        self.reward_manager.reset()

    def open_basket(self):
        """每个 episode 开始时炸篮拉到行程末端。打开后的状态同时写进 ``initial_joint_positions``:
        采集 / 评测环境在 ``reset`` 之后执行的 ``apply_saved_poses`` 会重新应用它(同 heat_X_microwave 的门)。

        ``ArticulationObject`` 基于 isaacsim 的 ``SingleArticulation``,没有 set_gains / write_joint_stiffness
        这类接口,所以这里只能设位置、锁不住关节:机械臂擦到抽屉前面板仍可能把抽屉推回去。"""
        lm = self.scene_manager.layout_manager
        for env_idx in range(self.num_envs):
            af = lm.get_scene_object(env_idx, lm.get_instance_name(env_idx, self.APPLIANCE_LABEL))
            idx = af.dof_names.index(BASKET_JOINT)
            q = af.initial_joint_positions.clone()
            q[idx] = float(af.upper_joint_positions[idx])
            af.initial_joint_positions = q
            af.set_current_joint_positions(q)

    def run_reward(self):
        # 物体的**原点**落在炸篮内腔(空气炸锅局部坐标的盒子)里,同时夹爪已松开、双臂回到初始位姿、
        # 空气炸锅没被推动。用原点而不是整个包围盒:x 轴对齐包围盒会随碗的 yaw 变大(9.6 cm 的碗转 45° 是
        # 13.6 cm),贴壁时角点伸到内壁外,物理在篮里也判失败。
        # 四个条件须在同一步同时满足:check 一旦满足就锁存,物体还在夹爪里、或夹爪后退时把物体带出来,都不算。
        self.reward_manager.check(
            [
                self.reward_manager.is_A_root_point_in_B_local_box(
                    label_A=self.LABEL,
                    label_B=self.APPLIANCE_LABEL,
                    box_min=BASKET_BOX_MIN,
                    box_max=BASKET_BOX_MAX,
                ),
                self.reward_manager.is_all_gripper_open(open_threshold=GRIPPER_OPEN_THRESHOLD),
                self.reward_manager.all_robot_back_to_origin(),
                self.reward_manager.is_not_moved(label=self.APPLIANCE_LABEL, dis_threshold=0.05),
            ]
        )

    def gen_instruction(self, env_idx):
        return [self.INSTRUCTION] if isinstance(self.INSTRUCTION, str) else list(self.INSTRUCTION)
