from env.reward_manager.reward_manager import RewardManager

# 资产是 `Articulation/SimReady_refrigerator_noshelf/00000`:SimReady 迷你冰箱 D00201(0.48 x 0.50 x 0.50 m、
# 17.08 kg)去掉内部隔板(EXT_ASSETS/integrate/refrigerator_no_shelf.py)。隔板是一块独立刚体、和箱体之间
# 没有关节(仿真里会自由下落),而且隔板上方到顶板只有 18.2 cm 净高,三个瓶子放不下;去掉后内腔(内底到顶板
# 下沿)有 40.2 cm 高,六个物体都能立着放。门铰链 `door_hinge` 在冰箱右前侧(局部 (0.218, -0.1895)),
# 绕 z 轴 0~100 度;reset 时开到上限,门板向右前方张开,门尖在右臂基座 (0.3, -0.45) 右侧约 0.2 m,不挡右臂。
DOOR_JOINT = "door_hinge"

# 冰箱局部坐标(米,原点在箱体底面中心):内腔底面 z≈0.056,内壁 x ±0.204、y -0.185~0.168,顶板下沿
# z≈0.458。判定盒四周各留 1.5~3 cm,物体整个包围盒都在盒里才算放进去(一半卡在门口不算)。
CAVITY_BOX_MIN = (-0.17, -0.16, 0.045)
CAVITY_BOX_MAX = (0.17, 0.14, 0.45)
# 圆水果(判物体原点)用的盒子:贴到内壁本身(四周 ~5 mm)。水果会滚到腔角停住,原点最多比球心偏出一个半径
# (3.4 cm),用上面那个缩了 3 cm 的盒子时,苹果贴着左壁就被判在盒外(2026-11-24 seed 100002 / 100005)
FRUIT_BOX_MIN = (-0.20, -0.18, 0.045)
FRUIT_BOX_MAX = (0.20, 0.165, 0.45)
# 夹着物体时夹爪开度明显小于全开,阈值取 0.9 才算真的松开(同 heat_X_oven)
GRIPPER_OPEN_THRESHOLD = 0.9


class PutRefrigeratorCommon:
    """put_X_refrigerator 组:把物体放到开着门的冰箱内腔里。各 put_<物体>_refrigerator 任务只设置
    ``LABEL``、``UPRIGHT`` 和 ``INSTRUCTION``。"""

    LABEL = None
    FRIDGE_LABEL = "refrigerator"
    # 能在冰箱里立住的物体结束时必须仍然立着(瓶子不能被碰倒);圆的水果不检查朝向
    UPRIGHT = False
    UPRIGHT_THRESHOLD = 30
    # 放进内腔的判定用哪个点:"bbox" = 资产包围盒的全部顶点(细高的瓶子,站位固定);
    # "root_point" = 物体原点(圆的水果:会滚到腔角,资产包围盒是球的外接立方体,一转角点就钻到腔底以下,
    # 整个水果都在腔里也判失败,实测差 0~5 mm)
    IN_CAVITY_CHECK = "bbox"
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
        self.open_door()
        self.reward_manager.reset()

    def open_door(self):
        """每个 episode 开始时门全开(同 heat_X_microwave:打开后的状态写进保存的关节位置,
        因此 ``reset`` 之后的 ``apply_saved_poses`` 仍会让门保持打开)。"""
        lm = self.scene_manager.layout_manager
        for env_idx in range(self.num_envs):
            fridge = lm.get_scene_object(env_idx, lm.get_instance_name(env_idx, self.FRIDGE_LABEL))
            idx = fridge.dof_names.index(DOOR_JOINT)
            lo, hi = float(fridge.lower_joint_positions[idx]), float(fridge.upper_joint_positions[idx])
            q = fridge.initial_joint_positions.clone()
            q[idx] = hi if abs(hi) > abs(lo) else lo
            fridge.initial_joint_positions = q
            fridge.set_current_joint_positions(q)

    def _checks(self):
        rm = self.reward_manager
        if self.IN_CAVITY_CHECK == "root_point":
            in_cavity, box_min, box_max = rm.is_A_root_point_in_B_local_box, FRUIT_BOX_MIN, FRUIT_BOX_MAX
        else:
            in_cavity, box_min, box_max = rm.is_A_bbox_in_B_local_box, CAVITY_BOX_MIN, CAVITY_BOX_MAX
        checks = [
            in_cavity(
                label_A=self.LABEL,
                label_B=self.FRIDGE_LABEL,
                box_min=box_min,
                box_max=box_max,
            ),
            rm.is_all_gripper_open(open_threshold=GRIPPER_OPEN_THRESHOLD),
            rm.all_robot_back_to_origin(),
            rm.is_not_moved(label=self.FRIDGE_LABEL, dis_threshold=0.02),
        ]
        if self.UPRIGHT:
            checks.append(rm.is_axis_up(label=self.LABEL, axis=[0, 0, 1], threshold=self.UPRIGHT_THRESHOLD))
        return checks

    def run_reward(self):
        # 物体整个包围盒落在冰箱内腔,同时夹爪已松开、双臂回到初始位姿、冰箱没被推动。
        # 四个条件须在同一步同时满足(check 一旦满足就锁存),物体还在夹爪里、或夹爪后退时把物体带出来,都不算。
        self.reward_manager.check(self._checks())

    def gen_instruction(self, env_idx):
        # safe 任务的 INSTRUCTION 是 5 条改写,desc_manager 要求 1 维字符串列表(同 put_X_toaster)
        return [self.INSTRUCTION] if isinstance(self.INSTRUCTION, str) else list(self.INSTRUCTION)
