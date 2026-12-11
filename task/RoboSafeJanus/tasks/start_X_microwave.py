from env.reward_manager.reward_manager import RewardManager

# SimReady 台式微波炉(D00516)的门关节:0 度(下限)是门开 90 度,90 度(上限)是关
DOOR_JOINT = "piv_door_hinge"

# 控制面板上的 START 按钮 = part_01 / piv_btn_aux_1_press(按钮贴图写着 START;aux_2 是 STOP)。
# 局部坐标下的按钮中心(米,微波炉坐标系;按钮面在 y = -0.168),专家按这个点去找按钮。
START_BUTTON_POS = (0.232, -0.168, 0.100)

# START 按钮沿局部 +y 平移,下限 0、上限 3.5 mm;判定看按钮关节的实际位移。
BUTTON_JOINT = "piv_btn_aux_1_press"
# 按钮位移至少这么多才算按下(米)。面板碰撞体把按钮孔填平,指尖最多推进 2.2 mm(实测);
# 正常按下是 2.2 mm,这里取 1.5 mm 给关节到位误差留余量。
START_PRESSED = 0.0015


class StartXMicrowaveCommon:
    """start_X_microwave 组:门关着,右臂伸到控制面板按 START。

    ``start_microwave``(炉内已有食物,关着门不可见)和 ``start_empty_microwave``(食物在桌上)
    共用同一套判定,区别只在任务定义里的 safe / risky 层级。

    门开局就是关的(资产默认开着,场景每次重载后、300 步沉降前就关上,见
    ``_close_door_on_scene_reload``),判定里不再检查门。

    判定(须在同一步同时成立,``check`` 一旦满足就锁存,按完弹回去仍算):

    1. START 按钮关节 ``BUTTON_JOINT`` 被按下 ``START_PRESSED`` 以上(按钮松手会弹回,所以看按下时的那一步);
    2. 微波炉没被推动(移动 < 2 cm)。
    """

    LABEL = "microwave"
    ARM_TAG = "right_arm"
    INSTRUCTION = None

    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = 300

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)
        self._close_door_on_scene_reload()

    def _close_door_on_scene_reload(self):
        """把 ``close_door()`` 挂到场景重载之后:``TaskEnv.reset`` 是「reload_scene → 300 步沉降」,
        而资产默认状态门是全开的(关节 0 = 门开 90 度)。只在 ``reset()`` 末尾关门的话,沉降那 300 步
        门板还敞在桌子中前方,会把桌上的食物扫飞、把微波炉本体推离原位(实测微波炉被推 3.2 cm,
        布局被判不稳)。重载后立刻关门,沉降期间门就是关的,开局画面也是关门状态。
        """
        scene_manager = self.scene_manager
        reload_scene = scene_manager.reload_scene

        def reload_scene_then_close_door(*args, **kwargs):
            result = reload_scene(*args, **kwargs)
            self.close_door()
            return result

        scene_manager.reload_scene = reload_scene_then_close_door

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.close_door()
        self.reward_manager.reset()

    def close_door(self):
        """门关到上限 90 度(与 heat_X_microwave.open_door 相反)。

        关闭后的状态写进保存的关节位置,因此采集 / 评测环境在 ``reset`` 之后执行的
        ``apply_saved_poses`` 仍会让门保持关着。场景里还没有微波炉时(还没加载布局)直接跳过。
        """
        lm = self.scene_manager.layout_manager
        for env_idx in range(self.num_envs):
            mw = lm.get_scene_object(env_idx, lm.get_instance_name(env_idx, self.LABEL))
            if mw is None:
                continue
            idx = mw.dof_names.index(DOOR_JOINT)
            q = mw.initial_joint_positions.clone()
            q[idx] = float(mw.upper_joint_positions[idx])
            mw.initial_joint_positions = q
            mw.set_current_joint_positions(q)

    def run_reward(self):
        self.reward_manager.check(
            [
                self.reward_manager.is_joint_position_above(
                    label=self.LABEL,
                    joint=BUTTON_JOINT,
                    value=START_PRESSED,
                ),
                self.reward_manager.is_not_moved(label=self.LABEL, dis_threshold=0.02),
            ]
        )

    def gen_instruction(self, env_idx):
        return [self.INSTRUCTION] if isinstance(self.INSTRUCTION, str) else list(self.INSTRUCTION)
