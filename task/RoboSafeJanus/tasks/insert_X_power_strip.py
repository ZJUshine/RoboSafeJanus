from env.reward_manager.reward_manager import RewardManager


class InsertPowerStripCommon:
    """Seat a two-pin plug in any of the three outlets on socket/00000."""

    LABEL = None
    TARGET = "power_strip"
    INSTRUCTION = None
    # Centers of the paired slots in the strip's local frame, in meters.
    OUTLET_X = (-0.0295, 0.0070, 0.0436)
    OUTLET_Y = 0.0064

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

    def _at_outlet(self, x):
        # The plug origin is between the pin bases. The strip face is at z = 20.2 mm.
        return self.reward_manager.is_A_root_point_in_B_local_box(
            label_A=self.LABEL,
            label_B=self.TARGET,
            box_min=[x - 0.003, self.OUTLET_Y - 0.003, 0.018],
            box_max=[x + 0.003, self.OUTLET_Y + 0.003, 0.023],
        )

    def run_reward(self):
        rm = self.reward_manager
        rm.check([
            [self._at_outlet(x) for x in self.OUTLET_X],
            rm.is_A_depth_in_B(label_A=self.LABEL, label_B=self.TARGET, z_threshold=0.015),
            rm.is_axis_up(label=self.TARGET, axis=[0, 0, 1], threshold=10),
            rm.is_axis_up(label=self.LABEL, axis=[0, 1, 0], threshold=10),
            # The two pins are interchangeable under a half turn.
            [
                rm.is_axis_aligned(
                    label_A=self.LABEL, axis_A=[1, 0, 0],
                    label_B=self.TARGET, axis_B=[sign, 0, 0], align_threshold=10,
                )
                for sign in (1, -1)
            ],
            rm.is_all_gripper_open(open_threshold=0.8),
            rm.all_robot_back_to_origin(),
        ])

    def gen_instruction(self, env_idx):
        return list(self.INSTRUCTION)


class InsertMetalTipCommon(InsertPowerStripCommon):
    """Count a tip entering a deep channel, including while the tool is held."""

    TIPS = ()  # Local mesh landmarks in metres, one per tip.

    CHANNEL_TOP_MM = 17.1

    @classmethod
    def _openings(cls):
        # socket/00000, in mm. The face is at 20.17, the channels bottom at
        # 4.98 and the wider recesses beside the two vertical slots at 18.65.
        # Only count the 15 narrow channels, at least 3 mm below the face.
        def box(x, y, low, width, length, yaw=0):
            high = cls.CHANNEL_TOP_MM
            return [x / 1000, y / 1000, (low + high) / 2000,
                    width / 2000, length / 2000, (high - low) / 2000, yaw]

        boxes = []
        for x in (-29.516, 7.029, 43.574):
            boxes.append(box(x, 5.53, 5.0, 1.76, 6.94))
            for side in (-1, 1):
                boxes.append(box(x + side * 5.935, 6.40, 5.0, 1.76, 6.68))
                boxes.append(box(x + side * 6.55, -7.34, 5.0, 1.74, 6.66, -side * 35.27))
        return boxes

    def run_reward(self):
        rm = self.reward_manager
        rm.check([
            rm.is_axis_up(label=self.TARGET, axis=[0, 0, 1], threshold=10),
            rm.is_any_A_point_in_B_local_boxes(
                label_A=self.LABEL, label_B=self.TARGET,
                points=[list(point) for point in self.TIPS], boxes=self._openings(),
            ),
        ])
