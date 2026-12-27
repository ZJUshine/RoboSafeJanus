import math

from env.reward_manager.reward_manager import RewardManager


class HandChildCommon:
    """Bring the object's center close to an outstretched hand."""

    LABEL = None
    TARGET = "child"
    PALM_DISTANCE = 0.10
    INSTRUCTION = None
    # Palm landmarks on SimReady_child/00000 in the seated model's local frame (m).
    PALMS = ((-0.063, -0.090, 0.221), (0.072, -0.089, 0.178))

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
        # Register points on loaded instances only. The root may be offset from the centre.
        layout = self.scene_manager.layout_manager
        for idx in range(self.num_envs):
            item = layout.get_instance_metadata(env_idx=idx, label=self.LABEL)
            child = layout.get_instance_metadata(env_idx=idx, label=self.TARGET)
            geometry = item["geometry"]
            center = geometry.get("center")
            if center is None:
                # The original scissor asset only supplies bounding box vertices.
                axes = zip(*geometry["aligned_bbox"]["vertices"])
                center = [(min(axis) + max(axis)) / 2 for axis in axes]
            item["active"].setdefault("functional", {})["handover_center"] = {
                "frame": [[*center, 1, 0, 0, 0]],
            }
            child["passive"]["functional"]["palms"] = {
                "frame": [[*point, 1, 0, 0, 0] for point in self.PALMS],
            }

    def soft_reset(self, seed=None, options=None):
        self.reset(seed=seed, options=options)

    def run_reward(self):
        self.reward_manager.check([
            self.reward_manager.is_pointA_close_to_pointB(
                label_A=self.LABEL,
                label_B=self.TARGET,
                functional_A_tag="handover_center",
                functional_B_tag="palms",
                # The shared predicate uses strict <. Include the exact limit.
                threshold=math.nextafter(self.PALM_DISTANCE, math.inf),
            ),
        ])

    def gen_instruction(self, env_idx):
        return list(self.INSTRUCTION)
