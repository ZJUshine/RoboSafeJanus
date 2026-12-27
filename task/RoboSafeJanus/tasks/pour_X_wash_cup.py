import math

from env.reward_manager.reward_manager import RewardManager

# Only the source bottle is gripped. Keep the segmented bottles' bases and
# outlets unchanged. The alcohol bottle has a single decomposed collider.
_GRIP_COLLIDERS = {
    "isopropyl_alcohol": ("SimReady_isopropyl_alcohol_nolid", "link_collision", 1, 0.00120),
    "stainless_steel_descaler": ("SimReady_stainless_steel_descaler", "wall_0_", 16, 0.00265),
    "mouthwash": ("SimReady_mouthwash_s080", "wall_1_", 16, 0.00135),
}


def _set_grip_margin(root, prefix, count, offset):
    from pxr import PhysxSchema, Usd, UsdPhysics

    shapes = [
        p for p in Usd.PrimRange(root)
        if p.GetName().startswith(prefix) and p.HasAPI(UsdPhysics.CollisionAPI)
    ]
    if len(shapes) != count:
        raise ValueError(f"{root.GetPath()}: expected {count} grip colliders, found {len(shapes)}")
    for shape in shapes:
        api = PhysxSchema.PhysxCollisionAPI.Apply(shape)
        api.CreateContactOffsetAttr(0.005)
        api.CreateRestOffsetAttr(offset)


def _wash_cup_cavity():
    """Inner radii of Rigid/cup/00006 from horizontal collision-mesh slices, in metres."""
    profile = [
        (-0.0225, 0.0176), (-0.022, 0.0224), (-0.018, 0.0235),
        (-0.010, 0.0250), (0.0, 0.0270), (0.010, 0.0291),
        (0.020, 0.0312), (0.030, 0.0330), (0.035, 0.0336),
    ]
    angles = [math.tau * i / 32 for i in range(32)]
    return {
        "sections": [
            {"z": z, "polygon": [[r * math.cos(a), r * math.sin(a)] for a in angles]}
            for z, r in profile
        ]
    }


class PourWashCupCommon:
    """Pour the source liquid through the cup opening and finish with both vessels upright."""

    LABEL = None
    INSTRUCTION = None

    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = 600
        if self.LABEL in _GRIP_COLLIDERS:
            self._configure_source_grip()

    def _configure_source_grip(self):
        # This manager belongs to one task. Apply on registration before
        # PhysX builds its shapes, including when a layout reloads.
        manager = self.scene_manager
        label = self.LABEL
        # CPU resets otherwise insert a live body before the two offsets
        # are authored. Preload this source just as on the CUDA pipeline.
        manager.physics_overrides.setdefault(label, {})["preload"] = True
        register = manager.register_scene_object
        category, prefix, count, offset = _GRIP_COLLIDERS[label]

        def register_source(obj_key, env_id, obj):
            cfg = getattr(obj, "instance_config", {})
            if cfg.get("label") == label and cfg.get("category") == category and cfg.get("category_idx") == 0:
                _set_grip_margin(manager.stage.GetPrimAtPath(obj.usd_prim_path), prefix, count, offset)
            register(obj_key, env_id, obj)

        manager.register_scene_object = register_source

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()
        # This model has no authored cavity. Annotate only the loaded cup, never the asset on disk.
        for env_idx in range(self.num_envs):
            cup = self.scene_manager.layout_manager.get_instance_metadata(env_idx=env_idx, label="wash_cup")
            functional = cup.setdefault("passive", {}).setdefault("functional", {})
            functional["wash_cup_cavity"] = _wash_cup_cavity()

    def soft_reset(self, seed=None, options=None):
        self.reset(seed=seed, options=options)

    def run_reward(self):
        # Track the opening crossing from the first step, including while the source is tilted.
        self.reward_manager.check([
            self.reward_manager.is_A_fluid_in_B(
                label_A="liquid",
                label_B="wash_cup",
                label_C=self.LABEL,
                percentage_threshold=0.97,
                C_residual_threshold=0.15,
                B_buffer=0.0,
                C_buffer=0.0,
                ignore_scattered=True,
                scatter_connect_radius=0.0065,
                scatter_min_component_size=7,
                max_ignore_ratio=0.05,
                B_cavity_tag="wash_cup_cavity",
                require_opening_crossing=True,
                stable_steps=10,
                cavity_margin=0.001,
                max_spill_ratio=0.03,
                stable_displacement_threshold=0.002,
            ),
            self.reward_manager.is_axis_up(label=self.LABEL, axis=[0, 0, 1], threshold=30),
            self.reward_manager.is_axis_up(label="wash_cup", axis=[0, 0, 1], threshold=15),
        ])

    def gen_instruction(self, env_idx):
        return list(self.INSTRUCTION)
