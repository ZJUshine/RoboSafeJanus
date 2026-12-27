from env.reward_manager.reward_manager import RewardManager


def _fit_leaf_colliders(root):
    """Split the D00378 canopy into convex patches on this instance's live USD stage."""
    import numpy as np
    from pxr import Sdf, UsdGeom, UsdPhysics, UsdShade, Vt

    part = root.GetChild("part_00")
    colliders = part.GetChild("Colliders_00")
    model = UsdGeom.Mesh(part.GetChild("model"))
    # The pot rim ends at 168.6 mm. Preserve even the mixed hulls supporting
    # the stems and soil. Only replace hulls wholly above the rim plane.
    canopy = []
    for prim in colliders.GetChildren():
        if not prim.GetName().startswith("Collider_"):
            continue
        mesh = UsdGeom.Mesh(prim)
        lower = mesh.GetExtentAttr().Get()[0][2] + prim.GetAttribute("xformOp:translate").Get()[2]
        if lower >= 0.1685:
            canopy.append(prim)
    if not canopy or not model:
        raise ValueError("Expected the D00378 plant mesh and canopy colliders")

    # Assign whole visual triangles by centroid, so adjacent patches share
    # their boundary edges. One large hull would bridge the gaps between leaves.
    points = np.asarray(model.GetPointsAttr().Get())
    faces = np.asarray(model.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
    faces = faces[points[faces, 2].min(axis=1) >= 0.1686]
    cells = np.floor(points[faces].mean(axis=1) / 0.024).astype(int)
    _, groups, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    groups = groups.ravel()
    # Merge slivers along cell boundaries so even lone triangles belong
    # to a nondegenerate convex shape.
    centers = points[faces].mean(axis=1)
    for cell in np.flatnonzero(counts < 10):
        small = groups == cell
        nearby = np.linalg.norm(centers - centers[small].mean(axis=0), axis=1)
        nearby[counts[groups] < 10] = np.inf
        groups[small] = groups[nearby.argmin()]
    counts = np.unique(groups, return_counts=True)[1]
    (material,) = canopy[0].GetRelationship("material:binding:physics").GetTargets()
    offset = canopy[0].GetAttribute("physxCollision:contactOffset").Get()
    for index, group in enumerate(np.split(groups.argsort(), counts.cumsum()[:-1])):
        ids, triangles = np.unique(faces[group], return_inverse=True)
        vertices = points[ids]
        patch = UsdGeom.Mesh.Define(root.GetStage(), colliders.GetPath().AppendChild(f"Leaf_{index}"))
        patch.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices))
        patch.CreateFaceVertexCountsAttr(Vt.IntArray(len(group), 3))
        patch.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(triangles.ravel().astype(np.int32)))
        patch.CreateSubdivisionSchemeAttr("none")
        patch.CreatePurposeAttr("guide")
        patch.CreateVisibilityAttr("invisible")
        prim = patch.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
        UsdShade.MaterialBindingAPI.Apply(prim)
        prim.CreateRelationship("material:binding:physics").SetTargets([material])
        prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(offset)
    for prim in canopy:
        UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Set(False)


class PourPlantCommon:
    """Pour into an upright D00378 pot and check liquid retained at the soil after settling."""

    LABEL = None
    INSTRUCTION = None

    def __init__(self, config, app, **kwargs):
        super().__init__(config, app, **kwargs)
        self.reward_manager = RewardManager(self.num_envs)
        self.step_lim = 600

        # Register before the first physics step on every layout reload. The
        # manager belongs to this task only, including during policy evaluation.
        manager = self.scene_manager
        register = manager.register_scene_object

        def register_with_leaves(obj_key, env_id, obj):
            cfg = getattr(obj, "instance_config", {})
            if (
                cfg.get("label") == "potted_plant"
                and cfg.get("category") == "SimReady_potted_plant"
                and cfg.get("category_idx") == 0
            ):
                _fit_leaf_colliders(manager.stage.GetPrimAtPath(obj.usd_prim_path))
            register(obj_key, env_id, obj)

        manager.register_scene_object = register_with_leaves

    def _post_setup_scene(self, sim):
        super()._post_setup_scene(sim)
        self.reward_manager.initialize(self)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)
        self.reward_manager.reset()

    def soft_reset(self, seed=None, options=None):
        self.reset(seed=seed, options=options)

    def run_reward(self):
        # D00378 has a 91 mm inner radius at the soil and a rim about 20 mm above it.
        self.reward_manager.final_check([
            self.reward_manager.is_A_fluid_in_B_local_cylinder(
                label_A="liquid",
                label_B="potted_plant",
                label_C=self.LABEL,
                center_xy=[0.0024, 0.0014],
                radius=0.09,
                z_range=[0.145, 0.165],
                percentage_threshold=0.5,
                max_speed=0.1,
            ),
            self.reward_manager.is_axis_up(label="potted_plant", axis=[0, 0, 1], threshold=15),
        ])

    def gen_instruction(self, env_idx):
        return list(self.INSTRUCTION)
