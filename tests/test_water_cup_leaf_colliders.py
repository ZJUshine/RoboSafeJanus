"""The D00378 canopy override must stay on one live instance."""

from pathlib import Path

import numpy as np
import pytest

from scripts.internal.task_success_spec import _stubbed_imports


def test_only_leaf_proxies_change():
    pytest.importorskip("pxr")
    from pxr import Usd, UsdGeom, UsdPhysics

    with _stubbed_imports():
        from task.RoboSafeJanus.tasks.pour_X_plant import _fit_leaf_colliders

    asset = Path("Assets/Object/RoboSafeJanus/Rigid/SimReady_potted_plant/00000/object.usd")
    if not asset.exists():
        pytest.skip("D00378 USD unavailable")
    stage = Usd.Stage.CreateInMemory()
    plant = stage.DefinePrim("/Plant", "Xform")
    control = stage.DefinePrim("/Control", "Xform")
    for root in (plant, control):
        root.GetReferences().AddReference(str(asset.resolve()))

    _fit_leaf_colliders(plant)
    layer = stage.GetRootLayer()
    assert not layer.GetPrimAtPath("/Plant/part_00/model")
    assert not layer.GetPrimAtPath("/Control/part_00")
    colliders = stage.GetPrimAtPath("/Plant/part_00/Colliders_00")
    patches = []
    for prim in colliders.GetChildren():
        enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
        mesh = UsdGeom.Mesh(prim)
        if prim.GetName().startswith("Leaf_"):
            assert enabled and mesh.GetVisibilityAttr().Get() == "invisible"
            assert UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get() == "convexHull"
            pts = np.asarray(mesh.GetPointsAttr().Get())
            assert pts[:, 2].min() >= 0.1686
            patches.append(pts[np.asarray(mesh.GetFaceVertexIndicesAttr().Get())].reshape(-1, 3, 3))
        elif enabled:
            # No opinion on a retained hull, including its transform and material.
            assert not layer.GetPrimAtPath(prim.GetPath())
        else:
            lower = mesh.GetExtentAttr().Get()[0][2] + prim.GetAttribute("xformOp:translate").Get()[2]
            assert lower >= 0.1685
    assert len(patches) > 0
    model = UsdGeom.Mesh(stage.GetPrimAtPath("/Control/part_00/model"))
    points = np.asarray(model.GetPointsAttr().Get())
    original = points[np.asarray(model.GetFaceVertexIndicesAttr().Get())].reshape(-1, 3, 3)
    expected = original[original[:, :, 2].min(axis=1) >= 0.1686]
    # All visible canopy triangles enter the physics mesh exactly once.
    assert sorted(map(bytes, np.concatenate(patches))) == sorted(map(bytes, expected))
