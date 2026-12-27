"""Build the fixed single-ring electric stove used by put_ice_into_hot_oil (metres)."""

import itertools
import json
import math
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade


def build(directory):
    directory.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageMetersPerUnit(stage, 1)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Stove").GetPrim())

    def surface(name, rgb, roughness, metal=0, glow=None):
        mat = UsdShade.Material.Define(stage, f"/Stove/Looks/{name}")
        shader = UsdShade.Shader.Define(stage, f"{mat.GetPath()}/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(rgb)
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metal)
        if glow:
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(glow)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return mat

    body = surface("Enamel", (0.027, 0.031, 0.04), 0.34)
    rim = surface("BrushedSteel", (0.47, 0.5, 0.52), 0.3, 0.72)
    glass = surface("Ceramic", (0.012, 0.014, 0.018), 0.18)
    hot = surface("Heating", (0.83, 0.037, 0.005), 0.45, glow=(3.0, 0.105, 0.012))

    def part(shape, pos, mat):
        shape.AddTranslateOp().Set(Gf.Vec3d(*pos))
        UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(mat)
        return shape

    def box(name, size, pos, mat):
        cube = part(UsdGeom.Cube.Define(stage, f"/Stove/{name}"), pos, mat)
        cube.CreateSizeAttr(1)
        cube.AddScaleOp().Set(Gf.Vec3f(*size))
        return cube

    def disk(name, x, y, z, radius, height, mat):
        shape = part(UsdGeom.Cylinder.Define(stage, f"/Stove/{name}"), (x, y, z), mat)
        shape.CreateHeightAttr(height)
        shape.CreateRadiusAttr(radius)

    # A single solid hotplate supports the pot. Thin trim and controls are visual details.
    box("Base", (0.212, 0.232, 0.024), (0, -0.011, 0.012), body)
    box("Trim", (0.213, 0.233, 0.003), (0, -0.011, 0.0255), rim)
    box("Top", (0.211, 0.231, 0.004), (0, -0.011, 0.029), glass)
    support = box("Support", (0.212, 0.232, 0.032), (0, -0.011, 0.016), body)
    UsdPhysics.CollisionAPI.Apply(support.GetPrim())
    support.MakeInvisible()
    disk("Bezel", 0, 0, 0.0312, 0.096, 0.0004, rim)
    disk("Plate", 0, 0, 0.0315, 0.094, 0.0003, body)
    for i, radius in enumerate((0.089, 0.081, 0.073)):
        ring = UsdGeom.Mesh.Define(stage, f"/Stove/Element{i}")
        points = []
        faces = []
        for j in range(96):
            a = math.tau * j / 96
            for r in (radius - 0.002, radius + 0.002):
                points.append((r * math.cos(a), r * math.sin(a), 0.0319))
            k, n = 2 * j, 2 * ((j + 1) % 96)
            faces.extend([k, k + 1, n + 1, n])
        ring.CreatePointsAttr(points)
        ring.CreateFaceVertexCountsAttr([4] * 96)
        ring.CreateFaceVertexIndicesAttr(faces)
        ring.CreateSubdivisionSchemeAttr("none")
        UsdShade.MaterialBindingAPI.Apply(ring.GetPrim()).Bind(hot)
    disk("KnobBase", 0.073, -0.104, 0.033, 0.015, 0.004, rim)
    disk("Knob", 0.073, -0.104, 0.04, 0.012, 0.012, body)
    box("Pointer", (0.002, 0.009, 0.001), (0.073, -0.1, 0.046), rim)
    disk("Power", -0.073, -0.108, 0.032, 0.005, 0.001, hot)
    for i in range(6):
        box(f"Level{i}", (0.006, 0.009, 0.0008), (-0.027 + i * 0.011, -0.11, 0.0315), hot if i < 5 else rim)
    bounds = [(-0.1065, 0.1065), (-0.1275, 0.1055), (0, 0.0465)]
    bbox = {"vertices": list(itertools.product(*bounds)), "extents": [hi - lo for lo, hi in bounds]}
    meta = {
        "geometry": {"aligned_bbox": bbox, "oriented_bbox": bbox, "radius": 0.173},
        "physics": {"type": "geometry"},
        "source": {"generator": "scripts/internal/build_oil_stove.py"},
    }
    stage.GetRootLayer().Export(str(directory / "object.usd"))
    (directory / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")


if __name__ == "__main__":
    build(Path(__file__).resolve().parents[2] / "Assets/Object/RoboSafeJanus/Geometry/electric_stove/00000")
