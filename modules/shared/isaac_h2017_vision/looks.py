"""PBR materials and warehouse dressing. No perception code imports this module."""

import shutil
from pathlib import Path

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, UsdUtils

TEXTURES = Path(__file__).resolve().parent / "textures"


def material(stage, name, color=(0.5, 0.5, 0.5), roughness=0.5, metallic=0.0, maps=None, repeat=1):
    path = "/World/Looks/" + name
    mat = UsdShade.Material.Define(stage, path)
    surf = UsdShade.Shader.Define(stage, path + "/surface")
    surf.CreateIdAttr("UsdPreviewSurface")
    surf.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    surf.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    surf.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    mat.CreateSurfaceOutput().ConnectToSource(surf.ConnectableAPI(), "surface")
    if maps:
        uv = UsdShade.Shader.Define(stage, path + "/uv")
        uv.CreateIdAttr("UsdPrimvarReader_float2")
        uv.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        uv.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        scale = UsdShade.Shader.Define(stage, path + "/uv_scale")
        scale.CreateIdAttr("UsdTransform2d")
        scale.CreateInput("in", Sdf.ValueTypeNames.Float2).ConnectToSource(
            uv.ConnectableAPI(), "result"
        )
        scale.CreateInput("scale", Sdf.ValueTypeNames.Float2).Set(Gf.Vec2f(repeat))
        scale.CreateOutput("result", Sdf.ValueTypeNames.Float2)
        for channel, filename in maps.items():
            tex = UsdShade.Shader.Define(stage, path + "/" + channel)
            tex.CreateIdAttr("UsdUVTexture")
            tex.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(
                Sdf.AssetPath(str(TEXTURES / filename))
            )
            tex.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                scale.ConnectableAPI(), "result"
            )
            tex.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            tex.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            tex.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set(
                "sRGB" if channel == "color" else "raw"
            )
            tex.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
            tex.CreateOutput("r", Sdf.ValueTypeNames.Float)
            if channel == "normal":
                tex.CreateInput("scale", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(2, 2, 2, 1))
                tex.CreateInput("bias", Sdf.ValueTypeNames.Float4).Set(Gf.Vec4f(-1, -1, -1, 0))
                surf.CreateInput("normal", Sdf.ValueTypeNames.Normal3f).ConnectToSource(
                    tex.ConnectableAPI(), "rgb"
                )
            else:
                surf.GetInput(
                    "diffuseColor" if channel == "color" else "roughness"
                ).ConnectToSource(tex.ConnectableAPI(), "rgb" if channel == "color" else "r")
    return mat


def bind(prim, mat):
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(
        mat, bindingStrength=UsdShade.Tokens.strongerThanDescendants
    )


def uv_cube(prim):
    """Give the existing collider explicit UVs without changing its transform."""
    prim.SetTypeName("Mesh")
    mesh = UsdGeom.Mesh(prim)
    faces = [
        [(-0.5, -0.5, 0.5), (0.5, -0.5, 0.5), (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5)],
        [(-0.5, 0.5, -0.5), (0.5, 0.5, -0.5), (0.5, -0.5, -0.5), (-0.5, -0.5, -0.5)],
        [(-0.5, -0.5, -0.5), (0.5, -0.5, -0.5), (0.5, -0.5, 0.5), (-0.5, -0.5, 0.5)],
        [(0.5, 0.5, -0.5), (-0.5, 0.5, -0.5), (-0.5, 0.5, 0.5), (0.5, 0.5, 0.5)],
        [(0.5, -0.5, -0.5), (0.5, 0.5, -0.5), (0.5, 0.5, 0.5), (0.5, -0.5, 0.5)],
        [(-0.5, 0.5, -0.5), (-0.5, -0.5, -0.5), (-0.5, -0.5, 0.5), (-0.5, 0.5, 0.5)],
    ]
    mesh.CreatePointsAttr([p for face in faces for p in face])
    mesh.CreateFaceVertexCountsAttr([4] * 6)
    mesh.CreateFaceVertexIndicesAttr(list(range(24)))
    mesh.CreateSubdivisionSchemeAttr("none")
    if prim.HasAPI(UsdPhysics.CollisionAPI):
        UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")
    UsdGeom.PrimvarsAPI(prim).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying"
    ).Set([(0, 0), (1, 0), (1, 1), (0, 1)] * 6)


def apply_looks(stage, seed):
    from assets import cube, transform

    rng = np.random.default_rng(seed + 908)

    def maps(name):
        return {c: f"{name}_{c}.jpg" for c in ("color", "rough", "normal")}

    floor = material(stage, "Concrete", maps=maps("concrete_floor_worn_001"), repeat=7)
    wood = material(stage, "PalletWood", maps=maps("plywood"))
    metal = material(stage, "BrushedSteel", (0.47, 0.49, 0.50), 0.29, 0.85)
    dark = material(stage, "PowderCoat", (0.06, 0.075, 0.087), 0.43, 0.25)
    rubber = material(stage, "Rubber", (0.027, 0.029, 0.034), 0.76, 0)
    paint = material(stage, "RobotPaint", (0.73, 0.75, 0.78), 0.31, 0.18)
    blue = material(stage, "RobotJointBlue", (0.035, 0.16, 0.31), 0.28, 0.3)
    yellow = material(stage, "SafetyYellow", (0.78, 0.49, 0.035), 0.45, 0.12)
    white = material(stage, "Walls", (0.58, 0.61, 0.62), 0.88)
    # Keep the manufacturer's material regions and color values, translating
    # its MDL shaders to portable physically based USD surface shaders.
    for prim in list(stage.Traverse()):
        if prim.IsA(UsdShade.Material) and str(prim.GetPath()).startswith("/World/Robot/"):
            color = (0.75, 0.75, 0.75)
            for child in prim.GetChildren():
                attr = child.GetAttribute("inputs:diffuse_color_constant")
                if attr and attr.Get() is not None:
                    color = tuple(attr.Get())
            for child in list(prim.GetChildren()):
                child.SetActive(False)
            for prop in list(prim.GetProperties()):
                if prop.GetName().startswith("outputs:"):
                    prop.SetConnections([])
            mat = UsdShade.Material(prim)
            shader = UsdShade.Shader.Define(stage, str(prim.GetPath()) + "/PBR")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(*[c * 0.76 for c in color])
            )
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.29)
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(
                0.35 if max(color) < 0.8 else 0.12
            )
            mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    for p in list(stage.Traverse()):
        path = str(p.GetPath())
        if p.IsA(UsdGeom.Gprim) and path.startswith("/World/Robot/"):
            if "/cup_" in path:
                mat = rubber
            elif "/stem_" in path or "vacuum_plate" in path:
                mat = metal
            elif "tool_mount" in path:
                mat = dark
            else:
                mat = None
            if mat:
                bind(p, mat)
        elif p.IsA(UsdGeom.Cube):
            if "box_" in path and path.count("/") == 2:
                i = int(path.rsplit("_", 1)[1])
                uv_cube(p)
                bind(
                    p,
                    material(
                        stage,
                        f"Carton{i}",
                        maps={
                            "color": f"carton_{i}.jpg",
                            "rough": "cardboard_rough.jpg",
                            "normal": "cardboard_normal.jpg",
                        },
                    ),
                )
            elif "pallet_" in path:
                uv_cube(p)
                bind(p, wood)
            elif "infeed" in path:
                uv_cube(p)
                bind(p, metal)
            elif "table_leg" in path:
                bind(p, dark)
    p = cube(
        stage, "/World/Dressing/Floor", [14, 12, 0.018], [1, 0, -0.0365], [0.4, 0.4, 0.4], False
    )
    uv_cube(p)
    bind(p, floor)
    for name, sz, pos in [
        ("BackWall", [14, 0.15, 5], [1, 4, 2.45]),
        ("LeftWall", [0.15, 12, 5], [-4, 0, 2.45]),
    ]:
        p = cube(stage, "/World/Dressing/" + name, sz, pos, [0.6, 0.6, 0.6])
        bind(p, white)
    # Floor safety lines surround the working envelope, not the object targets.
    for i, (sz, pos) in enumerate(
        [
            ([3.8, 0.05, 0.003], [0.8, -1.5, -0.028]),
            ([3.8, 0.05, 0.003], [0.8, 1.45, -0.028]),
            ([0.05, 3, 0.003], [2.68, -0.025, -0.028]),
        ]
    ):
        bind(cube(stage, f"/World/Dressing/Line{i}", sz, pos, [0.8, 0.5, 0.03], False), yellow)
    # Warehouse rack with wood decking, cartons and structural detail.
    for bay in range(3):
        x = -1.7 + 1.8 * bay
        for post, dx in enumerate((-0.85, 0.85)):
            bind(
                cube(
                    stage,
                    f"/World/Dressing/RackPost{bay}_{post}",
                    [0.065, 0.075, 2.75],
                    [x + dx, 3.1, 1.34],
                    [0.1, 0.15, 0.2],
                ),
                blue,
            )
        for level, z in enumerate([0.35, 1.15, 1.95]):
            p = cube(
                stage,
                f"/World/Dressing/Shelf{bay}_{level}",
                [1.75, 0.7, 0.05],
                [x, 3.15, z],
                [0.5, 0.3, 0.1],
            )
            uv_cube(p)
            bind(p, wood)
            bind(
                cube(
                    stage,
                    f"/World/Dressing/Beam{bay}_{level}",
                    [1.75, 0.07, 0.09],
                    [x, 2.8, z - 0.03],
                    [0.9, 0.4, 0.1],
                ),
                yellow,
            )
            for j in range(3):
                p = cube(
                    stage,
                    f"/World/Dressing/Stock{bay}_{level}_{j}",
                    [0.40, 0.44, 0.30],
                    [x - 0.55 + 0.55 * j, 3.15, z + 0.175],
                    [0.5, 0.3, 0.15],
                )
                uv_cube(p)
                bind(p, UsdShade.Material(stage.GetPrimAtPath(f"/World/Looks/Carton{j}")))
    # Controller cabinet, cable trunk and protective posts.
    bind(
        cube(
            stage,
            "/World/Dressing/Cabinet",
            [0.50, 0.40, 0.82],
            [-0.9, -0.35, 0.39],
            [0.5, 0.5, 0.5],
        ),
        paint,
    )
    bind(
        cube(
            stage,
            "/World/Dressing/CabinetDoor",
            [0.43, 0.01, 0.69],
            [-0.9, -0.558, 0.42],
            [0.4, 0.4, 0.4],
            False,
        ),
        dark,
    )
    for i, (x, y) in enumerate([(-0.7, 1.4), (2.7, 1.4), (2.7, -1.5)]):
        bind(
            cube(
                stage,
                f"/World/Dressing/Bollard{i}",
                [0.10, 0.10, 0.65],
                [x, y, 0.30],
                [0.9, 0.6, 0.05],
            ),
            yellow,
        )
    # Visible pneumatic tubing, machined plate fasteners and compliant cup ribs.
    for i, (x, y) in enumerate((x, y) for x in (-0.075, 0, 0.075) for y in (-0.05, 0.05)):
        hose = UsdGeom.BasisCurves.Define(stage, f"/World/Robot/link_6/hose_{i}")
        hose.CreateTypeAttr("linear")
        hose.CreateCurveVertexCountsAttr([5])
        hose.CreatePointsAttr(
            [(x, y, 0.12), (x, y * 0.7, 0.106), (x * 0.75, 0, 0.099), (0, 0, 0.108), (0, 0, 0.067)]
        )
        hose.CreateWidthsAttr([0.007])
        hose.SetWidthsInterpolation("constant")
        bind(hose.GetPrim(), blue)
        for j, z in enumerate((0.157, 0.164, 0.171)):
            ring = UsdGeom.Cylinder.Define(stage, f"/World/Robot/link_6/cup_rib_{i}_{j}")
            ring.CreateRadiusAttr(0.025)
            ring.CreateHeightAttr(0.0025)
            ring.CreateAxisAttr("Z")
            transform(ring.GetPrim(), [x, y, z])
            bind(ring.GetPrim(), rubber)
    for i, (x, y) in enumerate((x, y) for x in (-0.101, 0.101) for y in (-0.064, 0.064)):
        bolt = UsdGeom.Cylinder.Define(stage, f"/World/Robot/link_6/plate_bolt_{i}")
        bolt.CreateRadiusAttr(0.0045)
        bolt.CreateHeightAttr(0.004)
        bolt.CreateAxisAttr("Z")
        transform(bolt.GetPrim(), [x, y, 0.092])
        bind(bolt.GetPrim(), metal)
    stage.RemovePrim("/World/KeyLight")
    dome = UsdLux.DomeLight(stage.GetPrimAtPath("/World/DomeLight"))
    dome.GetIntensityAttr().Set(500.0)
    for i, (x, y) in enumerate([(-1, -1), (2, -1), (-1, 2), (2, 2)]):
        light = UsdLux.RectLight.Define(stage, f"/World/CeilingLight{i}")
        light.CreateWidthAttr(1.6)
        light.CreateHeightAttr(0.48)
        light.CreateIntensityAttr(float(rng.uniform(2600, 3400)))
        light.CreateEnableColorTemperatureAttr(True)
        light.CreateColorTemperatureAttr(float(rng.uniform(4200, 5100)))
        light.AddTranslateOp().Set(Gf.Vec3d(x, y, 3.8))


def export_textured(stage, destination):
    """Flatten USD and package relative texture paths, preserving PBR networks."""
    destination = Path(destination)
    clean = Usd.Stage.Open(stage.Flatten())
    # Flattened layers can remove weaker referenced MDL opinions completely.
    # Keep the equivalent authored universal PBR output, with no install-local MDL.
    for prim in list(clean.Traverse()):
        if not prim:
            continue
        if prim.IsA(UsdShade.Material) and clean.GetPrimAtPath(str(prim.GetPath()) + "/PBR"):
            for prop in list(prim.GetProperties()):
                if prop.GetName().startswith("outputs:mdl:"):
                    prim.RemoveProperty(prop.GetName())
            for child in list(prim.GetAllChildren()):
                if child.GetName() != "PBR":
                    clean.RemovePrim(child.GetPath())
    for p in list(clean.GetPseudoRoot().GetChildren()):
        if p.GetName() in {"Render", "Orchestrator"} or p.GetName().startswith("OmniverseKit_"):
            clean.RemovePrim(p.GetPath())
    folder = destination.parent / "textures"
    folder.mkdir(exist_ok=True)
    for p in clean.Traverse():
        for a in p.GetAttributes():
            value = a.Get()
            if isinstance(value, Sdf.AssetPath) and value.path:
                source = Path(value.resolvedPath or value.path)
                if source.is_file() and source.suffix.lower() in {".jpg", ".png"}:
                    target = folder / source.name
                    if not target.exists():
                        shutil.copy2(source, target)
                    a.Set(Sdf.AssetPath("textures/" + source.name))
    clean.GetRootLayer().Export(str(destination))
    _, _, missing = UsdUtils.ComputeAllDependencies(str(destination))
    if missing:
        raise RuntimeError(f"Unresolved packaged textures: {missing}")
