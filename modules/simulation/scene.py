"""Physical warehouse geometry, authored only by the simulator process."""

import numpy as np
from assets import cube
from looks import bind, material, uv_cube
from pxr import Gf, PhysxSchema, UsdGeom, UsdLux, UsdPhysics, UsdShade


def make_materials(stage):
    def maps(name):
        return {c: f"{name}_{c}.jpg" for c in ("color", "rough", "normal")}

    result = {
        "floor": material(stage, "Concrete", maps=maps("concrete_floor_worn_001"), repeat=6),
        "wood": material(stage, "PalletWood", maps=maps("plywood")),
        "plastic": material(stage, "PalletPlastic", (0.13, 0.24, 0.30), 0.40),
        "wall": material(stage, "WallPaint", (0.70, 0.72, 0.72), 0.85),
        "metal": material(stage, "PedestalSteel", (0.11, 0.15, 0.19), 0.36, 0.65),
        "yellow": material(stage, "SafetyYellow", (0.8, 0.5, 0.035), 0.6),
        "blue": material(stage, "AWorkspaceBlue", (0.04, 0.20, 0.42), 0.55),
    }
    for i in range(4):
        result[f"carton{i}"] = material(
            stage,
            f"Carton{i}",
            maps={
                "color": f"carton_{i}.jpg",
                "rough": "cardboard_rough.jpg",
                "normal": "cardboard_normal.jpg",
            },
        )
    physics = UsdShade.Material.Define(stage, "/World/Looks/CartonPhysics")
    api = UsdPhysics.MaterialAPI.Apply(physics.GetPrim())
    api.CreateStaticFrictionAttr(0.65)
    api.CreateDynamicFrictionAttr(0.50)
    api.CreateRestitutionAttr(0.0)
    result["physics"] = physics
    return result


def box(stage, path, size, position, mat, collision=True):
    prim = cube(stage, path, size, position, [0.5, 0.5, 0.5], collision)
    uv_cube(prim)
    bind(prim, mat)
    return prim


def build_room(stage, mats, *, scene_profile="warehouse"):
    """Retain the commissioned collision room; hide its shell for H1 debugging."""
    if scene_profile not in ("warehouse", "h1-debug"):
        raise ValueError("Unknown scene profile")
    def room_box(path, size, position, mat):
        prim = box(stage, path, size, position, mat)
        if scene_profile == "h1-debug":
            # Visibility affects rendering only. Removing the collider would
            # disagree with the unchanged commissioned planning world.
            UsdGeom.Imageable(prim).CreateVisibilityAttr("invisible")
        return prim

    # Inside clear dimensions exactly 6 x 12 x 3.5 metres, floor z=0.
    box(stage, "/World/Room/Floor", [6.30, 12.30, 0.15], [3, 6, -0.075], mats["floor"])
    for name, size, pos in [
        ("West", [0.15, 12.30, 3.5], [-0.075, 6, 1.75]),
        ("East", [0.15, 12.30, 3.5], [6.075, 6, 1.75]),
        ("North", [6, 0.15, 3.5], [3, 12.075, 1.75]),
        ("SouthLeft", [3.85, 0.15, 3.5], [1.925, -0.075, 1.75]),
        ("SouthRight", [0.75, 0.15, 3.5], [5.625, -0.075, 1.75]),
        ("DoorHeader", [1.4, 0.15, 1.15], [4.55, -0.075, 2.925]),
        ("Ceiling", [6.30, 12.30, 0.10], [3, 6, 3.55]),
    ]:
        room_box(f"/World/Room/{name}", size, pos, mats["wall"])
    # Closed door completes the room collision boundary; panels show its opening.
    room_box("/World/Room/Door", [1.36, 0.045, 2.32], [4.55, -0.025, 1.16], mats["metal"])
    dome = UsdLux.DomeLight.Define(stage, "/World/Lighting/Dome")
    dome.CreateIntensityAttr(180.0)
    for col, x in enumerate((1.5, 4.5)):
        for row, y in enumerate((1.5, 4.5, 7.5, 10.5)):
            light = UsdLux.RectLight.Define(stage, f"/World/Lighting/Panel{col}_{row}")
            light.AddTranslateOp().Set(Gf.Vec3d(x, y, 3.43))
            light.CreateWidthAttr(1.4)
            light.CreateHeightAttr(0.65)
            light.CreateIntensityAttr(15000.0)
            light.CreateEnableColorTemperatureAttr(True)
            light.CreateColorTemperatureAttr(4500.0)
    # Flush-mounted service cabinets remain outside the robot work regions.
    for i, y in enumerate((3.55, 7.15, 10.75)):
        room_box(f"/World/Room/Controller{i}", [0.34, 0.50, 0.70], [0.19, y, 0.55], mats["metal"])


def contact_material(stage, values):
    """Author the exported contact values, independently of visual appearance."""
    suffix = "_".join(format(float(values[k]), ".8g").replace(".", "p")
                      for k in ("static_friction", "dynamic_friction", "restitution"))
    mat = UsdShade.Material.Define(stage, "/World/Looks/Contact_" + suffix)
    api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
    api.CreateStaticFrictionAttr(float(values["static_friction"]))
    api.CreateDynamicFrictionAttr(float(values["dynamic_friction"]))
    api.CreateRestitutionAttr(float(values["restitution"]))
    return mat


def build_pallet(stage, path, center_xy, mats, *, imported_parts_world=None, imported_spec=None):
    """EPAL1 nominal1200x800x144mm:11boards,9blocks; nails omitted.

    Long axis follows world/local Y; top deck isz=.144m. Five topboards
    runalongY. Board/block dimensions followEPAL construction envelope.
    """
    x, y = center_xy
    root = stage.DefinePrim(path, "Xform")
    if imported_parts_world is not None:
        spec = imported_spec or {}
        physics = spec.get("pallet_physics")
        dynamic = bool(physics and physics["body_type"] == "dynamic")
        origin = np.array([x, y, 0.0]) if dynamic else np.zeros(3)
        if dynamic:
            UsdGeom.Xformable(root).AddTranslateOp().Set(Gf.Vec3d(*map(float, origin)))
            UsdPhysics.RigidBodyAPI.Apply(root).CreateRigidBodyEnabledAttr(True)
            UsdPhysics.MassAPI.Apply(root).CreateMassAttr(float(spec["pallet_mass_kg"]))
        surface = mats["plastic"] if spec.get("pallet_model") == "plastic_deck" else mats["wood"]
        contact = contact_material(stage, physics["material"]) if physics else mats["physics"]
        for part in imported_parts_world:
            prim = box(stage, f"{path}/{part['name']}", part["size_m"],
                       np.asarray(part["center_world_m"]) - origin, surface)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                contact, materialPurpose="physics")
        return
    # Bottom deck:3longitudinal boards, 22mm. Crossbearers:3at22mm.
    for i, dx in enumerate((-0.3275, 0, 0.3275)):
        width = 0.145 if i != 1 else 0.145
        box(stage, f"{path}/Bottom{i}", [width, 1.2, 0.022], [x + dx, y, 0.011], mats["wood"])
    for i, dx in enumerate((-0.3275, 0, 0.3275)):
        for j, dy in enumerate((-0.5275, 0, 0.5275)):
            box(
                stage,
                f"{path}/Block{i}_{j}",
                [0.145, 0.145, 0.078],
                [x + dx, y + dy, 0.061],
                mats["wood"],
            )
    for j, dy in enumerate((-0.5275, 0, 0.5275)):
        box(stage, f"{path}/Bearer{j}", [0.8, 0.145, 0.022], [x, y + dy, 0.111], mats["wood"])
    widths = [0.145, 0.1, 0.145, 0.1, 0.145]
    gap = (0.8 - sum(widths)) / 4
    cursor = -0.4
    for i, width in enumerate(widths):
        box(
            stage,
            f"{path}/Deck{i}",
            [width, 1.2, 0.022],
            [x + cursor + width / 2, y, 0.133],
            mats["wood"],
        )
        cursor += width + gap


def orient_carton(prim, quaternion_wxyz):
    """Rotate local box dimensions without scaling its rotation or translation."""
    quaternion = np.asarray(quaternion_wxyz, dtype=float)
    if (quaternion.shape != (4,) or not np.isfinite(quaternion).all()
            or not np.isclose(np.linalg.norm(quaternion), 1., atol=1e-6)):
        raise ValueError("Carton orientation must be a normalized finite quaternion")
    xform = UsdGeom.Xformable(prim)
    translation, scale = xform.GetOrderedXformOps()
    rotation = xform.AddOrientOp()
    rotation.Set(Gf.Quatf(float(quaternion[0]), Gf.Vec3f(*map(float, quaternion[1:]))))
    xform.SetXformOpOrder([translation, rotation, scale])


def build_carton(stage, path, pos, dims, mats, index, *, orientation_wxyz=None, mass_kg=4.0,
                 physics=None, inertia_kg_m2=None, center_of_mass_m=None):
    prim = box(stage, path, dims, pos, mats[f"carton{index % 4}"])
    if orientation_wxyz is not None:
        orient_carton(prim, orientation_wxyz)
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass = UsdPhysics.MassAPI.Apply(prim)
    mass.CreateMassAttr(float(mass_kg))
    if inertia_kg_m2 is not None:
        mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, inertia_kg_m2)))
    if center_of_mass_m is not None:
        mass.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, center_of_mass_m)))
    rb = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    rb.CreateEnableCCDAttr(True)
    rb.CreateSolverPositionIterationCountAttr(24)
    rb.CreateSolverVelocityIterationCountAttr(1)
    contact = contact_material(stage, physics["material"]) if physics else mats["physics"]
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(contact, materialPurpose="physics")
    return prim


def workspace_ring(stage, path, xy, radius, mat):
    """Non-colliding floor marks; nominal flange workspace, not a safety fence."""
    count = 96
    angles = np.linspace(0, 2 * np.pi, count + 1)
    for i in range(count):
        angle = (angles[i] + angles[i + 1]) / 2
        p = cube(
            stage,
            f"{path}/Mark{i}",
            [2 * np.pi * radius / count * 0.72, 0.016, 0.001],
            [xy[0] + radius * np.cos(angle), xy[1] + radius * np.sin(angle), 0.001],
            [0.5, 0.5, 0.5],
            False,
        )
        xform = UsdGeom.Xformable(p)
        xform.AddRotateZOp().Set(float(np.rad2deg(angle) + 90))
        bind(p, mat)


def pedestal(stage, path, base, mats):
    from layout import PEDESTAL_SIZE

    x, y, z = base
    width, depth = PEDESTAL_SIZE[:2]
    box(stage, path + "/BasePlate", [width, depth, 0.025], [x, y, 0.0125], mats["metal"])
    box(
        stage,
        path + "/Column",
        [width - 0.10, depth - 0.10, z - 0.05],
        [x, y, z / 2],
        mats["metal"],
    )
    box(stage, path + "/TopPlate", [width, depth, 0.025], [x, y, z - 0.0125], mats["metal"])


def portable_robot_paint(stage, root):
    """Convert manufacturer MDL material regions to portable PBR equivalents."""
    from pxr import Sdf

    for prim in list(stage.Traverse()):
        if not str(prim.GetPath()).startswith(root) or not prim.IsA(UsdShade.Material):
            continue
        if stage.GetPrimAtPath(str(prim.GetPath()) + "/PBR"):
            continue
        color = (0.74, 0.74, 0.74)
        for child in prim.GetChildren():
            attr = child.GetAttribute("inputs:diffuse_color_constant")
            if attr and attr.Get() is not None:
                color = tuple(attr.Get())
            child.SetActive(False)
        mat = UsdShade.Material(prim)
        shader = UsdShade.Shader.Define(stage, str(prim.GetPath()) + "/PBR")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(*[c * 0.76 for c in color])
        )
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.3)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.15)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
