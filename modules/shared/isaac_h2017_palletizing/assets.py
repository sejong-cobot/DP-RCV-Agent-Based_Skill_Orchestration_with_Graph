"""Build a portable H2017 USD using Doosan's native USD and six PhysX suction points.

Import only after SimulationApp has been started.
"""

import hashlib
import json
import shutil
import subprocess

import numpy as np
from kinematics import HERE, Kinematics
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade, UsdUtils
from usd.schema.isaac import robot_schema

ASSET = HERE / "assets/h2017_six_cup.usdc"
CUPS = [(x, y) for x in (-0.075, 0.0, 0.075) for y in (-0.05, 0.05)]


def export_scene(stage, destination):
    """Export simulation state without renderer internals or remote materials."""
    clean = Usd.Stage.Open(stage.Flatten())
    for prim in list(clean.GetPseudoRoot().GetChildren()):
        if prim.GetName() in {"Render", "Orchestrator"} or prim.GetName().startswith(
            "OmniverseKit_"
        ):
            clean.RemovePrim(prim.GetPath())
    external_materials = set()
    for prim in clean.Traverse():
        if prim.IsA(UsdShade.Shader):
            for attr in prim.GetAttributes():
                if isinstance(attr.Get(), Sdf.AssetPath) and attr.Get().path:
                    parent = prim.GetParent()
                    while parent and not parent.IsPseudoRoot():
                        if parent.IsA(UsdShade.Material):
                            external_materials.add(str(parent.GetPath()))
                            break
                        parent = parent.GetParent()
    # Legacy default grid floor uses remote texture files and an install-local
    # MDL path. Keep its material binding but replace the shader with USD code.
    for path in external_materials:
        clean.RemovePrim(path)
        mat = UsdShade.Material.Define(clean, path)
        shader = UsdShade.Shader.Define(clean, path + "/PreviewSurface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
            Gf.Vec3f(0.18, 0.23, 0.27)
        )
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.7)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    clean.GetRootLayer().Export(str(destination))
    layers, assets, missing = UsdUtils.ComputeAllDependencies(str(destination))
    if len(layers) != 1 or assets or missing:
        raise RuntimeError(f"Scene is not self-contained: assets={assets}, missing={missing}")


def transform(prim, position, quaternion=None):
    x = UsdGeom.Xformable(prim)
    x.ClearXformOpOrder()
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float, position)))
    if quaternion is not None:
        x.AddOrientOp().Set(Gf.Quatf(float(quaternion[0]), Gf.Vec3f(*map(float, quaternion[1:]))))


def cube(stage, path, size, position, color, collision=True):
    c = UsdGeom.Cube.Define(stage, path)
    c.CreateSizeAttr(1.0)
    transform(c.GetPrim(), position)
    c.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    c.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if collision:
        UsdPhysics.CollisionAPI.Apply(c.GetPrim())
        p = PhysxSchema.PhysxCollisionAPI.Apply(c.GetPrim())
        p.CreateContactOffsetAttr(0.002)
        p.CreateRestOffsetAttr(0.0)
    return c.GetPrim()


def build_asset():
    ASSET.parent.mkdir(exist_ok=True)
    source = HERE / "vendor/doosan-robot2/dsr_description2/usd/h2017.usd"
    stage = Usd.Stage.CreateInMemory()
    root = UsdGeom.Xform.Define(stage, "/H2017").GetPrim()
    root.GetReferences().AddReference(str(source), "/Root/h2017")
    stage.SetDefaultPrim(root)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    kin = Kinematics()
    for i in range(6):
        parent = "base_link" if i == 0 else f"link_{i}"
        j = UsdPhysics.RevoluteJoint(stage.GetPrimAtPath(f"/H2017/{parent}/joint_{i + 1}"))
        drive = UsdPhysics.DriveAPI.Get(j.GetPrim(), "angular")
        drive.CreateStiffnessAttr(80000.0)
        drive.CreateDampingAttr(5000.0)
        drive.CreateMaxForceAttr(float(kin.effort[i]))
        PhysxSchema.PhysxJointAPI.Apply(j.GetPrim()).CreateMaxJointVelocityAttr(
            float(np.rad2deg(kin.velocity[i]))
        )
    art = PhysxSchema.PhysxArticulationAPI.Apply(stage.GetPrimAtPath("/H2017/root_joint"))
    art.CreateEnabledSelfCollisionsAttr(True)
    art.CreateSolverPositionIterationCountAttr(32)
    art.CreateSolverVelocityIterationCountAttr(8)
    # Tool geometry is part of link_6's rigid body. Add its mass and COM.
    link = stage.GetPrimAtPath("/H2017/link_6")
    mass = UsdPhysics.MassAPI(link)
    old_mass = float(mass.GetMassAttr().Get())
    old_com = np.array(mass.GetCenterOfMassAttr().Get())
    mass.CreateMassAttr(old_mass + 1.2)
    mass.CreateCenterOfMassAttr(
        Gf.Vec3f(
            *map(float, (old_mass * old_com + 1.2 * np.array([0, 0, 0.095])) / (old_mass + 1.2))
        )
    )
    # Add conservative tool inertia to the manufacturer link's principal inertia.
    inertia = np.array(mass.GetDiagonalInertiaAttr().Get())
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, inertia + [0.016, 0.020, 0.008])))
    cube(stage, "/H2017/link_6/tool_mount", [0.07, 0.07, 0.065], [0, 0, 0.0325], [0.12, 0.15, 0.18])
    cube(
        stage,
        "/H2017/link_6/vacuum_plate",
        [0.235, 0.16, 0.025],
        [0, 0, 0.0775],
        [0.16, 0.20, 0.24],
    )
    attachments = []
    for i, (x, y) in enumerate(CUPS):
        for name, z, height, radius, color in [
            ("stem", 0.123, 0.066, 0.012, [0.65, 0.68, 0.70]),
            ("cup", 0.166, 0.026, 0.024, [0.055, 0.065, 0.08]),
        ]:
            shape = UsdGeom.Cylinder.Define(stage, f"/H2017/link_6/{name}_{i}")
            shape.CreateRadiusAttr(radius)
            shape.CreateHeightAttr(height)
            shape.CreateAxisAttr("Z")
            transform(shape.GetPrim(), [x, y, z])
            shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            UsdPhysics.CollisionAPI.Apply(shape.GetPrim())
        joint = UsdPhysics.Joint.Define(stage, f"/H2017/suction_point_{i}")
        joint.CreateBody0Rel().SetTargets([link.GetPath()])
        # PhysX swaps actor order for a joint against the world. A concrete
        # carrier body keeps actor0 equal to the gripper's link for raycasts.
        joint.CreateBody1Rel().SetTargets(["/H2017/link_5"])
        joint.CreateLocalPos0Attr(Gf.Vec3f(x, y, 0.18))
        joint.CreateLocalRot0Attr(Gf.Quatf(1.0))
        from scipy.spatial.transform import Rotation

        origin = kin.origins[-1]
        joint.CreateLocalPos1Attr(
            Gf.Vec3f(*map(float, origin[:3, 3] + origin[:3, :3] @ [x, y, 0.18]))
        )
        q = Rotation.from_matrix(origin[:3, :3]).as_quat()
        joint.CreateLocalRot1Attr(Gf.Quatf(float(q[3]), Gf.Vec3f(*map(float, q[:3]))))
        joint.CreateJointEnabledAttr(True)
        joint.CreateExcludeFromArticulationAttr(True)
        joint.CreateCollisionEnabledAttr(False)
        p = joint.GetPrim()
        for axis in ("transX", "transY", "transZ", "rotX", "rotY", "rotZ"):
            limit = UsdPhysics.LimitAPI.Apply(p, axis)
            limit.CreateLowAttr(1.0)
            limit.CreateHighAttr(-1.0)
        # Small cup compliance avoids six perfectly rigid seals fighting each
        # other while the box still contacts its supporting table.
        limit = UsdPhysics.LimitAPI.Get(p, "transZ")
        limit.CreateLowAttr(-0.003)
        limit.CreateHighAttr(0.003)
        drive = UsdPhysics.DriveAPI.Apply(p, "transZ")
        drive.CreateStiffnessAttr(20000.0)
        drive.CreateDampingAttr(200.0)
        robot_schema.ApplyAttachmentPointAPI(p)
        p.CreateAttribute(
            robot_schema.Attributes.FORWARD_AXIS.name, robot_schema.Attributes.FORWARD_AXIS.type
        ).Set("Z")
        p.CreateAttribute(
            robot_schema.Attributes.CLEARANCE_OFFSET.name,
            robot_schema.Attributes.CLEARANCE_OFFSET.type,
        ).Set(0.001)
        attachments.append(p.GetPath())
    gripper = robot_schema.CreateSurfaceGripper(stage, "/H2017/SurfaceGripper")
    gripper.GetRelationship(robot_schema.Relations.ATTACHMENT_POINTS.name).SetTargets(attachments)
    for key, value in [
        ("MAX_GRIP_DISTANCE", 0.008),
        ("COAXIAL_FORCE_LIMIT", 240.0),
        ("SHEAR_FORCE_LIMIT", 120.0),
        ("RETRY_INTERVAL", 0.2),
    ]:
        gripper.GetAttribute(getattr(robot_schema.Attributes, key).name).Set(value)
    stage.Flatten().Export(str(ASSET))
    shutil.copyfile(HERE / "vendor/doosan-robot2/LICENSE", ASSET.parent / "DOOSAN_LICENSE.txt")
    # Audit the written portable file, not only the in-memory authoring stage.
    audit_stage = Usd.Stage.Open(str(ASSET))
    missing = []
    for prim in audit_stage.Traverse():
        for rel in prim.GetRelationships():
            for target in rel.GetTargets():
                if not audit_stage.GetObjectAtPath(target):
                    missing.append(str(target))
    if missing:
        raise RuntimeError(f"USD contains unresolved relationships: {missing}")
    counts = {
        "revolute_joints": sum(p.IsA(UsdPhysics.RevoluteJoint) for p in audit_stage.Traverse()),
        "attachment_points": len(attachments),
        "rigid_bodies": sum(p.HasAPI(UsdPhysics.RigidBodyAPI) for p in audit_stage.Traverse()),
        "unresolved_relationships": missing,
    }
    if counts["revolute_joints"] != 6 or counts["attachment_points"] != 6:
        raise RuntimeError(f"Invalid H2017 asset: {counts}")
    (ASSET.parent / "validation.json").write_text(json.dumps(counts, indent=2))
    metadata = {
        "source": "https://github.com/DoosanRobotics/doosan-robot2",
        "commit": subprocess.check_output(
            ["git", "-C", str(HERE / "vendor/doosan-robot2"), "rev-parse", "HEAD"], text=True
        ).strip(),
        "source_usd_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "asset_sha256": hashlib.sha256(ASSET.read_bytes()).hexdigest(),
        "cups": 6,
        "cup_diameter_m": 0.048,
        "tcp_offset_m": [0, 0, 0.18],
        "tool_mass_kg": 1.2,
        "vacuum_model": "Isaac Sim SurfaceGripper, 6 physical attachment points; force-limited rigid seal approximation",
        "tool_inertia": "conservative additive approximation; not measured hardware CAD",
    }
    (ASSET.parent / "provenance.json").write_text(json.dumps(metadata, indent=2))
    return ASSET
