"""Zivid 3 XL250 nominal sensor profile using the cloned Zivid Isaac engine.

The upstream extension does not yet contain a Zivid 3 model. This adapter uses
its RGBDSensor, Frame and camera/projector visibility implementation unchanged,
with explicitly documented datasheet-derived Zivid 3 optics and official CAD.
Isaac/Omniverse imports are deferred until a SimulationApp has been created.
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import urllib.request
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np

CLONE_ROOT = Path("@@ZIVID_REPOSITORY@@")
ASSET_ROOT = Path("@@ZIVID_ASSET_ROOT@@")
MODEL = "Zivid 3 XL250 — custom nominal profile"
CAD_URL = "https://www.zivid.com/hubfs/files/CAD/Zivid%203.stl"
DATASHEET_URL = (
    "https://www.zivid.com/hubfs/User%20guides%20and%20datasheets/Zivid%203%20XL250%20Datasheet.pdf"
)
NATIVE_RESOLUTION = 2816
CAMERA_FOV_DEG = 38.96  # Datasheet figure 4; rounded 39 degrees in table.
PROJECTOR_FOV_DEG = (56.83, 42.57)
RECOMMENDED_RANGE_M = (1.5, 4.0)
BASELINE_M = 0.250
CAMERA_OFFSET_X_M = -1.175
TARGET_CAMERA_OFFSET_X_M = 2.425
CAMERA_LOOK_AT_Z_M = 1.10
INSTALLATION_TOP_Z_M = 1.754  # 1.744 m transfer top plus 10 mm geometric margin.
SENSOR_CAPTURE_BARRIER = {
    "profile": "all_products_post_request_v1",
    "clock": "World.current_time",
    "required_products": 4,
    "initial_physics_steps": 64,
    "retry_physics_steps": 16,
    "max_cycles": 13,
    "timestamp_rounding_tolerance_s": 1e-8,
    "require_rendering_time_at_or_after_request": True,
    "require_frame_reference_advance": True,
}


def _capture_checkpoint(camera, name, started):
    """Small host-only aggregates, kept outside the returned policy sensor data."""
    now = perf_counter()
    if not hasattr(camera, "capture_host_timing"):
        camera.capture_host_timing = {
            "components": {}, "clock": "time.perf_counter",
            "scope": "Host blocking durations, no GPU synchronization. Per camera, all foreground "
                     "and background captures combined. Completed stages counted; capture_total "
                     "counts successful captures only and includes the components, so do not add "
                     "it to them. Depth/XYZ stages include native getter/readback and unprojection. "
                     "Noise stage also records calls with noise disabled. First deferred imports "
                     "are outside this timer. This is diagnostic metadata, not sensor data.",
        }
    row = camera.capture_host_timing["components"].setdefault(
        name, {"calls": 0, "wall_seconds": 0., "max_wall_seconds": 0.})
    elapsed = now - started
    row["calls"] += 1
    row["wall_seconds"] += elapsed
    row["max_wall_seconds"] = max(row["max_wall_seconds"], elapsed)
    return now


def sensor_capture_profile(name="standard"):
    """Polling cadence may change; all four freshness predicates stay identical."""
    if name not in {"standard", "adaptive"}:
        raise ValueError(f"Unknown sensor capture profile: {name}")
    profile = dict(SENSOR_CAPTURE_BARRIER)
    if name == "adaptive":
        profile.update(profile="all_products_post_request_adaptive_v1",
                       initial_physics_steps=16, max_cycles=16)
    return profile


def capture_freshness(before: dict, after: dict, request_time_s: float) -> dict:
    """Audit all native products against the physical capture request clock.

    A fresh image is not established by an application update, noisy pixels,
    or another camera's progress. Missing/nonfinite metadata fails closed.
    The 10ns tolerance only accounts for the native nanosecond time encoding.
    """
    def finite_number(value):
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError):
            return None
        return result if math.isfinite(result) and result >= 0 else None

    def reference_time(value):
        if isinstance(value, dict):
            numerator = finite_number(value.get("referenceTimeNumerator"))
            denominator = finite_number(value.get("referenceTimeDenominator"))
            if numerator is None or denominator is None or denominator <= 0:
                return None
            return finite_number(numerator / denominator)
        return finite_number(value)

    requested = finite_number(request_time_s)
    products = {}
    tolerance = SENSOR_CAPTURE_BARRIER["timestamp_rounding_tolerance_s"]
    for view in ("source", "target"):
        for name in ("camera", "projector"):
            previous = before.get(view, {}).get(name, {})
            current = after.get(view, {}).get(name, {})
            old_time = finite_number(previous.get("rendering_time"))
            new_time = finite_number(current.get("rendering_time"))
            old_frame = reference_time(previous.get("rendering_frame"))
            new_frame = reference_time(current.get("rendering_frame"))
            checks = {
                "valid_request_time": requested is not None,
                "valid_current_time": new_time is not None,
                "valid_previous_time": old_time is not None,
                "rendered_after_request": requested is not None and new_time is not None
                and new_time + tolerance >= requested,
                "rendering_time_advanced": old_time is not None and new_time is not None
                and new_time > old_time,
                "frame_reference_advanced": old_frame is not None and new_frame is not None
                and new_frame > old_frame,
            }
            products[f"{view}/{name}"] = {
                "passed": all(checks.values()), "checks": checks,
                "rendering_time_s": new_time,
                "request_lag_s": requested - new_time
                if requested is not None and new_time is not None else None,
            }
    return {"passed": all(p["passed"] for p in products.values()),
            "request_time_s": requested, "products": products}


class CaptureFreshnessError(RuntimeError):
    def __init__(self, audit):
        super().__init__("Zivid capture freshness timeout: all four native products must "
                         "advance to a frame rendered after the physical capture request")
        self.audit = audit


def wait_for_fresh_capture(before: dict, request_time_s: float, advance, read_frames,
                           *, profile="standard") -> dict:
    """Bounded physics/render barrier. Callbacks are supplied by the plant."""
    configuration = sensor_capture_profile(profile)
    history = []
    for cycle in range(configuration["max_cycles"]):
        steps = configuration[
            "initial_physics_steps" if cycle == 0 else "retry_physics_steps"
        ]
        advance(steps)
        frames = read_frames()
        freshness = capture_freshness(before, frames, request_time_s)
        history.append({"cycle": cycle, "physics_steps": steps, "frames": frames,
                        **freshness})
        audit = {"profile": configuration, "passed": freshness["passed"],
                 "request_time_s": request_time_s, "cycles": len(history),
                 "additional_cycles": cycle, "history": history}
        if freshness["passed"]:
            return audit
    raise CaptureFreshnessError(audit)


def look_at_cv(position, target) -> np.ndarray:
    """Camera-to-world extrinsics: X right, Y down, Z forward, metres."""
    p = np.asarray(position, dtype=float)
    z = np.asarray(target, dtype=float) - p
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    if np.linalg.norm(x) < 1e-8:
        x = np.array([1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    t = np.eye(4)
    t[:3, :3] = np.column_stack([x, y, z])
    t[:3, 3] = p
    return t


def enable_zivid_extension(clone_root: Path = CLONE_ROOT) -> dict[str, Any]:
    """Enable the actual cloned extension, following its demo utilities.py."""
    import omni.kit.app
    from isaacsim.core.utils.extensions import enable_extension
    from omni.ext import ExtensionPathType

    extension_path = Path(clone_root) / "source" / "isaacsim.zivid"
    if not (extension_path / "config" / "extension.toml").is_file():
        raise FileNotFoundError(f"Zivid extension not found: {extension_path}")
    manager = omni.kit.app.get_app().get_extension_manager()
    manager.add_path(str(extension_path), ExtensionPathType.DIRECT_PATH)
    if not enable_extension("isaacsim.zivid"):
        raise RuntimeError("Could not enable the cloned isaacsim.zivid extension")
    commit = subprocess.check_output(
        ["git", "-C", str(clone_root), "rev-parse", "HEAD"], text=True
    ).strip()
    return {"clone_root": str(clone_root), "commit": commit, "extension": "isaacsim.zivid"}


def prepare_casing_asset(asset_root: Path = ASSET_ROOT, *, verify: bool = True) -> Path:
    """Convert the manufacturer's millimetre STL to a reusable metre USD.

    Registration places the nominal optical centre inside the housing, with a
    70 mm near clip to avoid the opaque CAD window blocking its own sensor.
    The original mesh is preserved; no photoreal material calibration is claimed.
    """
    root = Path(asset_root)
    usd_path = root / "zivid3_xl250_casing.usdc"
    if not verify:
        # The simulation requires a real prepared asset. Loading it directly
        # avoids source hashing, acceptance audits and conversion at runtime.
        if not usd_path.is_file():
            raise FileNotFoundError(usd_path)
        return usd_path
    import trimesh
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    root.mkdir(parents=True, exist_ok=True)
    stl = root / "zivid3.stl"
    if not stl.exists():
        temporary = stl.with_suffix(".stl.part")
        urllib.request.urlretrieve(CAD_URL, temporary)
        temporary.replace(stl)
    digest = hashlib.sha256(stl.read_bytes()).hexdigest()
    manifest_path = root / "cad_manifest.json"
    if usd_path.exists() and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("source_sha256") == digest and manifest.get("adapter_version") == 2:
            return usd_path
    source = trimesh.load(stl, force="mesh", process=False)
    # STL's datum is translated relative to its CAD assembly frame. These
    # nominal offsets register the CAD against the optical-centre drawing;
    # they are visual mounting registration, never per-unit calibration.
    optical_center_stl_mm = np.array([300.5, 50.0854, 87.0])
    points = (source.vertices - optical_center_stl_mm) * np.array([-1, -1, 1]) * 0.001
    stage = Usd.Stage.CreateNew(str(usd_path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root_prim = UsdGeom.Xform.Define(stage, "/Zivid3XL250")
    stage.SetDefaultPrim(root_prim.GetPrim())
    mesh = UsdGeom.Mesh.Define(stage, "/Zivid3XL250/Casing")
    mesh.CreatePointsAttr(points.astype(np.float32))
    mesh.CreateFaceVertexCountsAttr(np.full(len(source.faces), 3, dtype=np.int32))
    mesh.CreateFaceVertexIndicesAttr(source.faces.reshape(-1).astype(np.int32))
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDoubleSidedAttr(True)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    material = UsdShade.Material.Define(stage, "/Zivid3XL250/Material")
    shader = UsdShade.Shader.Define(stage, "/Zivid3XL250/Material/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    from pxr import Sdf

    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.045, 0.05, 0.055))
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.5)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.34)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    root_prim.GetPrim().SetCustomData({"model": MODEL, "source": CAD_URL, "source_sha256": digest})
    stage.GetRootLayer().Save()
    manifest_path.write_text(
        json.dumps(
            {
                "adapter_version": 2,
                "source_url": CAD_URL,
                "source_sha256": digest,
                "source_units": "mm",
                "source_bounds_mm": source.bounds.tolist(),
                "casing_dimensions_m": (source.extents * 0.001).tolist(),
                "triangles": int(len(source.faces)),
                "optical_center_stl_mm_nominal": optical_center_stl_mm.tolist(),
                "registration": "Nominal CAD assembly registration; not measured per-unit calibration",
                "material": "Uniform matte dark metal approximation; manufacturer CAD has no textures",
                "collision": "Static convex hull of the official casing mesh",
                "output": str(usd_path),
            },
            indent=2,
        )
    )
    return usd_path


class ZividXL250:
    """One XL250 profile backed by the real cloned camera/projector engine."""

    def __init__(
        self,
        prim_path: str,
        camera_to_world,
        *,
        resolution: int = 1408,
        seed: int = 1,
        asset_root: Path = ASSET_ROOT,
        strict_range: bool = True,
        runtime_verification: str = 'full',
    ):
        from isaacsim.core.prims import SingleXFormPrim
        from isaacsim.core.utils.stage import add_reference_to_stage
        from isaacsim.zivid.camera._impl.camera_calibration import CameraCalibration
        from isaacsim.zivid.camera._impl.lensmodel import (
            CameraMatrix,
            DistortionCoefficients,
            LensModel,
        )
        from isaacsim.zivid.camera._impl.rgbd_sensor import RGBDSensor
        from isaacsim.zivid.resolution import Resolution
        from isaacsim.zivid.transforms import Rotation, Transform
        from pxr import Sdf

        if resolution not in (2816, 1408, 704):
            raise ValueError("XL250 output resolution must be 2816, 1408, or 704")
        self.prim_path = prim_path
        self.resolution = int(resolution)
        self.camera_to_world = np.asarray(camera_to_world, dtype=float).copy()
        self.strict_range = strict_range
        self.runtime_verification = runtime_verification
        self.rng = np.random.default_rng(seed)
        self.last_diagnostics: dict[str, Any] = {}
        self.calibration_audit: dict[str, Any] = {}
        add_reference_to_stage(str(prepare_casing_asset(
            asset_root, verify=runtime_verification != 'none')), prim_path)
        self.prim = SingleXFormPrim(prim_path)
        self.prim.set_world_pose(
            self.camera_to_world[:3, 3],
            Rotation.from_matrix(self.camera_to_world[:3, :3]).as_quat(),
        )
        # Do not set upstream's is_zivid_camera flag: its GUI enum cannot
        # represent Zivid 3, and must not silently relabel this profile as Zivid 2.
        self.prim.prim.CreateAttribute("zivid_custom_model", Sdf.ValueTypeNames.String).Set(MODEL)
        self.prim.prim.CreateAttribute("zivid_profile_source", Sdf.ValueTypeNames.String).Set(
            DATASHEET_URL
        )
        f = resolution / (2 * math.tan(math.radians(CAMERA_FOV_DEG / 2)))
        self.intrinsics = np.array([[f, 0, resolution / 2], [0, f, resolution / 2], [0, 0, 1]])
        lens = LensModel(
            CameraMatrix.from_array(self.intrinsics),
            DistortionCoefficients(),
            2.74e-6 * NATIVE_RESOLUTION / resolution,
            2.5,
            Resolution(resolution, resolution),
        )
        projector_w, projector_h = 1000, 720
        projector_matrix = CameraMatrix(
            projector_w / (2 * math.tan(math.radians(PROJECTOR_FOV_DEG[0] / 2))),
            projector_h / (2 * math.tan(math.radians(PROJECTOR_FOV_DEG[1] / 2))),
            projector_w / 2,
            projector_h / 2,
        )
        projector_lens = LensModel(
            projector_matrix,
            DistortionCoefficients(),
            5.4e-6,
            2.5,
            Resolution(projector_w, projector_h),
        )
        self.projector_extrinsics = Transform(
            np.array([BASELINE_M, 0.0, 0.0]),
            Rotation.from_axis_angle(np.array([0, -math.radians(5.0), 0])),
        )
        self.calibration = CameraCalibration(lens, projector_lens, self.projector_extrinsics)
        self.camera = RGBDSensor(prim_path + "/camera", lens, Transform.identity())
        self.projector = RGBDSensor(
            prim_path + "/projector", projector_lens, self.projector_extrinsics
        )

    def initialize(self) -> None:
        """Call after world.reset(). Then render at least 12 warm-up frames."""
        self.prim.initialize()
        self.camera.initialize()
        self.projector.initialize()
        self.camera.set_aperture(3.0)  # XL250 has fixed f/3.0.
        self.projector.set_aperture(0.0)
        # Upstream near=1e-13 causes own opaque CAD glass to obscure a sensor
        # located at its optical centre. All useful observations begin at 1.5m.
        self.camera.get_camera_sensor().set_clipping_range(0.07, 5.0)
        self.projector.get_camera_sensor().set_clipping_range(0.07, 5.0)
        if getattr(self, 'runtime_verification', 'full') == 'none':
            self.calibration_audit = {'checked': False, 'runtime_verification': 'none'}
        else:
            self._audit_effective_calibration()

    def _audit_effective_calibration(self) -> None:
        """Fail before capture if USD optics disagree with the delivered calibration."""
        sensor = self.camera.get_camera_sensor()
        actual_k = np.asarray(sensor.get_intrinsics_matrix(), dtype=float)
        cx, cy, fx, fy, distortion = sensor.get_opencv_pinhole_properties()
        opencv_k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
        actual_pose = self.camera.get_world_pose().to_matrix()
        for label, actual in (("USD physical", actual_k), ("OpenCV rendering", opencv_k)):
            if not np.allclose(actual, self.intrinsics, rtol=1e-6, atol=2e-4):
                raise RuntimeError(
                    f"{self.prim_path}: {label} K disagrees with policy calibration: "
                    f"{actual.tolist()} vs {self.intrinsics.tolist()}"
                )
        if not np.allclose(actual_pose, self.camera_to_world, rtol=0, atol=2e-6):
            raise RuntimeError(
                f"{self.prim_path}: effective optical pose disagrees with calibration"
            )
        if not np.allclose(distortion, 0, rtol=0, atol=1e-12):
            raise RuntimeError(
                f"{self.prim_path}: nominal undistorted profile has nonzero distortion"
            )
        projector_sensor = self.projector.get_camera_sensor()
        pcx, pcy, pfx, pfy, _ = projector_sensor.get_opencv_pinhole_properties()
        actual_projector_k = np.array([[pfx, 0, pcx], [0, pfy, pcy], [0, 0, 1]])
        expected_projector_k = self.calibration.projector_model.camera_matrix.to_array()
        if not np.allclose(actual_projector_k, expected_projector_k, rtol=1e-6, atol=2e-4):
            raise RuntimeError(
                f"{self.prim_path}: projector rendering K disagrees with ray calibration"
            )
        self.calibration_audit = {
            "passed": True,
            "effective_usd_intrinsics": actual_k.tolist(),
            "effective_opencv_intrinsics": opencv_k.tolist(),
            "max_intrinsic_difference_pixels": float(np.max(np.abs(actual_k - self.intrinsics))),
            "max_optical_transform_difference": float(
                np.max(np.abs(actual_pose - self.camera_to_world))
            ),
            "effective_projector_opencv_intrinsics": actual_projector_k.tolist(),
            "zero_distortion_verified": True,
        }

    def capture(self, *, add_noise: bool = True) -> dict[str, np.ndarray]:
        """Return only RGB-D and calibrated transforms; do not advance simulation."""
        from isaacsim.zivid.camera._impl.zivid_camera_impl import _points_visible
        from isaacsim.zivid.frame import Frame
        from calibrated_unprojection import sensor_xyz

        capture_started = checkpoint = perf_counter()
        rgb = self.camera.get_data_rgb()
        checkpoint = _capture_checkpoint(self, "rgb_getter", checkpoint)
        xyz = sensor_xyz(self.camera)
        checkpoint = _capture_checkpoint(self, "camera_depth_and_xyz", checkpoint)
        projector_xyz = sensor_xyz(self.projector)
        checkpoint = _capture_checkpoint(self, "projector_depth_and_xyz", checkpoint)
        verify = getattr(self, 'runtime_verification', 'full') != 'none'
        raw_diagnostics = {
            "raw_rgb_sha256": hashlib.sha256(np.ascontiguousarray(rgb).tobytes()).hexdigest(),
            "raw_camera_xyz_sha256": hashlib.sha256(
                np.ascontiguousarray(xyz).tobytes()).hexdigest(),
            "raw_projector_xyz_sha256": hashlib.sha256(
                np.ascontiguousarray(projector_xyz).tobytes()).hexdigest(),
        } if verify else {}
        for name, points in (("camera", xyz), ("projector", projector_xyz)) if verify else ():
            raw_depth = points[..., 2]
            raw_valid = np.isfinite(points).all(axis=-1) & (raw_depth > 0)
            raw_diagnostics[f"raw_{name}_xyz_valid_fraction"] = float(raw_valid.mean())
            raw_diagnostics[f"raw_{name}_depth_range_m"] = (
                [float(raw_depth[raw_valid].min()), float(raw_depth[raw_valid].max())]
                if raw_valid.any()
                else None
            )
        if rgb is None or np.asarray(rgb).shape[:2] != (self.resolution, self.resolution):
            raise RuntimeError(
                "Zivid camera has no image yet; initialize and render warm-up frames"
            )
        checkpoint = _capture_checkpoint(self, "raw_diagnostics", checkpoint)
        visible = _points_visible(xyz, projector_xyz, self.calibration)
        checkpoint = _capture_checkpoint(self, "projector_visibility", checkpoint)
        frame = Frame(np.asarray(rgb)[..., :3], np.where(visible[..., None], xyz, np.nan))
        rgb = frame.get_data_rgb(clone=True)
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb * (255 if rgb.max(initial=0) <= 1 else 1), 0, 255).astype(np.uint8)
        depth = frame.get_data_xyz()[..., 2].astype(np.float32)
        finite = np.isfinite(depth) & (depth > 0)
        within_range = (
            finite & (depth >= RECOMMENDED_RANGE_M[0]) & (depth <= RECOMMENDED_RANGE_M[1])
        )
        self.last_diagnostics = {
            **raw_diagnostics,
            "projector_visible_fraction": float(finite.mean()),
            "within_recommended_range_fraction": float(within_range.mean()),
            "range_rejected_fraction": float((finite & ~within_range).mean()),
            "raw_rendered_depth_range_m": [float(depth[finite].min()), float(depth[finite].max())]
            if finite.any()
            else None,
        } if verify else {'runtime_verification': 'none', 'quality_diagnostics_checked': False}
        # Keep the historical field for recorded-report compatibility. Its
        # values are already projector masked, unlike the raw component arrays.
        if verify:
            self.last_diagnostics["projector_visible_depth_range_m"] = self.last_diagnostics[
                "raw_rendered_depth_range_m"
            ]
        valid = within_range if self.strict_range else finite
        checkpoint = _capture_checkpoint(self, "frame_and_range", checkpoint)
        if add_noise:
            # Declared approximation: quadratic range noise anchored at the
            # manufacturer's 0.25mm focus precision, not an emulated SDK solver.
            sigma = 0.00025 * (np.where(valid, depth, 2.5) / 2.5) ** 2
            depth += self.rng.normal(0, sigma, depth.shape).astype(np.float32)
            depth = np.round(depth / 0.00025) * 0.00025
            valid &= self.rng.random(depth.shape) >= 0.004
            rgb = np.clip(rgb.astype(float) + self.rng.normal(0, 1.0, rgb.shape), 0, 255).astype(
                np.uint8
            )
        checkpoint = _capture_checkpoint(self, "noise", checkpoint)
        if self.strict_range:
            valid &= (depth >= RECOMMENDED_RANGE_M[0]) & (depth <= RECOMMENDED_RANGE_M[1])
        depth[~valid] = 0
        if verify:
            self.last_diagnostics.update(
                delivered_valid_depth_range_m=[float(depth[valid].min()), float(depth[valid].max())]
                if valid.any()
                else None,
                delivered_valid_fraction=float(valid.mean()),
                delivered_invalid_fraction=float((~valid).mean()),
                noise_applied=bool(add_noise),
            )
        else:
            self.last_diagnostics['noise_applied'] = bool(add_noise)
        payload = {
            "rgb": rgb,
            "depth": depth,
            "intrinsics": self.intrinsics.copy(),
            "camera_to_world": self.camera_to_world.copy(),
        }
        _capture_checkpoint(self, "final_diagnostics_and_payload", checkpoint)
        _capture_checkpoint(self, "capture_total", capture_started)
        return payload

    def coverage(self, corners_world) -> dict[str, Any]:
        """Offline installation audit of planned envelope, never policy input."""
        points = np.asarray(corners_world, dtype=float)
        pc = (points - self.camera_to_world[:3, 3]) @ self.camera_to_world[:3, :3]
        pixels = pc @ self.intrinsics.T
        pixels = pixels[:, :2] / pixels[:, 2:3]
        in_camera = (pc[:, 2] > 0) & np.all((pixels >= 0) & (pixels < self.resolution), axis=1)
        in_range = (pc[:, 2] >= RECOMMENDED_RANGE_M[0]) & (pc[:, 2] <= RECOMMENDED_RANGE_M[1])
        proj = (pc - self.projector_extrinsics.t) @ self.projector_extrinsics.rot.to_matrix()
        pk = self.calibration.projector_model.camera_matrix.to_array()
        puv = proj @ pk.T
        puv = puv[:, :2] / puv[:, 2:3]
        pres = np.array(self.calibration.projector_model.resolution.as_tuple())
        in_projector = (proj[:, 2] > 0) & np.all((puv >= 0) & (puv < pres), axis=1)
        return {
            "all_corners_in_camera": bool(in_camera.all()),
            "all_corners_in_projector": bool(in_projector.all()),
            "all_corners_in_recommended_range": bool(in_range.all()),
            "camera_depth_range_m": [float(pc[:, 2].min()), float(pc[:, 2].max())],
            "projector_depth_range_m": [float(proj[:, 2].min()), float(proj[:, 2].max())],
            "pixel_bounds": [pixels.min(axis=0).tolist(), pixels.max(axis=0).tolist()],
            "projector_pixel_bounds": [puv.min(axis=0).tolist(), puv.max(axis=0).tolist()],
            "minimum_projector_image_margin_pixels": float(np.minimum(puv, pres - puv).min()),
            "minimum_image_margin_pixels": float(
                np.minimum(pixels, self.resolution - pixels).min()
            ),
            "corners_checked": len(points),
            "excludes_occlusion": True,
        }

    def destroy(self) -> None:
        self.camera.destroy()
        self.projector.destroy()


class ZividRig:
    """Two fixed 3m optical-height cameras, one for each pallet of a station.

    station_floor_xyz is the floor origin, not the raised robot base. The pair
    provides views of both pallets at each observation. Geometric coverage
    includes a payload at transfer height; dynamic occlusion is not ruled out.
    """

    def __init__(
        self,
        name: str,
        station_floor_xyz,
        *,
        prim_path: str | None = None,
        source_y: float = -0.625,
        target_y: float = 0.625,
        pallet_x: float = 0.625,
        camera_mount: str = "oblique",
        camera_height_m: float = 3.0,
        observation_top_z_m: float = INSTALLATION_TOP_Z_M,
        source_pallet_size_m=(0.8, 1.2, 0.144),
        source_pallet_offset_xy_m=(0.,0.),
        resolution: int = 1408,
        seed: int = 1,
        data_root: Path = ASSET_ROOT,
        clone_root: Path = CLONE_ROOT,
        runtime_verification: str = 'full',
    ):
        self.name = name
        self.runtime_verification = runtime_verification
        if camera_mount not in {"oblique", "overhead"}:
            raise ValueError("Unknown camera mounting profile")
        self.camera_mount = camera_mount
        if not math.isfinite(camera_height_m) or (runtime_verification != 'none'
                                                  and camera_height_m <= INSTALLATION_TOP_Z_M):
            raise ValueError("Camera optical height must be finite and above the work envelope")
        self.camera_height_m = float(camera_height_m)
        if not math.isfinite(observation_top_z_m) or (runtime_verification != 'none'
                                                     and observation_top_z_m < 1.344):
            raise ValueError("Observation envelope must include the full initial stack")
        self.observation_top_z_m = float(observation_top_z_m)
        self.station_floor_xyz = np.asarray(station_floor_xyz, dtype=float)
        source_size = np.asarray(source_pallet_size_m, dtype=float)
        source_offset = np.asarray(source_pallet_offset_xy_m,dtype=float)
        if source_offset.shape != (2,) or not np.isfinite(source_offset).all():
            raise ValueError("Source pallet offset must have two finite coordinates")
        if source_size.shape != (3,) or not np.isfinite(source_size).all() or np.any(source_size <= 0):
            raise ValueError("Source pallet dimensions must be three finite positive lengths")
        self.extension = enable_zivid_extension(clone_root)
        self.cameras: dict[str, ZividXL250] = {}
        self._coverage = {}
        self._transit_coverage = {}
        prim_path = prim_path or f"/World/Sensors/{name}"
        for i, (key, py) in enumerate((("source", source_y), ("target", target_y))):
            offset = source_offset if key == "source" else np.zeros(2)
            px,py = pallet_x+offset[0],py+offset[1]
            optical_x = px
            if camera_mount == "oblique":
                # Preserve the nominal camera-to-pallet separation under either pallet translation.
                optical_x += (CAMERA_OFFSET_X_M if key == "source" else TARGET_CAMERA_OFFSET_X_M) - .625
            optical = self.station_floor_xyz + np.array([optical_x, py, self.camera_height_m])
            target = self.station_floor_xyz + np.array([px, py, CAMERA_LOOK_AT_Z_M])
            camera = ZividXL250(
                f"{prim_path}/{key}",
                look_at_cv(optical, target),
                resolution=resolution,
                seed=seed + i,
                asset_root=data_root,
                runtime_verification=runtime_verification,
            )
            camera.runtime_verification = runtime_verification
            self.cameras[key] = camera
            sx, sy, deck_z = source_size if key == "source" else (0.8, 1.2, 0.144)
            envelope = np.array(
                [
                    self.station_floor_xyz + np.array([x, y, z])
                    for x in (px - sx / 2, px + sx / 2)
                    for y in (py - sy / 2, py + sy / 2)
                    for z in (deck_z, self.observation_top_z_m)
                ]
            )
            self._coverage[key] = camera.coverage(envelope)
            transit_envelope = np.array([
                self.station_floor_xyz + np.array([x, y, z])
                for x in (px - sx / 2, px + sx / 2)
                for y in (py - sy / 2, py + sy / 2)
                for z in (deck_z, INSTALLATION_TOP_Z_M)])
            self._transit_coverage[key] = camera.coverage(transit_envelope)
            self._transit_coverage[key]["envelope_floor_z_m"] = [float(deck_z), INSTALLATION_TOP_Z_M]
            self._transit_coverage[key]["role"] = "Diagnostic; continuous transit visibility is not claimed"
            self._coverage[key]["envelope_floor_z_m"] = [float(deck_z), self.observation_top_z_m]
            self._coverage[key]["envelope_xy_size_m"] = [float(sx), float(sy)]
            self._coverage[key]["includes_nominal_held_payload_at_transfer_height"] = (
                self.observation_top_z_m >= INSTALLATION_TOP_Z_M)
            if runtime_verification != 'none' and camera_mount == "oblique" and not all(
                self._coverage[key][k]
                for k in (
                    "all_corners_in_camera",
                    "all_corners_in_projector",
                    "all_corners_in_recommended_range",
                )
            ):
                raise ValueError(
                    f"Camera {name}/{key} misses pallet height envelope: {self._coverage[key]}"
                )

    def initialize(self) -> None:
        for camera in self.cameras.values():
            camera.initialize()

    def capture(self, *, add_noise: bool = True) -> dict[str, dict[str, np.ndarray]]:
        return {name: camera.capture(add_noise=add_noise) for name, camera in self.cameras.items()}

    def set_updates_enabled(self, enabled: bool) -> None:
        """Toggle actual rendering of both RGB cameras and both projectors.

        This must follow initialize(). Isaac Camera.pause() stops acquisition
        callbacks only; it does not disable render-product GPU work. The native
        HydraTexture API used here is also used by NVIDIA's Replicator examples.
        After enabling, the plant must render fresh frames before capture().
        """
        setters = []
        for name, camera in self.cameras.items():
            for kind, sensor in (("camera", camera.camera), ("projector", camera.projector)):
                native = sensor.get_camera_sensor()
                product = getattr(native, "_render_product", None)
                texture = getattr(product, "hydra_texture", None)
                setter = getattr(texture, "set_updates_enabled", None)
                if not callable(setter):
                    raise RuntimeError(
                        f"{self.name}/{name}/{kind}: initialized Isaac render product with "
                        "HydraTexture.set_updates_enabled is required"
                    )
                setters.append(setter)
        for setter in setters:
            setter(bool(enabled))

    def metadata(self) -> dict[str, Any]:
        return {
            "camera_mount": self.camera_mount,
            "camera_height_m": self.camera_height_m,
            "required_observation_top_z_m": self.observation_top_z_m,
            "transit_top_z_m": 1.744,
            "transit_top_camera_distance_m": self.camera_height_m - 1.744,
            "coverage_policy": "Record true coverage; overhead coverage gaps are not hidden",
            "model": MODEL,
            "profile_is_upstream_native": False,
            "profile_basis": "Manufacturer datasheet nominal optics; no per-unit calibration supplied",
            "extension": self.extension,
            "datasheet": DATASHEET_URL,
            "cad_source": CAD_URL,
            "camera_fov_degrees": CAMERA_FOV_DEG,
            "projector_fov_degrees": list(PROJECTOR_FOV_DEG),
            "baseline_m": BASELINE_M,
            "native_resolution": [NATIVE_RESOLUTION, NATIVE_RESOLUTION],
            "recommended_depth_range_m": list(RECOMMENDED_RANGE_M),
            "range_enforcement": "Out-of-range depth pixels are invalid (zero)",
            "fnumber": 3.0,
            "limitations": [
                "Custom Zivid 3 profile, not vendor-validated Zivid 3 simulation",
                "Pinhole intrinsics derived from nominal FOV; distortion is zero, not factory calibration",
                "Projector resolution is a render approximation; FOV/baseline/toe-in follow datasheet",
                "Depth noise is an explicit approximation, not structured-light reconstruction or SDK HDR",
                "No simulation of exposure timing, motion corruption, thermal drift or camera interference",
                "CAD visual registration and uniform material are nominal approximations",
            ],
            "cameras": {
                name: {
                    "prim_path": camera.prim_path,
                    "optical_position_world_m": camera.camera_to_world[:3, 3].tolist(),
                    "camera_to_world": camera.camera_to_world.tolist(),
                    "intrinsics": camera.intrinsics.tolist(),
                    "resolution": [camera.resolution, camera.resolution],
                    "installation_coverage": self._coverage[name],
                    "full_transit_envelope_coverage": self._transit_coverage[name],
                    "effective_calibration_audit": camera.calibration_audit,
                    "latest_frame_diagnostics": camera.last_diagnostics,
                    "capture_host_timing": getattr(camera, "capture_host_timing", None),
                }
                for name, camera in self.cameras.items()
            },
        }

    def destroy(self) -> None:
        for camera in self.cameras.values():
            camera.destroy()


def save_coverage_overlay(
    frame: dict[str, np.ndarray],
    destination: Path,
    *,
    pallet_center_base: tuple[float, float],
    pallet_deck_base_z: float,
    camera_label: str = "Zivid XL250",
) -> dict[str, Any]:
    """Annotate a real sensor frame with the planned pallet-height envelope.

    Offline commissioning visualization only. The known installation envelope
    is never a detector, segmentation mask, pose estimate, or policy input.
    """
    from PIL import Image, ImageDraw, ImageFont

    rgb = np.asarray(frame["rgb"], dtype=np.uint8)
    t = np.asarray(frame["camera_to_base"], dtype=float)
    k = np.asarray(frame["intrinsics"], dtype=float)
    px, py = pallet_center_base
    corners_xy = [
        (px - 0.4, py - 0.6),
        (px + 0.4, py - 0.6),
        (px + 0.4, py + 0.6),
        (px - 0.4, py + 0.6),
    ]
    corners = np.array(
        [[x, y, z] for z in (pallet_deck_base_z, pallet_deck_base_z + 1.2) for x, y in corners_xy]
    )
    optical = (corners - t[:3, 3]) @ t[:3, :3]
    pixels = optical @ k.T
    pixels = pixels[:, :2] / pixels[:, 2:3]
    height, width = rgb.shape[:2]
    in_frame = (optical[:, 2] > 0) & np.all((pixels >= 0) & (pixels < [width, height]), axis=1)
    image = Image.fromarray(rgb).convert("RGBA")
    overlay = Image.new("RGBA", image.size)
    draw = ImageDraw.Draw(overlay)
    font_path = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    font = ImageFont.truetype(font_path, max(16, width // 56))
    small = ImageFont.truetype(font_path, max(13, width // 70))
    line_width = max(2, width // 350)
    colors = [(255, 186, 70, 255), (70, 231, 242, 255)]
    xy = [tuple(map(float, p)) for p in pixels]
    for layer, color in enumerate(colors):
        offset = 4 * layer
        draw.line(xy[offset : offset + 4] + [xy[offset]], fill=color, width=line_width)
        for idx in range(offset, offset + 4):
            u, v = xy[idx]
            radius = max(5, width // 200)
            draw.ellipse((u - radius, v - radius, u + radius, v + radius), fill=color)
            draw.text(
                (u + radius + 4, v - 15),
                str(idx + 1),
                font=font,
                fill=color,
                stroke_width=2,
                stroke_fill=(10, 10, 10, 255),
            )
    for start, end in zip(xy[:4], xy[4:], strict=True):
        for alpha in np.arange(0, 1, 0.08):
            a = np.array(start) * (1 - alpha) + np.array(end) * alpha
            beta = min(alpha + 0.035, 1)
            b = np.array(start) * (1 - beta) + np.array(end) * beta
            draw.line([tuple(a), tuple(b)], fill=(240, 240, 240, 180), width=max(1, line_width - 1))
    margin = float(np.minimum(pixels, np.array([width, height]) - pixels).min())
    depth = np.asarray(frame["depth"])
    valid = np.isfinite(depth) & (depth > 0)
    ranges = [float(depth[valid].min()), float(depth[valid].max())] if valid.any() else None
    bar = max(98, height // 11)
    draw.rectangle((0, height - bar, width, height), fill=(8, 14, 20, 225))
    draw.text(
        (18, height - bar + 9),
        f"{camera_label} | installation envelope — not perception",
        font=font,
        fill=(245, 245, 245, 255),
    )
    draw.text(
        (18, height - bar + 43),
        "Orange: pallet deck   Cyan: box stack top (+1.200 m)   Dashed: height extent",
        font=small,
        fill=(235, 235, 235, 255),
    )
    draw.text(
        (18, height - bar + 72),
        f"Corners in image: {in_frame.sum()}/8 | Minimum margin: {margin:.1f} px | Valid RGB-D: {valid.mean():.1%}",
        font=small,
        fill=(235, 235, 235, 255),
    )
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    Image.alpha_composite(image, overlay).convert("RGB").save(destination)
    result = {
        "image": str(destination),
        "annotation_type": "planned installation envelope; not perception/ground-truth object annotation",
        "corners_in_image": int(in_frame.sum()),
        "corners_camera_depth_m": optical[:, 2].tolist(),
        "corners_pixel_xy": pixels.tolist(),
        "minimum_image_margin_pixels": margin,
        "delivered_valid_depth_range_m": ranges,
        "delivered_valid_fraction": float(valid.mean()),
    }
    destination.with_suffix(".json").write_text(json.dumps(result, indent=2))
    return result
