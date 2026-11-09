"""Warehouse or H1 debug cell. Only this process imports USD and PhysX."""

import hashlib
import json
import threading
from copy import deepcopy
from pathlib import Path

import numpy as np
import omni.physx
import omni.usd
from camera_topology import native_pair_rgb, set_pair_updates, station_camera_indices
from isaacsim.core.api import World
from isaacsim.core.prims import SingleArticulation, SingleRigidPrim
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.surface_gripper import GripperView
from isaacsim.robot.surface_gripper.bindings._surface_gripper import GripperStatus
from isaacsim.sensors.camera import Camera
from kinematics import Kinematics
from looks import export_textured
from PIL import Image
from pxr import PhysicsSchemaTools, PhysxSchema, UsdGeom, UsdPhysics
from robot_control import (
    DAMPING_NMS_PER_RAD,
    STIFFNESS_NM_PER_RAD,
    CalibratedGravity,
    angular_gain_to_usd,
)
from scene import (
    box,
    build_carton,
    build_pallet,
    build_room,
    make_materials,
    pedestal,
    portable_robot_paint,
    workspace_ring,
)
from scipy.spatial.transform import Rotation
from sensor_contract import look_at_cv, validate_observation
from settling import evaluate_settling

from assets import CUPS, transform

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = Path("@@DATA_ROOT@@")


class WarehousePlant:
    def __init__(self, app, output, *, video=False, seed=1, sensor_resolution=1408,
                 camera_mount="overhead", camera_height_m=3.2, observation_top_z_m=1.754,
                 source_layout=None, capture_profile="standard", initial_home_branch="standard",
                 initial_home_station_indices=None, camera_topology="all",
                 camera_station_indices=None, joint_velocity_feedforward=False,
                 lift100=False, lift100_extension_m=.120, lift100_visual_asset=None,
                 runtime_verification='full', gui=False, scene_updates='physics',
                 scene_profile='warehouse'):
        from layout import (
            A0912_BASES,
            BOX_SIZE,
            H2017_BASE_Z,
            H2017_BASES,
            HOME_TCP_LOCAL,
            PALLET_SIZE,
            carton_centers,
            pallet_center,
            scene_profile_configuration,
        )
        self.scene_profile_metadata = scene_profile_configuration(
            scene_profile, camera_topology=camera_topology,
            camera_station_indices=camera_station_indices,
            home_station_indices=initial_home_station_indices,
            source_layout=source_layout, lift100=lift100)
        self.scene_profile = scene_profile
        if runtime_verification not in ('full', 'none'):
            raise ValueError('Unknown runtime verification mode')
        self.runtime_verification = runtime_verification
        if scene_updates not in ('physics', 'render'):
            raise ValueError('Unknown scene output update mode')
        self._scene_output = None
        if scene_updates == 'render':
            import carb.settings
            from scene_output import DeferredSceneOutput

            self._scene_output = DeferredSceneOutput(carb.settings.get_settings(), self._publish_native_scene)
        self.app, self.output = app, Path(output)
        self.gui_enabled = bool(gui)
        self.gui_render_interval_s = .05
        self._last_render_started_s = -float('inf')
        self.source_layout = deepcopy(source_layout)
        self.lift100_metadata = None
        if type(lift100) is not bool:
            raise ValueError('Lift100 selection must be boolean')
        if lift100:
            from lift100 import lift100_configuration, lift100_pallet_clearance
            from lift100_scene import build_lift100, bundled_lift100_asset

            if scene_profile == 'h1-debug':
                # The existing dimensioned proxy keeps the same support
                # envelope without loading the optional manufacturer mesh.
                lift100_visual_asset = None
            else:
                lift100_visual_asset = (bundled_lift100_asset(ROOT) if lift100_visual_asset is None
                                        else Path(lift100_visual_asset))
                if not lift100_visual_asset.is_file():
                    raise FileNotFoundError(lift100_visual_asset)
            h1_source = (self.source_layout if self.source_layout
                         and self.source_layout['station_index'] == 0 else None)
            self.lift100_metadata = lift100_configuration(
                extension_m=lift100_extension_m, base_xy=H2017_BASES[0][:2],
                payload_mass_kg=max((float(c['mass_kg']) for c in h1_source['cartons']),
                                   default=3.) if h1_source else 4.,
                verify=runtime_verification != 'none')
            if runtime_verification != 'none' and not np.isclose(
                              self.lift100_metadata['world_from_robot_base'][2][3], H2017_BASE_Z,
                              atol=1e-9, rtol=0.):
                raise ValueError('Commissioned stationary Lift100 must preserve the .85 m robot base datum')
            pallet_parts = (deepcopy(h1_source['pallet_parts_world'])
                            if h1_source and h1_source.get('pallet_parts_world') else [
                                {'name': 'source', 'size_m': (h1_source['pallet_size_m']
                                    if h1_source else PALLET_SIZE), 'center_world_m': (
                                    h1_source['source_pallet_center_world_m'] if h1_source
                                    else pallet_center(0, 'source'))}])
            pallet_parts.append({'name': 'target', 'size_m': PALLET_SIZE,
                                 'center_world_m': pallet_center(0, 'destination')})
            self.lift100_metadata['pallet_clearance'] = (lift100_pallet_clearance(
                self.lift100_metadata, pallet_parts) if runtime_verification != 'none' else
                {'checked': False, 'runtime_verification': 'none'})
            if runtime_verification != 'none' and not self.lift100_metadata['pallet_clearance']['passed']:
                raise ValueError('Calibrated pallet parts overlap the Lift100 support footprint')
        self.output.mkdir(parents=True, exist_ok=True)
        self.tick = self.frames = 0
        self.main_thread = threading.get_ident()
        self.capture_requested = False
        from zivid_sensor import sensor_capture_profile

        sensor_capture_profile(capture_profile)
        self.capture_profile = capture_profile
        self.camera_topology = camera_topology
        if type(joint_velocity_feedforward) is not bool:
            raise ValueError("Joint velocity feedforward must be boolean")
        self.joint_velocity_feedforward = joint_velocity_feedforward
        self.camera_station_indices = station_camera_indices(
            camera_topology, len(self.scene_profile_metadata['instantiated_station_indices']),
            camera_station_indices)
        self.active = self.camera_station_indices[0]
        self.video_native_frames = {}
        self.contacts = []
        self.cup_contact_audit = {}
        self.contact_subscription = None
        self.max_velocity_ratio = 0.0
        self.kin = Kinematics()
        self.gravity_model = CalibratedGravity()
        self.world = World(
            physics_dt=1 / 240,
            rendering_dt=1 / 30,
            stage_units_in_meters=1.0,
            backend="numpy",
            device="cpu",
        )
        self.stage = omni.usd.get_context().get_stage()
        self.stage.DefinePrim("/World", "Xform")
        self.stage.SetDefaultPrim(self.stage.GetPrimAtPath("/World"))
        self.materials = make_materials(self.stage)
        build_room(self.stage, self.materials, scene_profile=scene_profile)
        self.robots, self.grippers, self.bases, self.boxes, self.box_meta = [], [], [], [], []
        hasset = DATA / "outputs/final/h2017_vision_assets/h2017_six_cup_pbr.usdc"
        aasset = DATA / "assets/warehouse/a0912_stationary.usdc"
        for i in self.scene_profile_metadata['instantiated_station_indices']:
            base = H2017_BASES[i]
            base = np.asarray(base, dtype=float)
            if len(base) == 2:
                base = np.r_[base, H2017_BASE_Z]
            self.bases.append(base)
            station = f"/World/Stations/H{i + 1}"
            self.stage.DefinePrim(station, "Xform").GetReferences().AddReference(str(hasset))
            path = station + "/Robot"
            root = self.stage.DefinePrim(path, "Xform")
            transform(root, base)
            if lift100 and i == 0:
                self.lift100_metadata['scene'] = build_lift100(
                    self.stage, station + '/Lift100', self.lift100_metadata,
                    visual_asset=lift100_visual_asset)
            else:
                pedestal(self.stage, station + "/Pedestal", base, self.materials)
            self.robots.append(
                self.world.scene.add(SingleArticulation(path, name=f"h2017_{i + 1}"))
            )
            self.grippers.append(GripperView(paths=path + "/SurfaceGripper"))
            if scene_profile == 'warehouse':
                workspace_ring(
                    self.stage, station + "/Envelope", base[:2], 1.7, self.materials["yellow"]
                )
            for name, key in [("Source", "source"), ("Target", "destination")]:
                imported = (self.source_layout if self.source_layout
                            and self.source_layout["station_index"] == i and key == "source" else {})
                build_pallet(
                    self.stage,
                    station + "/" + name + "Pallet",
                    np.asarray(imported.get("source_pallet_center_world_m", pallet_center(i, key)))[:2],
                    self.materials,
                    imported_parts_world=imported.get("pallet_parts_world"),
                    imported_spec=imported,
                )
            specs = (self.source_layout["cartons"]
                     if self.source_layout and self.source_layout["station_index"] == i else [
                         {"initial_xyz": list(center), "dimensions_m": list(BOX_SIZE),
                          "initial_quaternion_wxyz": [1., 0., 0., 0.], "mass_kg": 4.0}
                         for center in carton_centers(i)])
            for index, spec in enumerate(specs):
                pos = np.asarray(spec["initial_xyz"])
                path = f"{station}/Cartons/Box{index:02d}"
                build_carton(self.stage, path, pos, spec["dimensions_m"], self.materials, index,
                             orientation_wxyz=spec["initial_quaternion_wxyz"],
                             mass_kg=spec["mass_kg"], physics=spec.get("physics"),
                             inertia_kg_m2=spec.get("inertia_kg_m2"),
                             center_of_mass_m=spec.get("center_of_mass_m"))
                body = self.world.scene.add(SingleRigidPrim(path, name=f"h{i + 1}_box{index}"))
                self.boxes.append(body)
                self.box_meta.append(
                    {
                        **deepcopy(spec),
                        "station": i,
                        "index": index,
                        "initial_xyz": pos.tolist(),
                    }
                )
        self.idle_robots = []
        for i in self.scene_profile_metadata['idle_robot_indices']:
            base = A0912_BASES[i]
            base = np.asarray(base, dtype=float)
            if len(base) == 2:
                base = np.r_[base, 0.0]
            path = f"/World/IdleRobots/A{i + 1}"
            prim = self.stage.DefinePrim(path, "Xform")
            prim.GetReferences().AddReference(str(aasset))
            transform(prim, base)
            portable_robot_paint(self.stage, path)
            self.idle_robots.append(prim)
            workspace_ring(
                self.stage,
                f"/World/IdleRobots/EnvelopeA{i + 1}",
                base[:2],
                1.2,
                self.materials["blue"],
            )
        self.scene_profile_metadata.update(
            instantiated_h2017_count=len(self.robots),
            instantiated_a0912_count=len(self.idle_robots),
            instantiated_carton_count=len(self.boxes),
            carton_count_by_station={str(i): sum(row['station'] == i for row in self.box_meta)
                                    for i in self.scene_profile_metadata['instantiated_station_indices']},
        )
        for p in self.stage.Traverse():
            if p.IsA(UsdPhysics.RevoluteJoint) and "/Stations/" in str(p.GetPath()):
                drive = UsdPhysics.DriveAPI.Get(p, "angular")
                drive.CreateTypeAttr("force")
                drive.CreateStiffnessAttr(float(angular_gain_to_usd(STIFFNESS_NM_PER_RAD)))
                drive.CreateDampingAttr(float(angular_gain_to_usd(DAMPING_NMS_PER_RAD)))
            # TGS: use the documented velocity-iteration recommendation and
            # apply external forces at each position iteration. The preserved
            # final-stack comparison is in validation/diagnose_final_settling.py.
            for schema in (PhysxSchema.PhysxRigidBodyAPI, PhysxSchema.PhysxArticulationAPI):
                if p.HasAPI(schema):
                    schema(p).CreateSolverVelocityIterationCountAttr(1)
            if p.IsA(UsdPhysics.Scene):
                physics_scene = PhysxSchema.PhysxSceneAPI.Apply(p)
                physics_scene.CreateSolverTypeAttr("TGS")
                # Full contact manifolds avoid the measured sparse PCM contact
                # persisting while a slightly tilted carton crosses its support.
                # Same geometry/material/mass; see release_probe_15 diagnostic.
                physics_scene.CreateCollisionSystemAttr("SAT")
                physics_scene.CreateEnableExternalForcesEveryIterationAttr(True)
            # A report on either participant captures every robot contact.
            # Carton/carton contacts need no Python callback; their physical
            # states are still integrated and checked by the offline evaluator.
            if p.HasAPI(UsdPhysics.RigidBodyAPI) and "/Robot/" in str(p.GetPath()):
                PhysxSchema.PhysxContactReportAPI.Apply(p).CreateThresholdAttr(0.0)
        self._create_cameras(sensor_resolution=sensor_resolution, seed=seed,
                             camera_mount=camera_mount, camera_height_m=camera_height_m,
                             observation_top_z_m=observation_top_z_m)
        if scene_profile == 'h1-debug' and self.gui_enabled:
            self._set_debug_view()
        self.world.reset()
        from initial_posture import station_home_joints

        selected = (list(range(len(self.robots))) if initial_home_station_indices is None
                    else list(initial_home_station_indices))
        homes, self.initial_home_posture = station_home_joints(
            self.kin, HOME_TCP_LOCAL, len(self.robots), selected, initial_home_branch,
            verify=runtime_verification != 'none')
        self.q_home = homes[0].copy()
        self.nominal_joint_targets = [q.copy() for q in homes]
        for index, robot in enumerate(self.robots):
            robot.set_joint_positions(homes[index])
            robot.set_joint_velocities(np.zeros(6))
            self.command_joints(index, homes[index])
        for camera in (self.review_camera, self.overview_camera):
            if camera is not None:
                camera.initialize()
        for rig in self.rigs:
            if rig is not None:
                rig.initialize()
        self.video = None
        self.step(480)
        for _ in range(12):
            self.render_scene()
        self.contact_subscription = (
            omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(
                self.audit_contact
            )
        )
        self.snapshot("ready")
        self.overview("overview", snapshot_name="ready")
        (self.output / "zivid_metadata.json").write_text(
            json.dumps([r.metadata() for r in self.rigs if r is not None], indent=2)
        )
        if video:
            import imageio.v2 as iio

            self.video = iio.get_writer(
                str(self.output / "rollout.mp4"),
                fps=15,
                codec="libx264",
                quality=7,
                macro_block_size=16,
            )
        self.set_render_products()

    def _set_debug_view(self):
        """Frame H1 in the GUI without allocating another sensor or render product."""
        from isaacsim.core.utils.viewports import set_camera_view

        set_camera_view(eye=np.array([5.1, -2.4, 3.6]),
                        target=np.array([2.15, 1.8, .9]))
        # The viewport utility can return without a window during startup;
        # this records the request, not evidence of a displayed frame.
        self.scene_profile_metadata['gui_view_request'] = 'h1_workcell_perspective'

    def _create_cameras(self, *, sensor_resolution, seed, camera_mount,
                        camera_height_m, observation_top_z_m):
        from layout import station_pallets_local
        from zivid_sensor import ZividRig

        self.rigs = [None] * len(self.bases)
        for i in self.camera_station_indices:
            base = self.bases[i]
            local = station_pallets_local(i)
            self.rigs[i] = ZividRig(
                f"h{i + 1}",
                [base[0], base[1], 0.0],
                pallet_x=local["source"][0],
                source_y=local["source"][1],
                target_y=local["destination"][1],
                resolution=sensor_resolution,
                seed=seed + i,
                camera_mount=camera_mount,
                camera_height_m=camera_height_m,
                observation_top_z_m=observation_top_z_m,
                source_pallet_size_m=(self.source_layout["pallet_size_m"]
                                      if self.source_layout and self.source_layout["station_index"] == i
                                      else (0.8, 1.2, 0.144)),
                source_pallet_offset_xy_m=(self.source_layout["source_offset_xy_m"]
                                          if self.source_layout and self.source_layout["station_index"] == i
                                          else (0.,0.)),
                runtime_verification=getattr(self, 'runtime_verification', 'full'),
            )
        for i in self.camera_station_indices:
            for name in ("Source", "Target"):
                camera_position = self.rigs[i].cameras[name.lower()].camera_to_world[:3, 3]
                mount_bottom = float(camera_position[2]) + 0.03
                mount_top = 3.49
                box(
                    self.stage,
                    f"/World/SensorMounts/H{i + 1}{name}",
                    [0.04, 0.04, mount_top - mount_bottom],
                    [camera_position[0], camera_position[1], (mount_top + mount_bottom) / 2],
                    self.materials["metal"],
                )
                box(
                    self.stage,
                    f"/World/SensorMounts/H{i + 1}{name}CeilingPlate",
                    [0.12, 0.12, 0.025],
                    [camera_position[0], camera_position[1], 3.4875],
                    self.materials["metal"],
                )
        self.review_camera = self.overview_camera = None
        if self.camera_topology == "active-pair":
            return
        self.review_camera = Camera("/World/ReviewCamera", resolution=(1280, 960), frequency=15)
        review_t = look_at_cv([5.65, 0.35, 3.20], [2.65, 6.3, 0.95])
        self.review_camera.set_world_pose(
            review_t[:3, 3],
            Rotation.from_matrix(review_t[:3, :3]).as_quat()[[3, 0, 1, 2]],
            camera_axes="ros",
        )
        self.review_camera.prim.GetAttribute("focalLength").Set(13.0)
        self.overview_camera = Camera("/World/OverviewCamera", resolution=(960, 1440), frequency=15)
        self.overview_camera.set_world_pose(
            np.array([3.0, 6.0, 16.0]), np.array([0.0, 1.0, 0.0, 0.0]), camera_axes="ros"
        )
        self.overview_camera.prim.GetAttribute("projection").Set("orthographic")
        self.overview_camera.prim.GetAttribute("horizontalAperture").Set(88.0)
        self.overview_camera.prim.GetAttribute("verticalAperture").Set(132.0)

    def command_joints(self, index, nominal_q):
        """Emulate bounded gravity compensation using robot/tool calibration."""
        target = self.gravity_model.drive_target(
            nominal_q, verify=getattr(self, 'runtime_verification', 'full') != 'none')
        self._command_drive_target(index, nominal_q, target)

    def _command_drive_target(self, index, nominal_q, target, nominal_qd=None):
        """Apply a target already checked by the calibrated gravity model."""
        self.nominal_joint_targets[index] = np.asarray(nominal_q).copy()
        # Position-only actions retain Isaac's previous velocity target. Every
        # hold, settle and abort therefore explicitly clears that target.
        velocity = np.zeros(6) if nominal_qd is None else np.asarray(nominal_qd, dtype=float)
        self.robots[index].apply_action(ArticulationAction(
            joint_positions=target, joint_velocities=velocity))

    def _stop_joint_motion(self, index):
        # Clear velocity before gravity compensation can reject a measured
        # encoder overshoot. Keep the last bounded target if that occurs.
        self.robots[index].apply_action(ArticulationAction(joint_velocities=np.zeros(6)))
        measured_q = self.robots[index].get_joint_positions()
        try:
            target = self.gravity_model.drive_target(measured_q)
        except (ValueError, RuntimeError):
            measured_q = self.nominal_joint_targets[index].copy()
            target = self.gravity_model.drive_target(measured_q)
        self._command_drive_target(index, measured_q, target)

    def set_render_products(self, sensor_station=None, review=False, overview=False):
        """Enable only the allocated products needed for capture or presentation."""
        stream = getattr(self, "_tracking_stream", None)
        stream_station = (stream.pending["station"]
                          if stream is not None and stream.pending is not None else None)
        for i, rig in enumerate(self.rigs):
            if rig is None:
                continue
            if self.camera_topology == "active-pair":
                set_pair_updates(rig, capture=i == sensor_station or i == stream_station,
                                 rgb=i == self.active and
                                 (review or overview or self.video is not None))
            else:
                rig.set_updates_enabled(i == sensor_station or i == stream_station)
        if self.review_camera is not None:
            self.review_camera._render_product.hydra_texture.set_updates_enabled(
                review or self.video is not None)
        if self.overview_camera is not None:
            self.overview_camera._render_product.hydra_texture.set_updates_enabled(overview)

    def robot_video_frame(self):
        """Read live presentation RGB without capturing depth or advancing noise."""
        if self.camera_topology == "active-pair":
            image, self.video_native_frames = native_pair_rgb(self.rigs[self.active])
            return image
        rgba = self.review_camera.get_rgba()
        if rgba is not None and rgba.shape == (960, 1280, 4):
            return np.ascontiguousarray(rgba[:, :, :3])
        return None

    def enable_tracking_stream(self, writer, hz=2.):
        from camera_stream import NativeTrackingStream

        stream = NativeTrackingStream(self, writer, hz=hz)
        previous = getattr(self, "_tracking_stream", None)
        if previous is not None:
            previous.close()
        self._tracking_stream = stream
        self.tracking_stream_stats = stream.stats

    def configure_tracking_stream(self, object_id):
        stream = getattr(self, "_tracking_stream", None)
        if stream is None:
            raise RuntimeError("Tracking stream has not been enabled")
        stream.configure(object_id)
        robot = self.robots[self.active]
        return {"joint_positions": robot.get_joint_positions().copy(),
                "joint_velocities": robot.get_joint_velocities().copy(),
                "vacuum_ok": self.vacuum_ok(), "timestamp_s": self.tick / 240}

    def native_frame_tags(self):
        tags = {}
        for name, camera in self.rigs[self.active].cameras.items():
            tags[name] = {}
            for product in ("camera", "projector"):
                frame = getattr(camera, product).get_camera_sensor().get_current_frame()
                tags[name][product] = {
                    key: value.item() if isinstance(value, np.generic) else value
                    for key in ("rendering_time", "rendering_frame")
                    for value in (frame.get(key),)}
        return deepcopy(tags)

    def audit_contact(self, headers, data):
        if getattr(self, 'runtime_verification', 'full') == 'none':
            from unchecked_plant import record_contacts
            record_contacts(self, headers, data, PhysicsSchemaTools.intToSdfPath)
            return
        for h in headers:
            paths = [
                str(PhysicsSchemaTools.intToSdfPath(h.actor0)),
                str(PhysicsSchemaTools.intToSdfPath(h.actor1)),
            ]
            robot_paths = [p for p in paths if "/Robot/" in p and "/Stations/" in p]
            if not robot_paths:
                continue
            other = [p for p in paths if p not in robot_paths]
            if (
                len(robot_paths) == 1
                and robot_paths[0].endswith("/base_link")
                and all("/Pedestal/" in p or p == '/World/Stations/H1/Lift100/SupportEnvelope'
                        for p in other)
            ):
                continue
            if (
                len(robot_paths) == 1
                and robot_paths[0].endswith("/link_6")
                and all("/Cartons/" in p for p in other)
            ):
                station = int(robot_paths[0].split("/")[3][1:]) - 1
                tcp = self.kin.fk(self.robots[station].get_joint_positions())
                tcp[:3, 3] += self.bases[station]
                points = np.asarray(
                    [
                        data[i].position
                        for i in range(
                            h.contact_data_offset, h.contact_data_offset + h.num_contact_data
                        )
                    ]
                )
                if len(points):
                    local = (points - tcp[:3, 3]) @ tcp[:3, :3]
                    radial = np.linalg.norm(
                        local[:, None, :2] - np.asarray(CUPS)[None, :, :], axis=-1
                    ).min(axis=1)
                    at_cup_rims = np.all((radial < 0.030) & (np.abs(local[:, 2]) < 0.015))
                    same_station = all(
                        p.startswith(f"/World/Stations/H{station + 1}/Cartons/") for p in other
                    )
                    if at_cup_rims and same_station:
                        key = " | ".join(sorted(paths))
                        entry = self.cup_contact_audit.setdefault(
                            key, {"events": 0, "first_s": self.tick / 240}
                        )
                        entry.update(events=entry["events"] + 1, last_s=self.tick / 240)
                        continue
            impulse = sum(
                float(np.linalg.norm(data[i].impulse))
                for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data)
            )
            if impulse > 0.01:
                self.contacts.append(
                    {"time": self.tick / 240, "bodies": paths, "impulse_Ns": impulse}
                )

    def _profile(self):
        profile = getattr(self, "_step_profile", None)
        if profile is None:
            from step_profile import StepProfile
            self._step_profile = profile = StepProfile()
        self.step_profile_summary = profile.summary
        return profile

    def render_scene(self, component="render_external", *, wait_for_complete=False):
        """Record every plant render and share its time with the GUI scheduler."""
        self.publish_scene_output()
        profile = self._profile()
        started = profile.clock()
        try:
            if wait_for_complete:
                from scene_output import complete_native_render
                complete_native_render()
            else:
                self.world.render()
        finally:
            profile.record(component, started)
        self._last_render_started_s = started

    def render_image_frames(self, count=4):
        """Warm image products, then complete their current frame in deferred mode."""
        for index in range(count):
            self.render_scene(wait_for_complete=(index == count - 1 and
                getattr(self, '_scene_output', None) is not None))

    def _publish_native_scene(self):
        """Publish current PhysX output to rendering and USD without a step."""
        import carb.settings

        profile = self._profile()
        started = profile.clock()
        try:
            local = bool(carb.settings.get_settings().get('/physics/outputVelocitiesLocalSpace'))
            # USD-only output leaves rigid-body rendering at an old pose even
            # when USD reads agree with PhysX. Publish Fast Cache as well.
            omni.physx.get_physx_interface().update_transformations(True, True, True, local)
        finally:
            profile.record('scene_output_publish', started)

    def publish_scene_output(self):
        from scene_output import publish_scene_output
        return publish_scene_output(self)

    def render_gui_if_due(self, *, in_step=False):
        """One wall-clock GUI budget, shared by automatic and manual control.

        Rendering drives Kit's native input processing. A recent camera/video
        render also serviced the UI, so it satisfies this budget already.
        Headless physics never creates GUI-only renders.
        """
        if not getattr(self, 'gui_enabled', False):
            return False
        profile = self._profile()
        if (profile.clock() - getattr(self, '_last_render_started_s', -float('inf'))
                < getattr(self, 'gui_render_interval_s', .05)):
            return False
        self.render_scene('gui_render_step' if in_step else 'gui_render_external')
        return True

    def step(self, n):
        assert threading.get_ident() == self.main_thread
        profile = self._profile()
        clock, record = profile.clock, profile.record
        for _ in range(n):
            step_started = clock()
            try:
                self.tick += 1
                started = clock()
                try:
                    self.world.step(render=False)
                finally:
                    output = getattr(self, '_scene_output', None)
                    if output is not None:
                        output.mark_dirty()
                    record("world_step", started)
                if self.contacts and getattr(self, 'runtime_verification', 'full') != 'none':
                    raise RuntimeError(f"Unexpected physical contact: {self.contacts[-1]}")
                if self.tick % 16 == 0:
                    stream = getattr(self, "_tracking_stream", None)
                    if stream is not None:
                        started = clock()
                        try:
                            stream.before_render()
                        finally:
                            record("stream_before_render", started)
                    pending_stream = stream is not None and stream.pending is not None
                    if self.video is not None or self.capture_requested or pending_stream:
                        self.render_scene("world_render")
                        if stream is not None:
                            started = clock()
                            try:
                                stream.after_render(stream_only=self.video is None and not self.capture_requested)
                            finally:
                                record("stream_after_render", started)
                        if self.video is not None:
                            started = clock()
                            try:
                                image = self.robot_video_frame()
                            finally:
                                record("video_frame", started)
                            if image is not None:
                                started = clock()
                                try:
                                    self.video.append_data(image)
                                    self.frames += 1
                                finally:
                                    record("video_append", started)
                if self.tick % 24 == 0:
                    started = clock()
                    try:
                        for robot in self.robots:
                            q, qd = robot.get_joint_positions(), robot.get_joint_velocities()
                            self.max_velocity_ratio = max(
                                self.max_velocity_ratio, float(np.max(np.abs(qd) / self.kin.velocity))
                            )
                            if getattr(self, 'runtime_verification', 'full') != 'none' and (
                                not np.all(np.isfinite(q))
                                or np.any(q < self.kin.lower - 0.01)
                                or np.any(q > self.kin.upper + 0.01)
                            ):
                                raise RuntimeError("Invalid robot encoders")
                    finally:
                        record("encoder_audit", started)
                self.render_gui_if_due(in_step=True)
            finally:
                record("step_total", step_started)

    def vacuum_ok(self):
        return bool(
            GripperStatus(self.grippers[self.active].get_surface_gripper_status()[0])
            == GripperStatus.Closed
        )

    def select_station(self, index):
        if index not in self.camera_station_indices:
            raise ValueError(f"Station H{index + 1} has no allocated camera pair")
        self.active = index
        if self.camera_topology == "active-pair":
            self.set_render_products()
            return
        center_y = float(self.bases[index][1])
        t = look_at_cv([4.20, center_y - 1.65, 2.70], [2.2, center_y, 1.05])
        self.review_camera.set_world_pose(
            t[:3, 3], Rotation.from_matrix(t[:3, :3]).as_quat()[[3, 0, 1, 2]], camera_axes="ros"
        )
        self.set_render_products(review=True)
        for _ in range(4):
            self.render_scene()
        self.set_render_products()

    def sensors(self):
        if getattr(self, 'runtime_verification', 'full') == 'none':
            from unchecked_plant import sensors_once
            return sensors_once(self)
        from zivid_sensor import CaptureFreshnessError, wait_for_fresh_capture

        rig = self.rigs[self.active]
        if rig is None:
            raise ValueError(f"Station H{self.active + 1} has no allocated camera pair")

        frame_tags = self.native_frame_tags

        before_tags = frame_tags()
        request_time_s = float(self.world.current_time)
        self.set_render_products(sensor_station=self.active)
        self.capture_requested = True
        try:
            barrier = wait_for_fresh_capture(
                before_tags, request_time_s, self.step, frame_tags,
                profile=self.capture_profile,
            )
            cameras = rig.capture()
            after_tags = frame_tags()
        except CaptureFreshnessError as error:
            # Sensor evidence only; rejected arrays never cross the policy IPC.
            rejection_dir = self.output / "sensor_capture_rejections"
            rejection_dir.mkdir(exist_ok=True)
            prefix = f"h{self.active + 1}_tick{self.tick}"
            rejection = {"station": self.active, "timestamp_s": float(self.world.current_time),
                         "frames_before_enable": before_tags, "barrier": error.audit,
                         "error": str(error), "raw_captures": {}}
            for name, camera in rig.cameras.items():
                try:
                    raw = camera.capture(add_noise=False)
                    raw["native_camera_xyz"] = camera.camera.get_data_xyz()
                    raw["native_projector_xyz"] = camera.projector.get_data_xyz()
                    path = rejection_dir / f"{prefix}_{name}.npz"
                    np.savez_compressed(path, **raw)
                    rejection["raw_captures"][name] = str(path.relative_to(self.output))
                except Exception as capture_error:
                    rejection["raw_captures"][name] = {"capture_error": str(capture_error)}
            (rejection_dir / f"{prefix}.json").write_text(
                json.dumps(rejection, indent=2, default=lambda value: value.item()
                           if isinstance(value, np.generic) else str(value)) + "\n"
            )
            raise
        finally:
            self.capture_requested = False
            self.set_render_products()
        world_to_base = np.eye(4)
        world_to_base[:3, 3] = -self.bases[self.active]
        result = {}
        for name, frame in cameras.items():
            result[name] = {
                "rgb": frame["rgb"],
                "depth": frame["depth"],
                "intrinsics": frame["intrinsics"],
                "camera_to_base": world_to_base @ frame["camera_to_world"],
            }
        robot = self.robots[self.active]
        obs = validate_observation(
            {
                "cameras": result,
                "joint_positions": robot.get_joint_positions().copy(),
                "joint_velocities": robot.get_joint_velocities().copy(),
                "vacuum_ok": self.vacuum_ok(),
                "timestamp_s": self.tick / 240,
            }
        )
        # Adapter-side sensor diagnostics are not added to the policy contract.
        # They distinguish incomplete rendering, projector masking and range
        # rejection when a delivered RGB-D capture is unusable.
        with (self.output / "sensor_captures.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    {
                        "station": self.active,
                        "timestamp_s": self.tick / 240,
                        "capture_barrier": barrier,
                        "frames_before_enable": before_tags,
                        "frames_after_capture": after_tags,
                        "cameras": {
                            name: {
                                **rig.cameras[name].last_diagnostics,
                                "valid_depth_pixels": int(
                                    np.count_nonzero(
                                        np.isfinite(frame["depth"]) & (frame["depth"] > 0)
                                    )
                                ),
                                "rgb_std": float(np.std(frame["rgb"])),
                            }
                            for name, frame in obs["cameras"].items()
                        },
                    },
                    default=lambda value: (
                        value.item()
                        if isinstance(value, np.generic)
                        else value.tolist()
                        if isinstance(value, np.ndarray)
                        else str(value)
                    ),
                )
                + "\n"
            )
        with (self.output / "evaluation_observations.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    {
                        "station": self.active,
                        "timestamp_s": self.tick / 240,
                        "joint_positions": robot.get_joint_positions().tolist(),
                        "objects": self.evaluator_state(),
                    }
                )
                + "\n"
            )
        return obs

    def handle(self, request):
        if getattr(self, 'runtime_verification', 'full') == 'none':
            from unchecked_plant import handle
            return handle(self, request)
        from ipc_contract import execute_guarded_trajectory

        op = request["op"]
        vacuum_lost = False
        if op == "observe":
            return self.sensors()
        if op == "trajectory":
            use_feedforward = getattr(self, "joint_velocity_feedforward", False)
            joint_rates = None
            if sum(key in request for key in ('positions', 'compact_spline', 'curobo_v2')) != 1:
                raise ValueError("Exactly one trajectory representation is required")
            if 'curobo_v2' in request:
                from curobo_v2.trajectory_packet import decode_packet
                derivatives = decode_packet(request['curobo_v2'])
                points = derivatives['positions']
                if np.any(np.abs(derivatives['velocities']) > self.kin.velocity * (1. + 1e-6)):
                    raise ValueError('Native planner command exceeds joint velocity limits')
                measured = self.robots[self.active].get_joint_positions()
                if np.max(np.abs(np.asarray(measured) - points[0])) > .01:
                    raise ValueError('Native planner packet start is stale relative to measured joints')
                joint_rates = derivatives['velocities'] if use_feedforward else None
                payload_format = 'curobo_v2'
            elif "compact_spline" in request:
                from compact_spline import decode_compact_spline

                # Reconstruct and hash-check every preflighted 240 Hz command
                # before applying any actuator target.
                if use_feedforward:
                    from compact_spline_kinematics import decode_compact_spline_kinematics

                    derivatives = decode_compact_spline_kinematics(request["compact_spline"])
                    points = derivatives["positions"]
                    joint_rates = derivatives["joint_velocities"]
                    # These are commanded-curve checks, not measured noisy
                    # finite differences and not manufacturer acceleration claims.
                    for key, limit in (("joint_velocities", self.kin.velocity),
                                       ("joint_accelerations", 2.), ("joint_jerks", 10.)):
                        if np.any(np.abs(derivatives[key]) > np.asarray(limit) * (1. + 1e-6)):
                            raise ValueError("Feedforward command exceeds commissioned " + key)
                else:
                    points = decode_compact_spline(request["compact_spline"])
                payload_format = "compact_spline"
            else:
                if use_feedforward:
                    raise ValueError("Velocity feedforward requires a checked derivative packet")
                points = np.asarray(request["positions"], dtype=float)
                payload_format = "dense"
            if (
                points.ndim != 2
                or points.shape[1] != 6
                or len(points) == 0
                or len(points) > 50000
                or not np.all(np.isfinite(points))
            ):
                raise ValueError("Invalid joint trajectory")
            if np.any(points < self.kin.lower) or np.any(points > self.kin.upper):
                raise ValueError("Joint trajectory out of bounds")
            # Only calibration arithmetic is batched. Every command still passes
            # the original per-tick vacuum and physical contact checks.
            targets = self.gravity_model.drive_targets(points)
            target_iterator = iter(targets)
            rate_iterator = iter(joint_rates) if joint_rates is not None else None
            try:
                guard = execute_guarded_trajectory(points,
                    lambda q:self._command_drive_target(self.active,q,next(target_iterator),
                        next(rate_iterator) if rate_iterator is not None else None),
                    self.step, self.vacuum_ok, require_vacuum=request.get("require_vacuum",False))
            except Exception as original:
                try:
                    self._stop_joint_motion(self.active)
                except Exception as stop_error:
                    original.add_note("Clearing controller targets also failed: " + str(stop_error))
                raise
            vacuum_lost = guard["vacuum_lost"]
            if not vacuum_lost:
                settling = execute_guarded_trajectory([points[-1]]*72,
                    lambda q:self._command_drive_target(self.active,q,targets[-1]), self.step, self.vacuum_ok,
                    require_vacuum=request.get("require_vacuum",False))
                guard["settle_steps_executed"] = settling["steps_executed"]
                vacuum_lost = settling["vacuum_lost"]
            if vacuum_lost:
                self._stop_joint_motion(self.active)
            # Offline motion diagnosis only. This file never crosses IPC.
            # In particular, grasped-object drift must be measured by cameras
            # in the worker, not corrected from this simulator state.
            with (self.output / "motion_audit.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "station": self.active,
                            "trajectory_vacuum_guard": {**guard,"vacuum_lost":vacuum_lost,
                                                        "required":request.get("require_vacuum",False)},
                            "timestamp_s": self.tick / 240,
                            "commanded_joint_positions": points[-1].tolist(),
                            "trajectory_positions_shape": list(points.shape),
                            "trajectory_payload_format": payload_format,
                            "joint_velocity_feedforward": use_feedforward,
                            "commanded_joint_velocity_sha256": (hashlib.sha256(
                                np.ascontiguousarray(joint_rates).tobytes()).hexdigest()
                                if joint_rates is not None else None),
                            "trajectory_positions_dtype": str(points.dtype),
                            "trajectory_positions_sha256": hashlib.sha256(
                                np.ascontiguousarray(points).tobytes()).hexdigest(),
                            "gravity_biased_drive_target": self.gravity_model.drive_target(
                                points[-1]
                            ).tolist(),
                            "robot_tool_gravity_torque_Nm": self.gravity_model.holding_torque(
                                points[-1]
                            ).tolist(),
                            "measured_joint_positions": self.robots[self.active]
                            .get_joint_positions()
                            .tolist(),
                            "measured_joint_velocities": self.robots[self.active]
                            .get_joint_velocities()
                            .tolist(),
                            "vacuum_ok": self.vacuum_ok(),
                            "objects": self.evaluator_state(),
                        }
                    )
                    + "\n"
                )
        elif op == "vacuum":
            self.grippers[self.active].apply_gripper_action([1.0 if request["closed"] else -1.0])
            self.step(100)
            with (self.output / "vacuum_audit.jsonl").open("a") as stream:
                stream.write(
                    json.dumps(
                        {
                            "station": self.active,
                            "timestamp_s": self.tick / 240,
                            "requested_closed": bool(request["closed"]),
                            "vacuum_ok": self.vacuum_ok(),
                            "joint_positions": self.robots[self.active]
                            .get_joint_positions()
                            .tolist(),
                            "joint_velocities": self.robots[self.active]
                            .get_joint_velocities()
                            .tolist(),
                            "objects": self.evaluator_state(),
                        }
                    )
                    + "\n"
                )
        elif op == "wait":
            self.step(min(max(int(request["steps"]), 0), 480))
        else:
            raise ValueError(f"Unsupported command: {op}")
        return {
            "joint_positions": self.robots[self.active].get_joint_positions().copy(),
            "joint_velocities": self.robots[self.active].get_joint_velocities().copy(),
            "vacuum_ok": False if vacuum_lost else self.vacuum_ok(),
        }

    def evaluator_state(self):
        return [
            {
                **meta,
                "position": b.get_world_pose()[0].tolist(),
                "quaternion": b.get_world_pose()[1].tolist(),
                "speed_m_s": float(np.linalg.norm(b.get_linear_velocity())),
            }
            for b, meta in zip(self.boxes, self.box_meta, strict=True)
        ]

    @property
    def runtime_verification_metadata(self):
        from unchecked_plant import metadata
        return metadata(getattr(self, 'runtime_verification', 'full'))

    def audit_settling(self, station):
        """Observe a fixed post-policy interval without changing any body state."""
        series = []
        for index in range(1, 481):
            self.step(1)
            series.append({"time_s": index / 240, "bodies": self.evaluator_state()})
        summary = evaluate_settling(series, expected_ids=[
            (meta["station"], meta["index"]) for meta in self.box_meta])
        path = self.output / f"settling_h{station}.npz"
        np.savez_compressed(
            path,
            time_s=np.array([sample["time_s"] for sample in series]),
            body_ids=np.array([[body["station"], body["index"]] for body in series[0]["bodies"]]),
            positions=np.array(
                [[body["position"] for body in sample["bodies"]] for sample in series]
            ),
            quaternions=np.array(
                [[body["quaternion"] for body in sample["bodies"]] for sample in series]
            ),
            speed_m_s=np.array(
                [[body["speed_m_s"] for body in sample["bodies"]] for sample in series]
            ),
        )
        summary.update(station=station, raw_capture=path.name)
        (self.output / f"settling_h{station}.json").write_text(json.dumps(summary, indent=2))
        return summary

    def snapshot(self, name):
        self.publish_scene_output()
        self.set_render_products(review=True)
        for i in range(len(self.robots)):
            # Preserve the actual spring target, including its gravity term.
            # Recorded joint state remains the separately exported PhysX state.
            targets = self.gravity_model.drive_target(self.nominal_joint_targets[i],
                verify=getattr(self, 'runtime_verification', 'full') != 'none')
            for j, angle in enumerate(targets):
                parent = "base_link" if j == 0 else f"link_{j}"
                prim = self.stage.GetPrimAtPath(
                    f"/World/Stations/H{i + 1}/Robot/{parent}/joint_{j + 1}"
                )
                UsdPhysics.DriveAPI.Get(prim, "angular").GetTargetPositionAttr().Set(
                    float(np.rad2deg(angle))
                )
        self.render_image_frames()
        image = self.robot_video_frame()
        if image is None:
            raise RuntimeError("No complete native RGB frame for snapshot")
        Image.fromarray(image).save(self.output / f"{name}.png")
        export_textured(self.stage, self.output / f"{name}.usdc")
        (self.output / f"{name}_evaluator.json").write_text(
            json.dumps(self.evaluator_state(), indent=2)
        )
        self.set_render_products()

    def close(self):
        stream = getattr(self, "_tracking_stream", None)
        if stream is not None:
            stream.close()
        if self.video is not None:
            self.video.close()
            self.video = None
        self.contact_subscription = None
        self.set_render_products()
        self.world.stop()
        # Release annotators and render products while the USD context is alive.
        # Leaving them to Python finalizers can race Hydra's stage destruction.
        print("SENSOR_CLEANUP_BEGIN", flush=True)
        for rig in self.rigs:
            if rig is None:
                continue
            for camera in rig.cameras.values():
                camera.camera.get_camera_sensor().destroy()
                camera.projector.get_camera_sensor().destroy()
            rig.destroy()
        for camera in (self.review_camera, self.overview_camera):
            if camera is not None:
                camera.destroy()
        for _ in range(4):
            self.app.update()
        print("SENSOR_CLEANUP_COMPLETE", flush=True)

    def overview(self, name, *, snapshot_name=None):
        """Top inspection view only; restore the physical ceiling for all sensors."""
        if self.camera_topology == "active-pair":
            if snapshot_name is not None:
                # Startup already saved this exact pair. Preserve the legacy
                # artifact path without another render or encoding.
                from shutil import copyfile

                copyfile(self.output / f"{snapshot_name}.png", self.output / f"{name}.png")
                return
            self.set_render_products(overview=True)
            try:
                self.render_image_frames()
                image = self.robot_video_frame()
                if image is None:
                    raise RuntimeError("No complete native RGB pair for overview")
                Image.fromarray(image).save(self.output / f"{name}.png")
            finally:
                self.set_render_products()
            return
        ceiling = UsdGeom.Imageable(self.stage.GetPrimAtPath("/World/Room/Ceiling"))
        self.set_render_products(overview=True)
        ceiling.MakeInvisible()
        self.render_image_frames(8)
        Image.fromarray(self.overview_camera.get_rgba()[:, :, :3]).save(self.output / f"{name}.png")
        ceiling.MakeVisible()
        self.render_image_frames(8)
        self.set_render_products()
