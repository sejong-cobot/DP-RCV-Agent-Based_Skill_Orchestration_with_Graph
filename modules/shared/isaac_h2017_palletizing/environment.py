"""PhysX workcell and GaP connector. All USD/PhysX writes stay on the main thread."""

import copy
import json
import threading
from pathlib import Path

import numpy as np
import omni.physx
import omni.usd
from assets import ASSET, CUPS, cube, export_scene
from gap_core.tools import ToolRegistry
from gap_core.types import make_pose
from isaacsim.core.api import World
from isaacsim.core.api.objects import GroundPlane
from isaacsim.core.prims import SingleArticulation, SingleRigidPrim, SingleXFormPrim
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.surface_gripper import GripperView
from isaacsim.robot.surface_gripper.bindings._surface_gripper import GripperStatus
from kinematics import TCP_OFFSET, Kinematics
from pxr import Gf, PhysicsSchemaTools, PhysxSchema, UsdLux, UsdPhysics, UsdShade
from scipy.spatial.transform import Rotation


class PalletCell:
    def __init__(self, app, output, seed=1, render=True, mode="cycle", fault="none"):
        self.app, self.output = app, Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.seed, self.render = seed, render
        self.fault = fault
        self.contacts = []
        self.contact_report_count = 0
        self.tick = 0
        self.current = None
        self.max_velocity_ratio = 0.0
        self.main_thread = threading.get_ident()
        self.kin = Kinematics()
        self.clearance_z = 0.80
        self.world = World(
            physics_dt=1 / 240,
            rendering_dt=1 / 30,
            stage_units_in_meters=1.0,
            backend="numpy",
            device="cpu",
        )
        self.stage = omni.usd.get_context().get_stage()
        self.stage.DefinePrim("/World/Robot", "Xform").GetReferences().AddReference(str(ASSET))
        self.stage.SetDefaultPrim(self.stage.GetPrimAtPath("/World"))
        self.robot = self.world.scene.add(
            SingleArticulation(prim_path="/World/Robot", name="h2017")
        )
        self.ee = SingleXFormPrim("/World/Robot/link_6")
        self.world.scene.add(
            GroundPlane(
                prim_path="/World/defaultGroundPlane",
                size=20.0,
                z_position=-0.03,
                color=np.array([0.18, 0.23, 0.27]),
            )
        )
        cube(
            self.stage, "/World/infeed", [0.9, 0.66, 0.08], [0.98, -0.57, 0.41], [0.24, 0.32, 0.38]
        )
        for ix, x in enumerate([0.61, 1.35]):
            for iy, y in enumerate([-0.82, -0.32]):
                cube(
                    self.stage,
                    f"/World/table_leg_{ix}_{iy}",
                    [0.05, 0.05, 0.38],
                    [x, y, 0.19],
                    [0.12, 0.16, 0.2],
                )
        # Pallet collision geometry: three runners and five separated top boards.
        for i, y in enumerate([0.32, 0.55, 0.78]):
            cube(
                self.stage,
                f"/World/pallet_runner_{i}",
                [0.82, 0.09, 0.12],
                [0.975, y, 0.06],
                [0.39, 0.23, 0.10],
            )
        for i, x in enumerate(np.linspace(0.61, 1.34, 5)):
            cube(
                self.stage,
                f"/World/pallet_board_{i}",
                [0.14, 0.64, 0.04],
                [x, 0.55, 0.14],
                [0.60, 0.40, 0.20],
            )
        light = UsdLux.DomeLight.Define(self.stage, "/World/DomeLight")
        light.CreateIntensityAttr(1100.0)
        distant = UsdLux.DistantLight.Define(self.stage, "/World/KeyLight")
        distant.CreateIntensityAttr(2500.0)
        distant.AddRotateXYZOp().Set(Gf.Vec3f(25.0, -35.0, -25.0))
        material = UsdShade.Material.Define(self.stage, "/World/BoxMaterial")
        mat = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        mat.CreateStaticFrictionAttr(0.8)
        mat.CreateDynamicFrictionAttr(0.65)
        mat.CreateRestitutionAttr(0.0)
        rng = np.random.default_rng(seed)
        self.size = np.array([0.28, 0.22, 0.16]) * rng.uniform(0.96, 1.04, 3)
        self.boxes = []
        self.sources = []
        self.targets = []
        for i in range(4):
            source = np.array(
                [0.8 + 0.35 * (i % 2), -0.40 - 0.32 * (i // 2), 0.45 + self.size[2] / 2]
            )
            source[:2] += rng.uniform(-0.012, 0.012, 2)
            self.sources.append(source)
            self.targets.append(
                np.array([0.8 + 0.35 * (i % 2), 0.55, 0.16 + self.size[2] * (0.5 + i // 2)])
            )
            path = f"/World/box_{i}"
            p = cube(
                self.stage,
                path,
                self.size,
                source,
                [0.60 + 0.035 * i, 0.34 + 0.025 * i, 0.14 + 0.02 * i],
            )
            UsdPhysics.RigidBodyAPI.Apply(p)
            UsdPhysics.MassAPI.Apply(p).CreateMassAttr(float(rng.uniform(1.5, 2.5)))
            PhysxSchema.PhysxRigidBodyAPI.Apply(p).CreateEnableCCDAttr(True)
            UsdShade.MaterialBindingAPI.Apply(p).Bind(material, materialPurpose="physics")
            self.boxes.append(self.world.scene.add(SingleRigidPrim(path, name=f"box_{i}")))
        if mode == "depalletize":
            for box, pos in zip(self.boxes, self.targets, strict=True):
                box.set_world_pose(position=pos)
                box.set_default_state(position=pos)
        if fault == "obstacle":
            cube(
                self.stage,
                "/World/test_obstacle",
                [0.22, 0.22, 0.12],
                [self.sources[0][0], self.sources[0][1], 0.85],
                [0.8, 0.05, 0.05],
            )
        for prim in self.stage.Traverse():
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
        self.contact_subscription = (
            omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(
                self.on_contact
            )
        )
        self.gripper = GripperView(paths="/World/Robot/SurfaceGripper")
        self.frames = 0
        self.video = None
        self.camera = None
        if render:
            from isaacsim.core.utils.viewports import set_camera_view
            from isaacsim.sensors.camera import Camera

            self.camera = Camera(
                prim_path="/World/Camera",
                position=np.array([3.0, -3.0, 2.55]),
                resolution=(960, 720),
                frequency=15,
            )
            self.camera.prim.GetAttribute("focalLength").Set(24.0)
            set_camera_view(
                eye=np.array([3.0, -3.0, 2.55]),
                target=np.array([0.65, 0, 0.65]),
                camera_prim_path="/World/Camera",
            )
        self.stage.GetRootLayer().Export(str(self.output / "workcell_initial.usda"))
        self.world.reset()
        if self.camera:
            self.camera.initialize()
        self.q_home = self.kin.solve([0.60, 0.0, 1.20], np.array([0.0, 0.3, 1.6, 0.0, 1.2, 0.0]))
        self.robot.set_joint_positions(self.q_home)
        self.robot.set_joint_velocities(np.zeros(6))
        self.robot.apply_action(ArticulationAction(joint_positions=self.q_home))
        self.tick = 0
        self.cached = {}
        self.events = []
        self.completed = []
        self.current = None
        self.mode = "palletize"
        self.max_tcp_error = 0.0
        self.max_joint_error = 0.0
        self.held = None
        self.tool_registry = ToolRegistry()
        for name, fn in [
            ("cell.select", self.select),
            ("cell.approach", self.approach),
            ("cell.grasp", self.grasp),
            ("cell.lift", self.lift),
            ("cell.transport", self.transport),
            ("cell.place", self.place),
            ("cell.verify", self.verify),
            ("cell.finish", self.finish),
        ]:
            self.tool_registry.register_callable(name, fn, summary=fn.__doc__ or name)
        self.step(240)
        self.validate_fk()
        self.snapshot("ready")
        if render:
            import imageio.v2 as iio

            self.video = iio.get_writer(
                str(self.output / "rollout.mp4"),
                fps=15,
                codec="libx264",
                quality=7,
                macro_block_size=16,
            )

    def on_contact(self, headers, data):
        for h in headers:
            self.contact_report_count += 1
            paths = [
                str(PhysicsSchemaTools.intToSdfPath(h.actor0)),
                str(PhysicsSchemaTools.intToSdfPath(h.actor1)),
            ]
            robot = [p for p in paths if p.startswith("/World/Robot/")]
            if not robot:
                continue
            other = [p for p in paths if p not in robot]
            if (
                len(robot) == 1
                and robot[0].endswith("/base_link")
                and any("GroundPlane" in p for p in other)
            ):
                continue
            if (
                len(robot) == 1
                and robot[0].endswith("/link_6")
                and other == [f"/World/box_{self.current}"]
            ):
                continue
            impulse = sum(
                float(np.linalg.norm(data[i].impulse))
                for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data)
            )
            if impulse > 0.01:  # 2.4 N over a 1/240 s step; ignore solver roundoff.
                self.contacts.append({"tick": self.tick, "bodies": paths, "impulse_Ns": impulse})

    def validate_fk(self):
        q = self.robot.get_joint_positions()
        predicted = self.kin.fk(q)
        actual = self.tcp()
        error = np.linalg.norm(predicted[:3, 3] - actual[:3, 3])
        angle = np.linalg.norm(
            Rotation.from_matrix(predicted[:3, :3].T @ actual[:3, :3]).as_rotvec()
        )
        print("FK_CHECK", error, angle, "JOINTS", q, flush=True)
        if error > 0.002 or angle > 0.005:
            raise RuntimeError(f"USD / URDF FK mismatch: {error} m, {angle} rad")

    def tcp(self):
        p, q = self.ee.get_world_pose()
        t = np.eye(4)
        t[:3, :3] = Rotation.from_quat(np.asarray(q)[[1, 2, 3, 0]]).as_matrix()
        t[:3, 3] = p + t[:3, :3] @ TCP_OFFSET
        return t

    def step(self, n):
        assert threading.get_ident() == self.main_thread, "Isaac Sim must run on its owning thread"
        for _ in range(n):
            self.tick += 1
            draw = self.render and self.tick % 16 == 0
            # A rendered World.step() advances an entire rendering interval.
            # Step physics explicitly so video and headless runs share dt.
            self.world.step(render=False)
            if draw:
                self.world.render()
            if self.contacts:
                raise RuntimeError(f"Unexpected physical contact: {self.contacts[-1]}")
            if draw and self.video is not None:
                rgba = self.camera.get_rgba()
                if rgba is not None and rgba.shape == (720, 960, 4):
                    self.video.append_data(rgba[:, :, :3])
                    self.frames += 1
            if self.tick % 24 == 0:
                q = self.robot.get_joint_positions()
                qd = self.robot.get_joint_velocities()
                self.max_velocity_ratio = max(
                    self.max_velocity_ratio, float(np.max(np.abs(qd) / self.kin.velocity))
                )
                if (
                    not np.all(np.isfinite(q))
                    or np.any(q < self.kin.lower - 0.01)
                    or np.any(q > self.kin.upper + 0.01)
                ):
                    raise RuntimeError(f"Invalid or out-of-limit joint state: {q}")
                if self.max_velocity_ratio > 1.02:
                    raise RuntimeError("Measured joint velocity exceeded URDF limit")
                self.cached = {
                    "arms": [
                        {"joint_state": {"positions": self.robot.get_joint_positions().copy()}}
                    ],
                    "cameras": {},
                    "objects": {
                        f"box_{i}": make_pose(*b.get_world_pose()) for i, b in enumerate(self.boxes)
                    },
                }

    def get_observation(self):
        # GaP's background observer never calls USD or PhysX.
        return copy.deepcopy(self.cached)

    def move(self, xyz, linear=False):
        start = self.tcp()[:3, 3].copy()
        q0 = self.robot.get_joint_positions().copy()
        qgoal = self.kin.solve(xyz, q0)
        if linear:
            count = max(2, int(np.linalg.norm(np.array(xyz) - start) / 0.012))
            seed = q0.copy()
            targets = []
            for f in np.linspace(0, 1, count + 1)[1:]:
                seed = self.kin.solve(start + (np.asarray(xyz) - start) * f, seed)
                targets.append(seed)
        else:
            targets = [qgoal]
        for target in targets:
            qstart = self.robot.get_joint_positions().copy()
            seconds = max(
                0.12, float(np.max(np.abs(target - qstart) / (0.25 * self.kin.velocity))) * 1.9
            )
            n = int(np.ceil(seconds * 240))
            for f in np.linspace(0, 1, n):
                blend = f * f * (3 - 2 * f)
                command = qstart + (target - qstart) * blend
                self.robot.apply_action(ArticulationAction(joint_positions=command))
                self.step(1)
        self.step(90)
        error = float(np.linalg.norm(self.tcp()[:3, 3] - xyz))
        joint_error = float(np.max(np.abs(self.robot.get_joint_positions() - qgoal)))
        self.max_tcp_error = max(self.max_tcp_error, error)
        self.max_joint_error = max(self.max_joint_error, joint_error)
        if error > 0.012:
            raise RuntimeError(
                f"Motion did not converge: TCP error {error:.4f} m target {xyz}, actual {self.tcp()[:3, 3]}"
            )
        return {"tcp_error_m": error, "joint_error_rad": joint_error}

    def set_mode(self, mode):
        self.mode = mode
        self.completed = []
        self.current = None

    def select(self) -> dict:
        """Choose the next box; depalletize from the highest layer first."""
        order = list(range(4)) if self.mode == "palletize" else [3, 2, 1, 0]
        remaining = [i for i in order if i not in self.completed]
        if not remaining:
            return {"route": "done"}
        self.current = remaining[0]
        print("SELECT", self.mode, self.current, flush=True)
        return {"route": "next", "box": self.current}

    def approach(self) -> dict:
        """Move above the measured box top, then descend along world Z."""
        pos = self.boxes[self.current].get_world_pose()[0]
        self.pick = pos + np.array([0, 0, self.size[2] / 2 + 0.0015])
        self.move([pos[0], pos[1], self.clearance_z])
        return self.move(self.pick, linear=True)

    def grasp(self) -> dict:
        """Close the native six-point surface gripper and check object identity."""
        # Check the entire cup footprint, rather than attaching by object name.
        tcp = self.tcp()
        direction = tcp[:3, 2]
        self.cup_rays = []
        for x, y in CUPS:
            origin = tcp[:3, 3] + tcp[:3, :3] @ np.array([x, y, 0]) + 0.001 * direction
            hit = omni.physx.get_physx_scene_query_interface().raycast_closest(
                tuple(origin), tuple(direction), 0.007
            )
            if not hit["hit"] or hit["rigidBody"] != f"/World/box_{self.current}":
                raise RuntimeError(f"Cup footprint misses target: {hit}")
            self.cup_rays.append(float(hit["distance"]) + 0.001)
        self.gripper.apply_gripper_action([-1.0 if self.fault == "vacuum-off" else 1.0])
        self.step(80)
        status = self.gripper.get_surface_gripper_status()
        held = self.gripper.get_gripped_objects()
        print("GRIP", status, held, flush=True)
        expected = f"/World/box_{self.current}"
        if held != [[expected]] or GripperStatus(status[0]) != GripperStatus.Closed:
            raise RuntimeError(f"Suction failed: expected {expected}, status={status}, held={held}")
        self.held = self.current
        self.grasp_z = float(self.boxes[self.current].get_world_pose()[0][2])
        return {
            "status": str(status),
            "objects": held,
            "eligible_cups": len(self.cup_rays),
            "cup_gaps_m": self.cup_rays,
        }

    def lift(self) -> dict:
        """Confirm the box physically follows the tool after leaving its support."""
        p = self.tcp()[:3, 3].copy()
        p[2] = self.clearance_z
        self.move(p, linear=True)
        z = float(self.boxes[self.current].get_world_pose()[0][2])
        if z - self.grasp_z < 0.10:
            raise RuntimeError("Box failed physical lift verification")
        self.grasp_offset = self.tcp()[:3, 3] - self.boxes[self.current].get_world_pose()[0]
        return {"lift_m": z - self.grasp_z, "tcp_to_box_m": self.grasp_offset.tolist()}

    def transport(self) -> dict:
        """Carry through a clear elevated waypoint while the seal remains closed."""
        self.destination = (self.targets if self.mode == "palletize" else self.sources)[
            self.current
        ]
        result = self.move([self.destination[0], self.destination[1], self.clearance_z])
        if self.gripper.get_gripped_objects() != [[f"/World/box_{self.current}"]]:
            raise RuntimeError("Suction lost during transport")
        return result

    def place(self) -> dict:
        """Lower to the support, release vacuum, and retreat under joint control."""
        self.move(self.destination + self.grasp_offset + np.array([0, 0, 0.005]), linear=True)
        self.gripper.apply_gripper_action([-1.0])
        self.step(120)
        self.held = None
        if GripperStatus(self.gripper.get_surface_gripper_status()[0]) != GripperStatus.Open:
            raise RuntimeError("Vacuum did not release")
        p = self.tcp()[:3, 3].copy()
        p[2] = self.clearance_z
        self.move(p, linear=True)
        self.step(120)
        return {"released": True}

    def verify(self) -> dict:
        """Check settled box position, orientation, velocity, and vacuum release."""
        b = self.boxes[self.current]
        p, q = b.get_world_pose()
        error = float(np.linalg.norm(p - self.destination))
        tilt = float(
            np.arccos(
                np.clip(Rotation.from_quat(np.asarray(q)[[1, 2, 3, 0]]).as_matrix()[2, 2], -1, 1)
            )
        )
        speed = float(np.linalg.norm(b.get_linear_velocity()))
        ok = error < 0.025 and tilt < 0.08 and speed < 0.025
        event = {
            "mode": self.mode,
            "box": self.current,
            "error_m": error,
            "tilt_rad": tilt,
            "speed_m_s": speed,
            "success": bool(ok),
            "position": p.tolist(),
            "target": self.destination.tolist(),
        }
        self.events.append(event)
        print("VERIFY", json.dumps(event), flush=True)
        if not ok:
            raise RuntimeError(f"Placement verification failed: {event}")
        self.completed.append(self.current)
        return {**event, "route": "next"}

    def finish(self) -> dict:
        """Recheck every destination together after gravity settling."""
        self.step(240)
        expected = self.targets if self.mode == "palletize" else self.sources
        errors = [
            float(np.linalg.norm(b.get_world_pose()[0] - p))
            for b, p in zip(self.boxes, expected, strict=True)
        ]
        if len(self.completed) != 4 or max(errors) > 0.025 or self.held is not None:
            raise RuntimeError(f"Final state is incomplete: {errors}")
        self.snapshot(self.mode)
        return {"success": True, "position_errors_m": errors}

    def snapshot(self, name):
        # Persist a stationary controller target matching the photographed pose.
        q = self.robot.get_joint_positions()
        for i, angle in enumerate(q):
            parent = "base_link" if i == 0 else f"link_{i}"
            prim = self.stage.GetPrimAtPath(f"/World/Robot/{parent}/joint_{i + 1}")
            UsdPhysics.DriveAPI.Get(prim, "angular").GetTargetPositionAttr().Set(
                float(np.rad2deg(angle))
            )
        export_scene(self.stage, self.output / f"{name}.usdc")
        if self.camera is not None:
            from PIL import Image

            Image.fromarray(self.camera.get_rgba()[:, :, :3]).save(self.output / f"{name}.png")

    def close(self):
        if self.video is not None:
            self.video.close()
            self.video = None
        self.world.stop()
        self.contact_subscription = None
