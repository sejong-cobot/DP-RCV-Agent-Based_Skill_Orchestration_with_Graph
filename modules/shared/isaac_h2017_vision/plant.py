"""Isaac plant only. No policy/perception code can access this process's objects."""

import json
import threading

import numpy as np
from environment import PalletCell
from isaacsim.core.utils.types import ArticulationAction
from isaacsim.robot.surface_gripper.bindings._surface_gripper import GripperStatus
from isaacsim.sensors.camera import Camera
from looks import apply_looks, export_textured
from PIL import Image
from pxr import UsdPhysics
from scipy.spatial.transform import Rotation
from sensor_contract import look_at_cv, noisy_rgbd, validate_observation


class SensorPlant(PalletCell):
    def __init__(self, app, output, seed=1, video=True, mode="cycle", fault="none"):
        self.rgbd = {}
        self.capture_requested = True
        self.calibration = {}
        self.sensor_rng = np.random.default_rng(seed + 764)
        self.snapshot_enabled = False
        super().__init__(app, output, seed, True, mode, "none")
        if not video and self.video:
            self.video.close()
            self.video = None
        self.fault = fault
        self.contact_subscription = None  # Evaluator installs its own contact audit below.
        self.contacts = []
        self.initial_poses = []
        rng = np.random.default_rng(seed + 81)
        # Scene randomization belongs to the plant; none of it is on the wire.
        for b in self.boxes:
            p, q = b.get_world_pose()
            p[:2] += rng.uniform(-0.015, 0.015, 2)
            yaw = float(rng.uniform(-0.12, 0.12))
            xyzw = Rotation.from_euler("z", yaw).as_quat()
            b.set_world_pose(p, xyzw[[3, 0, 1, 2]])
            self.initial_poses.append(p.tolist())
        self.world.stop()
        apply_looks(self.stage, seed)
        for name, pos, target in [
            ("overhead", [1.00, -0.08, 2.55], [0.98, -0.02, 0.30]),
            ("oblique", [2.50, -2.10, 1.90], [0.95, 0.05, 0.34]),
        ]:
            t = look_at_cv(pos, target)
            c = Camera(prim_path=f"/World/Sensors/{name}", resolution=(1280, 960), frequency=15)
            q = Rotation.from_matrix(t[:3, :3]).as_quat()[[3, 0, 1, 2]]
            c.set_world_pose(np.asarray(pos), q, camera_axes="ros")
            c.prim.GetAttribute("focalLength").Set(16.0 if name == "overhead" else 20.0)
            c.prim.GetAttribute("horizontalAperture").Set(20.955)
            c.prim.GetAttribute("verticalAperture").Set(15.71625)
            c.initialize()
            c.add_distance_to_image_plane_to_frame()
            self.rgbd[name] = c
            # Static rig calibration, equivalent to a calibrated real camera.
            self.calibration[name] = {"intrinsics": c.get_intrinsics_matrix(), "camera_to_base": t}
        (self.output / "camera_calibration.json").write_text(
            json.dumps(
                {n: {k: v.tolist() for k, v in f.items()} for n, f in self.calibration.items()},
                indent=2,
            )
        )
        # Rebuild PhysX views after converting primitive visual/collision meshes.
        self.world.reset()
        self.robot.set_joint_positions(self.q_home)
        self.robot.set_joint_velocities(np.zeros(6))
        self.robot.apply_action(ArticulationAction(joint_positions=self.q_home))
        for b, pos in zip(self.boxes, self.initial_poses, strict=True):
            q = Rotation.from_euler("z", float(rng.uniform(-0.12, 0.12))).as_quat()[[3, 0, 1, 2]]
            b.set_world_pose(np.asarray(pos), q)
        for c in self.rgbd.values():
            c.initialize()
            c.add_distance_to_image_plane_to_frame()
        self.step(240)
        self.snapshot_enabled = True
        self.snapshot("ready")
        self.capture_requested = False
        # Record contacts for post-run evaluation only; no paths or contacts enter policy.
        import omni.physx

        self.contact_subscription = (
            omni.physx.get_physx_simulation_interface().subscribe_contact_report_events(
                self.audit_contact
            )
        )

    def audit_contact(self, headers, data):
        from pxr import PhysicsSchemaTools

        for h in headers:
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
                and any("GroundPlane" in x for x in other)
            ):
                continue
            if (
                len(robot) == 1
                and robot[0].endswith("/link_6")
                and all(x.startswith("/World/box_") for x in other)
            ):
                continue
            impulse = sum(
                float(np.linalg.norm(data[i].impulse))
                for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data)
            )
            if impulse > 0.01:
                self.contacts.append(
                    {"time": self.tick / 240, "bodies": paths, "impulse_Ns": impulse}
                )

    def tcp(self):
        return self.kin.fk(self.robot.get_joint_positions())

    def validate_fk(self):
        pass  # Asset FK validated in the baseline; feedback here is encoders only.

    def step(self, n):
        assert threading.get_ident() == self.main_thread
        for _ in range(n):
            self.tick += 1
            self.world.step(render=False)
            if self.tick % 16 == 0 and (self.video is not None or self.capture_requested):
                self.world.render()
                if self.video is not None:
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
                    raise RuntimeError("Joint encoder outside limits")

    def sensors(self):
        # Four fresh frames settle temporal rendering after a camera-on-demand
        # interval. Physics still advances during acquisition and inference.
        self.capture_requested = True
        self.step(64)
        self.capture_requested = False
        cameras = {}
        for name, c in self.rgbd.items():
            rgb = c.get_rgba()[:, :, :3]
            depth = c.get_depth()
            if depth is None:
                raise RuntimeError("RGB-D sensor unavailable")
            rgb, d = noisy_rgbd(rgb, depth, self.sensor_rng)
            if self.fault == "blank-camera":
                rgb[:] = 0
            if self.fault == "missing-depth":
                d[:] = 0
            cameras[name] = {"rgb": rgb, "depth": d, **self.calibration[name]}
        observation = validate_observation(
            {
                "cameras": cameras,
                "joint_positions": self.robot.get_joint_positions().copy(),
                "joint_velocities": self.robot.get_joint_velocities().copy(),
                "vacuum_ok": bool(
                    GripperStatus(self.gripper.get_surface_gripper_status()[0])
                    == GripperStatus.Closed
                ),
                "timestamp_s": self.tick / 240,
            }
        )
        # One-way, offline evaluator log. This is never part of an IPC response.
        with (self.output / "evaluation_observations.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    {
                        "timestamp_s": self.tick / 240,
                        "size": self.size.tolist(),
                        "objects": self.evaluator_state(),
                    }
                )
                + "\n"
            )
        return observation

    def handle(self, request):
        op = request["op"]
        if op == "observe":
            return self.sensors()
        if op == "trajectory":
            points = np.asarray(request["positions"], dtype=float)
            if points.ndim != 2 or points.shape[1] != 6 or len(points) > 30000:
                raise ValueError("Invalid trajectory")
            if (
                not np.all(np.isfinite(points))
                or np.any(points < self.kin.lower)
                or np.any(points > self.kin.upper)
            ):
                raise ValueError("Trajectory outside joint limits")
            for q in points:
                self.robot.apply_action(ArticulationAction(joint_positions=q))
                self.step(1)
            self.step(72)
        elif op == "vacuum":
            closed = request["closed"] and self.fault != "vacuum-off"
            self.gripper.apply_gripper_action([1.0 if closed else -1.0])
            self.step(100)
        elif op == "wait":
            self.step(min(int(request["steps"]), 480))
        else:
            raise ValueError(f"Unknown actuator command: {op}")
        # Encoders and a binary vacuum switch only; never gripped object identity.
        return {
            "joint_positions": self.robot.get_joint_positions().copy(),
            "vacuum_ok": bool(
                GripperStatus(self.gripper.get_surface_gripper_status()[0]) == GripperStatus.Closed
            ),
        }

    def snapshot(self, name):
        if not self.snapshot_enabled:
            return
        q = self.robot.get_joint_positions()
        for i, angle in enumerate(q):
            parent = "base_link" if i == 0 else f"link_{i}"
            prim = self.stage.GetPrimAtPath(f"/World/Robot/{parent}/joint_{i + 1}")
            UsdPhysics.DriveAPI.Get(prim, "angular").GetTargetPositionAttr().Set(
                float(np.rad2deg(angle))
            )
        export_textured(self.stage, self.output / f"{name}.usdc")
        Image.fromarray(self.camera.get_rgba()[:, :, :3]).save(self.output / f"{name}.png")

    def evaluator_state(self):
        return [
            {
                "id": i,
                "position": b.get_world_pose()[0].tolist(),
                "quaternion": b.get_world_pose()[1].tolist(),
                "speed": float(np.linalg.norm(b.get_linear_velocity())),
            }
            for i, b in enumerate(self.boxes)
        ]
