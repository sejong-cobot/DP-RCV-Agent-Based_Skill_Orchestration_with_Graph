"""Bind DP-RCV-VR_Teleoperation to the current WarehousePlant and Kit stage."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation


class ExistingStageVR:
    def __init__(self, plant, options, output):
        self.plant, self.options, self.output = plant, options, Path(output)
        self.cleanup = ExitStack()
        self.control = None

    def __enter__(self):
        root = Path(self.options['vr_repo'])
        sys.path.insert(0, str(root / 'src'))
        self.cleanup.callback(sys.path.remove, str(root / 'src'))
        try:
            from doosan_teleop.teleop.embedded import EmbeddedTeleop
            from doosan_teleop.teleop.doosan_ik_client import DoosanIkClient
            from doosan_teleop.teleop.virtual_controller import VirtualDoosanController
            from doosan_teleop.teleop.xr_input import read_hand, start_cloudxr
            from omni.kit.xr.core import XRCore
            from pxr import Gf, UsdGeom
            import carb.settings

            imported = Path(sys.modules[EmbeddedTeleop.__module__].__file__).resolve()
            if not imported.is_relative_to((root / 'src').resolve()):
                raise RuntimeError('VR control imported outside the frozen run snapshot: ' + str(imported))

            self.output.mkdir(parents=True, exist_ok=True)
            start_cloudxr(self.cleanup)
            self.xr = XRCore.get_singleton()
            # End the swapchain session before stopping CloudXR on handback.
            # Automatic rendering must not wait on an XR runtime we just closed.
            self.cleanup.callback(carb.settings.get_settings().set, '/xr/profile/ar/enabled', False)
            if not self.xr.is_xr_display_enabled():
                carb.settings.get_settings().set('/xr/profile/ar/enabled', True)
            self.read_hand = read_hand
            # Add an XR anchor to the current stage; never load the VR demo USD.
            base = np.asarray(self.plant.bases[self.plant.active])
            eye = base + np.array([-0.8, 0., .7])
            look = base + np.array([.6, 0., .1])
            matrix = Gf.Matrix4d().SetLookAt(
                Gf.Vec3d(*(float(v) for v in eye)), Gf.Vec3d(*(float(v) for v in look)),
                Gf.Vec3d(0., 0., 1.)).GetInverse()
            anchor = UsdGeom.Xform.Define(self.plant.stage, '/World/InterventionXRAnchor')
            layer = anchor.GetPrim().GetPrimStack()[0].layer.identifier
            self.xr.set_world_transform_matrix('/World/InterventionXRAnchor', matrix, layer)
            controller = self.options.get('controller', 'virtual')
            if controller == 'virtual':
                emulator = self.cleanup.enter_context(VirtualDoosanController())
                ik = DoosanIkClient(root, sdk_host='127.0.0.1', sdk_port=emulator.port, sdk_virtual=True)
            elif controller == 'existing':
                ik = DoosanIkClient(root, sdk_host=self.options.get('host', '127.0.0.1'),
                                    sdk_port=self.options.get('port', 12345))
            else:
                ik = DoosanIkClient(root, self.options.get('namespace', 'dsr01'))
            self.cleanup.callback(ik.close)
            ik.await_ready()
            q, tcp, base_pose = self.measured()
            self.control = EmbeddedTeleop(ik, joints=q, tcp=tcp, base=base_pose,
                limits=np.column_stack((self.plant.kin.lower, self.plant.kin.upper)),
                velocities=self.plant.kin.velocity, tool_to_cup=Rotation.identity(),
                cup_normal_sign=tcp.rotation.apply([0., 0., 1.])[2],
                vacuum_closed=not self.is_released(), scale=self.options.get('scale', 1.),
                speed_scale=self.options.get('speed_scale', .8))
            self.cleanup.callback(self.control.close)
            self.stream = self.cleanup.enter_context((self.output / 'teleop.jsonl').open('w'))
            self.capture('before')
            return self
        except BaseException:
            self.cleanup.close()
            raise

    def measured(self):
        from doosan_teleop.teleop.relative_pose import Pose
        q = self.plant.robots[self.plant.active].get_joint_positions().copy()
        matrix = self.plant.kin.fk(q)
        base = np.asarray(self.plant.bases[self.plant.active], dtype=float)
        # This is the graph's URDF TCP (including its 180mm tool offset).
        # Calibrate that frame against Doosan FK at each handover.
        return q, Pose(base + matrix[:3, 3], Rotation.from_matrix(matrix[:3, :3])), Pose(base, Rotation.identity())

    def is_released(self):
        from isaacsim.robot.surface_gripper.bindings._surface_gripper import GripperStatus
        status = self.plant.grippers[self.plant.active].get_surface_gripper_status()[0]
        return GripperStatus(status) == GripperStatus.Open

    def capture(self, name):
        observation = self.plant.sensors()
        arrays = {'joints': observation['joint_positions']}
        for camera, frame in observation['cameras'].items():
            arrays.update({f'{camera}_{key}': frame[key]
                           for key in ('rgb', 'depth', 'intrinsics', 'camera_to_base')})
        np.savez_compressed(self.output / f'{name}.npz', **arrays)

    def step(self):
        q, tcp, base = self.measured()
        hand = self.read_hand(self.xr)
        command = self.control.step(hand, joints=q, tcp=tcp, base=base, dt=1/240)
        self.plant.command_joints(self.plant.active, command['joint_target'])
        if command['vacuum_command'] is not None:
            self.plant.grippers[self.plant.active].apply_gripper_action(
                [1. if command['vacuum_command'] else -1.])
        self.stream.write(json.dumps({
            'timestamp_s': self.plant.tick / 240, 'measured_joints_rad': q.tolist(),
            'commanded_joints_rad': command['joint_target'].tolist(),
            'vacuum_command': command['vacuum_command'], 'vacuum_ok': self.plant.vacuum_ok(),
            'clutched': command['clutched'], 'vertical_mode': command['vertical_mode'],
            'controller_position_m': hand.pose.position.tolist() if hand.pose else None,
            'controller_quaternion_xyzw': hand.pose.rotation.as_quat().tolist() if hand.pose else None,
            'trigger': hand.trigger, 'squeeze': hand.squeeze, 'ik_error': command['ik_error'],
            'placement_verified': False}) + '\n')
        self.plant.step(1)
        if self.plant.tick % 8 == 0:
            self.plant.world.render()

    def __exit__(self, *args):
        try:
            self.plant._stop_joint_motion(self.plant.active)
            if self.control is not None:
                self.capture('after')
        finally:
            self.cleanup.close()
