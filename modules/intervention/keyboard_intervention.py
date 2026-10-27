"""Keyboard jogging of the existing simulation, with no XR or vendor IK service."""
from contextlib import ExitStack
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation


ENABLE_KEYS = {'LEFT_SHIFT', 'RIGHT_SHIFT'}
HOTKEYS = {'F1': 'request', 'F5': 'resume', 'ESCAPE': 'abort'}
JOG_KEYS = (ENABLE_KEYS | {'W', 'S', 'A', 'D', 'R', 'F', 'Z', 'X', 'UP', 'DOWN',
                         'LEFT', 'RIGHT', 'J', 'V'} | {f'KEY_{i}' for i in range(1, 7)})


class KeyboardState:
    """Key edges are distinct from OS repeat; clearing requires a fresh press."""
    def __init__(self):
        self.held = set()
        self.edges = set()

    def event(self, key, kind):
        if kind == 'KEY_RELEASE':
            self.held.discard(key)
        elif kind == 'KEY_PRESS' and key not in self.held:
            self.held.add(key)
            self.edges.add(key)

    def clear(self):
        self.held.clear()
        self.edges.clear()

    def read(self):
        result = (set(self.held), set(self.edges))
        self.edges.clear()
        return result


class KeyboardJog:
    """Measured-state differential IK; no accumulated target or cached trajectory.

    Cartesian translation/rotation use robot-base axes. Damped IK permits small
    motions near singularities; joint mode remains available for repositioning.
    """
    def __init__(self, kin):
        self.kin = kin
        self.mode = 'tcp'
        self.joint = 0
        self.linear_speed = .05  # m/s
        self.angular_speed = np.deg2rad(15.)
        self.joint_speed = np.deg2rad(10.)

    @staticmethod
    def axis(held, positive, negative):
        return float(positive in held) - float(negative in held)

    def step(self, q, held, edges, dt=1/60):
        q = np.asarray(q, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError('Keyboard jogging requires six finite measured joints')
        if not np.isfinite(dt) or not 0 < dt <= .05:
            raise ValueError('Keyboard jogging dt must be in (0, .05] seconds')
        if 'J' in edges:
            self.mode = 'joint' if self.mode == 'tcp' else 'tcp'
        for i in range(6):
            if f'KEY_{i+1}' in edges:
                self.joint = i
        enabled = bool(ENABLE_KEYS & held)
        vacuum_toggle = enabled and 'V' in edges
        rate = np.zeros(6)
        if enabled:
            if self.mode == 'joint':
                rate[self.joint] = self.axis(held, 'UP', 'DOWN') * self.joint_speed
            else:
                linear = np.array([self.axis(held, 'W', 'S'), self.axis(held, 'A', 'D'),
                                   self.axis(held, 'R', 'F')])
                angular = np.array([self.axis(held, 'Z', 'X'), self.axis(held, 'UP', 'DOWN'),
                                    self.axis(held, 'LEFT', 'RIGHT')])
                twist = np.r_[linear / max(1., np.linalg.norm(linear)) * self.linear_speed,
                              angular / max(1., np.linalg.norm(angular)) * self.angular_speed]
                if np.any(twist):
                    origin = self.kin.fk(q)
                    jacobian = np.zeros((6, 6))
                    epsilon = 1e-5
                    for i in range(6):
                        shifted = q.copy()
                        shifted[i] += epsilon
                        pose = self.kin.fk(shifted)
                        jacobian[:3, i] = (pose[:3, 3] - origin[:3, 3]) / epsilon
                        jacobian[3:, i] = Rotation.from_matrix(
                            pose[:3, :3] @ origin[:3, :3].T).as_rotvec() / epsilon
                    weights = np.array([1., 1., 1., .3, .3, .3])
                    jacobian = weights[:, None] * jacobian
                    rate = jacobian.T @ np.linalg.solve(
                        jacobian @ jacobian.T + .025**2 * np.eye(6), weights * twist)
        maximum = np.minimum(self.kin.velocity, self.joint_speed)
        rate /= max(1., float(np.max(np.abs(rate) / maximum)))
        # Never snap an out-of-bounds encoder to the joint limit.
        delta = np.clip(rate * dt, np.minimum(0., self.kin.lower - q),
                        np.maximum(0., self.kin.upper - q))
        return {'joint_target': q + delta, 'vacuum_toggle': vacuum_toggle,
                'jog_active': bool(np.any(delta)), 'enabled': enabled,
                'mode': self.mode, 'selected_joint': self.joint + 1}


class KitKeyboard:
    """Subscribe once, including during automatic execution, on Kit's main thread."""
    def __init__(self, action):
        import carb.input
        import omni.appwindow
        import omni.ui as ui

        self.action = action
        self.keys = KeyboardState()
        self.phase = 'automatic'
        self.window = omni.appwindow.get_default_app_window()
        if self.window is None or self.window.get_keyboard() is None:
            raise RuntimeError('Keyboard intervention needs an Isaac Sim GUI window')
        self.device = self.window.get_keyboard()
        self.interface = carb.input.acquire_input_interface()
        self.key_enum = carb.input.KeyboardInput
        # Kit's viewport hotkeys subscribe to the general input stream at order
        # zero. Insert ahead of them so reserved robot keys cannot also execute
        # viewport actions such as Shift+W (the global wireframe shortcut).
        self.subscription = self.interface.subscribe_to_input_events(
            self.on_input_event, device=self.device, order=0)
        self.panel = ui.Window('Keyboard intervention', width=490, height=275)
        with self.panel.frame:
            with ui.VStack(spacing=4):
                self.phase_label = ui.Label('')
                self.mode_label = ui.Label('TCP mode')
                self.notice_label = ui.Label('', word_wrap=True, height=35)
                ui.Label('F1: take over    F5: restored + resume    Esc: abort')
                ui.Label('Hold Shift to move or toggle vacuum (V)')
                ui.Label('W/S: X    A/D: Y    R/F: Z (robot base axes)')
                ui.Label('Z/X: roll    Up/Down: pitch    Left/Right: yaw')
                ui.Label('J: TCP/joint mode; 1-6: joint; Up/Down: +/-')
                ui.Label('Before F5: return current box to source; release gripper')

    def on_input_event(self, event):
        return self.on_event(event.event)

    def on_event(self, event):
        if not self.window.is_focused():
            self.clear()
            return True
        kind = event.type.name
        # CHAR carries text (str), not a KeyboardInput enum. Consume text while
        # jogging so it cannot also edit a focused Kit text field.
        if kind == 'CHAR':
            return self.phase != 'manual'
        key = event.input.name
        if key in HOTKEYS:
            if kind == 'KEY_PRESS':
                self.action(HOTKEYS[key])
            return False
        if key in JOG_KEYS:
            # Reserve these keys throughout the handover, including automatic
            # execution and requested/starting phases. Operators can press a
            # jog key before manual control is ready, or hold it across F5.
            if self.phase == 'manual':
                self.keys.event(key, kind)
            return False
        return True

    def read(self):
        if not self.window.is_focused():
            self.clear()
        # A missed release/focus event must not leave a jog key latched.
        for key in tuple(self.keys.held):
            if self.interface.get_keyboard_value(self.device, getattr(self.key_enum, key)) <= 0:
                self.keys.held.discard(key)
        return self.keys.read()

    def clear(self):
        self.keys.clear()

    def set_phase(self, phase):
        self.phase = phase
        self.clear()
        self.phase_label.text = 'Control: ' + phase
        self.notice_label.text = ''

    def notice(self, message):
        self.notice_label.text = message

    def describe(self, command):
        self.mode_label.text = (f"Joint {command['selected_joint']} mode" if command['mode'] == 'joint'
                                else 'TCP mode') + (' | Shift held' if command['enabled'] else ' | stopped')

    def close(self):
        self.clear()
        if self.subscription is not None:
            self.interface.unsubscribe_to_input_events(self.subscription)
            self.subscription = None
        self.panel.destroy()


class ExistingStageKeyboard:
    def __init__(self, plant, options, output, *, keyboard):
        self.plant, self.output = plant, Path(output)
        self.keyboard = keyboard
        self.cleanup = ExitStack()
        self.control = KeyboardJog(plant.kin)
        self.vacuum_closed = None

    def __enter__(self):
        try:
            self.output.mkdir(parents=True, exist_ok=True)
            self.keyboard.clear()
            # A closing/faulted gripper is treated as holding until a new V press.
            self.vacuum_closed = not self.is_released()
            self.stream = self.cleanup.enter_context((self.output / 'teleop.jsonl').open('w'))
            self.capture('before')
            return self
        except BaseException:
            self.cleanup.close()
            raise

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
        started = time.monotonic()
        self.plant.render_gui_if_due()
        q = self.plant.robots[self.plant.active].get_joint_positions().copy()
        held, edges = self.keyboard.read()
        command = self.control.step(q, held, edges)
        self.plant.command_joints(self.plant.active, command['joint_target'])
        vacuum_command = None
        if command['vacuum_toggle']:
            self.vacuum_closed = not self.vacuum_closed
            vacuum_command = self.vacuum_closed
            self.plant.grippers[self.plant.active].apply_gripper_action([1. if vacuum_command else -1.])
        self.keyboard.describe(command)
        self.stream.write(json.dumps({
            'timestamp_s': self.plant.tick / 240, 'backend': 'keyboard',
            'measured_joints_rad': q.tolist(), 'commanded_joints_rad': command['joint_target'].tolist(),
            'held_keys': sorted(held), 'pressed_keys': sorted(edges),
            'vacuum_command': vacuum_command, 'vacuum_ok': self.plant.vacuum_ok(),
            'mode': command['mode'], 'selected_joint': command['selected_joint'],
            'jog_active': command['jog_active'], 'placement_verified': False}) + '\n')
        self.plant.step(4)
        # Four 240 Hz physics steps per input sample; never run faster than real time.
        time.sleep(max(0., 1/60 - (time.monotonic() - started)))

    def __exit__(self, *args):
        try:
            self.keyboard.clear()
            self.plant._stop_joint_motion(self.plant.active)
            self.capture('after')
        finally:
            self.cleanup.close()
