import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from scipy.spatial.transform import Rotation

import palletizing
from modules.intervention import keyboard_intervention as keyboard_module
from modules.intervention.human_intervention import InterventionCoordinator, issue_command
from modules.intervention.keyboard_intervention import KeyboardJog, KeyboardState, KitKeyboard
from release_tools.intervention import from_args, prepare, validate


class Kinematics:
    lower = np.full(6, -2.)
    upper = np.full(6, 2.)
    velocity = np.full(6, .1)

    def fk(self, q):
        pose = np.eye(4)
        pose[:3, 3] = q[:3]
        pose[:3, :3] = Rotation.from_rotvec(q[3:]).as_matrix()
        return pose


class JogTests(unittest.TestCase):
    def setUp(self):
        self.kin = Kinematics()
        self.jog = KeyboardJog(self.kin)
        self.q = np.zeros(6)

    def test_motion_and_vacuum_need_enable_key_and_key_edges_do_not_repeat(self):
        state = KeyboardState()
        state.event('W', 'KEY_PRESS')
        state.event('V', 'KEY_PRESS')
        command = self.jog.step(self.q, *state.read())
        np.testing.assert_array_equal(command['joint_target'], self.q)
        self.assertFalse(command['vacuum_toggle'])
        state.event('LEFT_SHIFT', 'KEY_PRESS')
        state.event('V', 'KEY_REPEAT')
        command = self.jog.step(self.q, *state.read())
        self.assertGreater(command['joint_target'][0], 0)
        self.assertFalse(command['vacuum_toggle'])
        state.event('V', 'KEY_RELEASE')
        state.event('V', 'KEY_PRESS')
        self.assertTrue(self.jog.step(self.q, *state.read())['vacuum_toggle'])
        self.assertFalse(self.jog.step(self.q, *state.read())['vacuum_toggle'])

    def test_tcp_axes_opposing_keys_and_release_do_not_replay_old_motion(self):
        for key, axis in [('W', 0), ('A', 1), ('R', 2), ('Z', 3), ('UP', 4), ('LEFT', 5)]:
            with self.subTest(key=key):
                command = self.jog.step(self.q, {'LEFT_SHIFT', key}, set())
                self.assertGreater(command['joint_target'][axis], 0)
                self.assertTrue(command['jog_active'])
        command = self.jog.step(self.q, {'LEFT_SHIFT', 'W', 'S'}, set())
        np.testing.assert_array_equal(command['joint_target'], self.q)
        # A displaced measured pose is held rather than a previous jog target.
        measured = np.full(6, .2)
        command = self.jog.step(measured, set(), set())
        np.testing.assert_array_equal(command['joint_target'], measured)

    def test_joint_mode_limits_velocity_and_position_without_snapping_encoders(self):
        q = np.array([0., 0., 1.9999, 0., 0., 0.])
        command = self.jog.step(q, {'LEFT_SHIFT', 'UP'}, {'J', 'KEY_3'})
        self.assertEqual(command['selected_joint'], 3)
        self.assertEqual(command['mode'], 'joint')
        self.assertEqual(command['joint_target'][2], 2.)
        self.assertLessEqual(np.max(np.abs(command['joint_target'] - q)), .1 / 60)
        q[2] = 2.05
        command = self.jog.step(q, {'LEFT_SHIFT', 'UP'}, set())
        self.assertEqual(command['joint_target'][2], q[2])
        command = self.jog.step(q, {'LEFT_SHIFT', 'DOWN'}, set())
        self.assertLess(command['joint_target'][2], q[2])
        self.assertGreater(command['joint_target'][2], 2.)

    def test_singular_fk_has_finite_bounded_output(self):
        self.kin.fk = lambda q: np.eye(4)
        command = self.jog.step(self.q, {'LEFT_SHIFT', 'W'}, set())
        np.testing.assert_array_equal(command['joint_target'], self.q)

    def test_cleared_or_released_input_needs_a_new_press(self):
        state = KeyboardState()
        state.event('LEFT_SHIFT', 'KEY_PRESS')
        state.event('W', 'KEY_PRESS')
        state.clear()
        state.event('LEFT_SHIFT', 'KEY_REPEAT')
        state.event('W', 'KEY_REPEAT')
        self.assertEqual(state.read(), (set(), set()))
        state.event('W', 'KEY_PRESS')
        state.event('W', 'KEY_RELEASE')
        held, edges = state.read()
        self.assertNotIn('W', held)

    def test_invalid_encoder_or_step_does_not_produce_motion(self):
        for q, dt in [(np.full(6, np.nan), 1/60), (np.zeros(5), 1/60), (self.q, 2.)]:
            with self.assertRaises(ValueError):
                self.jog.step(q, {'LEFT_SHIFT', 'W'}, set(), dt=dt)


class KitInputTests(unittest.TestCase):
    def setUp(self):
        self.actions = []
        self.keyboard = KitKeyboard.__new__(KitKeyboard)
        self.keyboard.action = self.actions.append
        self.keyboard.keys = KeyboardState()
        self.keyboard.phase = 'automatic'
        self.focused = True
        self.keyboard.window = SimpleNamespace(is_focused=lambda: self.focused)

    def event(self, key, kind='KEY_PRESS'):
        return self.keyboard.on_event(SimpleNamespace(
            input=SimpleNamespace(name=key), type=SimpleNamespace(name=kind)))

    def test_hotkeys_request_resume_abort_without_repeat_or_automatic_joint_control(self):
        self.assertFalse(self.event('W'))
        self.assertEqual(self.keyboard.keys.read(), (set(), set()))
        for key in ('F1', 'F5', 'ESCAPE'):
            self.assertFalse(self.event(key))
            self.event(key, 'KEY_REPEAT')
        self.assertEqual(self.actions, ['request', 'resume', 'abort'])

    def test_text_events_have_string_input_and_do_not_generate_jog_edges(self):
        event = SimpleNamespace(input='W', type=SimpleNamespace(name='CHAR'))
        self.assertTrue(self.keyboard.on_input_event(SimpleNamespace(event=event)))
        self.keyboard.phase = 'manual'
        self.assertFalse(self.keyboard.on_input_event(SimpleNamespace(event=event)))
        self.assertEqual(self.keyboard.keys.read(), (set(), set()))
        self.assertEqual(self.actions, [])

    def test_jog_press_repeat_and_release_are_consumed_before_viewport_hotkeys(self):
        self.keyboard.phase = 'manual'
        for kind in ('KEY_PRESS', 'KEY_REPEAT', 'KEY_RELEASE'):
            self.assertFalse(self.event('LEFT_SHIFT', kind))
            self.assertFalse(self.event('W', kind))
        self.assertEqual(self.keyboard.keys.read()[0], set())
        for phase in ('automatic', 'requested', 'starting'):
            self.keyboard.phase = phase
            self.assertFalse(self.event('W'))
            self.assertFalse(self.event('LEFT_SHIFT'))
            self.assertEqual(self.keyboard.keys.read()[0], set())
        self.assertTrue(self.event('B'))

    def test_focus_loss_and_missed_release_clear_the_deadman(self):
        self.keyboard.phase = 'manual'
        self.event('LEFT_SHIFT')
        self.event('W')
        self.focused = False
        self.event('V')
        self.assertEqual(self.keyboard.keys.read(), (set(), set()))
        self.focused = True
        self.event('LEFT_SHIFT')
        self.event('W')
        self.keyboard.device = object()
        self.keyboard.key_enum = SimpleNamespace(LEFT_SHIFT='LEFT_SHIFT', W='W')
        self.keyboard.interface = SimpleNamespace(get_keyboard_value=lambda device, key: 0.)
        self.assertEqual(self.keyboard.read()[0], set())


class KeyboardLaunchTests(unittest.TestCase):
    def test_keyboard_configuration_and_snapshot_need_no_vr_checkout_or_xr(self):
        args = SimpleNamespace(vr_intervention=False, keyboard_intervention=True,
            vr_teleop_repo=None, vr_xr_experience=None, headless=False,
            intervention_timeout=30., intervention_trigger='request')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            options = from_args(root, args)
            self.assertEqual(options, {'backend': 'keyboard', 'timeout_s': 30., 'trigger': 'request'})
            validate(options, runtime=True)
            prepare(root, options)
            self.assertEqual(json.loads((root/'intervention.json').read_text()), options)
            self.assertFalse((root/'vr-teleop').exists())
        args.headless = True
        with self.assertRaisesRegex(ValueError, 'GUI'):
            from_args(Path('/unused'), args)

    def test_public_cli_routes_keyboard_backend_and_rejects_conflicting_modes(self):
        with mock.patch.object(sys, 'argv', ['palletizing.py', 'run', '--keyboard-intervention', '--dry-run']), \
             mock.patch.object(palletizing, 'load_config', return_value={}), \
             mock.patch.object(palletizing, 'preview_launch', return_value={}) as preview, \
             contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(palletizing.main(), 0)
        self.assertEqual(preview.call_args.kwargs['intervention']['backend'], 'keyboard')
        with mock.patch.object(sys, 'argv', ['palletizing.py', 'run', '--keyboard-intervention', '--vr-intervention']), \
             contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            palletizing.main()


class KeyboardSessionTests(unittest.TestCase):
    def test_existing_scene_keyboard_jog_preserves_vacuum_then_restarts_after_release(self):
        """Real keyboard session/controller/coordinator; fake only physics and OS input."""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            joints = np.zeros(6)
            gripper = [True]
            vacuum_actions, targets = [], []
            plant = SimpleNamespace(active=0, tick=0, kin=Kinematics(),
                app=SimpleNamespace(is_running=lambda: True),
                robots=[SimpleNamespace(get_joint_positions=lambda: joints.copy())],
                _stop_joint_motion=lambda i: None, vacuum_ok=lambda: gripper[0],
                sensors=lambda: {'joint_positions': joints.copy(), 'cameras': {}})
            def command_joints(i, q):
                targets.append(q.copy())
                joints[:] = q
            def vacuum(action):
                vacuum_actions.append(action)
                gripper[0] = action[0] > 0
            plant.command_joints = command_joints
            plant.grippers = [SimpleNamespace(apply_gripper_action=vacuum)]
            plant.step = lambda n: setattr(plant, 'tick', plant.tick + n)
            plant.render_gui_if_due = lambda: None
            frames = [({'LEFT_SHIFT', 'W'}, set()),
                      ({'LEFT_SHIFT', 'V'}, {'V'}), (set(), set())]
            def read():
                held, edges = frames.pop(0)
                if not frames:
                    issue_command(root, 'resume', scene_restored=True)
                return held, edges
            keys = SimpleNamespace(clear=lambda: None, read=read, describe=lambda c: None,
                set_phase=lambda p: None, close=lambda: None, notice=lambda m: None)
            coordinator = InterventionCoordinator(plant, root, {'backend': 'keyboard', 'timeout_s': 10})
            coordinator.keyboard = keys
            with mock.patch.dict(sys.modules, {'keyboard_intervention': keyboard_module}), \
                 mock.patch.object(keyboard_module.ExistingStageKeyboard, 'is_released',
                                   lambda s: not gripper[0]), \
                 mock.patch.object(keyboard_module.time, 'sleep'):
                outcome = coordinator.intervene({'skill': 'lift', 'cause': 'user_request'})
            self.assertEqual(outcome['decision'], 'restart_cycle')
            self.assertGreater(joints[0], 0)
            self.assertEqual(vacuum_actions, [[-1.]])
            self.assertEqual(len(targets), 3)
            self.assertEqual(plant.tick, 12)
            self.assertFalse(outcome['placement_verified'])
            self.assertTrue((coordinator.root/outcome['session_id']/'before.npz').is_file())
            self.assertTrue((coordinator.root/outcome['session_id']/'after.npz').is_file())
            rows = [json.loads(row) for row in
                    (coordinator.root/outcome['session_id']/'teleop.jsonl').read_text().splitlines()]
            self.assertIsNone(rows[0]['vacuum_command'])
            self.assertFalse(rows[1]['vacuum_command'])
            self.assertTrue(all(row['backend'] == 'keyboard' for row in rows))


if __name__ == '__main__':
    unittest.main()
