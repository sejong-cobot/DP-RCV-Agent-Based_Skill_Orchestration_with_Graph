"""The public opt-in must be reviewed before creating a simulation run."""
import contextlib
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import palletizing
from release_tools.project import command_for, launch, preview_launch
from release_tools.recording import validate_launch


def options():
    return {'run_id': 'record_trial/h1', 'action_frame': 'H1/robot_base',
            'gripper_tool_id': 'H1/six_cup_tcp', 'sensor_frame_id': 'H1/source_optical'}


def profile():
    return {'arguments': ['--stations', '1', '--graph-profile', 'unchecked',
                          '--runtime-verification', 'none'], 'timeout_seconds': 100}


class RecordingLaunchTests(unittest.TestCase):
    def test_config_is_copied_and_command_points_at_snapshot(self):
        config = options()
        original = copy.deepcopy(config)
        command = command_for(Path('/snapshot'), Path('/runs/record_trial'), 1,
                              profile(), {}, action_recording=config)
        self.assertEqual(command[command.index('--action-recording-config') + 1],
                         '/snapshot/action_recording.json')
        self.assertEqual(config, original)
        disabled = command_for(Path('/snapshot'), Path('/runs/record_trial'), 1, profile(), {})
        self.assertNotIn('--action-recording-config', disabled)

    def test_rejects_incompatible_profiles_and_run_identity(self):
        cases = [
            (options(), ['--stations', '1', '2', '--graph-profile', 'unchecked', '--runtime-verification', 'none']),
            (options(), ['--stations', '1', '--graph-profile', 'atomic', '--runtime-verification', 'none']),
            (options(), profile()['arguments'] + ['--capture-only']),
            (options(), profile()['arguments'] + ['--human-intervention-config', '/tmp/human.json']),
            (options(), profile()['arguments'] + ['--action-recording-config', '/tmp/hidden.json']),
            ({**options(), 'run_id': 'wrong/h1'}, profile()['arguments']),
            ({**options(), 'data_origin': 'synthetic'}, profile()['arguments']),
            ({**options(), 'misspelled_tool': 'tcp'}, profile()['arguments']),
        ]
        for config, arguments in cases:
            with self.subTest(config=config, arguments=arguments), self.assertRaises(ValueError):
                validate_launch(config, run=Path('/runs/record_trial'), arguments=arguments)
        with self.assertRaisesRegex(ValueError, 'intervention'):
            validate_launch(options(), run=Path('/runs/record_trial'),
                            arguments=profile()['arguments'], intervention={'backend': 'keyboard'})

    def test_dry_run_reads_config_without_creating_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo, artifacts = root/'repo', root/'artifacts'
            (repo/'.local').mkdir(parents=True)
            (repo/'configs').mkdir()
            (repo/'.local/config.json').write_text(json.dumps({'artifact_root': str(artifacts), 'bindings': {}}))
            (repo/'configs/organized24.json').write_text(json.dumps(profile()))
            recording = root/'recording.json'
            recording.write_text(json.dumps(options()))
            argv = ['palletizing.py', 'run', '--name', 'record_trial', '--dry-run', '--headless',
                    '--action-recording-config', str(recording)]
            stream = io.StringIO()
            with mock.patch.object(palletizing, 'ROOT', repo), mock.patch.object(sys, 'argv', argv), \
                    contextlib.redirect_stdout(stream):
                self.assertEqual(palletizing.main(), 0)
            result = json.loads(stream.getvalue())
            self.assertFalse(result['executed'])
            self.assertEqual(result['action_recording']['run_id'], 'record_trial/h1')
            self.assertIn('--action-recording-config', result['command'])
            self.assertFalse(artifacts.exists())

    def test_invalid_config_fails_before_setup_or_output_creation(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo, artifacts = root/'repo', root/'artifacts'
            (repo/'.local').mkdir(parents=True)
            (repo/'configs').mkdir()
            (repo/'.local/config.json').write_text(json.dumps({'artifact_root': str(artifacts), 'bindings': {}}))
            (repo/'configs/organized24.json').write_text(json.dumps(profile()))
            with mock.patch('release_tools.doctor.inspect') as inspect, \
                    self.assertRaisesRegex(ValueError, 'run_id'):
                launch(repo, name='record_trial', boxes=1, gui=False,
                       action_recording={**options(), 'run_id': 'another/h1'})
            inspect.assert_not_called()
            self.assertFalse(artifacts.exists())

    def test_public_option_reaches_actual_launch(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root/'recording.json'
            config.write_text(json.dumps(options()))
            argv = ['palletizing.py', 'run', '--name', 'record_trial', '--headless',
                    '--action-recording-config', str(config)]
            with mock.patch.object(sys, 'argv', argv), mock.patch.object(palletizing, 'load_config', return_value={}), \
                    mock.patch.object(palletizing, 'launch', return_value=(0, root/'run')) as start, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(palletizing.main(), 0)
            self.assertEqual(start.call_args.kwargs['action_recording'], options())


if __name__ == '__main__':
    unittest.main()
