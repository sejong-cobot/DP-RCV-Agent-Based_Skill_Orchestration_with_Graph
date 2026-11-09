import contextlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import palletizing
from release_tools.project import command_for, launch, preview_launch, reuse_bindings, runtime_environment, validate_name


class ProjectTests(unittest.TestCase):
    def test_venv_executable_spelling_is_not_resolved(self):
        bindings = reuse_bindings(Path('/external data'))
        self.assertEqual(bindings['ISAAC_PYTHON'], '/external data/envs/isaac-overlay/bin/python')
        self.assertEqual(bindings['RUNTIME_ASSET_ROOT'],
                         '/external data/release-assets/runtime-resources')

    def test_runtime_environment_overrides_old_workspace_and_registry(self):
        values = {'CACHE_ROOT': '/cache', 'HF_CACHE': '/hf', 'OPEN_ROBOT_SKILLS_REPOSITORY': '/skills',
                  'CUDA_TOOLKIT': '/selected/cuda'}
        env = runtime_environment(Path('/new snapshot'), values,
                                  {'PYTHONPATH': '/old/workspace', 'GAP_SKILLS_PATH': '/old/skills',
                                   'CUDA_HOME': '/old/cuda', 'TORCH_EXTENSIONS_DIR': '/old/builds'})
        self.assertEqual(env['PYTHONPATH'], '/new snapshot:/new snapshot/gap-core/src')
        self.assertEqual(env['GAP_SKILLS_PATH'], '/skills')
        self.assertEqual(env['CUDA_HOME'], '/selected/cuda')
        self.assertEqual(env['TORCH_EXTENSIONS_DIR'], '/cache/torch_extensions')

    def test_unchecked_command_keeps_native_launch_contract(self):
        profile = {'arguments': ['--stations', '1', '--source-layout', '@@SOURCE_SCENARIO@@',
                                 '--runtime-verification', 'none'], 'timeout_seconds': 100}
        command = command_for(Path('/snapshot/graph-as-policy'), Path('/runs/a'), 24,
                              profile, {'SOURCE_SCENARIO': '/assets with spaces/source.json'})
        self.assertEqual(command[:2], ['/snapshot/graph-as-policy/.venv-isaac/bin/python',
                         '/snapshot/graph-as-policy/examples/isaac_warehouse/launch_trial.py'])
        self.assertIn('/assets with spaces/source.json', command)
        self.assertEqual(command[command.index('--limit') + 1], '24')
        self.assertEqual(command.count('--gui'), 1)

    def test_selected_display_mode_overrides_profile_flags(self):
        profile = {'arguments': ['--gui', '--runtime-verification', 'none', '--headless', '--gui'],
                   'timeout_seconds': 100}
        original = list(profile['arguments'])
        for gui in (True, False):
            with self.subTest(gui=gui):
                command = command_for(Path('/snapshot'), Path('/runs/a'), 24, profile, {}, gui=gui)
                self.assertEqual(command.count('--gui'), int(gui))
                self.assertNotIn('--headless', command)
                self.assertEqual(command[command.index('--runtime-verification') + 1], 'none')
        self.assertEqual(profile['arguments'], original)

    def test_recording_override_disables_dependent_view_recording_without_changing_profile(self):
        profile = {'arguments': ['--video', '--record-views', '--runtime-verification', 'none'],
                   'timeout_seconds': 100}
        original = list(profile['arguments'])
        disabled = command_for(Path('/snapshot'), Path('/runs/a'), 1, profile, {}, record_video=False)
        self.assertNotIn('--video', disabled)
        self.assertNotIn('--record-views', disabled)
        self.assertIn('--gui', disabled)
        default = command_for(Path('/snapshot'), Path('/runs/a'), 1, profile, {})
        self.assertIn('--video', default)
        self.assertIn('--record-views', default)
        enabled = command_for(Path('/snapshot'), Path('/runs/a'), 1,
                              {'arguments': [], 'timeout_seconds': 100}, {}, record_video=True)
        self.assertEqual(enabled.count('--video'), 1)
        self.assertEqual(profile['arguments'], original)

    def test_runtime_uses_configured_cuda_over_callers_toolkit(self):
        bindings = {'CACHE_ROOT': '/cache', 'HF_CACHE': '/hf',
                    'OPEN_ROBOT_SKILLS_REPOSITORY': '/skills', 'CUDA_TOOLKIT': '/chosen cuda'}
        parent = {'CUDA_PATH': '/other/cuda', 'CUDA_HOME': '/other/cuda',
                  'PATH': '/other/cuda/bin:/usr/bin', 'LD_LIBRARY_PATH': '/other/cuda/lib64'}
        env = runtime_environment(Path('/snapshot'), bindings, parent)
        self.assertEqual(env['CUDA_PATH'], '/chosen cuda')
        self.assertEqual(env['CUDA_HOME'], '/chosen cuda')
        self.assertEqual(env['PATH'].split(os.pathsep)[0], '/chosen cuda/bin')
        self.assertEqual(env['LD_LIBRARY_PATH'].split(os.pathsep)[0], '/chosen cuda/lib64')
        self.assertEqual(parent['CUDA_PATH'], '/other/cuda')

    def test_reject_escape_and_invalid_transfer_counts(self):
        for name in ('../run', 'name/child', '', '.hidden'):
            with self.assertRaises(ValueError):
                validate_name(name)
        with self.assertRaises(ValueError):
            command_for(Path('/r'), Path('/o'), 25, {'arguments': [], 'timeout_seconds': 1}, {})


class SimulatorModeTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.repo = Path(temporary.name) / 'repository'
        self.artifacts = Path(temporary.name) / 'artifacts'
        (self.repo / '.local').mkdir(parents=True)
        (self.repo / 'configs').mkdir()
        (self.repo / '.local/config.json').write_text(json.dumps({
            'artifact_root': str(self.artifacts), 'bindings': {}}))
        (self.repo / 'configs/organized24.json').write_text(json.dumps({
            'arguments': ['--gui', '--runtime-verification', 'none'], 'timeout_seconds': 100}))

    def test_cli_passes_display_mode_to_both_launch_paths(self):
        for action in ('run-in-simulator', 'run'):
            for headless in (False, True):
                for dry_run in (False, True):
                    with self.subTest(action=action, headless=headless, dry_run=dry_run):
                        argv = ['palletizing.py', action, '--name', 'test']
                        argv += ['--headless'] if headless else []
                        argv += ['--dry-run'] if dry_run else []
                        function = 'preview_launch' if dry_run else 'launch'
                        result = {'executed': False} if dry_run else (0, self.artifacts / 'runs/test')
                        with mock.patch.object(palletizing, 'ROOT', self.repo), \
                                mock.patch.object(sys, 'argv', argv), \
                                mock.patch.object(palletizing, function, return_value=result) as run, \
                                contextlib.redirect_stdout(io.StringIO()):
                            self.assertEqual(palletizing.main(), 0)
                        self.assertEqual(run.call_args.kwargs['gui'], not headless)

    def test_preview_resolves_gui_and_headless_without_a_display_or_artifacts(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            default = preview_launch(self.repo, name='test')
            headless = preview_launch(self.repo, name='test', gui=False)
        self.assertEqual(default['command'].count('--gui'), 1)
        self.assertNotIn('--gui', headless['command'])
        self.assertFalse(default['executed'])
        self.assertFalse(self.artifacts.exists())

    def test_public_recording_override_reaches_both_launch_paths(self):
        for dry_run in (True, False):
            function = 'preview_launch' if dry_run else 'launch'
            result = {} if dry_run else (0, self.artifacts/'runs/test')
            argv = ['palletizing.py', 'run', '--no-record-video'] + (['--dry-run'] if dry_run else [])
            with mock.patch.object(palletizing, 'ROOT', self.repo), \
                    mock.patch.object(sys, 'argv', argv), \
                    mock.patch.object(palletizing, function, return_value=result) as call, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(palletizing.main(), 0)
            self.assertIs(call.call_args.kwargs['record_video'], False)

    def test_gui_without_display_fails_before_setup_or_artifact_creation(self):
        for env in ({}, {'WAYLAND_DISPLAY': 'wayland-0'}, {'DISPLAY': ''}):
            with self.subTest(env=env), mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch('sys.platform', 'linux'), \
                    mock.patch('release_tools.doctor.inspect') as inspect:
                with self.assertRaisesRegex(ValueError, 'DISPLAY.*--headless'):
                    launch(self.repo, name='test')
                inspect.assert_not_called()
        self.assertFalse(self.artifacts.exists())

    def test_display_or_explicit_headless_reaches_setup_check(self):
        for gui, env in ((True, {'DISPLAY': ':1'}), (False, {})):
            with self.subTest(gui=gui, env=env), \
                    mock.patch.dict(os.environ, env, clear=True), \
                    mock.patch('sys.platform', 'linux'), \
                    mock.patch('release_tools.doctor.inspect', return_value={'passed': False}) as inspect:
                with self.assertRaisesRegex(ValueError, 'Dependency setup check failed'):
                    launch(self.repo, name='test', gui=gui)
                inspect.assert_called_once()
        self.assertFalse(self.artifacts.exists())


if __name__ == '__main__':
    unittest.main()
