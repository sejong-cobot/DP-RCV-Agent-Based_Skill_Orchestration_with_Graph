"""Experiment selections must survive public preview and worker recipe boundaries."""
import argparse
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import palletizing
from release_tools.project import command_for, preview_launch, select_profile


ROOT = Path(__file__).resolve().parents[1]
SUPPORTED = ['--stations', '1', '--camera-topology', 'active-pair',
             '--graph-profile', 'unchecked', '--runtime-verification', 'none']
SPEC = importlib.util.spec_from_file_location('debug_migration_options', ROOT/'modules/orchestration/migration_options.py')
OPTIONS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(OPTIONS)


class DebugProfileTests(unittest.TestCase):
    def test_overrides_reach_native_command_and_preserve_source_and_speed_settings(self):
        profile = json.loads((ROOT/'configs/organized24-resident.json').read_text())
        original = json.dumps(profile, sort_keys=True)
        bindings = {token: '/assets/'+token for token in
                    ('SOURCE_SCENARIO', 'SAM3_REPOSITORY', 'SAM3_CHECKPOINT', 'FOUNDATIONPOSE_REFERENCE_ROOT')}
        for scene in ('warehouse', 'h1-debug'):
            for objective in ('legacy', 'cycle_time'):
                command = command_for(Path('/runtime'), Path('/runs/a'), 1, profile, bindings,
                                      scene_profile=scene, planner_objective=objective, record_video=False)
                self.assertEqual(command[command.index('--scene-profile')+1], scene)
                self.assertEqual(command[command.index('--planner-objective')+1], objective)
                self.assertEqual(command[command.index('--motion-profile')+1], 'transit_fast')
                self.assertEqual(command[command.index('--source-layout')+1], '/assets/SOURCE_SCENARIO')
                self.assertEqual(command[command.index('--stations')+1], '1')
                self.assertEqual(command[command.index('--camera-topology')+1], 'active-pair')
        self.assertEqual(json.dumps(profile, sort_keys=True), original)

    def test_explicit_override_replaces_repeated_and_equals_flags(self):
        profile = {'arguments': ['--scene-profile=warehouse', '--scene-profile', 'warehouse',
                                 '--planner-objective', 'legacy', '--limit', '1', *SUPPORTED]}
        selected = select_profile(profile, scene_profile='h1-debug', planner_objective='cycle_time')
        self.assertEqual(selected['arguments'], ['--limit', '1', *SUPPORTED, '--scene-profile', 'h1-debug',
                                                 '--planner-objective', 'cycle_time'])
        self.assertEqual(select_profile(profile), profile)
        for kwargs in ({'scene_profile': 'missing'}, {'planner_objective': 'unbounded'}):
            with self.assertRaises(ValueError):
                select_profile(profile, **kwargs)
        with self.assertRaisesRegex(ValueError, 'Missing value'):
            select_profile({'arguments': ['--scene-profile', '--gui']}, scene_profile='h1-debug')

    def test_public_cli_passes_both_overrides_to_preview_and_launch(self):
        for dry_run in (True, False):
            method = 'preview_launch' if dry_run else 'launch'
            result = {'executed': False} if dry_run else (0, Path('/runs/a'))
            argv = ['palletizing.py', 'run', '--scene-profile', 'h1-debug', '--planner-objective', 'cycle_time']
            if dry_run:
                argv.append('--dry-run')
            with mock.patch.object(sys, 'argv', argv), mock.patch.object(palletizing, 'load_config', return_value={}), \
                    mock.patch.object(palletizing, method, return_value=result) as call, \
                    contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(palletizing.main(), 0)
            self.assertEqual(call.call_args.kwargs['scene_profile'], 'h1-debug')
            self.assertEqual(call.call_args.kwargs['planner_objective'], 'cycle_time')

    def test_preview_uses_selected_arguments_without_creating_a_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root/'.local').mkdir()
            (root/'configs').mkdir()
            artifacts = root/'artifacts'
            (root/'.local/config.json').write_text(json.dumps({'artifact_root': str(artifacts), 'bindings': {}}))
            (root/'configs/organized24.json').write_text(json.dumps({'arguments': SUPPORTED, 'timeout_seconds': 60}))
            preview = preview_launch(root, name='debug', scene_profile='h1-debug', planner_objective='cycle_time')
            self.assertFalse(preview['executed'])
            self.assertIn('h1-debug', preview['command'])
            self.assertIn('cycle_time', preview['command'])
            self.assertFalse(artifacts.exists())

    def test_invalid_scene_and_objective_combinations_fail_before_setup(self):
        for flag, invalid in (('--stations', '2'), ('--camera-topology', 'all'),
                              ('--graph-profile', 'atomic'), ('--runtime-verification', 'full'),
                              ('--trajectory-mode', 'segmented_ik')):
            arguments = [*SUPPORTED, '--trajectory-mode', 'curobo_v2']
            arguments[arguments.index(flag) + 1] = invalid
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                select_profile({'arguments': arguments}, scene_profile='h1-debug', planner_objective='cycle_time')
        with self.assertRaisesRegex(ValueError, 'h1-debug requires'):
            select_profile({'arguments': ['--scene-profile=h1-debug']})

    def test_objective_reaches_worker_recipe_and_rejects_unsupported_execution(self):
        parser = argparse.ArgumentParser()
        OPTIONS.add_options(parser)
        parser.add_argument('--trajectory-mode', default='curobo_v2')
        args = parser.parse_args(['--graph-profile', 'unchecked', '--runtime-verification', 'none',
                                  '--planner-objective', 'cycle_time'])
        self.assertEqual(OPTIONS.recipe_options(args)['planner_objective'], 'cycle_time')
        worker = OPTIONS.worker_arguments(args)
        self.assertEqual(worker[worker.index('--planner-objective')+1], 'cycle_time')
        for name, invalid in [('graph_profile', 'atomic'), ('runtime_verification', 'full'),
                               ('trajectory_mode', 'segmented_ik')]:
            original = getattr(args, name)
            setattr(args, name, invalid)
            with self.assertRaisesRegex(ValueError, 'cycle_time objective requires'):
                OPTIONS.recipe_options(args)
            setattr(args, name, original)
        self.assertEqual(OPTIONS.recipe_options(parser.parse_args([]))['planner_objective'], 'legacy')


if __name__ == '__main__':
    unittest.main()
