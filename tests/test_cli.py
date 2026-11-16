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
from release_tools.project import (command_for, configure, launch, materialize_runtime,
                                   preview_launch, read_json, reuse_bindings, runtime_environment,
                                   runtime_links, validate_name)
from release_tools.resources import prepare_resources


class ProjectTests(unittest.TestCase):
    def test_venv_executable_spelling_is_not_resolved(self):
        bindings = reuse_bindings(Path('/external data'))
        self.assertEqual(bindings['ISAAC_PYTHON'], '/external data/envs/isaac-overlay/bin/python')
        self.assertEqual(bindings['RUNTIME_ASSET_ROOT'],
                         '/external data/release-assets/runtime-resources')

    def test_runtime_environment_overrides_old_workspace_and_registry(self):
        values = {'CACHE_ROOT': '/cache', 'HF_CACHE': '/hf', 'OPEN_ROBOT_SKILLS_REPOSITORY': '/skills',
                  'CUDA_TOOLKIT': '/selected/cuda', 'WAPR_REPOSITORY': '/selected/WAPR',
                  'WAPR_CACHE_DIR': '/selected/wapr-cache'}
        env = runtime_environment(Path('/new snapshot'), values,
                                  {'PYTHONPATH': '/old/workspace', 'GAP_SKILLS_PATH': '/old/skills',
                                   'CUDA_HOME': '/old/cuda', 'TORCH_EXTENSIONS_DIR': '/old/builds',
                                   'WAPR_REPOSITORY': '/old/WAPR', 'WAPR_RENDERER': 'nvdiffrast'})
        self.assertEqual(env['PYTHONPATH'], '/new snapshot:/new snapshot/gap-core/src')
        self.assertEqual(env['GAP_SKILLS_PATH'], '/skills')
        self.assertEqual(env['CUDA_HOME'], '/selected/cuda')
        self.assertEqual(env['TORCH_EXTENSIONS_DIR'], '/cache/torch_extensions')
        self.assertEqual(env['WAPR_REPOSITORY'], '/selected/WAPR')
        self.assertEqual(env['WAPR_CACHE_DIR'], '/selected/wapr-cache')
        self.assertEqual(env['WAPR_RENDERER'], 'ogl')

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

    def test_wapr_runtime_link_and_environment_do_not_inherit_foundationpose(self):
        bindings = {'ISAAC_PYTHON': '/env/isaac/bin/python', 'WAPR_PYTHON': '/env/wapr/bin/python',
                    'GRASPGEN_PYTHON': '/env/grasp/bin/python', 'SAM3_PYTHON': '/env/sam/bin/python',
                    'DOOSAN_REPOSITORY': '/vendor/doosan', 'VISION_TEXTURES': '/assets/textures',
                    'BASELINE_ROBOT_ASSETS': '/assets/base'}
        links = runtime_links(bindings, pose_backend='wapr')
        destinations = {row['destination'] for row in links}
        self.assertIn('.venv-wapr', destinations)
        self.assertNotIn('.venv-foundationpose', destinations)
        self.assertEqual(next(row['source'] for row in links if row['destination'] == '.venv-wapr'),
                         '/env/wapr')

    def test_wapr_configure_resources_materialize_and_dry_run_need_no_foundationpose(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repository = root / 'release'
            source_root = Path(__file__).resolve().parents[1]
            for relative in ('modules/orchestration/run.py', 'modules/orchestration/launch_trial.py'):
                target = repository / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((source_root / relative).read_bytes())
            manifest = {'schema_version': 1, 'required_tokens': [], 'external_resources': [], 'files': [
                {'source': 'modules/orchestration/run.py',
                 'destination': 'examples/isaac_warehouse/run.py'},
                {'source': 'modules/orchestration/launch_trial.py',
                 'destination': 'examples/isaac_warehouse/launch_trial.py'}]}
            (repository / 'manifests').mkdir(parents=True)
            (repository / 'manifests/source-map.json').write_text(json.dumps(manifest))
            (repository / 'configs').mkdir()
            profile = {'timeout_seconds': 100, 'arguments': [
                '--pose-backend', 'wapr', '--pose-initialization', 'upright_surface_center',
                '--wapr-renderer', 'ogl']}
            (repository / 'configs/organized24-wapr.json').write_text(json.dumps(profile))
            external = root / 'external'
            bindings = {'DATA_ROOT': str(external / 'data'),
                        'CACHE_ROOT': str(external / 'cache'), 'HF_CACHE': str(external / 'hf'),
                        'CUDA_TOOLKIT': str(external / 'cuda'),
                        'GRASPGEN_REPOSITORY': str(external / 'vendor/GraspGen'),
                        'GRASPGEN_MODEL_ROOT': str(external / 'models/graspgen'),
                        'GRASPGEN_TRAINING_RUN': str(external / 'training/graspgen'),
                        'WAPR_REPOSITORY': str(external / 'vendor/WAPR'),
                        'WAPR_CACHE_DIR': str(external / 'wapr'),
                        'FOUNDATIONPOSE_REFERENCE_ROOT': str(external / 'catalog'),
                        'H2017_ROBOT_USD': str(external / 'robots/h2017.usdc'),
                        'A0912_ROBOT_USD': str(external / 'robots/a0912.usdc'),
                        'DOOSAN_REPOSITORY': str(external / 'vendor/doosan'),
                        'VISION_TEXTURES': str(external / 'textures'),
                        'BASELINE_ROBOT_ASSETS': str(external / 'baseline')}
            for token, layer in [('ISAAC_PYTHON', 'isaac'), ('WAPR_PYTHON', 'wapr'),
                                 ('GRASPGEN_PYTHON', 'graspgen'), ('SAM3_PYTHON', 'sam3')]:
                bindings[token] = str(external / f'envs/{layer}/bin/python')
            for token in ('CUDA_TOOLKIT', 'GRASPGEN_REPOSITORY', 'WAPR_REPOSITORY',
                          'DOOSAN_REPOSITORY', 'VISION_TEXTURES', 'BASELINE_ROBOT_ASSETS',
                          'FOUNDATIONPOSE_REFERENCE_ROOT'):
                Path(bindings[token]).mkdir(parents=True, exist_ok=True)
            for token in ('H2017_ROBOT_USD', 'A0912_ROBOT_USD', 'ISAAC_PYTHON', 'WAPR_PYTHON',
                          'GRASPGEN_PYTHON', 'SAM3_PYTHON'):
                path = Path(bindings[token]); path.parent.mkdir(parents=True, exist_ok=True); path.touch()
            model = Path(bindings['GRASPGEN_MODEL_ROOT']); model.mkdir(parents=True)
            (model / 'model.yml').write_text('model\n')
            training = Path(bindings['GRASPGEN_TRAINING_RUN']); training.mkdir(parents=True)
            protocol = {'arguments': {'vendor': '/old', 'config': '/old/model.yml'}}
            protocol_bytes = (json.dumps(protocol) + '\n').encode()
            (training / 'protocol.json').write_bytes(protocol_bytes)
            complete = {'models': [{'mode': mode, 'checkpoint': '/old'}
                                   for mode in ('generator', 'discriminator')]}
            (training / 'training_complete.json').write_text(json.dumps(complete))
            for mode in ('generator', 'discriminator'):
                path = training / mode / 'best.pth'; path.parent.mkdir(); path.touch()
            (Path(bindings['FOUNDATIONPOSE_REFERENCE_ROOT']) / 'model_catalog.json').write_text('{}\n')
            private = root / 'bindings.json'; private.write_text(json.dumps(bindings))
            config = configure(repository, bindings_file=private, data_root=root / 'runs',
                               pose_backend='wapr')
            self.assertNotIn('FOUNDATIONPOSE_REPOSITORY', config['bindings'])
            self.assertNotIn('FOUNDATIONPOSE_PYTHON', config['bindings'])
            self.assertNotIn('FOUNDATIONPOSE_MODEL_ROOT', config['bindings'])
            preview = preview_launch(repository, name='wapr-dry', boxes=1, gui=False,
                                     pose_backend='wapr')
            runtime = Path(preview['command'][0]).parents[2]
            view = prepare_resources(runtime.parent / 'resources', config['bindings'],
                                     pose_backend='wapr')
            build = materialize_runtime(repository, runtime, view['bindings'],
                                        runtime_links=runtime_links(view['bindings'], pose_backend='wapr'),
                                        pose_backend='wapr')
            command = preview['command']
            self.assertTrue((runtime / '.venv-wapr').is_symlink())
            self.assertFalse((runtime / '.venv-foundationpose').exists())
            self.assertIn('wapr', command)
            rendered = (runtime / 'examples/isaac_warehouse/run.py').read_text()
            self.assertIn('"wapr": ".venv-wapr"', rendered)
            self.assertIn('"--wapr-initialization", args.wapr_initialization', rendered)
            self.assertIn('"--wapr-initialization", "--pose-initialization"', rendered)
            self.assertIn('choices=("ogl",)', rendered)
            self.assertIn('args.pose_backend not in ("foundationpose", "wapr")', rendered)
            self.assertIn('WAPR persistent tracking is unsupported', rendered)
            self.assertEqual(build['modified_source_files'], [])
            self.assertEqual(read_json(repository / '.local/config.json')['pose_backend'], 'wapr')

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

    def test_wapr_dry_run_selects_wapr_profile_without_dependency_checks(self):
        (self.repo / '.local/config.json').write_text(json.dumps({
            'artifact_root': str(self.artifacts), 'pose_backend': 'wapr', 'bindings': {}}))
        (self.repo / 'configs/organized24-wapr.json').write_text(json.dumps({
            'arguments': ['--pose-backend', 'wapr', '--pose-initialization',
                          'upright_surface_center'], 'timeout_seconds': 100}))
        result = preview_launch(self.repo, name='wapr-test', pose_backend='wapr')
        self.assertEqual(result['command'][result['command'].index('--pose-backend') + 1], 'wapr')
        self.assertIn('upright_surface_center', result['command'])
        self.assertFalse(result['dependencies_checked'])
        self.assertFalse(self.artifacts.exists())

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
