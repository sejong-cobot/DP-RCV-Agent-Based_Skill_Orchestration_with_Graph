"""CPU-only safety regressions for the fresh-environment installer."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


REPOSITORY = Path(__file__).resolve().parents[1]


class SetupEnvironmentTests(unittest.TestCase):
    def make_setup(self, data):
        from release_tools.setup_environment import Setup
        return Setup(REPOSITORY, data, Path('/usr/local/cuda-12.8'))

    def test_plan_is_read_only_and_lists_separate_layers(self):
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp) / 'fresh data'
            result = subprocess.run([
                sys.executable, '-m', 'release_tools.setup_environment',
                '--data-root', str(data), '--cuda-toolkit', '/not-installed/cuda', 'plan'],
                cwd=REPOSITORY, text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads(result.stdout)
            self.assertEqual(plan['layers'], ['env_isaaclab', 'isaac-overlay', 'perception',
                             'foundationpose', 'graspgen', 'sam3-lift100-01', 'curobo-v080'])
            self.assertFalse(data.exists())

    def test_wapr_plan_and_sources_exclude_foundationpose_and_nvdiffrast(self):
        from release_tools.setup_environment import Setup
        with tempfile.TemporaryDirectory() as temp:
            setup = Setup(REPOSITORY, Path(temp) / 'data', Path('/usr/local/cuda-12.8'),
                          pose_backend='wapr')
            self.assertEqual(setup.layers, ['env_isaaclab', 'isaac-overlay', 'perception',
                             'wapr', 'graspgen', 'sam3-lift100-01', 'curobo-v080'])
            names = {row['name'] for row in setup.source_rows()}
            self.assertIn('WAPR', names)
            self.assertTrue({'FoundationPose', 'pytorch3d', 'nvdiffrast'}.isdisjoint(names))
            self.assertNotIn('nvdiffrast', setup.lock('wapr')['selected_visible_distributions'])
            self.assertEqual(setup.env['WAPR_BACKEND'], 'torch')
            self.assertEqual(setup.env['WAPR_RENDERER'], 'ogl')

    def test_backend_selection_is_persisted_and_cannot_fall_back(self):
        from release_tools.setup_environment import Setup
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp) / 'data'
            Setup(REPOSITORY, data, Path('/usr/local/cuda-12.8'),
                  pose_backend='wapr').initialize()
            selection = json.loads((data / 'config/setup.json').read_text())
            self.assertEqual(selection['pose_backend'], 'wapr')
            with self.assertRaisesRegex(ValueError, 'different pose backend'):
                Setup(REPOSITORY, data, Path('/usr/local/cuda-12.8'))

    def test_init_refuses_unowned_nonempty_data_root(self):
        with tempfile.TemporaryDirectory() as temp:
            data = Path(temp)
            sentinel = data / 'user-file'
            sentinel.write_text('keep')
            with self.assertRaisesRegex(ValueError, 'fresh|unowned'):
                self.make_setup(data).initialize()
            self.assertEqual(sentinel.read_text(), 'keep')
            self.assertEqual(list(data.iterdir()), [sentinel])

    def test_init_preserves_existing_bindings_and_binds_required_tokens(self):
        with tempfile.TemporaryDirectory() as temp:
            setup = self.make_setup(Path(temp) / 'data')
            setup.initialize()
            path = setup.data / 'config/bindings.json'
            bindings = json.loads(path.read_text())
            tokens = json.loads((REPOSITORY / 'manifests/path-tokens.json').read_text())['tokens']
            self.assertFalse(set(tokens) - {'RUNTIME_ROOT'} - set(bindings))
            self.assertNotIn('RUNTIME_ROOT', bindings)
            bindings['SAM3_CHECKPOINT'] = '/separate/models/sam3.pt'
            path.write_text(json.dumps(bindings, indent=4))
            before = path.read_bytes()
            setup.initialize()
            self.assertEqual(path.read_bytes(), before)

    def test_lock_inputs_keep_torch_per_layer_and_include_decord(self):
        with tempfile.TemporaryDirectory() as temp:
            setup = self.make_setup(Path(temp) / 'data')
            sam = setup.lock_inputs('sam3-lift100-01')
            base = setup.lock_inputs('env_isaaclab')
            self.assertIn('decord==0.6.0', sam['index'])
            self.assertIn('torch==2.10.0+cu128', sam['torch'])
            self.assertNotIn('torch==2.11.0+cu128', sam['torch'])
            self.assertIn('torch==2.11.0+cu128', base['torch'])
            self.assertEqual(setup.lock_inputs('foundationpose')['torch'], [])
            isaac = next(x for x in base['sources'] if x['canonical_name'] == 'isaaclab')
            self.assertTrue(isaac['direct_url']['dir_info']['editable'])
            self.assertEqual(setup.lock_inputs('isaac-overlay')['bundled'],
                             ['graph-as-policy', 'graph-as-policy-core'])

    def test_owned_root_does_not_authorize_existing_environment(self):
        with tempfile.TemporaryDirectory() as temp:
            setup = self.make_setup(Path(temp) / 'data')
            setup.initialize()
            env = setup.data / 'envs/env_isaaclab'
            env.mkdir(parents=True)
            (env / 'user-file').write_text('keep')
            with self.assertRaisesRegex(ValueError, 'unowned'):
                setup.ensure_environment('env_isaaclab')
            self.assertEqual((env / 'user-file').read_text(), 'keep')

    def test_symlinked_environment_cannot_escape_owned_root(self):
        with tempfile.TemporaryDirectory() as temp:
            setup = self.make_setup(Path(temp) / 'data')
            setup.initialize()
            outside = Path(temp) / 'shared'
            outside.mkdir()
            (setup.data / 'envs').symlink_to(outside)
            with self.assertRaisesRegex(ValueError, 'outside|symlink'):
                setup.ensure_environment('env_isaaclab')
            self.assertEqual(list(outside.iterdir()), [])

    def test_inheritance_is_ordered_recursive_for_graspgen_and_idempotent(self):
        with tempfile.TemporaryDirectory() as temp:
            setup = self.make_setup(Path(temp) / 'data')
            setup.initialize()
            # Claim only temporary test environments; never invoke uv or install anything.
            for layer in setup.layers:
                env = setup.data / 'envs' / layer
                env.mkdir(parents=True)
                (env / '.gap-setup-owned.json').write_text(json.dumps({'data_root': str(setup.data)}))
                (env / 'lib/python3.12/site-packages').mkdir(parents=True)
            setup.write_inheritance()
            foundation = setup.site('foundationpose') / 'perception_dependencies.pth'
            self.assertEqual(foundation.read_text().splitlines(), [
                str(setup.site('perception')), str(setup.site('isaac-overlay')),
                str(setup.site('env_isaaclab'))])
            grasp = setup.site('graspgen') / 'perception_deps.pth'
            self.assertEqual(grasp.read_text(), f'import site; site.addsitedir({str(setup.site("perception"))!r})\n')
            before = grasp.stat().st_mtime_ns
            setup.write_inheritance()
            self.assertEqual(grasp.stat().st_mtime_ns, before)
            foundation.write_text('custom user settings\n')
            with self.assertRaisesRegex(ValueError, 'existing|conflict'):
                setup.write_inheritance()
            self.assertEqual(foundation.read_text(), 'custom user settings\n')

    def test_existing_source_wrong_revision_is_not_reset(self):
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp) / 'source'
            repo.mkdir()
            subprocess.run(['git', 'init', '-q', str(repo)], check=True)
            subprocess.run(['git', '-C', str(repo), '-c', 'user.name=Test',
                            '-c', 'user.email=test@example.invalid', 'commit', '--allow-empty',
                            '-qm', 'original'], check=True)
            original = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
            setup = self.make_setup(Path(temp) / 'data')
            with self.assertRaisesRegex(ValueError, 'revision'):
                setup.validate_source(repo, {'name': 'fixture', 'commit': '0' * 40})
            self.assertEqual(subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'],
                                                    text=True).strip(), original)
            setup.validate_source(repo, {'name': 'fixture', 'commit': original})

    def test_cuda_architecture_requires_valid_explicit_target(self):
        from release_tools.setup_environment import validate_cuda_arch
        self.assertEqual(validate_cuda_arch('8.9;12.0+PTX'), '8.9;12.0+PTX')
        with self.assertRaisesRegex(ValueError, 'CUDA architecture'):
            validate_cuda_arch('Blackwell')

    def test_installer_ignores_callers_indexes_python_and_cuda_overrides(self):
        conflicts = {'UV_INDEX': 'https://unrelated.invalid/simple', 'UV_EXTRA_INDEX_URL':
                     'https://unrelated.invalid/extra', 'PIP_EXTRA_INDEX_URL': 'https://unrelated.invalid',
                     'PYTHONPATH': '/shared/other-python', 'CUDA_PATH': '/old/cuda',
                     'PYTORCH3D_FORCE_NO_CUDA': '1', 'CUROBO_USE_PYBIND': '1', 'UV_NO_BUILD_ISOLATION': '1'}
        with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, conflicts):
            setup = self.make_setup(Path(temp) / 'data')
            for key in ('UV_INDEX', 'UV_EXTRA_INDEX_URL', 'PIP_EXTRA_INDEX_URL',
                        'PYTHONPATH', 'PYTORCH3D_FORCE_NO_CUDA', 'UV_NO_BUILD_ISOLATION'):
                self.assertTrue(key not in setup.env, f'Inherited override was retained: {key}')
            self.assertEqual(setup.env['CUDA_PATH'], '/usr/local/cuda-12.8')
            self.assertEqual(setup.env['CUROBO_USE_PYBIND'], '0')
            self.assertEqual(setup.env['UV_NO_CONFIG'], '1')
            self.assertEqual(setup.env['UV_MANAGED_PYTHON'], '1')

    def test_temporary_build_directory_is_owned_and_recreated_for_old_layout(self):
        with tempfile.TemporaryDirectory() as temp:
            setup = self.make_setup(Path(temp) / 'data')
            setup.initialize()
            temporary = setup.data / 'cache/tmp'
            self.assertTrue(temporary.is_dir())
            self.assertEqual(setup.env['TMPDIR'], str(temporary))
            temporary.rmdir()
            setup.prepare_build_temp()
            self.assertTrue(temporary.is_dir())
            temporary.rmdir()
            outside = Path(temp) / 'outside'
            outside.mkdir()
            temporary.symlink_to(outside)
            with self.assertRaisesRegex(ValueError, 'outside|symlink'):
                setup.prepare_build_temp()
            self.assertEqual(list(outside.iterdir()), [])

    def test_index_split_and_cuda12_override_preserve_exact_inventory(self):
        with tempfile.TemporaryDirectory() as temp:
            setup = self.make_setup(Path(temp) / 'data')
            inputs = setup.lock_inputs('env_isaaclab')
            self.assertEqual(sorted(pin.split('==')[0] for pin in inputs['nvidia']),
                             ['isaacsim-extscache-kit', 'isaacsim-extscache-kit-sdk', 'isaacteleop'])
            self.assertIn('mujoco-usd-converter==0.2.0', inputs['index'])
            self.assertEqual(sorted(pin.split('==')[0] for pin in inputs['cu12_overrides']),
                             ['nvidia-cudnn-cu12', 'nvidia-cusparselt-cu12', 'nvidia-nccl-cu12', 'nvidia-nvshmem-cu12'])
            self.assertTrue(any(pin.startswith('nvidia-cudnn-cu13==') for pin in inputs['index']))
            expected = {f"{row['name']}=={row['version']}" for row in setup.lock('env_isaaclab')['own_distributions']
                        if 'direct_url' not in row}
            actual = inputs['index'] + inputs['nvidia'] + inputs['torch'] + inputs['cu12_overrides']
            self.assertEqual(set(actual), expected)
            self.assertEqual(len(actual), len(expected))

    def test_environment_shell_quotes_paths_and_reentry_preserves_it(self):
        with tempfile.TemporaryDirectory() as temp:
            setup = self.make_setup(Path(temp) / "data 'quoted' space")
            setup.initialize()
            script = setup.data / 'config/environment.sh'
            code = 'source "$1"; printf "%s\\n" "$GAP_DATA" "$CUDA_PATH" "$UV_PYTHON_INSTALL_DIR"'
            output = subprocess.check_output(['bash', '-c', code, 'bash', str(script)], text=True)
            self.assertEqual(output.splitlines(), [str(setup.data), '/usr/local/cuda-12.8',
                                                  str(setup.data / 'toolchains/python')])
            script.write_text(script.read_text() + '# personal setting\n')
            before = script.read_bytes()
            setup.initialize()
            self.assertEqual(script.read_bytes(), before)

    def test_weights_link_reentry_is_idempotent(self):
        with tempfile.TemporaryDirectory() as temp:
            setup = self.make_setup(Path(temp) / 'data')
            setup.initialize()
            for layer in setup.layers:
                env = setup.environment(layer)
                env.mkdir(parents=True)
                (env / '.gap-setup-owned.json').write_text(json.dumps({'data_root': str(setup.data)}))
                setup.site(layer).mkdir(parents=True)
            checkout = Path(setup.bindings['FOUNDATIONPOSE_REPOSITORY'])
            checkout.mkdir(parents=True)
            setup.links()
            setup.links()
            self.assertTrue((checkout / 'weights').is_symlink())

    def test_package_install_restores_cuda12_last_and_resumes_without_reinstall(self):
        """The subprocess stand-in models shared wheel filenames and inventories.

        Downloads are deliberately outside this test; the installer must choose
        isolated indexes, preserve per-layer ownership and restore CU12 bytes.
        """
        import re
        with tempfile.TemporaryDirectory() as temp:
            setup = self.make_setup(Path(temp) / 'data')
            setup.initialize()
            inventories = {layer: {} for layer in setup.layers}
            commands = []
            interrupted = []

            def execute(command, **kwargs):
                command = list(map(str, command))
                if command == ['uv', '--version']:
                    return 'uv 0.11.32'
                if command[:3] == ['uv', 'python', 'install']:
                    self.assertEqual(command[-1], '3.12.13')
                    return ''
                if command[:2] == ['uv', 'venv']:
                    env = Path(command[-1])
                    (env / 'bin').mkdir()
                    (env / 'bin/python').touch()
                    (env / 'lib/python3.12/site-packages').mkdir(parents=True)
                    return ''
                if command[:3] == ['uv', 'pip', 'install']:
                    self.assertIn('--no-deps', command)
                    env = Path(command[command.index('--python') + 1]).parent.parent
                    requirements = Path(command[command.index('-r') + 1])
                    pins = requirements.read_text().splitlines()
                    index = command[command.index('--index-url') + 1]
                    commands.append((env.name, index, pins))
                    for pin in pins:
                        name, version = pin.split('==')
                        inventories[env.name][re.sub(r'[-_.]+', '-', name).lower()] = version
                        if name.startswith('nvidia-cudnn-cu'):
                            (env / 'libcudnn.so').write_text(name)
                    if interrupted:
                        interrupted.pop()
                        raise subprocess.CalledProcessError(1, command)
                    return ''
                if command[1:3] == ['-I', '-c']:
                    if 'platform.python_version' in command[3]:
                        return '3.12.13'
                    return json.dumps(inventories[Path(command[0]).parent.parent.name])
                self.fail(f'Unexpected external operation: {command}')

            with patch.object(setup, 'run', side_effect=execute), patch('shutil.which', return_value='/usr/bin/tool'):
                setup.packages()
                self.assertEqual((setup.environment('env_isaaclab') / 'libcudnn.so').read_text(), 'nvidia-cudnn-cu12')
                base_calls = [row for row in commands if row[0] == 'env_isaaclab']
                self.assertEqual([row[1] for row in base_calls], ['https://pypi.org/simple',
                    'https://pypi.nvidia.com', 'https://download.pytorch.org/whl/cu128', 'https://pypi.org/simple'])
                self.assertTrue(all(pin.split('==')[0] in {'nvidia-cudnn-cu12', 'nvidia-nccl-cu12',
                    'nvidia-cusparselt-cu12', 'nvidia-nvshmem-cu12'} for pin in base_calls[-1][2]))
                receipt = json.loads((setup.data / 'setup-inputs/env_isaaclab.cu12-overrides-installed.json').read_text())
                self.assertEqual(receipt['installed_after'], ['index', 'nvidia', 'torch'])
                self.assertIn('torch==2.10.0+cu128', next(row[2] for row in commands
                    if row[0] == 'sam3-lift100-01' and row[1] == 'https://download.pytorch.org/whl/cu128'))
                count = len(commands)
                setup.packages()
                self.assertEqual(len(commands), count)
                # A failed process may have installed CU13 bytes successfully.
                # Resume must repair CU12 even if all metadata now matches.
                del inventories['env_isaaclab']['nvidia-cudnn-cu13']
                interrupted.append(True)
                with self.assertRaises(subprocess.CalledProcessError):
                    setup.packages()
                self.assertEqual((setup.environment('env_isaaclab') / 'libcudnn.so').read_text(), 'nvidia-cudnn-cu13')
                setup.packages()
                self.assertEqual((setup.environment('env_isaaclab') / 'libcudnn.so').read_text(), 'nvidia-cudnn-cu12')

    def test_changed_cuda_target_rebuilds_native_wheels_before_recording_new_target(self):
        from release_tools.setup_environment import Setup
        with tempfile.TemporaryDirectory() as temp:
            cuda = Path(temp) / 'cuda'
            (cuda / 'bin').mkdir(parents=True)
            (cuda / 'bin/nvcc').touch()
            setup = Setup(REPOSITORY, Path(temp) / 'data', cuda, cuda_arch='8.9')
            setup.initialize()
            for layer in setup.layers:
                env = setup.environment(layer)
                env.mkdir(parents=True)
                (env / '.gap-setup-owned.json').write_text(json.dumps({'data_root': str(setup.data)}))
                setup.site(layer).mkdir(parents=True)
            receipt = setup.data / 'setup-inputs/native-build.json'
            receipt.write_text(json.dumps({'cuda_arch_list': '12.0'}))
            operations = []

            def execute(command, **kwargs):
                command = list(map(str, command))
                operations.append((command, kwargs))
                if command[-1] == '--version':
                    return 'Cuda compilation tools, release 12.8, V12.8.93'
                if command[-1] == '--cmakedir':
                    return '/test/pybind11'
                return ''

            original_is_file = Path.is_file
            def prerequisite_file(path):
                return str(path).startswith('/usr/include/') or original_is_file(path)

            def inventory(layer):
                return {row['canonical_name']: row['version'] for row in setup.lock(layer)['own_distributions']
                        if row['canonical_name'] not in ('rl-games', 'robomimic')}

            with patch.object(setup, 'run', side_effect=execute), patch.object(setup, 'require_uv'), \
                 patch.object(setup, 'source_rows', return_value=[]), \
                 patch.object(setup, 'own_inventory', side_effect=inventory), \
                 patch('shutil.which', return_value='/usr/bin/tool'), \
                 patch.object(Path, 'is_file', prerequisite_file):
                setup.native()
            all_installs = [(command, kwargs) for command, kwargs in operations if command[:3] == ['uv', 'pip', 'install']]
            vcs_installs = [command for command, _ in all_installs if command[-1].startswith('git+')]
            self.assertEqual({command[-1] for command in vcs_installs}, {
                'git+https://github.com/isaac-sim/rl_games.git@6b3534f29568158e9e29ec8bf83cc88fce5f0cae',
                'git+https://github.com/ARISE-Initiative/robomimic.git@7c66e7a41b5d9dcc905b1a68346bfee1b49b79c9'})
            for command in vcs_installs:
                self.assertNotIn('--no-build-isolation', command)
                self.assertIn('--no-deps', command)
            installs = [(command, kwargs) for command, kwargs in all_installs if not command[-1].startswith('git+')]
            self.assertEqual(len(installs), 2)
            self.assertEqual({Path(command[-1]).name for command, _ in installs}, {'pytorch3d', 'nvdiffrast'})
            for command, kwargs in installs:
                self.assertIn('--reinstall', command)
                self.assertIn('--no-cache', command)
                self.assertIn('--no-build-isolation', command)
                self.assertEqual(kwargs['extra_env']['TORCH_CUDA_ARCH_LIST'], '8.9')
                self.assertEqual(kwargs['extra_env']['FORCE_CUDA'], '1')
                self.assertEqual(kwargs['extra_env'].get('PATH', '').split(os.pathsep)[:2],
                                 [str(cuda / 'bin'), str(setup.environment('foundationpose') / 'bin')])
            cmake_calls = [(command, kwargs) for command, kwargs in operations if command[0].endswith('/bin/cmake')]
            self.assertEqual(len(cmake_calls), 2)
            for _, kwargs in cmake_calls:
                self.assertEqual(kwargs['extra_env'].get('PATH', '').split(os.pathsep)[:2],
                                 [str(cuda / 'bin'), str(setup.environment('foundationpose') / 'bin')])
            self.assertEqual(json.loads(receipt.read_text())['cuda_arch_list'], '8.9')



if __name__ == '__main__':
    unittest.main()
