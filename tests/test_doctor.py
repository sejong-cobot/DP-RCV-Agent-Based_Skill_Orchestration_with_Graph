"""Real CPU subprocess regressions for caller-environment isolation."""
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from release_tools.doctor import inspect
from release_tools.project import configure, write_json


class DoctorTests(unittest.TestCase):
    def test_metadata_probes_ignore_callers_conflicting_pythonpath(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repository = root / 'release'
            # Use a real installed distribution; the conflicting metadata is
            # visible without importing that package or loading a GPU library.
            clean = dict(os.environ)
            clean.pop('PYTHONPATH', None)
            name, version = json.loads(subprocess.check_output([
                sys.executable, '-c', 'import importlib.metadata as m,json; '
                'p=next(iter(m.distributions()));print(json.dumps([p.metadata["Name"],p.version]))'],
                env=clean, cwd=root, text=True))
            bad = root / 'other environment'
            info = bad / (name.replace('-', '_') + '-0.0.dist-info')
            info.mkdir(parents=True)
            (info / 'METADATA').write_text(f'Name: {name}\nVersion: 0.0\n')
            source_map = {'required_tokens': [], 'external_resources': []}
            write_json(repository / 'manifests/source-map.json', source_map)
            for filename, value in [('models.lock.json', {'files': []}),
                                    ('sources.lock.json', {'repositories': []}),
                                    ('native-extensions.lock.json', {'files': []}),
                                    ('probe.json', {'python_executable_template': '@@ISAAC_PYTHON@@'}),
                                    ('environment-lock.json', {
                                        'python': platform.python_version(), 'environments': [{
                                            'role': 'runtime', 'name': 'probe', 'lock_file': 'probe.json',
                                            'selected_visible_distributions': {name: version}}]})]:
                write_json(repository / 'environments' / filename, value)
            script = repository / 'release_tools/curobo_source_check.py'
            script.parent.mkdir(parents=True)
            script.write_text('import importlib.metadata as m,json\n'
                              f'print(json.dumps({{"passed":m.version({name!r}) == {version!r}}}))\n')
            tokens = ('ISAAC_PYTHON FOUNDATIONPOSE_PYTHON GRASPGEN_PYTHON SAM3_PYTHON '
                      'CUROBO_PYTHON OPEN_ROBOT_SKILLS_REPOSITORY DOOSAN_REPOSITORY '
                      'BASELINE_ROBOT_ASSETS VISION_TEXTURES SAM3_CHECKPOINT SAM3_REPOSITORY '
                      'FOUNDATIONPOSE_REFERENCE_ROOT RUNTIME_ASSET_ROOT CUROBO_REPOSITORY '
                      'CACHE_ROOT HF_CACHE CUDA_TOOLKIT').split()
            bindings = {token: str(root) for token in tokens}
            for token in tokens:
                if token.endswith('_PYTHON'):
                    bindings[token] = sys.executable
            # Missing scene keeps this metadata regression independent of the
            # full assembly fixture. That failure must still be reported.
            bindings['SOURCE_SCENARIO'] = str(root / 'missing-scene.json')
            config = {'bindings': bindings, 'artifact_root': str(root / 'artifacts')}
            with patch.dict(os.environ, {'PYTHONPATH': str(bad)}):
                contaminated = subprocess.check_output([
                    sys.executable, '-c', 'import importlib.metadata as m,sys;print(m.version(sys.argv[1]))',
                    name], text=True).strip()
                self.assertEqual(contaminated, '0.0')
                result = inspect(repository, config)
            checks = {row['check']: row for row in result['checks']
                      if row['check'] in ('effective_environment_versions', 'installed_curobo_source_identity')}
            self.assertFalse(result['passed'])
            self.assertEqual(len(checks), 2)
            for row in checks.values():
                self.assertTrue(row['passed'], row)

    def test_configure_creates_declared_cache_directories_before_doctor(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repository = root / 'release'
            values = {'DATA_ROOT': str(root / 'data'), 'CACHE_ROOT': str(root / 'new/cache'),
                      'HF_CACHE': str(root / 'new/models/cache')}
            private = root / 'bindings.json'
            write_json(private, values)
            configure(repository, bindings_file=private, data_root=root / 'runs')
            for token in ('CACHE_ROOT', 'HF_CACHE'):
                self.assertTrue(Path(values[token]).is_dir())

    def test_configure_rejects_cache_file_before_writing_configuration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cache = root / 'cache-file'
            cache.write_text('existing user data')
            private = root / 'bindings.json'
            write_json(private, {'DATA_ROOT': str(root / 'data'), 'CACHE_ROOT': str(cache)})
            with self.assertRaises((FileExistsError, NotADirectoryError)):
                configure(root / 'release', bindings_file=private, data_root=root / 'runs')
            self.assertFalse((root / 'release/.local/config.json').exists())
            self.assertEqual(cache.read_text(), 'existing user data')


if __name__ == '__main__':
    unittest.main()
