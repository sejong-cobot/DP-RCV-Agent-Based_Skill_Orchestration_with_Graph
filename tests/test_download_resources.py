"""Offline resource acquisition checks; fake fetches never import model code."""
import copy
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


class DownloadResourceTests(unittest.TestCase):
    def run_download(self, repository, bindings, **kwargs):
        self.assertIsNotNone(importlib.util.find_spec('release_tools.download_resources'),
                             'Pinned resource downloader is missing')
        from release_tools.download_resources import download_resources
        return download_resources(repository, bindings, **kwargs)

    def fixture(self, root):
        repository = root / 'release'
        (repository / 'environments').mkdir(parents=True)
        payload = b'original checkpoint bytes\n'
        entry = {'path': 'generator/best.pth', 'binding': 'TRAINING',
                 'relative_path': 'generator/best.pth', 'bytes': len(payload),
                 'sha256': hashlib.sha256(payload).hexdigest()}
        lock = {'schema_version': 1, 'repositories': [
            {'repo_id': 'example/model', 'repo_type': 'model',
             'revision': 'a' * 40, 'group': 'models', 'files': [entry]}],
            'direct_files': []}
        bindings = {'TRAINING': str(root / 'training'), 'CACHE_ROOT': str(root / 'cache'),
                    'HF_CACHE': str(root / 'hf-cache'), 'SCENARIO': str(root / 'scene.json')}
        self.write_lock(repository, lock)
        return repository, bindings, lock, payload

    def write_lock(self, repository, lock):
        (repository / 'environments/downloads.lock.json').write_text(json.dumps(lock))

    def local_fixture(self, root):
        repository, bindings, lock, payload = self.fixture(root)
        source = repository / 'assets/SCENARIO/scenario.json'
        source.parent.mkdir(parents=True)
        source.write_bytes(payload)
        lock['local_files'] = [{'path': 'assets/SCENARIO/scenario.json',
                                'binding': 'SCENARIO', 'relative_path': '',
                                'group': 'assets', 'bytes': len(payload),
                                'sha256': hashlib.sha256(payload).hexdigest()}]
        self.write_lock(repository, lock)
        return repository, bindings, lock, payload, source

    def test_installs_local_assets_without_network_dependencies_and_preserves_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repository, bindings, _, payload, source = self.local_fixture(root)
            original = source.stat()
            bindings.pop('HF_CACHE')
            bindings.pop('CACHE_ROOT')
            with patch.dict('sys.modules', {'huggingface_hub': None, 'gdown': None}):
                result = self.run_download(repository, bindings, only='assets')
            target = root / 'scene.json'
            self.assertTrue(target.is_file(), 'The checked-in asset was not installed')
            self.assertEqual(target.read_bytes(), payload)
            self.assertEqual(result['files'][0]['status'], 'installed')
            self.assertEqual(len(result['files']), 1)
            self.assertFalse((root / 'training').exists())
            self.assertNotEqual(target.stat().st_ino, original.st_ino)
            self.assertEqual(source.read_bytes(), payload)
            self.assertEqual(source.stat().st_mtime_ns, original.st_mtime_ns)
            installed = target.stat()
            result = self.run_download(repository, bindings, only='assets')
            self.assertEqual(result['files'][0]['status'], 'verified')
            self.assertEqual(target.stat().st_ino, installed.st_ino)
            self.assertEqual(target.stat().st_mtime_ns, installed.st_mtime_ns)

    def test_local_asset_changed_destination_is_preserved(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repository, bindings, _, payload, source = self.local_fixture(root)
            target = root / 'scene.json'
            target.write_bytes(b'user-owned asset')
            with self.assertRaises(FileExistsError):
                self.run_download(repository, bindings, only='assets')
            self.assertEqual(target.read_bytes(), b'user-owned asset')
            self.assertEqual(source.read_bytes(), payload)

    def test_local_asset_bad_hash_does_not_publish_or_leave_staging_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repository, bindings, _, _, source = self.local_fixture(root)
            source.write_bytes(b'corrupt asset')
            with self.assertRaises(ValueError):
                self.run_download(repository, bindings, only='assets')
            self.assertFalse((root / 'scene.json').exists())
            self.assertFalse(list(root.glob('.gap-download-*')))
            self.assertEqual(source.read_bytes(), b'corrupt asset')

    def test_local_source_paths_are_confined_before_any_acquisition(self):
        for path in ('../outside', '/absolute/file', 'assets/../outside',
                     'assets\\SCENARIO\\scenario.json', 'environments/downloads.lock.json'):
            with self.subTest(path=path), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                repository, bindings, lock, _, _ = self.local_fixture(root)
                lock['local_files'][0]['path'] = path
                self.write_lock(repository, lock)
                with self.assertRaises(ValueError):
                    self.run_download(repository, bindings,
                                      fetch=lambda *_: self.fail('All sources need preflight'))
                self.assertFalse((root / 'training').exists())
                self.assertFalse((root / 'scene.json').exists())

    def test_local_source_symlink_cannot_escape_asset_directory(self):
        for escape in ('file', 'assets-root'):
            with self.subTest(escape=escape), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                repository, bindings, _, payload, source = self.local_fixture(root)
                if escape == 'file':
                    outside = repository / 'outside.json'
                    outside.write_bytes(payload)
                    source.unlink()
                    source.symlink_to(outside)
                else:
                    outside = root / 'external-assets'
                    (repository / 'assets').rename(outside)
                    (repository / 'assets').symlink_to(outside, target_is_directory=True)
                with self.assertRaises(ValueError):
                    self.run_download(repository, bindings,
                                      fetch=lambda *_: self.fail('All sources need preflight'))
                self.assertFalse((root / 'training').exists())
                self.assertFalse((root / 'scene.json').exists())

    def test_local_verify_only_reports_missing_without_copying(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repository, bindings, _, _, _ = self.local_fixture(root)
            bindings['SCENARIO'] = str(root / 'installed/scene.json')
            result = self.run_download(repository, bindings, only='assets', verify_only=True)
            self.assertFalse(result['ok'])
            self.assertEqual(result['files'][0]['status'], 'missing')
            self.assertFalse((root / 'installed').exists())

    def test_checked_in_assets_install_and_verify_without_download_clients(self):
        repository = Path(__file__).resolve().parents[1]
        lock = json.loads((repository / 'environments/downloads.lock.json').read_text())
        assets = lock['local_files']
        self.assertTrue(assets, 'The release needs checked-in scene assets')
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bindings = {entry['binding']: str(root / entry['binding']) for entry in assets}
            with patch.dict('sys.modules', {'huggingface_hub': None, 'gdown': None}), patch(
                    'release_tools.download_resources.urlopen',
                    side_effect=AssertionError('Scene installation must be offline')):
                installed = self.run_download(repository, bindings, only='assets')
                verified = self.run_download(repository, bindings, only='assets', verify_only=True)
            self.assertTrue(installed['ok'])
            self.assertEqual(len(installed['files']), len(assets))
            self.assertEqual({row['status'] for row in installed['files']}, {'installed'})
            self.assertTrue(verified['ok'])
            self.assertEqual({row['status'] for row in verified['files']}, {'verified'})
            for entry in assets:
                target = Path(bindings[entry['binding']])
                if entry['relative_path']:
                    target /= entry['relative_path']
                self.assertEqual(target.stat().st_size, entry['bytes'])
                self.assertEqual(hashlib.sha256(target.read_bytes()).hexdigest(), entry['sha256'])

    def test_publishes_only_hash_verified_complete_file_and_preserves_matching_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repository, bindings, _, payload = self.fixture(root)
            target = root / 'training/generator/best.pth'

            def fetch(entry, staging):
                self.assertFalse(target.exists())
                self.assertEqual(entry['revision'], 'a' * 40)
                staging.write_bytes(payload)

            result = self.run_download(repository, bindings, fetch=fetch)
            self.assertTrue(result['ok'])
            self.assertEqual(target.read_bytes(), payload)
            self.assertEqual(result['files'][0]['status'], 'downloaded')
            before = target.stat()

            def forbidden_fetch(*args):
                self.fail('A matching original must not be downloaded again')

            result = self.run_download(repository, bindings, fetch=forbidden_fetch)
            self.assertEqual(result['files'][0]['status'], 'verified')
            self.assertEqual(target.stat().st_ino, before.st_ino)
            self.assertEqual(target.stat().st_mtime_ns, before.st_mtime_ns)

    def test_changed_existing_file_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repository, bindings, _, _ = self.fixture(root)
            target = root / 'training/generator/best.pth'
            target.parent.mkdir(parents=True)
            target.write_bytes(b'user-owned differing original')
            with self.assertRaises(FileExistsError):
                self.run_download(repository, bindings,
                                  fetch=lambda *_: self.fail('Must refuse before fetching'))
            self.assertEqual(target.read_bytes(), b'user-owned differing original')

    def test_bad_hash_or_size_leaves_no_final_or_staging_file(self):
        for wrong in (b'x' * 26, b'short'):
            with self.subTest(wrong=wrong), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                repository, bindings, _, _ = self.fixture(root)
                with self.assertRaises(ValueError):
                    self.run_download(repository, bindings,
                                      fetch=lambda entry, path: path.write_bytes(wrong))
                self.assertEqual(list((root / 'training/generator').iterdir()), [])

    def test_transfer_error_leaves_no_partial_file(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repository, bindings, _, _ = self.fixture(root)

            def fetch(entry, path):
                path.write_bytes(b'partial')
                raise OSError('interrupted transfer')

            with self.assertRaises(OSError):
                self.run_download(repository, bindings, fetch=fetch)
            self.assertEqual(list((root / 'training/generator').iterdir()), [])

    def test_file_created_during_transfer_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repository, bindings, _, payload = self.fixture(root)
            target = root / 'training/generator/best.pth'

            def fetch(entry, staging):
                staging.write_bytes(payload)
                target.write_bytes(b'concurrent user file')

            with self.assertRaises(FileExistsError):
                self.run_download(repository, bindings, fetch=fetch)
            self.assertEqual(target.read_bytes(), b'concurrent user file')
            self.assertEqual(list(target.parent.iterdir()), [target])

    def test_verify_only_reports_missing_without_creating_directories_or_fetching(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repository, bindings, _, _ = self.fixture(root)
            result = self.run_download(repository, bindings, verify_only=True,
                                       fetch=lambda *_: self.fail('Verification cannot fetch'))
            self.assertFalse(result['ok'])
            self.assertEqual(result['files'][0]['status'], 'missing')
            for name in ('training', 'cache', 'hf-cache'):
                self.assertFalse((root / name).exists())

    def test_rejects_destination_and_remote_traversal_before_any_download(self):
        for field in ('relative_path', 'path'):
            for value in ('../escape', '/absolute/file', 'nested/../../escape', 'x\\..\\escape'):
                with self.subTest(field=field, value=value), tempfile.TemporaryDirectory() as temp:
                    root = Path(temp)
                    repository, bindings, lock, _ = self.fixture(root)
                    bad = copy.deepcopy(lock['repositories'][0]['files'][0])
                    bad[field] = value
                    lock['repositories'][0]['files'].append(bad)
                    self.write_lock(repository, lock)
                    with self.assertRaises(ValueError):
                        self.run_download(repository, bindings,
                                          fetch=lambda *_: self.fail('All paths need preflight'))
                    self.assertFalse((root / 'training').exists())

    def test_rejects_symlink_escape_before_writing(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repository, bindings, _, _ = self.fixture(root)
            (root / 'training').mkdir()
            (root / 'outside').mkdir()
            (root / 'training/generator').symlink_to(root / 'outside', target_is_directory=True)
            with self.assertRaises(ValueError):
                self.run_download(repository, bindings,
                                  fetch=lambda *_: self.fail('Symlink escaped binding'))
            self.assertEqual(list((root / 'outside').iterdir()), [])

    def test_group_selection_and_empty_relative_path_for_file_binding(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repository, bindings, lock, payload = self.fixture(root)
            entry = {'url': 'https://example.org/scenario.json', 'binding': 'SCENARIO',
                     'relative_path': '', 'group': 'assets', 'bytes': len(payload),
                     'sha256': hashlib.sha256(payload).hexdigest()}
            lock['direct_files'].append(entry)
            self.write_lock(repository, lock)
            result = self.run_download(repository, bindings, only='assets',
                                       fetch=lambda entry, path: path.write_bytes(payload))
            self.assertTrue(result['ok'])
            self.assertEqual((root / 'scene.json').read_bytes(), payload)
            self.assertFalse((root / 'training').exists())
            self.assertEqual(len(result['files']), 1)

    def test_wapr_backend_download_excludes_foundationpose_resources(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repository, bindings, lock, payload = self.fixture(root)
            lock['repositories'][0]['pose_backends'] = ['foundationpose']
            lock['direct_files'] = [{
                'url': 'https://huggingface.co/SEU-WYL/WAPR/resolve/revision/wapr_w_mask.pth',
                'binding': 'WAPR_CACHE_DIR', 'relative_path': 'cache/weights/wapr_w_mask.pth',
                'group': 'models', 'pose_backends': ['wapr'], 'bytes': len(payload),
                'sha256': hashlib.sha256(payload).hexdigest()}]
            bindings['WAPR_CACHE_DIR'] = str(root / 'wapr')
            self.write_lock(repository, lock)
            seen = []
            result = self.run_download(repository, bindings, pose_backend='wapr',
                                       fetch=lambda entry, path: (seen.append(entry), path.write_bytes(payload))[1])
            self.assertTrue(result['ok'])
            self.assertEqual(result['pose_backend'], 'wapr')
            self.assertEqual(len(seen), 1)
            self.assertEqual(seen[0]['binding'], 'WAPR_CACHE_DIR')
            self.assertFalse((root / 'training').exists())

    def test_unpinned_repository_or_ambiguous_destination_is_rejected(self):
        for invalid in ('revision', 'duplicate'):
            with self.subTest(invalid=invalid), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                repository, bindings, lock, _ = self.fixture(root)
                if invalid == 'revision':
                    lock['repositories'][0]['revision'] = 'main'
                else:
                    lock['repositories'][0]['files'] *= 2
                self.write_lock(repository, lock)
                with self.assertRaises(ValueError):
                    self.run_download(repository, bindings,
                                      fetch=lambda *_: self.fail('Invalid lock cannot fetch'))

    def test_hub_fetch_pins_source_and_keeps_download_caches_in_bindings(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repository, bindings, _, payload = self.fixture(root)
            original = root / 'fake hub object'
            original.write_bytes(payload)

            def hub_download(**kwargs):
                self.assertEqual(kwargs['repo_id'], 'example/model')
                self.assertEqual(kwargs['filename'], 'generator/best.pth')
                self.assertEqual(kwargs['revision'], 'a' * 40)
                self.assertEqual(kwargs['repo_type'], 'model')
                self.assertEqual(kwargs['cache_dir'], bindings['HF_CACHE'])
                self.assertTrue(Path(os.environ['HF_XET_CACHE']).is_relative_to(bindings['CACHE_ROOT']))
                self.assertNotIn('token', kwargs)
                return str(original)

            with patch.dict('sys.modules', {'huggingface_hub': SimpleNamespace(hf_hub_download=hub_download)}), patch.dict(os.environ):
                self.run_download(repository, bindings)
            self.assertEqual((root / 'training/generator/best.pth').read_bytes(), payload)

    def test_gdrive_stream_does_not_create_unmanaged_part_files_or_use_cookies(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repository, bindings, lock, payload = self.fixture(root)
            lock['repositories'] = []
            lock['direct_files'] = [{'gdrive_id': 'fixed-file-id', 'binding': 'SCENARIO',
                                     'relative_path': '', 'group': 'assets', 'bytes': len(payload),
                                     'sha256': hashlib.sha256(payload).hexdigest()}]
            self.write_lock(repository, lock)

            def gdrive_download(**kwargs):
                self.assertEqual(kwargs['id'], 'fixed-file-id')
                self.assertFalse(kwargs['use_cookies'])
                self.assertFalse(kwargs['resume'])
                self.assertTrue(hasattr(kwargs['output'], 'write'))
                kwargs['output'].write(payload)
                return kwargs['output']

            with patch.dict('sys.modules', {'gdown': SimpleNamespace(download=gdrive_download)}):
                self.run_download(repository, bindings)
            self.assertEqual((root / 'scene.json').read_bytes(), payload)
            self.assertFalse(list(root.glob('.gap-download-*')))

    def test_cli_verify_only_accepts_config_wrapper_and_returns_missing_exit_code(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repository, bindings, _, _ = self.fixture(root)
            config = root / 'private.json'
            config.write_text(json.dumps({'bindings': bindings}))
            from release_tools import download_resources as module
            stdout = io.StringIO()
            with patch.object(module, '__file__', str(repository / 'release_tools/download_resources.py')), patch('sys.stdout', stdout):
                code = module.main(['--bindings', str(config), '--verify-only'])
            self.assertEqual(code, 1)
            self.assertFalse(json.loads(stdout.getvalue())['ok'])
            self.assertFalse((root / 'training').exists())


if __name__ == '__main__':
    unittest.main()
