import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class MaterializationTests(unittest.TestCase):
    def fixture(self, root):
        repo = root / 'relocated repository'
        (repo / 'modules/policy').mkdir(parents=True)
        (repo / 'manifests').mkdir()
        text = 'from pathlib import Path\nVALUE = Path("@@DATA_ROOT@@")\n'
        (repo / 'modules/policy/sample.py').write_text(text)
        (repo / 'manifests/source-map.json').write_text(json.dumps({
            'schema_version': 1, 'files': [{
                'source': 'modules/policy/sample.py', 'destination': 'gap/sample.py',
                'kind': 'python', 'template_sha256': hashlib.sha256(text.encode()).hexdigest(),
            }], 'external_resources': [],
        }))
        return repo

    def test_relocated_source_runs_with_configured_data_path(self):
        from release_tools.materialize import materialize
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repo = self.fixture(root)
            target = root / 'separate output/graph-as-policy'
            data = root / 'large data'
            receipt = materialize(repo, target, {'DATA_ROOT': str(data)})
            script = 'import gap.sample; print(gap.sample.VALUE); print(gap.sample.__file__)'
            result = subprocess.run([sys.executable, '-S', '-c', script], cwd=target,
                                    capture_output=True, text=True, check=True)
            self.assertEqual(result.stdout.splitlines()[0], str(data))
            self.assertEqual(Path(result.stdout.splitlines()[1]), target / 'gap/sample.py')
            self.assertEqual(receipt['files_written'], 1)

    def test_missing_binding_does_not_leave_partially_built_runtime(self):
        from release_tools.materialize import materialize
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repo = self.fixture(root)
            target = root / 'run'
            with self.assertRaisesRegex(ValueError, 'DATA_ROOT'):
                materialize(repo, target, {})
            self.assertFalse(target.exists())

    def test_existing_snapshot_is_never_overwritten(self):
        from release_tools.materialize import materialize
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repo = self.fixture(root)
            target = root / 'run'
            target.mkdir()
            marker = target / 'evidence.txt'
            marker.write_text('preserve')
            with self.assertRaises(FileExistsError):
                materialize(repo, target, {'DATA_ROOT': str(root)})
            self.assertEqual(marker.read_text(), 'preserve')

    def test_manifest_destination_cannot_escape_snapshot(self):
        from release_tools.materialize import materialize
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repo = self.fixture(root)
            manifest = repo / 'manifests/source-map.json'
            record = json.loads(manifest.read_text())
            record['files'][0]['destination'] = '../outside.py'
            manifest.write_text(json.dumps(record))
            with self.assertRaisesRegex(ValueError, 'destination'):
                materialize(repo, root / 'run', {'DATA_ROOT': str(root)})
            self.assertFalse((root / 'outside.py').exists())

    def test_resource_links_are_external_and_source_edits_are_recorded(self):
        from release_tools.materialize import materialize
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repo = self.fixture(root)
            source = repo / 'modules/policy/sample.py'
            source.write_text(source.read_text() + 'CHANGED = True\n')
            asset = root / 'stored assets/robot.usda'
            asset.parent.mkdir()
            asset.write_text('#usda 1.0\n')
            manifest = repo / 'manifests/source-map.json'
            record = json.loads(manifest.read_text())
            record['external_resources'] = [{'destination': 'assets/robot.usda',
                                              'source': '@@ROBOT_ASSET@@'}]
            manifest.write_text(json.dumps(record))
            target = root / 'run'
            receipt = materialize(repo, target, {'DATA_ROOT': str(root), 'ROBOT_ASSET': str(asset)})
            self.assertTrue((target / 'assets/robot.usda').is_symlink())
            self.assertEqual((target / 'assets/robot.usda').resolve(), asset)
            self.assertEqual(receipt['modified_source_files'], ['modules/policy/sample.py'])

    def test_wapr_omits_foundationpose_resources_without_resolving_their_bindings(self):
        from release_tools.materialize import materialize
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            repo = self.fixture(root)
            manifest = repo / 'manifests/source-map.json'
            record = json.loads(manifest.read_text())
            mesh = root / 'carton.ply'
            mesh.write_text('independent reference')
            record['external_resources'] = [
                {'source': '@@FOUNDATIONPOSE_REPOSITORY@@/weights/config.yml',
                 'destination': 'fp/config.yml', 'pose_backends': ['foundationpose']},
                {'source': str(mesh), 'destination': 'reference/carton.ply'},
            ]
            manifest.write_text(json.dumps(record))
            bindings = {'DATA_ROOT': str(root)}
            receipt = materialize(repo, root / 'wapr-runtime', bindings, pose_backend='wapr')
            self.assertEqual(receipt['pose_backend'], 'wapr')
            self.assertFalse((root / 'wapr-runtime/fp').exists())
            self.assertEqual((root / 'wapr-runtime/reference/carton.ply').resolve(), mesh)
            with self.assertRaisesRegex(ValueError, 'FOUNDATIONPOSE_REPOSITORY'):
                materialize(repo, root / 'fp-runtime', bindings)
            self.assertFalse((root / 'fp-runtime').exists())


if __name__ == '__main__':
    unittest.main()
