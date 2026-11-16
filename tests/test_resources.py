"""CPU-only checks for relocation of opened resource paths and provenance."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


class ResourceTests(unittest.TestCase):
    def prepare(self, target, bindings, *, pose_backend='foundationpose'):
        # A missing adapter is the intentional initial red state.
        self.assertIsNotNone(importlib.util.find_spec('release_tools.resources'),
                             'Portable resource adapter is missing')
        from release_tools.resources import prepare_resources
        return prepare_resources(target, bindings, pose_backend=pose_backend)

    def fixture(self, root):
        external = root / 'independent resource storage'
        bindings = {}
        directories = {
            'FOUNDATIONPOSE_REPOSITORY': 'pose repo',
            'GRASPGEN_REPOSITORY': 'grasp repo',
            'GRASPGEN_MODEL_ROOT': 'official weights',
            'CUDA_TOOLKIT': 'cuda toolkit',
            'GRASPGEN_TRAINING_RUN': 'selected training',
        }
        for token, child in directories.items():
            path = external / child
            path.mkdir(parents=True)
            bindings[token] = str(path)
        for token, child in [('H2017_ROBOT_USD', 'robots/h2017.usdc'),
                             ('A0912_ROBOT_USD', 'robots/a0912.usdc'),
                             ('GRASPGEN_PYTHON', 'python environments/grasp/bin/python')]:
            path = external / child
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(token.encode())
            bindings[token] = str(path)
        bindings.update(CACHE_ROOT=str(external / 'new writable cache'),
                        HF_CACHE=str(external / 'new model cache'),
                        DATA_ROOT=str(root / 'unavailable old data'),
                        SOURCE_SCENARIO=str(external / 'scenario.json'))
        model = Path(bindings['GRASPGEN_MODEL_ROOT'])
        config = 'graspgen_single_suction_cup_30mm.yml'
        (model / config).write_text('unchanged official configuration\n')
        for suffix in ('gen', 'dis'):
            (model / f'graspgen_single_suction_cup_30mm_{suffix}.pth').write_bytes(suffix.encode())
        training = Path(bindings['GRASPGEN_TRAINING_RUN'])
        protocol = {
            'arguments': {'vendor': '/absent/original/vendor',
                          'config': '/absent/original/' + config,
                          'output': '/historical/training/output',
                          'dataset_root': '/historical/training/dataset'},
            'source_sha256': {'/historical/training/source.py': 'unchanged'},
            'evaluation_settings': {'seed': 71005},
        }
        original = json.dumps(protocol, separators=(',', ':')).encode() + b'\n\n'
        (training / 'protocol.json').write_bytes(original)
        # Reverse order to catch accidental positional pairing of generator/discriminator.
        complete = {'models': [{'mode': mode, 'checkpoint': '/absent/old/' + mode,
                               'checkpoint_sha256': hashlib.sha256(mode.encode()).hexdigest()}
                              for mode in ('discriminator', 'generator')],
                    'protocol_sha256': hashlib.sha256(original).hexdigest(),
                    'test_accessed': False}
        (training / 'training_complete.json').write_text(json.dumps(complete) + '\n')
        for mode in ('generator', 'discriminator'):
            (training / mode).mkdir()
            (training / mode / 'best.pth').write_bytes(mode.encode())
        return bindings, protocol, complete

    def test_relocated_training_paths_open_bound_resources_and_preserve_original_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bindings, protocol, complete = self.fixture(root)
            before = copy.deepcopy(bindings)
            target = root / 'snapshot/resources'
            result = self.prepare(target, bindings)
            effective = result['bindings']
            self.assertEqual(bindings, before)
            self.assertEqual(effective['DATA_ROOT'], str(target / 'data'))
            self.assertEqual(effective['SOURCE_SCENARIO'], bindings['SOURCE_SCENARIO'])
            training = Path(effective['GRASPGEN_TRAINING_RUN'])
            relocated = json.loads((training / 'protocol.json').read_text())
            selected = json.loads((training / 'training_complete.json').read_text())
            expected_protocol = copy.deepcopy(protocol)
            expected_protocol['arguments']['vendor'] = bindings['GRASPGEN_REPOSITORY']
            expected_protocol['arguments']['config'] = str(Path(bindings['GRASPGEN_MODEL_ROOT']) /
                                                          'graspgen_single_suction_cup_30mm.yml')
            self.assertEqual(relocated, expected_protocol)
            self.assertTrue(Path(relocated['arguments']['config']).is_file())
            self.assertTrue(Path(relocated['arguments']['vendor']).is_dir())
            expected_complete = copy.deepcopy(complete)
            for row in expected_complete['models']:
                row['checkpoint'] = str(training / row['mode'] / 'best.pth')
            self.assertEqual(selected, expected_complete)
            for row in selected['models']:
                self.assertEqual(Path(row['checkpoint']).read_bytes(), row['mode'].encode())
            receipt = json.loads(Path(result['receipt_path']).read_text())
            self.assertEqual(receipt, result['receipt'])
            for name in ('protocol.json', 'training_complete.json'):
                original = (Path(bindings['GRASPGEN_TRAINING_RUN']) / name).read_bytes()
                self.assertEqual((target / 'originals/graspgen' / name).read_bytes(), original)
                self.assertEqual(receipt['original_json'][name]['sha256'], hashlib.sha256(original).hexdigest())
                generated = (training / name).read_bytes()
                self.assertEqual(receipt['generated_json'][name]['sha256'], hashlib.sha256(generated).hexdigest())
                self.assertNotEqual(original, generated)

    def test_legacy_data_children_resolve_explicit_bindings_and_caches_are_writable(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bindings, _, _ = self.fixture(root)
            result = self.prepare(root / 'resources', bindings)
            data = Path(result['bindings']['DATA_ROOT'])
            expected = {
                'vendor/FoundationPose': 'FOUNDATIONPOSE_REPOSITORY',
                'vendor/GraspGen': 'GRASPGEN_REPOSITORY',
                'models/graspgen': 'GRASPGEN_MODEL_ROOT',
                'outputs/final/h2017_vision_assets/h2017_six_cup_pbr.usdc': 'H2017_ROBOT_USD',
                'assets/warehouse/a0912_stationary.usdc': 'A0912_ROBOT_USD',
                'toolchains/cuda-12.8': 'CUDA_TOOLKIT',
                'cache': 'CACHE_ROOT', 'huggingface': 'HF_CACHE',
            }
            for child, token in expected.items():
                self.assertEqual((data / child).resolve(), Path(bindings[token]).resolve(), child)
            python = data / 'envs/graspgen/bin/python'
            self.assertEqual(python.read_bytes(), Path(bindings['GRASPGEN_PYTHON']).read_bytes())
            for child in ('cache/torch_extensions/probe', 'huggingface/probe'):
                file = data / child
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text('new cache entry')
                self.assertEqual(file.read_text(), 'new cache entry')
            self.assertFalse(Path(bindings['DATA_ROOT']).exists())

    def test_wapr_resource_view_has_no_foundationpose_repository_or_weight_contract(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bindings, _, _ = self.fixture(root)
            bindings.pop('FOUNDATIONPOSE_REPOSITORY')
            external = root / 'independent resource storage'
            wapr_repo = external / 'wapr repo'
            wapr_repo.mkdir()
            wapr_python = external / 'python environments/wapr/bin/python'
            wapr_python.parent.mkdir(parents=True)
            wapr_python.write_bytes(b'wapr-python')
            catalog = external / 'shared mesh catalog'
            catalog.mkdir()
            (catalog / 'model_catalog.json').write_text('{}\n')
            bindings.update(WAPR_REPOSITORY=str(wapr_repo), WAPR_PYTHON=str(wapr_python),
                            WAPR_CACHE_DIR=str(external / 'wapr cache'),
                            FOUNDATIONPOSE_REFERENCE_ROOT=str(catalog))
            result = self.prepare(root / 'resources', bindings, pose_backend='wapr')
            data = Path(result['bindings']['DATA_ROOT'])
            receipt = result['receipt']
            self.assertFalse((data / 'vendor/FoundationPose').exists())
            self.assertEqual((data / 'vendor/WAPR').resolve(), wapr_repo.resolve())
            self.assertEqual((data / 'wapr').resolve(), Path(bindings['WAPR_CACHE_DIR']).resolve())
            self.assertNotIn('foundationpose_weights', receipt)
            self.assertFalse(receipt['wapr']['foundationpose_required'])
            self.assertEqual(result['bindings']['FOUNDATIONPOSE_REFERENCE_ROOT'], str(catalog))
            self.assertNotIn('FOUNDATIONPOSE_REPOSITORY', receipt['original_bindings'])

    def test_missing_selected_weight_leaves_no_partial_overlay(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bindings, _, _ = self.fixture(root)
            (Path(bindings['GRASPGEN_TRAINING_RUN']) / 'generator/best.pth').unlink()
            target = root / 'resources'
            with self.assertRaisesRegex(FileNotFoundError, 'generator'):
                self.prepare(target, bindings)
            self.assertFalse(target.exists())

    def test_duplicate_checkpoint_mode_is_rejected_before_creating_overlay(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bindings, _, complete = self.fixture(root)
            complete['models'][1]['mode'] = 'discriminator'
            (Path(bindings['GRASPGEN_TRAINING_RUN']) / 'training_complete.json').write_text(json.dumps(complete))
            target = root / 'resources'
            with self.assertRaisesRegex(ValueError, 'generator.*discriminator'):
                self.prepare(target, bindings)
            self.assertFalse(target.exists())

    def test_existing_overlay_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bindings, _, _ = self.fixture(root)
            target = root / 'resources'
            self.prepare(target, bindings)
            original = (target / 'resource_build.json').read_bytes()
            with self.assertRaises(FileExistsError):
                self.prepare(target, bindings)
            self.assertEqual((target / 'resource_build.json').read_bytes(), original)


if __name__ == '__main__':
    unittest.main()
