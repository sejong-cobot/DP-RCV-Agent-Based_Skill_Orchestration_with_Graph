import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

from release_tools import offline_summary

try:
    import numpy as np
except ImportError:
    np = None


class SummarySerializationTests(unittest.TestCase):
    def test_writes_json_and_preserves_existing_report(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'reports' / 'summary.json'
            offline_summary.write_summary(path, {'native_returncode': 1, 'pass': False})
            original = path.read_bytes()
            self.assertEqual(json.loads(original), {'native_returncode': 1, 'pass': False})
            with self.assertRaises(FileExistsError):
                offline_summary.write_summary(path, {'pass': True})
            self.assertEqual(path.read_bytes(), original)

    def test_unsupported_item_method_leaves_no_partial_report(self):
        class NotANumpyScalar:
            def item(self):
                return False

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'reports' / 'summary.json'
            with self.assertRaises(TypeError):
                offline_summary.write_summary(path, {'pass': NotANumpyScalar()})
            self.assertFalse(path.exists())
            self.assertFalse(path.parent.exists())

    def test_nonfinite_values_leave_no_partial_report(self):
        with tempfile.TemporaryDirectory() as directory:
            for number in (float('nan'), float('inf'), -float('inf')):
                with self.subTest(number=number):
                    path = Path(directory) / 'reports' / 'summary.json'
                    with self.assertRaises(ValueError):
                        offline_summary.write_summary(path, {'error_m': number})
                    self.assertFalse(path.exists())
                    self.assertFalse(path.parent.exists())

    @unittest.skipIf(np is None, 'NumPy scalar regression requires the Isaac environment')
    def test_failed_numpy_scalar_verdicts_keep_their_values(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'summary.json'
            offline_summary.write_summary(path, {
                'native_returncode': 1,
                'pose_valid': np.bool_(False),
                'checks': {'complete': np.bool_(False)},
                'count': np.int64(0),
                'error_m': np.float32(0.25),
            })
            self.assertEqual(json.loads(path.read_text()), {
                'native_returncode': 1, 'pose_valid': False,
                'checks': {'complete': False}, 'count': 0, 'error_m': 0.25,
            })

    @unittest.skipIf(np is None, 'NumPy scalar regression requires the Isaac environment')
    def test_numpy_arrays_are_not_silently_converted(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'summary.json'
            with self.assertRaises(TypeError):
                offline_summary.write_summary(path, {'value': np.array(False)})
            self.assertFalse(path.exists())


class SceneScopeTests(unittest.TestCase):
    def test_legacy_snapshot_still_requires_three_stations(self):
        evaluator = SimpleNamespace()
        rows = [dict(station=i, requested_transfers=int(i == 1)) for i in (1, 2, 3)]
        contract = offline_summary.validate_station_scope(evaluator, {}, {'stations': rows}, {})
        self.assertEqual(contract['instantiated_station_indices'], [0, 1, 2])
        with self.assertRaisesRegex(ValueError, 'station coverage'):
            offline_summary.validate_station_scope(evaluator, {}, {'stations': rows[:1]}, {})

    def test_old_evaluator_cannot_accept_a_new_reduced_declaration(self):
        for result in ({'scene_profile': {'profile': 'h1-debug'}},
                       {'layout': {'instantiated_station_indices': [0]}}):
            with self.subTest(result=result), self.assertRaisesRegex(ValueError, 'Frozen evaluator'):
                offline_summary.validate_station_scope(SimpleNamespace(), result, {}, {})

    def fixture(self):
        contract = dict(profile='h1-debug', instantiated_station_indices=[0],
                        idle_robot_indices=[], explicit=True)
        evaluator = SimpleNamespace(scene_contract=lambda _: contract)
        evaluation = dict(scene_contract=contract, stations=[dict(station=1, requested_transfers=1)])
        closure = dict(command=['python', 'launch.py', '--scene-profile', 'h1-debug'])
        return evaluator, evaluation, closure

    def test_debug_requires_matching_native_launch_and_evaluator_coverage(self):
        evaluator, evaluation, closure = self.fixture()
        self.assertEqual(offline_summary.validate_station_scope(evaluator, {}, evaluation, closure),
                         evaluation['scene_contract'])
        for command in ([], ['--scene-profile', 'warehouse'], ['--scene-profile'],
                        ['--scene-profile', 'h1-debug', '--scene-profile', 'h1-debug']):
            with self.subTest(command=command), self.assertRaises(ValueError):
                offline_summary.validate_station_scope(evaluator, {}, evaluation, {'command': command})
        evaluation['stations'].append(dict(station=2, requested_transfers=0))
        with self.assertRaisesRegex(ValueError, 'station coverage'):
            offline_summary.validate_station_scope(evaluator, {}, evaluation, closure)

    def test_report_cannot_substitute_a_different_scene_contract(self):
        evaluator, evaluation, closure = self.fixture()
        evaluation['scene_contract'] = dict(profile='warehouse')
        with self.assertRaisesRegex(ValueError, 'scene contract differs'):
            offline_summary.validate_station_scope(evaluator, {}, evaluation, closure)

    def test_legacy_idle_station_cannot_request_motion(self):
        rows = [dict(station=i, requested_transfers=1) for i in (1, 2, 3)]
        with self.assertRaisesRegex(ValueError, 'Idle stations requested'):
            offline_summary.validate_station_scope(SimpleNamespace(), {}, {'stations': rows}, {})


if __name__ == '__main__':
    unittest.main()
