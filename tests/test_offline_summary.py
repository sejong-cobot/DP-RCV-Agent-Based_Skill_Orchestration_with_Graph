import json
from pathlib import Path
import tempfile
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


if __name__ == '__main__':
    unittest.main()
