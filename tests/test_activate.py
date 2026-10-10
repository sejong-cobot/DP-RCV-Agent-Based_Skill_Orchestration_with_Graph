import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class ActivationTests(unittest.TestCase):
    def test_activation_reads_this_checkouts_data_path_from_any_directory(self):
        with tempfile.TemporaryDirectory() as temp:
            repo = Path(temp) / 'checkout with spaces'
            data = Path(temp) / "data 'quoted'"
            (repo / '.local').mkdir(parents=True)
            (data / 'config').mkdir(parents=True)
            (data / 'envs/tools/bin').mkdir(parents=True)
            (repo / '.local/config.json').write_text(json.dumps({'bindings': {'DATA_ROOT': str(data)}}))
            (data / 'config/environment.sh').write_text('export GAP_DATA="$(dirname "$(dirname "${BASH_SOURCE[0]}")")"\n')
            (data / 'envs/tools/bin/activate').write_text('export VIRTUAL_ENV="$GAP_DATA/envs/tools"\n')
            self.assertTrue((ROOT / 'activate.sh').is_file(), 'portable activation entrypoint missing')
            shutil.copy2(ROOT / 'activate.sh', repo / 'activate.sh')
            result = subprocess.run(['bash', '-c', 'source "$1" && printf "%s\\n" "$GAP_DATA" "$VIRTUAL_ENV"',
                                     'bash', str(repo / 'activate.sh')], cwd='/', text=True, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(result.stdout.splitlines(), [str(data), str(data / 'envs/tools')])

    def test_unconfigured_checkout_returns_error_without_exiting_the_shell(self):
        with tempfile.TemporaryDirectory() as temp:
            script = Path(temp) / 'activate.sh'
            self.assertTrue((ROOT / 'activate.sh').is_file(), 'portable activation entrypoint missing')
            shutil.copy2(ROOT / 'activate.sh', script)
            result = subprocess.run(['bash', '-c', 'source "$1"; rc=$?; printf "still-running:%s\\n" "$rc"',
                                     'bash', str(script)], text=True, capture_output=True)
            self.assertEqual(result.stdout.strip(), 'still-running:1')
            self.assertIn('configure', result.stderr)


if __name__ == '__main__':
    unittest.main()
