"""Public graph commands must work from a relocated checkout, before simulator setup."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
GRAPH = 'modules/resources/examples/isaac_warehouse/graph_unchecked/workflow.json'


class GraphCommandTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.repo = Path(self.temp.name) / 'relocated repository'
        shutil.copytree(ROOT, self.repo, ignore=shutil.ignore_patterns('.git', '.local', '__pycache__', '.venv*'))

    def cli(self, *args, env=None):
        return subprocess.run([sys.executable, str(self.repo / 'palletizing.py'), *args],
                              cwd=self.temp.name, capture_output=True, text=True, env=env)

    def build(self):
        result = self.cli('build-graph')
        self.assertEqual(result.returncode, 0, result.stderr)
        return self.repo / '.local/graph'

    def test_build_without_simulator_config_preserves_actual_graph(self):
        out = self.build()
        self.assertEqual((out / 'workflow.json').read_bytes(), (self.repo / GRAPH).read_bytes())
        self.assertFalse((self.repo / '.local/config.json').exists())
        self.assertEqual(json.loads((out / 'build.json').read_text())['validation_errors'], [])

    def test_native_validator_rejects_broken_graph_without_creating_output(self):
        path = self.repo / GRAPH
        graph = json.loads(path.read_text())
        graph['conditional_edges']['cycle']['mapping']['next'] = 'missing_node'
        path.write_text(json.dumps(graph))
        result = self.cli('build-graph')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('missing_node', result.stderr)
        self.assertFalse((self.repo / '.local/graph/workflow.json').exists())

    @unittest.skipUnless(shutil.which('dot'), 'Graphviz is required for SVG rendering')
    def test_visualization_uses_built_edges_and_all_atomic_tools(self):
        out = self.build()
        result = self.cli('visualize-graph')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('<svg', (out / 'graph.svg').read_text())
        dot = (out / 'graph.dot').read_text()
        self.assertIn('"advance" -> "cycle"', dot)
        self.assertIn('"cycle" -> "finish"', dot)
        html = (out / 'index.html').read_text()
        for stage in ('cycle', 'segment', 'select_target', 'estimate_pose', 'estimate_grasp',
                      'approach', 'suction', 'lift', 'transfer', 'descend', 'release', 'home',
                      'advance', 'finish'):
            self.assertIn('warehouse.unchecked.' + stage, html)
        self.assertNotIn('<script src=', html)

    def test_simulator_dry_run_uses_built_graph_without_starting_processes(self):
        from release_tools.project import reuse_bindings
        out = self.build()
        data = Path(self.temp.name) / 'external data'
        config = {'artifact_root': str(data / 'artifacts'), 'bindings': reuse_bindings(data)}
        (self.repo / '.local/config.json').write_text(json.dumps(config))
        env = {key: value for key, value in os.environ.items()
               if key not in ('DISPLAY', 'WAYLAND_DISPLAY')}
        for options, gui in (([], True), (['--headless'], False)):
            with self.subTest(gui=gui):
                result = self.cli('run-in-simulator', '--boxes', '24', '--name', 'example_001',
                                  '--dry-run', *options, env=env)
                self.assertEqual(result.returncode, 0, result.stderr)
                receipt = json.loads(result.stdout)
                self.assertEqual(receipt['graph'], str(out / 'workflow.json'))
                self.assertEqual(receipt['command'][receipt['command'].index('--limit') + 1], '24')
                self.assertEqual(receipt['command'].count('--gui'), int(gui))
                self.assertEqual(receipt['gui'], gui)
                self.assertFalse((data / 'artifacts/runs/example_001').exists())
                self.assertEqual(receipt['executed'], False)

    def test_stale_built_graph_is_rejected_before_simulator_launch(self):
        from release_tools.project import reuse_bindings
        self.build()
        data = Path(self.temp.name) / 'external data'
        (self.repo / '.local/config.json').write_text(json.dumps({
            'artifact_root': str(data / 'artifacts'), 'bindings': reuse_bindings(data)}))
        path = self.repo / GRAPH
        value = json.loads(path.read_text())
        value['meta']['description'] += ' edited'
        path.write_text(json.dumps(value))
        result = self.cli('run-in-simulator', '--name', 'stale', '--dry-run')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('build-graph', result.stderr)
        self.assertFalse((data / 'artifacts/runs/stale').exists())

    def test_snapshot_graph_install_updates_build_receipt(self):
        from release_tools import graphs
        out = self.build()
        payload = graphs.read_build(self.repo, out)
        runtime = Path(self.temp.name) / 'fresh runtime'
        graph_path = runtime / 'examples/isaac_warehouse/graph_unchecked/workflow.json'
        graph_path.parent.mkdir(parents=True)
        graph_path.write_text('{}')
        receipt = {'generated_sha256': {str(graph_path.relative_to(runtime)): 'old'}}
        graphs.install_built_graph(runtime, payload, receipt)
        self.assertEqual(graph_path.read_bytes(), (out / 'workflow.json').read_bytes())
        self.assertEqual(receipt['generated_sha256'][str(graph_path.relative_to(runtime))], payload['sha256'])
        self.assertEqual(json.loads((runtime / 'release_build.json').read_text())['graph_artifact']['sha256'], payload['sha256'])


if __name__ == '__main__':
    unittest.main()
