"""Execute the real GaP workflow and native command adapter without Isaac/XR."""
import contextlib
import importlib
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]


class RuntimeHandoverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.paths = list(sys.path)
        # Release tests also import deliberately tiny exported engine fixtures.
        # Keep this real-engine test independent of those cached packages.
        cls.prefixes = ('gap', 'gap_core', 'human_intervention', 'unchecked_worker',
                        'unchecked_plant', 'kinematics', 'planning_scene')
        cls.saved_modules = {name: module for name, module in sys.modules.copy().items()
                             if any(name == p or name.startswith(p + '.') for p in cls.prefixes)}
        for name in cls.saved_modules:
            sys.modules.pop(name, None)
        for relative in ('modules/intervention', 'modules/engine', 'modules/policy',
                         'modules/simulation', 'modules/motion', 'modules/sensors',
                         'modules/shared/isaac_h2017_palletizing'):
            sys.path.insert(0, str(ROOT / relative))
        cls.human = importlib.import_module('human_intervention')
        cls.worker = importlib.import_module('unchecked_worker')
        cls.adapter = importlib.import_module('unchecked_plant')
        cls.gap = importlib.import_module('gap')
        cls.registry = importlib.import_module('gap_core.tools').ToolRegistry

    @classmethod
    def tearDownClass(cls):
        sys.path[:] = cls.paths
        for name in list(sys.modules):
            if any(name == p or name.startswith(p + '.') for p in cls.prefixes):
                sys.modules.pop(name, None)
        sys.modules.update(cls.saved_modules)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)

    def plant(self):
        return SimpleNamespace(active=0, tick=0, vacuum_ok=lambda: False,
            app=SimpleNamespace(is_running=lambda: True),
            _stop_joint_motion=lambda index: None,
            robots=[SimpleNamespace(get_joint_positions=lambda: np.zeros(6),
                                    get_joint_velocities=lambda: np.zeros(6))])

    def test_real_graph_unwinds_error_then_reobserves_without_counting_manual_work(self):
        stages = self.worker.STAGES
        calls = []
        human = self.human
        run = self.out
        class VR:
            def __init__(self, plant, options, output):
                self.plant = plant
            def __enter__(self):
                calls.append('manual-start')
                return self
            def __exit__(self, *args):
                calls.append('manual-end')
            def is_released(self):
                return True
            def step(self):
                human.issue_command(run, 'resume', scene_restored=True)
        coordinator = human.InterventionCoordinator(self.plant(), run,
            {'trigger': 'both', 'timeout_s': 10}, session_factory=VR)
        p = SimpleNamespace(output=run/'policy', tool_registry=self.registry(), completed=[],
            last_sensor_state={}, calls=calls, limit=1, intervention_options={'trigger': 'both'},
            intervention_history=[], failed_skill=None, failure=None,
            placement_history=[], _cycle_placement_start=0,
            perception=SimpleNamespace(_selection_context=None), generation=0)
        p.output.mkdir()
        def request(op, **kwargs):
            response = coordinator.dispatch({'op': op, **kwargs}, lambda: None)
            if response.get('intervention_requested'):
                raise human.InterventionRequested(response['error'])
            self.assertTrue(response['ok'])
            return response['data']
        p.request = request
        p.reset_after_intervention = lambda: self.worker.UncheckedWarehousePolicy.reset_after_intervention(p)
        for name in stages:
            def call(name=name):
                calls.append(name)
                if name == 'cycle':
                    p._cycle_placement_start = len(p.placement_history)
                    return {'route': 'done' if p.completed else 'next'}
                if name == 'segment':
                    p.generation += 1
                    p.cached = {'new_observation': p.generation}
                if name == 'estimate_grasp':
                    p.pick_tcp = np.eye(4) * p.generation
                if name == 'approach' and p.generation == 1:
                    raise RuntimeError('native planner failed')
                if name == 'advance':
                    p.completed.append({'placement_verified': False})
                return {'route': 'next'}
            setattr(p, name, call)
        self.worker.install_skills(p)
        graph = ROOT/'modules/resources/examples/isaac_warehouse/graph_unchecked/workflow.json'
        result, attempts = human.execute_with_interventions(p, lambda attempt:
            self.gap.execute(graph, p, trace_dir=run/f'trace-{attempt}',
                             max_node_workers=1, checkpoints='off'))
        self.assertTrue(result.success, result.error)
        self.assertEqual(len(attempts), 2)
        self.assertEqual(p.generation, 2)
        self.assertEqual(p.completed, [{'placement_verified': False}])
        self.assertEqual(len(p.intervention_history), 1)
        self.assertEqual(p.intervention_history[0]['context']['cause'], 'execution_error')
        self.assertFalse(p.intervention_history[0]['placement_verified'])
        # Same payload is sent through pickle IPC into the parent's result.json.
        # Previously encoder ndarrays made the whole final report unwritable.
        report = json.loads(json.dumps({'station_results': [
            {'intervention_history': p.intervention_history}]}, allow_nan=False))
        self.assertEqual(report['station_results'][0]['intervention_history'][0]
                         ['joint_positions'], [0.] * 6)
        first, second = [i for i, name in enumerate(calls) if name == 'segment']
        self.assertNotIn('lift', calls[first:second])
        self.assertLess(calls.index('manual-end'), second)
        rows = [json.loads(line) for line in (p.output/'atomic_events.jsonl').read_text().splitlines()]
        self.assertTrue(any(r['event']=='execution_error' and r['skill']=='approach' for r in rows))

    def test_context_reset_discards_current_cycle_without_erasing_prior_commands(self):
        p = self.worker.UncheckedWarehousePolicy.__new__(self.worker.UncheckedWarehousePolicy)
        prior = {'commanded_top_pose': [1], 'placement_verified': False}
        p.placement_history = [prior, {'partial_release': True}]
        p.completed = [{'old_command_sequence': True}]
        p._cycle_placement_start = 1
        p.cached = {'stale': True}; p.current = {'stale': True}
        p.pick_tcp = np.eye(4); p.release_tcp = np.eye(4)
        p.perception = SimpleNamespace(_selection_context={'stale': True})
        p.reset_after_intervention()
        self.assertEqual(p.placement_history, [prior])
        self.assertEqual(p.completed, [{'old_command_sequence': True}])
        self.assertEqual(p.cached, {})
        self.assertIsNone(p.perception._selection_context)
        self.assertFalse(hasattr(p, 'pick_tcp'))
        self.assertFalse(hasattr(p, 'release_tcp'))

    def test_parent_survives_adapter_failure_and_redacts_private_diagnostics(self):
        p = self.plant()
        coordinator = self.human.InterventionCoordinator(p, self.out, {'trigger': 'both'})
        def fail():
            raise RuntimeError('/private/simulator/contact-diagnostics')
        with contextlib.redirect_stderr(io.StringIO()):
            response = coordinator.dispatch({'op': 'trajectory'}, fail)
        self.assertFalse(response['ok'])
        self.assertNotIn('/private', response['error'])
        self.assertEqual(coordinator.events[-1]['event'], 'adapter_error')
        self.assertIn('/private', coordinator.events[-1]['error'])

    def test_request_only_mode_retains_terminal_error_semantics(self):
        coordinator = self.human.InterventionCoordinator(self.plant(), self.out, {'trigger': 'request'})
        def fail():
            raise RuntimeError('native error')
        with self.assertRaisesRegex(RuntimeError, 'native error'):
            coordinator.dispatch({'op': 'trajectory'}, fail)

    def test_inflight_trajectory_stops_before_submitting_remaining_targets(self):
        commands = []
        p = self.plant()
        p.tick, p.output, p.joint_velocity_feedforward = 0, self.out, False
        p.gravity_model = SimpleNamespace(drive_targets=lambda points, **kw: points)
        p._command_drive_target = lambda index, q, target, rate=None: commands.append(q.copy())
        coordinator = self.human.InterventionCoordinator(p, self.out, {'trigger': 'both'},
                                                       clock=lambda: p.tick / 10)
        p.human_intervention = coordinator
        def step(n):
            p.tick += n
            if p.tick == 2:
                self.human.issue_command(self.out, 'request', reason='operator takeover')
        p.step = step
        request = {'op': 'trajectory', 'positions': np.zeros((10, 6))}
        response = coordinator.dispatch(request, lambda: self.adapter.handle(p, request))
        self.assertTrue(response['intervention_requested'])
        self.assertEqual(len(commands), 2)
        self.assertEqual(p.tick, 2)

    def test_worker_treats_parent_pause_as_interruption_not_adapter_failure(self):
        p = self.worker.UncheckedWarehousePolicy.__new__(self.worker.UncheckedWarehousePolicy)
        p.conn = SimpleNamespace(send=lambda value: None,
            recv=lambda: {'ok': False, 'intervention_requested': True, 'error': 'takeover'})
        with self.assertRaises(self.human.InterventionRequested):
            p.request('trajectory')
