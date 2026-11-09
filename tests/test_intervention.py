import json
from pathlib import Path
import tempfile
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

from modules.intervention.human_intervention import (
    InterventionCoordinator, InterventionRequested, atomic_json,
    execute_with_interventions, issue_command,
)
from release_tools.intervention import prepare
from release_tools.project import command_for


class Plant:
    def __init__(self):
        self.active = 0
        self.app = SimpleNamespace(is_running=lambda: True)
        self.holds = 0

    def _stop_joint_motion(self, index):
        self.holds += 1


class Session:
    def __init__(self, plant, options, output, *, callback=None):
        self.plant, self.output = plant, output
        self.callback = callback
        self.released = True
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def step(self):
        self.callback(self)

    def is_released(self):
        return self.released


class HandoverTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.run = Path(self.temp.name)
        self.plant = Plant()

    def coordinator(self, callback, **options):
        def factory(*args):
            self.session = Session(*args, callback=callback)
            return self.session
        return InterventionCoordinator(self.plant, self.run,
            {'trigger': 'both', 'timeout_s': 10, **options}, factory)

    def test_request_interrupts_automatic_control_and_holds_without_opening_vacuum(self):
        coordinator = self.coordinator(None)
        issue_command(self.run, 'request', reason='rearrange the source box')
        with self.assertRaisesRegex(InterventionRequested, 'rearrange'):
            coordinator.checkpoint()
        self.assertEqual(self.plant.holds, 1)
        self.assertEqual(json.loads((coordinator.root/'state.json').read_text())['phase'], 'requested')

    def test_command_polling_reuses_native_input_pumped_by_the_plant(self):
        coordinator = self.coordinator(None)
        self.plant.world = SimpleNamespace(render=mock.Mock(side_effect=AssertionError('duplicate render')))
        coordinator.keyboard = SimpleNamespace(set_phase=lambda phase: None)
        issue_command(self.run, 'request', reason='operator input already received')
        coordinator.poll(force=True)
        self.assertIsNotNone(coordinator.requested)
        self.plant.world.render.assert_not_called()

    def test_resume_requires_active_session_and_explicit_scene_restoration(self):
        coordinator = self.coordinator(None)
        with self.assertRaisesRegex(ValueError, 'active manual'):
            issue_command(self.run, 'resume', scene_restored=True)
        coordinator.state('manual')
        with self.assertRaises(ValueError):
            issue_command(self.run, 'resume')

    def test_same_plant_exclusive_session_rejects_loaded_resume_then_restarts(self):
        ticks = []
        def step(session):
            ticks.append(session.plant is self.plant)
            session.released = len(ticks) > 1
            issue_command(self.run, 'resume', scene_restored=True)
        coordinator = self.coordinator(step)
        outcome = coordinator.intervene({'skill': 'lift'})
        self.assertEqual(ticks, [True, True])
        self.assertEqual(outcome['decision'], 'restart_cycle')
        self.assertEqual(outcome['scene_restoration_evidence'], 'operator_declaration')
        self.assertTrue(self.session.closed)
        self.assertTrue(any(e['event']=='resume_rejected' for e in coordinator.events))
        self.assertFalse(outcome['placement_verified'])

    def test_abort_does_not_initialize_headset_or_release_gripper(self):
        coordinator = self.coordinator(lambda s: self.fail('must not run'))
        issue_command(self.run, 'abort')
        coordinator.poll(force=True)
        outcome = coordinator.intervene({'skill': 'approach'})
        self.assertEqual(outcome['decision'], 'abort')
        self.assertFalse(hasattr(self, 'session'))

    def test_stale_session_command_is_rejected_and_timeout_aborts(self):
        timer = [0.]
        def step(session):
            timer[0] += 1
            atomic_json(self.run/'intervention/commands/old.json', {
                'action': 'resume', 'session_id': 'older-session', 'scene_restored': True})
        coordinator = self.coordinator(step, timeout_s=3)
        coordinator.clock = lambda: timer[0]
        outcome = coordinator.intervene({'skill': 'transfer'})
        self.assertEqual(outcome['decision'], 'abort')
        self.assertTrue(any(e['event']=='stale_command_rejected' for e in coordinator.events))

    def test_missing_vr_backend_aborts_instead_of_resuming(self):
        def fail(*args):
            raise RuntimeError('XR is unavailable')
        coordinator = InterventionCoordinator(self.plant, self.run,
            {'timeout_s': 10}, session_factory=fail)
        outcome = coordinator.intervene({'skill': 'segment'})
        self.assertEqual(outcome['decision'], 'abort')
        self.assertEqual(outcome['error'], 'XR is unavailable')

    def test_closed_controller_and_error_only_mode_reject_user_request(self):
        coordinator = self.coordinator(None, trigger='error')
        with self.assertRaisesRegex(ValueError, 'execution-error'):
            issue_command(self.run, 'request')
        coordinator.close()
        with self.assertRaisesRegex(ValueError, 'closed'):
            issue_command(self.run, 'abort')

    def test_public_operator_cli_works_without_simulator_configuration(self):
        self.coordinator(None)
        script = Path(__file__).resolve().parents[1] / 'palletizing.py'
        result = subprocess.run([sys.executable, str(script), 'intervene', '--run', str(self.run),
            '--action', 'request', '--reason', '박스 정렬'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['action'], 'request')
        self.assertEqual(json.loads(result.stdout)['reason'], '박스 정렬')
        result = subprocess.run([sys.executable, str(script), 'intervene', '--run', str(self.run),
            '--action', 'status'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['state']['phase'], 'automatic')


class RestartTests(unittest.TestCase):
    def test_old_graph_finishes_before_handover_and_fresh_attempt(self):
        calls = []
        policy = SimpleNamespace(intervention_history=[])
        def execute(attempt):
            calls.append(('graph', attempt))
            policy.intervention_pending = {'skill': 'lift'} if attempt == 0 else None
            return SimpleNamespace(success=attempt > 0, duration_s=.1,
                                   error=RuntimeError('old motion cancelled') if attempt == 0 else None)
        def request(op, **kwargs):
            calls.append(('manual', op))
            return {'decision': 'restart_cycle', 'scene_restored': True, 'placement_verified': False}
        policy.request = request
        policy.reset_after_intervention = lambda: calls.append(('invalidate', None))
        result, attempts = execute_with_interventions(policy, execute)
        self.assertTrue(result.success)
        self.assertEqual(calls, [('graph', 0), ('manual', 'human_intervention'),
                                 ('invalidate', None), ('graph', 1)])
        self.assertEqual(len(attempts), 2)
        self.assertEqual(len(policy.intervention_history), 1)

    def test_aborted_intervention_never_retries_old_motion(self):
        policy = SimpleNamespace(intervention_history=[])
        def execute(attempt):
            self.assertEqual(attempt, 0)
            policy.intervention_pending = {'skill': 'approach'}
            return SimpleNamespace(success=False, duration_s=.1, error=RuntimeError('planning failed'))
        policy.request = lambda *a, **k: {'decision': 'abort'}
        policy.reset_after_intervention = lambda: self.fail('must not reset after abort')
        result, attempts = execute_with_interventions(policy, execute)
        self.assertFalse(result.success)
        self.assertEqual(len(attempts), 1)

    def test_unconfirmed_resume_cannot_start_another_graph_attempt(self):
        policy = SimpleNamespace(intervention_history=[])
        def execute(attempt):
            self.assertEqual(attempt, 0)
            policy.intervention_pending = {'skill': 'lift'}
            return SimpleNamespace(success=False, duration_s=.1, error=RuntimeError('interrupted'))
        policy.request = lambda *args, **kwargs: {'decision': 'restart_cycle'}
        policy.reset_after_intervention = lambda: self.fail('No scene restoration declaration')
        result, attempts = execute_with_interventions(policy, execute)
        self.assertFalse(result.success)
        self.assertEqual(len(attempts), 1)

    def test_launch_flag_is_opt_in(self):
        profile = {'arguments': [], 'timeout_seconds': 10}
        args = (Path('/snapshot'), Path('/run'), 1, profile, {})
        self.assertNotIn('--human-intervention-config', command_for(*args))
        command = command_for(*args, intervention={'trigger': 'both'})
        self.assertEqual(command[command.index('--human-intervention-config')+1], '/snapshot/intervention.json')

    def test_vr_sources_are_frozen_while_native_resources_stay_external(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            repo = root/'vr'
            for rel in ('src/doosan_teleop/__init__.py', 'src/doosan_teleop/teleop/embedded.py',
                        'scripts/doosan_sdk_ik_worker.py', 'scripts/doosan_ik_worker.py', 'LICENSE',
                        '.ros2/sdk/libdoosan_ik.so', 'xr.kit'):
                path = repo/rel; path.parent.mkdir(parents=True, exist_ok=True); path.write_text('')
            runtime = root/'runtime'; runtime.mkdir()
            prepare(runtime, {'vr_repo': str(repo), 'xr_experience': str(repo/'xr.kit'), 'controller': 'virtual'})
            (repo/'src/doosan_teleop/teleop/embedded.py').write_text('CHANGED = True\n')
            self.assertEqual((runtime/'vr-teleop/src/doosan_teleop/teleop/embedded.py').read_text(), '')
            self.assertTrue((runtime/'vr-teleop/.ros2').is_symlink())
            self.assertTrue((runtime/'vr-teleop/source_receipt.json').is_file())
