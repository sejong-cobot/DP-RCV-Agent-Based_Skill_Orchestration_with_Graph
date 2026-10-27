"""Local handover protocol and exclusive control of the existing simulation.

This module is also materialized as human_intervention.py for both native
processes. It imports no simulator, headset, or model at module import time.
"""
import json
import math
from pathlib import Path
import time
import traceback
import uuid


class InterventionRequested(RuntimeError):
    pass


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + '\n')
    temporary.replace(path)


def issue_command(run, action, *, reason='', scene_restored=False, session_id=None):
    root = Path(run).expanduser().resolve() / 'intervention'
    config = json.loads((root / 'config.json').read_text())
    state = json.loads((root / 'state.json').read_text()) if (root / 'state.json').is_file() else {}
    if action == 'status':
        return {'config': config, 'state': state}
    if action not in ('request', 'resume', 'abort'):
        raise ValueError('action must be request, resume, abort or status')
    if state.get('phase') == 'closed':
        raise ValueError('This intervention controller is closed')
    if action == 'request':
        if config.get('trigger', 'both') == 'error':
            raise ValueError('This run enables execution-error intervention only')
        if state.get('phase') in ('manual', 'starting', 'requested'):
            raise ValueError('An intervention is already pending or active')
    if action == 'resume':
        if state.get('phase') != 'manual' or not state.get('session_id'):
            raise ValueError('Resume requires an active manual session')
        if not scene_restored:
            raise ValueError('Resume requires --scene-restored: restore this cycle and prior target inventory')
    if action in ('resume', 'abort') and state.get('session_id'):
        if session_id is not None and session_id != state['session_id']:
            raise ValueError('Intervention session ID does not match')
        session_id = state['session_id']
    command = {'action': action, 'reason': reason, 'scene_restored': bool(scene_restored),
               'session_id': session_id, 'command_id': uuid.uuid4().hex,
               'created_ns': time.time_ns()}
    atomic_json(root / 'commands' / f"{command['created_ns']:020d}-{command['command_id']}.json", command)
    return command


class InterventionCoordinator:
    """Called only on the simulator's main thread; the policy waits over IPC."""
    def __init__(self, plant, run, options, session_factory=None, clock=time.monotonic):
        self.plant = plant
        self.root = Path(run) / 'intervention'
        self.options = dict(options)
        self.backend = options.get('backend', 'vr')
        if self.backend not in ('vr', 'keyboard'):
            raise ValueError('Intervention backend must be vr or keyboard')
        if options.get('trigger', 'both') not in ('both', 'request', 'error'):
            raise ValueError('Intervention trigger must be both, request or error')
        timeout = float(options.get('timeout_s', 900))
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError('Intervention timeout must be finite and positive')
        self.timeout = timeout
        self.clock = clock
        self.factory = session_factory
        self.requested = None
        self.abort_requested = False
        self.active = False
        self.session_id = None
        self.last_poll = -float('inf')
        self.events = []
        self.commands = []
        self.keyboard = None
        atomic_json(self.root / 'config.json', self.options)
        self.state('automatic')

    def open_input(self):
        if self.backend == 'keyboard' and self.keyboard is None:
            from keyboard_intervention import KitKeyboard
            self.keyboard = KitKeyboard(self.keyboard_action)
            self.keyboard.set_phase('automatic')

    def keyboard_action(self, action):
        try:
            issue_command(self.root.parent, action, scene_restored=action == 'resume',
                          reason='Keyboard operator: ' + action)
            if action in ('resume', 'abort'):
                self.keyboard.clear()
        except (OSError, ValueError) as exc:
            self.event('keyboard_command_rejected', action=action, reason=str(exc))

    def state(self, phase, **fields):
        value = {'phase': phase, 'session_id': self.session_id,
                 'wall_time_s': time.time(), **fields}
        atomic_json(self.root / 'state.json', value)
        if self.keyboard is not None:
            self.keyboard.set_phase(phase)

    def event(self, event, **fields):
        value = {'event': event, 'session_id': self.session_id, 'wall_time_s': time.time(), **fields}
        self.events.append(value)
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / 'events.jsonl').open('a') as stream:
            stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + '\n')
        if self.keyboard is not None and event in ('resume_rejected', 'keyboard_command_rejected'):
            self.keyboard.notice(fields.get('reason', event))

    def poll(self, force=False):
        now = self.clock()
        if not force and now - self.last_poll < .05:
            return
        self.last_poll = now
        # The plant's shared GUI pump processes native input while stepping.
        # Command polling itself never performs a second full scene render.
        for path in sorted((self.root / 'commands').glob('*.json')):
            try:
                command = json.loads(path.read_text())
                if not isinstance(command, dict):
                    raise ValueError('Expected an intervention command object')
            except (OSError, ValueError) as exc:
                command = {'action': 'invalid', 'error': str(exc)}
            archived = self.root / 'processed' / path.name
            archived.parent.mkdir(parents=True, exist_ok=True)
            path.replace(archived)
            action = command.get('action')
            if action in ('resume', 'abort') and command.get('session_id') != self.session_id:
                self.event('stale_command_rejected', command=command)
                continue
            if action == 'request' and not self.active:
                self.requested = command
                self.state('requested', reason=command.get('reason'))
            elif action == 'abort':
                self.abort_requested = True
                self.requested = self.requested or command
            elif action == 'resume' and self.active:
                self.commands.append(command)
            else:
                self.event('command_rejected', command=command)

    def checkpoint(self):
        if self.active:
            return
        self.poll()
        if self.requested is not None:
            self.plant._stop_joint_motion(self.plant.active)
            raise InterventionRequested(self.requested.get('reason') or 'User requested intervention')

    def intervene(self, context):
        self.poll(force=True)
        self.active = True
        self.session_id = uuid.uuid4().hex
        self.commands.clear()
        self.state('starting', context=context)
        self.plant._stop_joint_motion(self.plant.active)
        self.event('handover_started', context=context, station=self.plant.active)
        outcome = {'decision': 'abort', 'scene_restored': False}
        started = self.clock()
        try:
            if not self.abort_requested:
                factory = self.factory
                if factory is None:
                    if self.backend == 'keyboard':
                        self.open_input()
                        from keyboard_intervention import ExistingStageKeyboard
                        factory = lambda *args: ExistingStageKeyboard(*args, keyboard=self.keyboard)
                    else:
                        from vr_intervention import ExistingStageVR
                        factory = ExistingStageVR
                with factory(self.plant, self.options, self.root / self.session_id) as session:
                    self.state('manual', context=context)
                    while self.plant.app.is_running() and self.clock() - started < self.timeout:
                        self.poll(force=True)
                        if self.abort_requested:
                            outcome['reason'] = 'user_abort'
                            break
                        if self.commands:
                            command = self.commands.pop(0)
                            if command.get('scene_restored') is not True or not session.is_released():
                                self.event('resume_rejected', reason='Restore the scene and release the gripper')
                            else:
                                outcome = {'decision': 'restart_cycle', 'scene_restored': True,
                                           'scene_restoration_evidence': 'operator_declaration',
                                           'reason': command.get('reason', '')}
                                break
                        session.step()
                    else:
                        outcome['reason'] = 'timeout_or_simulator_closed'
            else:
                outcome['reason'] = 'user_abort'
        except Exception as exc:
            outcome.update(reason='teleop_error', error_type=type(exc).__name__, error=str(exc))
            self.event('teleop_error', **outcome)
        finally:
            self.plant._stop_joint_motion(self.plant.active)
            self.active = False
            self.requested = None
            self.abort_requested = False
        result = {**outcome, 'backend': self.backend, 'session_id': self.session_id,
                  'wall_seconds': self.clock() - started, 'placement_verified': False}
        self.event('handover_finished', **{k: v for k, v in result.items() if k != 'session_id'})
        self.state('automatic' if outcome['decision'] == 'restart_cycle' else 'closed', outcome=result)
        return result

    def close(self):
        self.state('closed')
        if self.keyboard is not None:
            self.keyboard.close()
            self.keyboard = None

    def dispatch(self, request, native):
        """Keep the parent alive for handover after an eligible adapter error."""
        try:
            if request['op'] == 'human_intervention':
                data = self.intervene(request['context'])
                robot = self.plant.robots[self.plant.active]
                # This outcome also becomes intervention_history in the final
                # parent JSON report; keep encoder observations JSON-compatible.
                data.update(joint_positions=robot.get_joint_positions().tolist(),
                            joint_velocities=robot.get_joint_velocities().tolist(),
                            vacuum_ok=self.plant.vacuum_ok(), timestamp_s=self.plant.tick / 240)
            elif request['op'] == 'intervention_checkpoint':
                self.checkpoint()
                data = {'requested': False}
            else:
                self.checkpoint()
                data = native()
            return {'ok': True, 'data': data}
        except InterventionRequested as exc:
            return {'ok': False, 'intervention_requested': True, 'error': str(exc)}
        except Exception as exc:
            if self.options.get('trigger', 'both') not in ('both', 'error'):
                raise
            from ipc_contract import adapter_error_response
            traceback.print_exc()
            self.plant._stop_joint_motion(self.plant.active)
            self.event('adapter_error', operation=request['op'],
                       error_type=type(exc).__name__, error=str(exc))
            return adapter_error_response(exc)


def execute_with_interventions(policy, execute):
    """Unwind the old graph and restart at cycle; never retry a stale motion."""
    attempts = []
    while True:
        policy.intervention_pending = None
        result = execute(len(attempts))
        attempts.append({'success': result.success, 'seconds': result.duration_s,
                         'error': str(result.error) if result.error else None})
        pending = policy.intervention_pending
        if pending is None:
            return result, attempts
        outcome = policy.request('human_intervention', context=pending)
        policy.intervention_history.append({'context': pending, **outcome})
        if outcome.get('decision') != 'restart_cycle' or outcome.get('scene_restored') is not True:
            return result, attempts
        policy.reset_after_intervention()
