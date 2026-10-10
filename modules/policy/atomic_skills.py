"""Typed task skills; primitive evidence remains attached to the actual calls.

Appendix D distinguishes atomic classes from composite graph orchestration.
These classes group command boundaries, never bypass sensor acceptance or
replace a failed primitive with an assumed success.
"""
from dataclasses import asdict, dataclass, field
import json
import time
from typing import Any, Literal


@dataclass(frozen=True)
class SkillResult:
    skill: str
    route: str
    transfer: int
    status: Literal['success', 'failure'] = 'success'
    outputs: dict[str, Any] = field(default_factory=dict)


class AtomicSkill:
    name = ''
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()

    def __init__(self, policy):
        self.policy = policy

    def primitive(self, name):
        # Original run_stage owns exact primitive failure, retries and timing.
        return self.policy.stage_callable(name)()

    def execute(self):
        raise NotImplementedError

    def __call__(self):
        started = time.perf_counter()
        transfer = len(self.policy.completed)
        self._record('start', transfer)
        try:
            value = self.execute()
            result = SkillResult(self.name, value.get('route', 'next'), transfer, outputs=value)
        except Exception as error:
            self._record('failure', transfer, wall_seconds=time.perf_counter() - started,
                         error_type=type(error).__name__, error=str(error),
                         failed_primitive=(self.policy.last_failure or {}).get('stage'))
            raise
        self._record('success', transfer, wall_seconds=time.perf_counter() - started,
                     route=result.route)
        return asdict(result)

    def _record(self, event, transfer, **extra):
        record = {'skill': self.name, 'event': event, 'transfer': transfer,
                  'wall_time_s': time.time(),
                  'timestamp_s': getattr(self.policy, 'last_sensor_state', {}).get('timestamp_s'),
                  **extra}
        with (self.policy.output / 'atomic_events.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')


class SelectGrasp(AtomicSkill):
    name = 'select'
    inputs = ('RGBDFramePair', 'Calibration', 'TaskInventory', 'JointState')
    outputs = ('SelectedCarton', 'AcceptedPose', 'SuctionGrasp', 'FeasibilityReceipt')

    def execute(self):
        return self.primitive('select')


class PickCarton(AtomicSkill):
    name = 'pick'
    inputs = ('SuctionGrasp', 'JointState', 'ObservedCollisionWorld')
    outputs = ('VacuumSeal', 'MeasuredPayload', 'ExecutionReceipt')

    def execute(self):
        # A recovered height observation must not repeat approach or re-grasp.
        if not getattr(self.policy, '_resume_lift_observation_only', False):
            self.primitive('approach')
            self.primitive('grasp')
        return self.primitive('lift')


class TransferPlace(AtomicSkill):
    name = 'transfer_place'
    inputs = ('MeasuredPayload', 'ObservedSupport', 'JointState', 'VacuumSeal')
    outputs = ('PlacementCommand', 'ReleasedPayload', 'ExecutionReceipt')

    def execute(self):
        self.primitive('transport')
        return self.primitive('place')


class VerifyPlacement(AtomicSkill):
    name = 'verify'
    inputs = ('RGBDFramePair', 'PlacementCommand', 'VacuumState')
    outputs = ('ObservedPlacementReceipt', 'TaskInventory')

    def execute(self):
        return self.primitive('verify')


class FinishTask(AtomicSkill):
    name = 'finish'
    inputs = ('TaskInventory', 'RGBDFramePair', 'VacuumState')
    outputs = ('TaskCompletionReceipt',)

    def execute(self):
        return self.primitive('finish')


class Recover(AtomicSkill):
    name = 'recover'
    inputs = ('PrimitiveFailure', 'JointState', 'VacuumState', 'RetryBudget')
    outputs = ('RecoveryRoute', 'FreshEvidence', 'RetryBudget')

    def execute(self):
        decision = self.primitive('diagnose')
        if decision['route'] != 'retry':
            return {'route': 'abort', 'decision': decision}
        self.primitive('reobserve')
        planned = self.primitive('replan')
        route = {'select': 'select', 'lift': 'pick', 'transport': 'transfer_place',
                 'verify': 'verify', 'abort': 'abort'}.get(planned['route'])
        if route is None:
            raise ValueError('Unknown bounded recovery route')
        return {'route': route, 'decision': decision, 'replan': planned}


class SafeAbort(AtomicSkill):
    name = 'safe_abort'
    inputs = ('PrimitiveFailure', 'VacuumState')
    outputs = ('StoppedReceipt',)

    def execute(self):
        return self.primitive('safe_abort')


SKILLS = (SelectGrasp, PickCarton, TransferPlace, VerifyPlacement, FinishTask, Recover, SafeAbort)


def install_atomic_skills(policy):
    for cls in SKILLS:
        policy.tool_registry.register_callable('warehouse.atomic.' + cls.name, cls(policy).__call__,
                                               summary=cls.__name__)
    catalog = {'reference': 'GaP Appendix D typed atomic/composite/primitive distinction',
               'graph': 'graph_optimized/workflow.json',
               'skills': [{'name': cls.name, 'class': cls.__name__, 'inputs': cls.inputs,
                           'outputs': cls.outputs} for cls in SKILLS],
               'primitive_evidence': ['perception/evidence/modules.jsonl',
                                      'perception/sam3/inference.jsonl',
                                      'perception/foundationpose/inference.jsonl',
                                      'perception/graspgen', 'curobo_v2',
                                      'trajectory_commands', 'stage_timings.jsonl'],
               'scope': 'Atomic grouping does not itself certify inference speedup. '
                        'SAM3 boxes and masks come from one real semantic call.'}
    (policy.output / 'atomic_skill_catalog.json').write_text(json.dumps(catalog, indent=2) + '\n')
