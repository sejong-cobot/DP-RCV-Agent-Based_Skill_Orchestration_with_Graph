"""Actual adapter dispatch must preserve commands and per-tick seal guards."""
import ast
import hashlib
import json
from pathlib import Path
from types import MethodType, SimpleNamespace

import numpy as np
import pytest
from compact_spline import encode_compact_spline
from initial_posture import commissioned_home_joints
from kinematics import DOWN, Kinematics
from robot_control import CalibratedGravity
from spline_motion import plan_single_ik_spline


@pytest.fixture(scope='module')
def plan():
    kin = Kinematics()
    q, _ = commissioned_home_joints(kin, [.5, 0., .894], 'mirrored')
    return plan_single_ik_spline(kin, q, [.5, 0., .884], DOWN, speed_limit_m_s=.12,
                                joint_velocity_fraction=.22, bound_mode='interval_correlated')


def adapter(tmp_path, plan, loss, *, feedforward=False):
    tree = ast.parse(Path(__file__).with_name('plant.py').read_text())
    owner = next(x for x in tree.body if isinstance(x, ast.ClassDef) and x.name == 'WarehousePlant')
    names = {'handle', 'command_joints', '_command_drive_target', '_stop_joint_motion'}
    methods = [x for x in owner.body if isinstance(x, ast.FunctionDef) and x.name in names]
    scope = {'np': np, 'json': json, 'hashlib': hashlib, 'ArticulationAction': SimpleNamespace}
    exec(compile(ast.fix_missing_locations(ast.Module(body=methods, type_ignores=[])), 'actual plant adapter', 'exec'), scope)
    model = CalibratedGravity()
    recorded = []
    rates = []
    def apply(action):
        if getattr(action, 'joint_positions', None) is not None:
            recorded.append(action.joint_positions.copy())
        rates.append(getattr(action, 'joint_velocities', None))
    robot = SimpleNamespace(apply_action=apply,
        get_joint_positions=lambda: plan['positions'][0].copy(), get_joint_velocities=lambda: np.zeros(6))
    plant = SimpleNamespace(active=0, gravity_model=model, robots=[robot], nominal_joint_targets=[plan['positions'][0].copy()],
        kin=SimpleNamespace(lower=model.lower, upper=model.upper, velocity=Kinematics().velocity),
        joint_velocity_feedforward=feedforward, velocity_commands=rates, tick=0, output=tmp_path,
        evaluator_state=lambda: [])
    def step(n):
        plant.tick += n
    plant.step = step
    plant.vacuum_ok = lambda: loss is None or plant.tick < loss
    for name in names.intersection(scope):
        setattr(plant, name, MethodType(scope[name], plant))
    return plant, recorded


@pytest.mark.parametrize('loss', [None, 2])
def test_compact_dispatch_preserves_checked_samples_and_first_seal_loss_stop(tmp_path, plan, loss):
    plant, commands = adapter(tmp_path, plan, loss)
    result = plant.handle({'op': 'trajectory', 'compact_spline': encode_compact_spline(plan),
                           'require_vacuum': True})
    points = plan['positions']
    count = len(points) if loss is None else loss
    expected = np.stack([plant.gravity_model.drive_target(q) for q in points[:count]])
    np.testing.assert_allclose(commands[:count], expected, atol=1e-12, rtol=0)
    assert plant.tick == (len(points) + 72 if loss is None else loss)
    assert result['vacuum_ok'] is (loss is None)
    receipt = json.loads((tmp_path / 'motion_audit.jsonl').read_text())
    assert receipt['trajectory_positions_sha256'] == hashlib.sha256(points.tobytes()).hexdigest()
    assert receipt['trajectory_payload_format'] == 'compact_spline'


def test_corrupt_or_ambiguous_packet_never_reaches_actuator(tmp_path, plan):
    plant, commands = adapter(tmp_path, plan, None)
    packet = encode_compact_spline(plan)
    packet['positions_sha256'] = '0' * 64
    with pytest.raises(ValueError):
        plant.handle({'op': 'trajectory', 'compact_spline': packet})
    assert commands == [] and plant.tick == 0
    with pytest.raises(ValueError):
        plant.handle({'op': 'trajectory', 'compact_spline': encode_compact_spline(plan),
                      'positions': plan['positions']})
    assert commands == [] and plant.tick == 0


@pytest.mark.parametrize('loss', [None, 2])
def test_feedforward_uses_curve_velocity_and_resets_hold_on_completion_or_loss(tmp_path, plan, loss):
    from compact_spline_kinematics import decode_compact_spline_kinematics
    plant, _ = adapter(tmp_path, plan, loss, feedforward=True)
    packet = encode_compact_spline(plan)
    exact = decode_compact_spline_kinematics(packet)
    plant.handle({'op': 'trajectory', 'compact_spline': packet, 'require_vacuum': True})
    count = len(plan['positions']) if loss is None else loss
    np.testing.assert_array_equal(np.stack(plant.velocity_commands[:count]), exact['joint_velocities'][:count])
    assert all(np.array_equal(value, np.zeros(6)) for value in plant.velocity_commands[count:])
    assert len(plant.velocity_commands[count:]) > 0


def test_feedforward_contact_exception_clears_nonzero_velocity_target(tmp_path, plan):
    plant, _ = adapter(tmp_path, plan, None, feedforward=True)
    def contact(n):
        plant.tick += n
        if plant.tick == 2:
            raise RuntimeError('physical contact')
    plant.step = contact
    with pytest.raises(RuntimeError, match='physical contact'):
        plant.handle({'op': 'trajectory', 'compact_spline': encode_compact_spline(plan)})
    assert len(plant.velocity_commands) >= 3
    np.testing.assert_array_equal(plant.velocity_commands[-1], np.zeros(6))


def test_contact_with_encoder_overshoot_clears_velocity_without_masking_contact(tmp_path, plan):
    plant, commands = adapter(tmp_path, plan, None, feedforward=True)
    overshoot = plan['positions'][0].copy()
    overshoot[0] = plant.kin.upper[0] + .001
    plant.robots[0].get_joint_positions = lambda: overshoot.copy()
    def contact(n):
        plant.tick += n
        if plant.tick == 2:
            raise RuntimeError('original physical contact')
    plant.step = contact
    with pytest.raises(RuntimeError, match='original physical contact'):
        plant.handle({'op': 'trajectory', 'compact_spline': encode_compact_spline(plan)})
    np.testing.assert_array_equal(plant.velocity_commands[-1], np.zeros(6))
    assert all(np.all(q >= plant.kin.lower) and np.all(q <= plant.kin.upper) for q in commands)
