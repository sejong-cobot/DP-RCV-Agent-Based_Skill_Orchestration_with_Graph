"""CPU behavior and native cost-boundary contracts for optional time guidance."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from curobo_v2.native_motion_objective import (
    NativeMotionTimeObjective, PATH_TIME_WEIGHT, path_time_terms,
)


def terms(q, x=None, speeds=None, tcp_speed=1.):
    if x is None:
        x = torch.zeros(q.shape[:-1]+(3,), dtype=q.dtype)
    if speeds is None:
        speeds = torch.ones(6, dtype=q.dtype)
    return path_time_terms(q, x, speeds, torch.tensor(tcp_speed, dtype=q.dtype))


def test_proxy_prefers_shorter_route_with_same_endpoints_and_limits():
    direct = torch.zeros((1, 3, 6), dtype=torch.float64)
    direct[0, :, 0] = torch.tensor([0., .5, 1.])
    detour = direct.clone()
    detour[0, 1, 1] = 1.
    assert terms(detour).sum() > terms(direct).sum()
    # Extra travel on a slower joint is more expensive, with no limit changes.
    speeds = torch.tensor([1., .2, 1., 1., 1., 1.], dtype=torch.float64)
    assert terms(detour, speeds=speeds).sum() > terms(detour).sum()
    torch.testing.assert_close(direct[:, [0, -1]], detour[:, [0, -1]])


def test_proxy_is_in_seconds_and_does_not_reward_slower_timestamps():
    q = torch.zeros((1, 2, 6), dtype=torch.float64)
    q[0, 1, 0] = 1.
    # 1 rad at 0.5 rad/s is approximately two proxy seconds. No trajectory dt
    # enters the objective, so a timing change cannot cheapen a fixed curve.
    value = terms(q, speeds=torch.full((6,), .5, dtype=q.dtype)).sum().item()
    assert abs(value - 2.) < .0002
    assert abs(value*PATH_TIME_WEIGHT - 200.) < .02


def test_tcp_travel_uses_requested_speed_and_favors_no_detour():
    q = torch.zeros((1, 3, 6), dtype=torch.float64)
    x = torch.tensor([[[0., 0., 0.], [.5, 0., 0.], [1., 0., 0.]]], dtype=q.dtype)
    detour = x.clone()
    detour[0, 1, 1] = 1.
    assert terms(q, detour).sum() > terms(q, x).sum()
    assert terms(q, x, tcp_speed=.25).sum() > terms(q, x, tcp_speed=.5).sum()


@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_zero_and_small_motion_have_finite_gradients(dtype):
    for distance in (0., 1.e-10, 1.e-5, 1.):
        q = torch.zeros((2, 4, 6), dtype=dtype)
        q[:, 1:, 0] = distance
        q.requires_grad_()
        x = torch.zeros((2, 4, 3), dtype=dtype, requires_grad=True)
        result = terms(q, x)
        assert result.shape == (2, 4)
        assert torch.isfinite(result).all() and (result >= 0).all()
        result.sum().backward()
        assert torch.isfinite(q.grad).all() and torch.isfinite(x.grad).all()
        if distance == 0:
            assert torch.count_nonzero(result) == 0
            assert torch.count_nonzero(q.grad) == 0


def test_gradient_reduces_a_joint_detour_and_passes_finite_difference():
    q = torch.zeros((1, 3, 6), dtype=torch.float64)
    q[0, :, 0] = torch.tensor([0., .5, 1.])
    q[0, 1, 1] = .4
    q.requires_grad_()
    x = torch.zeros((1, 3, 3), dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b: terms(a, b), (q, x))
    old = terms(q).sum()
    old.backward()
    assert q.grad[0, 1, 1] > 0
    candidate = q.detach().clone()
    candidate[0, 1] -= .01*q.grad[0, 1]
    assert terms(candidate).sum() < old


class Collection:
    def __init__(self):
        self.names, self.values = [], []

    def add(self, value, name):
        self.names.append(name)
        self.values.append(value)


class Manager:
    def __init__(self):
        self.calls = 0

    def compute_costs(self, state, *args, **kwargs):
        self.calls += 1
        collection = Collection()
        collection.add(torch.ones(state.joint_state.position.shape[:-1]+(1,)), 'native_cost')
        return collection


def setup():
    manager, metrics, constraints, ik = (Manager() for _ in range(4))
    rollout = SimpleNamespace(cost_manager=manager, metrics_cost_manager=metrics,
                              constraint_manager=constraints)
    planner = SimpleNamespace(config=SimpleNamespace(device_cfg=SimpleNamespace(device='cpu')),
        trajopt_solver=SimpleNamespace(core=SimpleNamespace(optimizer_rollouts=[rollout, rollout])),
        ik_solver=SimpleNamespace(cost_manager=ik))
    adapter = NativeMotionTimeObjective(planner)
    return adapter, (manager, metrics, constraints, ik)


def state():
    q = torch.zeros((1, 3, 6))
    q[0, :, 0] = torch.tensor([0., .5, 1.])
    return SimpleNamespace(joint_state=SimpleNamespace(position=q),
        tool_poses=SimpleNamespace(tool_frames=['another_tool', 'six_cup_tcp'],
            position=torch.zeros((1, 3, 2, 3))))


def test_only_optimizer_cost_is_extended_once_and_original_costs_unchanged():
    adapter, managers = setup()
    adapter.update(joint_velocity_limits=np.ones(6), speed_limit_m_s=.24)
    value = state()
    collection = managers[0].compute_costs(value)
    assert collection.names == ['native_cost', 'path_time_proxy']
    assert collection.values[-1].shape == collection.values[0].shape == (1, 3, 1)
    assert torch.equal(collection.values[0], torch.ones((1, 3, 1)))
    assert managers[0].calls == 1
    assert adapter.receipt()['optimizer_manager_count'] == 1
    for untouched in managers[1:]:
        assert untouched.compute_costs(value).names == ['native_cost']
    assert adapter.receipt()['native_constraints_changed'] is False


def test_request_limits_update_without_replacing_storage_or_leaking_previous_limits():
    adapter, managers = setup()
    pointers = (adapter.joint_speed.data_ptr(), adapter.tcp_speed.data_ptr(), adapter.enabled.data_ptr())
    adapter.update(joint_velocity_limits=np.ones(6), speed_limit_m_s=.24)
    original = managers[0].compute_costs(state()).values[-1].sum().item()
    adapter.update(joint_velocity_limits=np.full(6, .25), speed_limit_m_s=.05)
    assert managers[0].compute_costs(state()).values[-1].sum().item() > original
    adapter.update(joint_velocity_limits=np.ones(6), speed_limit_m_s=.24)
    assert managers[0].compute_costs(state()).values[-1].sum().item() == original
    assert pointers == (adapter.joint_speed.data_ptr(), adapter.tcp_speed.data_ptr(), adapter.enabled.data_ptr())
    assert adapter.receipt()['requested_limits']['tcp_speed_m_s'] == .24


def test_contact_requests_disable_cost_and_next_free_move_restores_it():
    adapter, managers = setup()
    adapter.update(joint_velocity_limits=np.ones(6), speed_limit_m_s=.24, active=True)
    expected = managers[0].compute_costs(state()).values[-1].clone()
    assert expected.sum() > 0
    adapter.update(joint_velocity_limits=np.ones(6), speed_limit_m_s=.05, active=False)
    assert torch.count_nonzero(managers[0].compute_costs(state()).values[-1]) == 0
    assert adapter.receipt()['active_for_request'] is False
    adapter.update(joint_velocity_limits=np.ones(6), speed_limit_m_s=.24, active=True)
    torch.testing.assert_close(managers[0].compute_costs(state()).values[-1], expected)


@pytest.mark.parametrize('joint,speed', [(np.zeros(6), .2), (np.ones(5), .2),
    (np.full(6, np.nan), .2), (np.ones(6), 0.), (np.ones(6), np.inf)])
def test_invalid_speed_limits_do_not_partially_update_native_buffers(joint, speed):
    adapter, _ = setup()
    before = (adapter.joint_speed.clone(), adapter.tcp_speed.clone())
    with pytest.raises(ValueError, match='finite positive'):
        adapter.update(joint_velocity_limits=joint, speed_limit_m_s=speed)
    torch.testing.assert_close(adapter.joint_speed, before[0])
    torch.testing.assert_close(adapter.tcp_speed, before[1])


def test_client_forwards_cycle_time_only_to_supported_runtime(tmp_path, monkeypatch):
    from curobo_v2 import client
    calls = []
    process = SimpleNamespace(poll=lambda: 0)
    monkeypatch.setattr(client.subprocess, 'Popen', lambda args, **kwargs: calls.append(args) or process)
    monkeypatch.setattr(client.CuroboV2Client, '_read', lambda *args, **kwargs: {'status': 'ready'})
    for objective in ('legacy', 'cycle_time'):
        instance = client.CuroboV2Client(output=tmp_path, runtime_verification='none',
                                        planner_objective=objective)
        assert ('--planner-objective' in calls[-1]) == (objective == 'cycle_time')
        if objective == 'cycle_time':
            assert calls[-1][-2:] == ['--planner-objective', 'cycle_time']
        instance.close()
    for objective in ('invalid', 'cycle_time'):
        with pytest.raises(ValueError):
            client.CuroboV2Client(output=tmp_path, planner_objective=objective)
    assert len(calls) == 2
