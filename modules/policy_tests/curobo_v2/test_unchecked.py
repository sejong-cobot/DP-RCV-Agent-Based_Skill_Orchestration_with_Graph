"""Unchecked mode still calls native planning, but no independent approval."""
import importlib
import io
import json
from types import SimpleNamespace
import threading

import numpy as np
import pytest


def lean_module():
    return importlib.import_module('curobo_v2.unchecked')


def test_loaded_orientation_uses_scalar_weight_and_restores_native_metrics():
    import torch
    optimizer_weight = torch.tensor([1.e6, 1.e5])
    metric_weight = torch.tensor([1., 1.])
    ik_weight = torch.tensor([10., 20.])
    def rollout(weight):
        component = SimpleNamespace(_weight=weight)
        return SimpleNamespace(cost_manager=SimpleNamespace(
            has_cost=lambda name: name == 'tool_pose', get_cost=lambda name: component))
    r = rollout(optimizer_weight)
    adapter = lean_module().NativeLoadedLinearOrientation(None,
        rollouts=[('trajopt/optimizer', r), ('trajopt/duplicate', r),
                  ('ik/optimizer', rollout(ik_weight))])
    pointer = optimizer_weight.data_ptr()
    adapter.begin(10000.)
    torch.testing.assert_close(optimizer_weight, torch.tensor([1.e6, 1.e9]))
    torch.testing.assert_close(metric_weight, torch.tensor([1., 1.]))
    torch.testing.assert_close(ik_weight, torch.tensor([10., 20.]))
    assert optimizer_weight.data_ptr() == pointer
    adapter.begin(1.)
    torch.testing.assert_close(optimizer_weight, torch.tensor([1.e6, 1.e5]))


def test_loaded_timing_reserve_preserves_seed_and_native_calls_and_bounds():
    import torch
    dt = torch.tensor([.05940428003668785, .24])
    saved_dt = dt.clone()
    compute_calls, optimize_calls = [], []
    result = object()
    solver = SimpleNamespace(
        compute_trajectory_dt=lambda *a, **kw: compute_calls.append((a, kw)) or dt,
        optimizer=SimpleNamespace(optimize=lambda *a, **kw: optimize_calls.append((a, kw)) or result),
        config=SimpleNamespace(minimum_trajectory_dt=.01, maximum_trajectory_dt=.25))
    reserve = lean_module().NativePostOptimizationTimingReserve(solver)
    reserve.begin(loaded=True)
    assert solver.compute_trajectory_dt('seed', scale_dt=True) is dt
    assert solver.optimizer.optimize('actions') is result
    actual = solver.compute_trajectory_dt('optimized', scale_dt=True)
    torch.testing.assert_close(actual, torch.tensor([.071285136, .25]))
    assert torch.equal(dt, saved_dt)
    assert compute_calls == [(('seed',), {'scale_dt': True}), (('optimized',), {'scale_dt': True})]
    assert optimize_calls == [(('actions',), {})]
    assert reserve.receipt()['post_optimization_dt_calls'] == 1
    assert reserve.receipt()['initial_seed_dt_unchanged'] is True
    # A subsequent request resets the native phase and never inherits a load.
    reserve.begin(loaded=False)
    assert solver.compute_trajectory_dt('next_seed') is dt
    assert solver.optimizer.optimize('next_actions') is result
    assert solver.compute_trajectory_dt('next_optimized') is dt
    assert reserve.receipt()['post_optimization_dt_calls'] == 0
    assert reserve.receipt()['requested_factor'] == 1.


def test_timing_reserve_does_not_advance_when_native_optimizer_raises():
    import torch
    dt = torch.tensor([.05])
    def failed(*args, **kwargs):
        raise RuntimeError('native failure')
    solver = SimpleNamespace(compute_trajectory_dt=lambda *a, **kw: dt,
        optimizer=SimpleNamespace(optimize=failed),
        config=SimpleNamespace(minimum_trajectory_dt=.01, maximum_trajectory_dt=.25))
    reserve = lean_module().NativePostOptimizationTimingReserve(solver)
    reserve.begin(loaded=True)
    with pytest.raises(RuntimeError, match='native failure'):
        solver.optimizer.optimize('actions')
    assert solver.compute_trajectory_dt('seed') is dt
    assert reserve.receipt()['post_optimization_dt_calls'] == 0


def test_native_ik_goal_winding_preserves_pose_and_measured_start():
    """Recorded fourth approach pinned J5 to an unnecessary full revolution."""
    import torch
    from kinematics import Kinematics
    kin = Kinematics()
    start = torch.tensor([[3.162012815, .279451400, -1.798067570,
                           -.000407901, -1.623244166, -6.262914658]], dtype=torch.float64)
    seed = torch.tensor([[[2.003547907, -.677741408, -1.408697486,
                           .003312144, 5.215684891, -3.378189087]]], dtype=torch.float64)
    limits = torch.tensor(np.stack([kin.lower + .02, kin.upper - .02]))
    saved_start, saved_seed = start.clone(), seed.clone()
    selected = lean_module().nearest_revolute_goal_seed(seed, start, limits)
    assert abs(selected[0, 0, 4].item() - (5.215684891 - 2*np.pi)) < 1e-12
    assert abs(selected[0, 0, 4] - start[0, 4]) < .56
    np.testing.assert_allclose(kin.fk(selected[0, 0].numpy()), kin.fk(seed[0, 0].numpy()), atol=1e-12)
    assert torch.all(selected >= limits[0]) and torch.all(selected <= limits[1])
    assert torch.equal(start, saved_start) and torch.equal(seed, saved_seed)


def test_goal_winding_uses_legal_equivalents_without_clipping_angles():
    import torch
    seed = torch.tensor([[[.1, -.254, .4]]], dtype=torch.float64)
    start = torch.tensor([[6.2, -6.26, .7]], dtype=torch.float64)
    # Joint 1 has two legal equivalents; joint 2 cannot take its nearest turn.
    # Joint 3 has no legal equivalent, so native planning must see it unchanged.
    limits = torch.tensor([[-6.3, -6.26, -.1], [6.5, 6.26, .1]], dtype=torch.float64)
    selected = lean_module().nearest_revolute_goal_seed(seed, start, limits)
    np.testing.assert_allclose(selected.numpy(), [[[.1 + 2*np.pi, -.254, .4]]], atol=1e-12)


def test_seed_adapter_calls_native_once_without_changing_current_state_or_options():
    import torch
    current = SimpleNamespace(position=torch.zeros((1, 6)), velocity=torch.full((1, 6), .04))
    seed = torch.tensor([[[0., 0., 0., 0., 5.2, 0.]]])
    limits = torch.tensor([[-6.26]*6, [6.26]*6])
    calls = []
    receipt = {}
    failed = SimpleNamespace(success=np.array([False]))
    native = lambda *args, **kwargs: calls.append((args, kwargs)) or failed
    result = lean_module().solve_pose_with_nearest_seed(native, limits, 'goal', current,
        receipt=receipt,
        seed_config=seed, seed_traj=None, use_implicit_goal=True,
        finetune_attempts=1, finetune_dt_scale=.55)
    assert result is failed and len(calls) == 1
    assert calls[0][0] == ('goal', current)
    assert calls[0][1]['seed_config'] is not seed
    assert seed[0, 0, 4] == torch.tensor(5.2)
    assert receipt['input_goal_q'] == seed.reshape(-1, 6).tolist()
    assert receipt['selected_goal_q'][0][4] < 0.
    assert receipt['policy'] == lean_module().IK_GOAL_SEED_POLICY
    assert torch.equal(current.velocity, torch.full((1, 6), .04))
    assert {key: value for key, value in calls[0][1].items() if key != 'seed_config'} == {
        'seed_traj': None, 'use_implicit_goal': True, 'finetune_attempts': 1, 'finetune_dt_scale': .55}


def test_native_solver_called_once_without_fallback():
    calls = []
    result = SimpleNamespace(success=np.array([True]))
    backend = SimpleNamespace(plan_pose=lambda *a, **kw: calls.append((a, kw)) or result)
    assert lean_module().solve_native_once(backend, 'goal', 'state') is result
    assert calls == [(('goal', 'state'), {'max_attempts': 1})]


@pytest.mark.parametrize('result', [None, SimpleNamespace(success=np.array([False]))])
def test_native_failure_is_not_a_fabricated_plan(result):
    backend = SimpleNamespace(plan_pose=lambda *a, **kw: result)
    with pytest.raises(RuntimeError, match='Native'):
        lean_module().solve_native_once(backend, 'goal', 'state')


def test_native_failure_explains_existing_solver_constraints_without_another_solve():
    calls = []
    constraints = SimpleNamespace(names=['cspace', 'self_collision', 'scene_collision'],
        values=[np.array([0.]), np.array([0., 1.25]), np.array([0.])])
    result = SimpleNamespace(success=np.array([False]),
        position_error=np.array([2e-7]), rotation_error=np.array([4e-7]),
        metrics=SimpleNamespace(costs_and_constraints=SimpleNamespace(constraints=constraints)))
    backend = SimpleNamespace(plan_pose=lambda *a, **kw: calls.append(kw) or result)
    with pytest.raises(RuntimeError) as error:
        lean_module().solve_native_once(backend, 'goal', 'state')
    assert 'self_collision' in str(error.value) and '1.25' in str(error.value)
    assert 'scene_collision' in str(error.value)
    assert calls == [{'max_attempts': 1}]


def test_native_success_does_not_read_metrics_for_logging():
    class Result:
        success = np.array([True])
        @property
        def metrics(self):
            raise AssertionError('No new metrics inspection on the execution path')
    result = Result()
    backend = SimpleNamespace(plan_pose=lambda *a, **kw: result)
    assert lean_module().solve_native_once(backend, 'goal', 'state') is result


def test_packet_keeps_format_without_start_derivative_or_hash_approval():
    packet_module = importlib.import_module('curobo_v2.trajectory_packet')
    arrays = {name: np.full((3, 6), 25.) for name in packet_module.FIELDS}
    packet = packet_module.encode_packet_unchecked(arrays, start_q=np.zeros(6), plan_id='p')
    assert packet['runtime_verification'] == 'none'
    assert packet['checks_run'] == []
    assert packet['array_sha256'] == {}
    decoded = packet_module.decode_packet_unchecked(packet)
    for name in arrays:
        np.testing.assert_array_equal(decoded[name], arrays[name])


def test_unchecked_client_does_not_call_approval_helpers(tmp_path, monkeypatch):
    m = importlib.import_module('curobo_v2.client')
    def forbidden(*a, **kw):
        raise AssertionError('Independent verification called')
    monkeypatch.setattr(m, 'validate_request', forbidden)
    monkeypatch.setattr(m, 'encode_packet', forbidden)
    monkeypatch.setattr(m, 'decode_packet', forbidden)
    arrays = {k: np.full((3, 6), 25.) for k in ('positions', 'velocities', 'accelerations', 'jerks')}
    file = tmp_path / 'plan.npz'
    np.savez(file, **arrays)
    client = m.CuroboV2Client.__new__(m.CuroboV2Client)
    client.runtime_verification = 'none'
    client.output = tmp_path
    client.lock = threading.Lock()
    client.closed = False
    client.plan_timeout_s = 2.
    client.process = SimpleNamespace(stdin=io.StringIO())
    client._read = lambda **kw: {'status': 'success', 'plan_file': str(file), 'plan_id': 'p',
        'start_position': [0., 0., 0.], 'motion_timing': {},
        'evidence': {'runtime_verification': 'none', 'checks_run': []}}
    plan = client.plan(np.zeros(6), np.zeros(3), np.eye(3),
                       speed_limit_m_s=.1, joint_velocity_fraction=.22,
                       orientation_path_weight=1000., goal_q=np.arange(6)/10)
    assert plan['curobo_evidence']['checks_run'] == []
    np.testing.assert_array_equal(plan['positions'], arrays['positions'])
    sent = json.loads(client.process.stdin.getvalue())
    assert sent['request']['orientation_path_weight'] == 1000.
    assert sent['request']['goal_q'] == (np.arange(6)/10).tolist()


def test_sample_time_scale_uses_zone_at_actual_position():
    m = lean_module()
    data = {'velocities': np.zeros((3, 6)), 'accelerations': np.zeros((3, 6)),
            'jerks': np.zeros((3, 6))}
    scale = m.command_time_scale(data, tcp_speed=np.array([.1, .05, .005]),
        fraction=np.array([0., .5, 1.]), speed_limit=.12,
        zones=[{'end_fraction': .9, 'speed_m_s': .12}, {'end_fraction': 1., 'speed_m_s': .01}],
        joint_velocity_limits=np.ones(6))
    assert scale == 1.


@pytest.mark.parametrize('orientation_weight, loaded, joint_home, linear, expected_axes', [
    (None, False, False, False, [0, 0, 0, 1000, 1000, 0]),
    (None, True, False, False, [0, 0, 0, 1, 1, 0]),
    (None, True, False, True, None),
    (None, False, False, True, None),
    (1000., False, False, False, [0, 0, 0, 1000., 1000., 1000.]),
    (1000., False, True, False, [0, 0, 0, 1000., 1000., 1000.]),
    (1000., False, False, True, [0, 0, 0, 1000., 1000., 1000.]),
])
@pytest.mark.parametrize('distance_m', [.01, 1.05])
def test_complete_unchecked_plan_skips_all_external_approvals(
        tmp_path, monkeypatch, orientation_weight, loaded, joint_home, linear, expected_axes, distance_m,
        clock_mode=None, cycle_time=False):
    import torch
    from kinematics import Kinematics
    from curobo_v2 import certificate, fixed_base_guard, payload_acceptance, inertial_calibration
    def forbidden(*args, **kwargs):
        raise AssertionError('External approval must not be called')
    monkeypatch.setattr(certificate, 'cubic_certificate', forbidden)
    monkeypatch.setattr(fixed_base_guard, 'validate_fixed_base_path', forbidden)
    monkeypatch.setattr(payload_acceptance, 'validate_payload_acceptance', forbidden)
    monkeypatch.setattr(inertial_calibration, 'verify_static_gravity', forbidden)
    class Raw:
        knot = torch.zeros((1,16,6))
        knot_dt = torch.tensor([.1])
        def clone(self): return self
        def view(self, *shape): return self
    q = np.array([3.16, .28, -1.8, 0., -1.62, .02])
    data = {key: np.zeros((3,6)) for key in ('positions','velocities','accelerations','jerks')}
    data['positions'][:] = q
    data['jerks'][:] = 25.  # Nominal scaling may run; no post-generation jerk approval.
    calls = []
    result = SimpleNamespace(success=np.array([True]), js_solution=Raw(),
        get_interpolated_plan=lambda: SimpleNamespace(position=torch.as_tensor(data['positions'])))
    criteria_calls = []
    native = SimpleNamespace(plan_pose=lambda *a, **kw: calls.append((a,kw)) or result,
        ik_solver=SimpleNamespace(config=SimpleNamespace(num_seeds=64)),
        update_tool_pose_criteria=lambda value: criteria_calls.append(value),
        trajopt_solver=SimpleNamespace(config=SimpleNamespace(num_seeds=4), auxiliary_rollout=SimpleNamespace(
            transition_model=SimpleNamespace(control_space=3))))
    planner = lean_module().LeanNativePlanner.__new__(lean_module().LeanNativePlanner)
    planner.output, planner.sequence, planner.kin = tmp_path, 0, Kinematics()
    planner.planner = native
    planner.native_goal_seed = {"previous": "pose call"}
    planner.native_pose_solve = lambda *a, **kw: calls.append((a, kw)) or result
    planner.native_lm_seed = {}
    timing_loaded = []
    planner.native_timing = SimpleNamespace(
        begin=lambda **kwargs: timing_loaded.append(kwargs['loaded']),
        receipt=lambda: {'requested_factor': 1.20 if timing_loaded[-1] else 1.})
    orientation_factors = []
    planner.native_orientation = SimpleNamespace(begin=orientation_factors.append)
    objective_requests = []
    if cycle_time:
        planner.planner_objective = 'cycle_time'
        def update_objective(**kwargs):
            assert not calls  # Updated before the existing single native solve.
            objective_requests.append(kwargs)
        planner.native_motion_objective = SimpleNamespace(update=update_objective,
            receipt=lambda: {'name': 'cycle_time', 'active_for_request': not linear})
    planner.Criteria = lambda **kw: kw
    planner.Criteria.linear_motion = lambda **kw: {"linear_parameters": kw}
    planner.GoalToolPose = lambda **kw: kw
    planner.tensor = lambda value: torch.as_tensor(value)
    planner.state = lambda *args: args
    planner._world_payload = lambda request: {'attached': False}
    sample_calls = []
    planner._sample = lambda *args: sample_calls.append(args) or data
    goal = planner.kin.fk(q)[:3,3]+[distance_m,0,0]
    request = {'start_q': q.tolist(), 'start_qd': [.2]*6, 'goal': goal.tolist(),
        'rotation': np.eye(3).tolist(), 'linear': linear, 'world': [], 'payload': {} if loaded else None,
        'speed_limit_m_s': .1, 'joint_velocity_fraction': .22, 'speed_zones': None,
        'orientation_path_weight': orientation_weight}
    if joint_home:
        request['goal_q'] = (q + [0, 0, 0, 0, 0, np.pi]).tolist()
    clock_calls = []
    if clock_mode:
        request['speed_zones'] = [{'end_fraction': .9, 'speed_m_s': .1},
                                  {'end_fraction': 1., 'speed_m_s': .01}]
        if clock_mode == 'uniform_lift':
            request['speed_zones'] = [{'end_fraction': .1, 'speed_m_s': .05},
                                      {'end_fraction': 1., 'speed_m_s': .1}]
        def generate(**kwargs):
            if clock_mode == 'uniform_lift':
                raise AssertionError('Increasing lift zones must retain the existing native generator')
            clock_calls.append(kwargs)
            if clock_mode == 'fallback':
                raise ValueError('No feasible start-preserving spatial clock')
            return dict(data=data, certificate={'test_generation': True},
                **{key: np.zeros((2, 6)) for key in ('native_controls', 'composite_controls',
                   'clock_controls', 'cell_ticks', 'spatial_controls')})
        monkeypatch.setattr(lean_module(), 'spatial_command_clock', generate)
    response = planner.plan(request)
    assert len(calls) == 1
    if cycle_time:
        assert len(objective_requests) == 1
        assert objective_requests[0]['active'] is (not linear)
        assert objective_requests[0]['speed_limit_m_s'] == request['speed_limit_m_s']
        np.testing.assert_array_equal(objective_requests[0]['joint_velocity_limits'],
            planner.kin.velocity*request['joint_velocity_fraction'])
        assert response['evidence']['native_motion_objective']['active_for_request'] is (not linear)
        assert response['motion_timing']['planner_objective'] == 'cycle_time'
    else:
        assert response['evidence']['native_motion_objective'] is None
        assert response['motion_timing']['planner_objective'] == 'legacy'
    assert timing_loaded == [loaded]
    assert response['evidence']['native_timing_reserve']['requested_factor'] == (1.20 if loaded else 1.)
    if joint_home:
        assert calls[0][1]['use_implicit_goal'] is True
        np.testing.assert_array_equal(calls[0][1]['seed_config'].reshape(4, 6),
                                      np.tile(np.asarray(request['goal_q'], np.float32), (4, 1)))
        assert response['evidence']['native_plan_pose_calls'] == 0
        assert response['evidence']['native_ik_calls'] == 0
        assert response['evidence']['native_trajopt_solve_pose_calls'] == 1
        assert response['evidence']['native_ik_goal_seed'] == {}
        for sample in sample_calls:
            np.testing.assert_array_equal(sample[2][0], request['goal_q'])
    else:
        assert calls[0][1] == {'max_attempts': 1}
        assert response['evidence']['native_plan_pose_calls'] == 1
    assert response['evidence']['checks_run'] == []
    if clock_mode == 'uniform_lift':
        assert not clock_calls
        assert response['evidence']['control_sampling_backend'] == 'native_CUDA_uniform_cubic'
        assert response['evidence']['spatial_clock_fallback_reason'] is None
        assert response['evidence']['uniform_sampling_time_reserve_factor'] == 1.01
        assert len(sample_calls) == 2
        assert sample_calls[-1][-1] == int(np.ceil(sample_calls[0][-1]*
            response['evidence']['nominal_clock_scale']))
    elif clock_mode:
        assert len(clock_calls) == 1
        np.testing.assert_array_equal(clock_calls[0]['start_qd'], request['start_qd'])
        if clock_mode == 'local':
            assert response['evidence']['control_sampling_backend'] == 'CPU_quintic_clock_on_native_cubic'
            assert response['evidence']['spatial_clock_generation_bounds'] == {'test_generation': True}
            with np.load(response['evidence']['controls_file']) as saved:
                assert 'native_controls' in saved and 'clock_controls' in saved
        else:
            assert response['evidence']['control_sampling_backend'] == 'native_CUDA_uniform_cubic'
            assert response['evidence']['spatial_clock_fallback_reason'] == 'No feasible start-preserving spatial clock'
    if orientation_weight is not None:
        assert response['evidence']['orientation_path_policy'] == 'full_orientation_guidance'
        assert response['evidence']['native_linear_axis'] is None
    # Empty approaches guide roll/pitch1000, while loaded transit retains1;
    # HOME retains its explicitly requested full-orientation cost.
    if expected_axes is None:
        expected_scale = (100. if distance_m >= 1. else 10.) if loaded else 1.
        if loaded:
            assert criteria_calls[0]['six_cup_tcp'] == {
                'project_distance_to_goal': False,
                'non_terminal_pose_axes_weight_factor': [0., expected_scale, expected_scale, 1., 1., 1.]}
            assert orientation_factors == [expected_scale**2]
        else:
            assert criteria_calls[0]['six_cup_tcp']['linear_parameters'] == {
                'axis': 'x', 'project_distance_to_goal': False,
                'non_terminal_scale': expected_scale}
            assert orientation_factors == [1.]
        assert response['evidence']['native_linear_non_terminal_scale'] == expected_scale
    else:
        assert criteria_calls[0]['six_cup_tcp']['non_terminal_pose_axes_weight_factor'] == expected_axes
        assert orientation_factors == [1.]
    with np.load(response['plan_file']) as saved:
        np.testing.assert_array_equal(saved['jerks'], data['jerks'])


@pytest.mark.parametrize('clock_mode', ['local', 'fallback', 'uniform_lift'])
def test_zoned_unchecked_command_generation_keeps_one_native_solve(tmp_path, monkeypatch, clock_mode):
    test_complete_unchecked_plan_skips_all_external_approvals(
        tmp_path, monkeypatch, None, True, False, True, None, 1.05, clock_mode)


@pytest.mark.parametrize('linear', [False, True])
def test_cycle_time_objective_updates_before_single_solve_and_disables_for_linear(tmp_path, monkeypatch, linear):
    test_complete_unchecked_plan_skips_all_external_approvals(
        tmp_path, monkeypatch, None, True, False, linear, None if linear else [0,0,0,1,1,0],
        1.05, cycle_time=True)


@pytest.mark.parametrize('seed_count', [1, 4])
def test_joint_home_is_one_direct_native_solve_with_exact_goal_and_actual_state(seed_count):
    import torch
    current = SimpleNamespace(position=torch.tensor([[0., 0., 0., 0., 0., -6.2]]),
                              velocity=torch.full((1, 6), .04))
    goal_q = torch.tensor([[[0., 0., 0., 0., 0., -3.12]]])
    calls = []
    result = SimpleNamespace(success=np.array([True]))
    def forbidden(*args, **kwargs):
        raise AssertionError('HOME must not invoke Cartesian IK or winding adaptation')
    backend = SimpleNamespace(plan_pose=forbidden,
        trajopt_solver=SimpleNamespace(config=SimpleNamespace(num_seeds=seed_count)))
    native = lambda *args, **kwargs: calls.append((args, kwargs)) or result
    actual = lean_module().solve_native_once(backend, 'goal', current,
        goal_q=goal_q, native_pose_solve=native)
    assert actual is result and len(calls) == 1
    assert calls[0][0] == ('goal', current)
    native_seed = calls[0][1]['seed_config']
    assert native_seed.shape == (1, seed_count, 6)
    assert native_seed.data_ptr() != goal_q.data_ptr()
    torch.testing.assert_close(native_seed, goal_q.expand(1, seed_count, 6))
    assert calls[0][1]['use_implicit_goal'] is True
    assert calls[0][1]['finetune_attempts'] == 1
    assert calls[0][1]['finetune_dt_scale'] == .55
    assert torch.equal(current.velocity, torch.full((1, 6), .04))
    assert current.position[0, 5] == torch.tensor(-6.2)


def test_joint_home_native_failure_propagates_without_pose_fallback():
    import torch
    def forbidden(*args, **kwargs):
        raise AssertionError('No Cartesian fallback after joint HOME failure')
    backend = SimpleNamespace(plan_pose=forbidden,
        trajopt_solver=SimpleNamespace(config=SimpleNamespace(num_seeds=4)))
    calls = []
    native = lambda *a, **kw: calls.append((a, kw)) or SimpleNamespace(success=np.array([False]))
    with pytest.raises(RuntimeError, match='Native'):
        lean_module().solve_native_once(backend, 'goal', 'actual state',
            goal_q=torch.zeros((1, 1, 6)), native_pose_solve=native)
    assert len(calls) == 1


@pytest.mark.parametrize('seed_count', [32, 64])
def test_lm_seed_winding_is_normalized_before_native_ranking_without_new_ik(seed_count):
    import copy
    import torch
    raw_q = torch.zeros((1, seed_count, 6)); raw_q[..., 4] = 5.215685
    raw_q[..., 0] = -4.279638
    class JointState:
        def __init__(self, q): self.position = q
        def clone(self): return copy.deepcopy(self)
    raw = SimpleNamespace(solution=raw_q.clone(), js_solution=JointState(raw_q.clone()),
        success=torch.ones((1, seed_count), dtype=torch.bool), solve_time=.123)
    current = SimpleNamespace(position=torch.tensor([[3.162, .279, -1.798, 0., -1.623, .02]]))
    limits = torch.tensor([[-6.28319]*6, [6.28319]*6])
    calls = []; receipt = {}
    native = lambda **kw: calls.append(kw) or raw
    result = lean_module().solve_lm_with_nearest_seeds(native, limits,
        current_state=current, return_seeds=seed_count, goal_tool_poses='goal', receipt=receipt)
    assert len(calls) == 1 and calls[0]['return_seeds'] == seed_count
    assert calls[0]['current_state'] is current
    assert result is not raw and result.js_solution is not raw.js_solution
    assert torch.equal(raw.solution, raw_q) and torch.equal(raw.js_solution.position, raw_q)
    assert torch.equal(result.solution, result.js_solution.position)
    assert result.success is raw.success and result.solve_time == raw.solve_time
    assert result.solution.shape == (1, seed_count, 6)
    assert torch.all(result.solution[..., 0] > 2.) and torch.all(result.solution[..., 4] < -1.)
    assert receipt['seed_count_per_batch'] == seed_count
    assert receipt['changed_joint_count'] == seed_count*2


def stopping_solver():
    class Core:
        def __init__(self):
            self.config = SimpleNamespace(fixed_iters=True, num_iters=100, inner_iters=25,
                cost_delta_threshold=0., cost_relative_threshold=0., convergence_iteration=10,
                converged_ratio=.8, return_best_action=True, minimum_iters=None)
            self.calls = []
        def _dispatch(self, method, *args, **kwargs):
            self.calls.append((method, args, kwargs))
            return args[0] if args else None
    class Optimizer:
        def __init__(self): self._core = Core()
        def optimize(self, seed, *, fail=False):
            self._core._dispatch('_prepare_initial_iteration_state', seed)
            for step in range(self._core.config.num_iters//self._core.config.inner_iters):
                self._core._dispatch('_opt_iters', seed, stage=step)
                if fail and step == 1: raise RuntimeError('native optimize failure')
            return seed
    return SimpleNamespace(optimizer=SimpleNamespace(optimizers=[Optimizer()]))


def test_native_stagnation_only_changes_fixed_flag_and_preserves_return_value():
    from curobo_v2.native_convergence import NativeConvergenceStopping
    solver = stopping_solver()
    other = stopping_solver()
    optimizer = solver.optimizer.optimizers[0]
    before = vars(optimizer._core.config).copy()
    controller = NativeConvergenceStopping(solver)
    assert vars(optimizer._core.config) == dict(before, fixed_iters=False)
    assert other.optimizer.optimizers[0]._core.config.fixed_iters is True
    token = object()
    controller.begin()
    assert optimizer.optimize(token) is token
    row = controller.receipt()['optimizer_calls'][0]
    assert row['maximum_iterations'] == row['iterations_executed'] == 100
    assert row['graph_batches_executed'] == 4 and row['returned'] is True
    assert len(optimizer._core.calls) == 5
    assert optimizer._core.calls[0] == ('_prepare_initial_iteration_state', (token,), {})
    assert optimizer._core.calls[-1] == ('_opt_iters', (token,), {'stage': 3})


def test_native_stagnation_records_each_finetune_budget_and_freezes_receipts():
    from curobo_v2.native_convergence import NativeConvergenceStopping
    solver = stopping_solver()
    optimizer = solver.optimizer.optimizers[0]
    controller = NativeConvergenceStopping(solver)
    controller.begin()
    optimizer.optimize(object())
    first = controller.receipt()
    optimizer._core.config.num_iters = 50
    optimizer.optimize(object())
    receipt = controller.receipt()
    assert [r['iterations_executed'] for r in receipt['optimizer_calls']] == [100, 50]
    assert [r['maximum_iterations'] for r in receipt['optimizer_calls']] == [100, 50]
    assert len(first['optimizer_calls']) == 1
    controller.begin()
    assert controller.receipt()['optimizer_calls'] == []
    assert len(receipt['optimizer_calls']) == 2


def test_native_stagnation_preserves_exception_and_counts_completed_dispatches():
    from curobo_v2.native_convergence import NativeConvergenceStopping
    solver = stopping_solver()
    controller = NativeConvergenceStopping(solver)
    with pytest.raises(RuntimeError, match='native optimize failure'):
        solver.optimizer.optimizers[0].optimize(object(), fail=True)
    row = controller.receipt()['optimizer_calls'][0]
    assert row['returned'] is False and row['iterations_executed'] == 50


def test_native_stagnation_rejects_missing_native_optimizer():
    from curobo_v2.native_convergence import NativeConvergenceStopping
    with pytest.raises(ValueError, match='Native trajectory gradient optimizer required'):
        NativeConvergenceStopping(SimpleNamespace(optimizer=SimpleNamespace(optimizers=[])))
