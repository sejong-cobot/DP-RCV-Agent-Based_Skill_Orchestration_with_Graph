"""The requested forward-only policy must not interpret telemetry as acceptance."""
import json
from pathlib import Path
from types import SimpleNamespace

import gap
import numpy as np
import pytest
from gap_core.tools import ToolRegistry
from scipy.spatial.transform import Rotation

from unchecked_worker import UncheckedWarehousePolicy, install_skills, make_destination_grid


# First observed HOME encoders from the closed release_full24_02 request 0.
OBSERVED_HOME_Q = np.array([3.1619935035705566, .2794540524482727,
    -1.798068881034851, -.0004078882629983127, -1.623253345489502, .02017580345273018])


def close_velocity_reply():
    from unchecked_plant import close_velocity_estimate
    rate = np.array([.001, -.002, .003, -.004, .005, -.006])
    samples = [{'timestamp_s': i/240, 'joint_positions': (OBSERVED_HOME_Q + rate*i/240).tolist(),
                'raw_joint_velocities': [.06]*6} for i in range(9)]
    reply = {'joint_positions': np.asarray(samples[-1]['joint_positions']),
             'joint_velocities': np.full(6, .06), 'vacuum_ok': False}
    reply['joint_velocity_estimate'] = close_velocity_estimate(samples, reply, 8/240)
    return reply, rate


def policy_with_close_response():
    reply, rate = close_velocity_reply()
    p = UncheckedWarehousePolicy.__new__(UncheckedWarehousePolicy)
    p.last_sensor_state = {}
    p.conn = SimpleNamespace(send=lambda message: None, recv=lambda: {'ok': True, 'data': reply})
    p.request('vacuum', closed=True)
    return p, reply, rate


def test_close_velocity_is_used_only_once_for_loaded_lift_and_preserves_raw_state():
    p, reply, rate = policy_with_close_response()
    selected, receipt = p._motion_start_velocity(operation='lift', loaded=True, departure_contact=True)
    np.testing.assert_allclose(selected, rate, atol=2e-13, rtol=0)
    np.testing.assert_array_equal(p.qd, reply['joint_velocities'])
    np.testing.assert_array_equal(p.last_sensor_state['joint_velocities'], reply['joint_velocities'])
    assert 'joint_velocity_estimate' not in p.last_sensor_state
    assert receipt['source'] == 'vacuum_close_encoder_window' and receipt['estimator_used'] is True
    assert receipt['estimate']['samples'] == reply['joint_velocity_estimate']['samples']
    again, proof = p._motion_start_velocity(operation='lift', loaded=True, departure_contact=True)
    np.testing.assert_array_equal(again, reply['joint_velocities'])
    assert proof['fallback_reason'] == 'no_current_close_estimate'


@pytest.mark.parametrize('operation,loaded,departure', [
    ('approach.contact', False, False), ('transfer', True, False), ('lift', False, True),
])
def test_other_motion_consumes_close_estimate_without_using_it(operation, loaded, departure):
    p, reply, _ = policy_with_close_response()
    actual, receipt = p._motion_start_velocity(operation=operation, loaded=loaded, departure_contact=departure)
    np.testing.assert_array_equal(actual, reply['joint_velocities'])
    assert receipt['fallback_reason'] == 'not_loaded_source_departure'
    assert p._close_velocity_estimate is None


@pytest.mark.parametrize('operation,kwargs', [('wait', {'steps': 1}), ('vacuum', {'closed': False}),
                                           ('trajectory', {}), ('observe', {})])
def test_any_new_ipc_command_invalidates_the_close_estimate(operation, kwargs):
    p, reply, _ = policy_with_close_response()
    # Even an accidentally repeated estimate in another response cannot renew it.
    p.request(operation, **kwargs)
    actual, receipt = p._motion_start_velocity(operation='lift', loaded=True, departure_contact=True)
    np.testing.assert_array_equal(actual, reply['joint_velocities'])
    assert receipt['fallback_reason'] == 'no_current_close_estimate'


def test_invalid_or_mismatched_close_estimate_falls_back_without_zeroing_velocity():
    for reason in ('unavailable', 'position_changed', 'velocity_changed', 'nonfinite'):
        p, _, _ = policy_with_close_response()
        if reason == 'unavailable':
            p._close_velocity_estimate.update(available=False, fallback_reason='nonconsecutive_physics_timestamps')
        elif reason == 'position_changed': p.q[0] += .001
        elif reason == 'velocity_changed': p.qd[0] += .001
        else: p._close_velocity_estimate['joint_velocities'][0] = float('nan')
        actual, receipt = p._motion_start_velocity(operation='lift', loaded=True, departure_contact=True)
        np.testing.assert_array_equal(actual, p.qd)
        assert receipt['estimator_used'] is False and receipt['fallback_reason']
        json.dumps(receipt, allow_nan=False)


def test_failed_lift_plan_records_raw_and_selected_velocity_before_native_failure(tmp_path):
    p, reply, rate = policy_with_close_response()
    p.output, p.completed, p.trajectory_dispatch_count = tmp_path, [], 2
    p.selected_proposal_index = 0
    p.world = lambda: [{'name': 'observed_source_0'}]
    p.payload = lambda: {'mass_kg': 3.}
    def fail_plan(q, goal, rotation, **kwargs):
        np.testing.assert_allclose(kwargs['start_qd'], rate, atol=2e-13)
        raise RuntimeError('native failure retained')
    p.curobo_planner = SimpleNamespace(plan=fail_plan)
    with pytest.raises(RuntimeError, match='native failure retained'):
        p.move([.4, .2, .5], np.eye(3), loaded=True, linear=True,
               departure_contact=True, operation='lift')
    saved = json.loads((tmp_path/'planning_boundaries.jsonl').read_text())
    assert saved['operation'] == 'lift' and saved['sequence'] == 2
    np.testing.assert_array_equal(saved['start_q'], p.q)
    proof = saved['velocity_boundary']
    assert proof['source'] == 'vacuum_close_encoder_window'
    np.testing.assert_array_equal(proof['raw_joint_velocities'], reply['joint_velocities'])
    np.testing.assert_allclose(proof['selected_joint_velocities'], rate, atol=2e-13)
    assert p._close_velocity_estimate is None


def test_pick_binds_same_observed_box_to_close_encoders_without_a_gate(tmp_path):
    p = UncheckedWarehousePolicy.__new__(UncheckedWarehousePolicy)
    p.output, p.completed = tmp_path, []
    p.q, p.qd, p.clearance = np.zeros(6), np.zeros(6), .65
    p.last_sensor_state = {'vacuum_ok': False, 'timestamp_s': 2.}
    p.pick_tcp = np.eye(4); p.pick_tcp[:3, 3] = [.4, -.3, .1]
    actual = p.pick_tcp.copy()
    actual[:3, :3] = Rotation.from_euler('y', .02, degrees=True).as_matrix()
    actual[:3, 3] += [.0001, 0., -.0003]
    observed = np.eye(4); observed[:3, 3] = [.41, -.3, .099]
    p.current = {'pose': observed.copy(), 'size': [.4, .3, .24]}
    p.desired_top = np.eye(4); p.desired_top[:3, 3] = [.5, .5, -.46]
    p.grasp_tcp_to_top = np.linalg.inv(p.pick_tcp) @ observed
    p.release_tcp = p.desired_top @ np.linalg.inv(p.grasp_tcp_to_top)
    p.kin = SimpleNamespace(fk=lambda q: actual.copy())
    calls = []
    p.move = lambda *args, **kwargs: calls.append(('move', args, kwargs))
    def request(op, **kwargs):
        calls.append((op, kwargs))
        p.q = np.ones(6)*.01
        return {'vacuum_ok': False}
    p.request = request
    p.pick()
    assert [x[0] for x in calls] == ['move', 'move', 'vacuum', 'move']
    assert calls[-1][2]['departure_contact'] is True
    assert all(not x[2].get('departure_contact', False) for x in calls[:2])
    np.testing.assert_allclose(actual @ p.grasp_tcp_to_top, observed, atol=1e-14)
    np.testing.assert_allclose(p.release_tcp @ p.grasp_tcp_to_top, p.desired_top, atol=1e-14)
    np.testing.assert_array_equal(p.current['pose'], observed)
    receipt = json.loads((tmp_path/'payload_attachment_model.jsonl').read_text())
    assert receipt['frame_source'] == 'same_observed_box_in_close_encoder_tcp'
    assert receipt['verification_performed'] is False
    assert receipt['actual_close_joint_positions'] == [.01]*6


def test_inferred_support_does_not_intersect_the_same_selected_fp_box():
    """Reproduces the archived 1.019 mm payload/support start overlap."""
    data = json.loads((Path(__file__).parent / 'fixtures/unchecked_source_contact.json').read_text())
    p = UncheckedWarehousePolicy.__new__(UncheckedWarehousePolicy)
    p.current = {'size': np.array(data['selected_dimensions']),
                 'pose': np.array(data['selected_top_pose'])}
    measured = np.array(data['observed_top_pose'])
    p.selected_proposal_index = 0
    p.observed_source_tops = [{'top': measured[:3, 3], 'size': data['observed_dimensions'],
                              'pose': measured}]
    p.recipe = {'commissioned_collision_cuboids': [], 'source_pallet_deck_z': data['pallet_deck_z']}
    p.placement_history = []
    support = p.world()[0]
    sp = np.asarray(support['pose'])
    spheres = np.asarray(data['start_payload_spheres'])
    local = (spheres[:, :3] - sp[:3]) @ Rotation.from_quat(sp[[4, 5, 6, 3]]).as_matrix()
    delta = np.abs(local) - np.asarray(support['dims'])/2
    gap = (np.linalg.norm(np.maximum(delta, 0), axis=1)
           + np.minimum(np.max(delta, axis=1), 0) - spheres[:, 3])
    assert gap.min() > .0008, f'Carried box still intersects inferred support: {gap.min()} m'
    assert .0019 < .01992016304866917-(sp[2]+support['dims'][2]/2) < .0021
    np.testing.assert_allclose(sp[:2], [.40996313095092773, -.39288729429244995])
    np.testing.assert_allclose(support['dims'][:2], [.39710691571235657, .29624584317207336])
    assert abs(sp[2]-support['dims'][2]/2-data['pallet_deck_z']) < 1e-12


def test_source_contact_geometry_never_lowers_other_stacks_or_known_pallets():
    p = UncheckedWarehousePolicy.__new__(UncheckedWarehousePolicy)
    p.current = {'size': np.array([.4, .3, .24]), 'pose': np.eye(4)}
    p.current['pose'][:3, 3] = [.4, -.4, .26]
    p.current['pose'][:3, :3] = Rotation.from_euler('y', .5, degrees=True).as_matrix()
    measured = np.eye(4); measured[:3, 3] = [.4, -.4, .26]
    p.observed_source_tops = [{'top': measured[:3, 3], 'size': [.4, .3, .001], 'pose': measured}]
    pallet = {'name': 'commissioned_source_pallet', 'pose': [.5, -.5, -.775, 1, 0, 0, 0],
              'dims': [1.1, 1.1, .15]}
    p.recipe = {'commissioned_collision_cuboids': [pallet], 'source_pallet_deck_z': -.7}
    p.placement_history = []
    p.selected_proposal_index = None
    world = p.world()
    assert world[0] == pallet
    assert abs(world[1]['pose'][2]+world[1]['dims'][2]/2-.26) < 1e-12
    p.selected_proposal_index = 0
    assert p.world()[0] == pallet


def test_actual_gap_graph_has_no_verification_or_recovery_even_with_false_seal(tmp_path):
    p = SimpleNamespace(output=tmp_path, tool_registry=ToolRegistry(), completed=[],
                        last_sensor_state={'vacuum_ok': False}, calls=[], limit=2)
    stages = ('cycle', 'segment', 'select_target', 'estimate_pose', 'estimate_grasp',
              'approach', 'suction', 'lift', 'transfer', 'descend', 'release', 'home',
              'advance', 'finish')
    for name in stages:
        def call(name=name):
            p.calls.append(name)
            if name == 'cycle':
                return {'route': 'done' if len(p.completed) == p.limit else 'next'}
            if name == 'advance':
                p.completed.append({'command_sequence_complete': True, 'placement_verified': False})
            return {'route': 'next', 'placement_verified': False}
        setattr(p, name, call)
    install_skills(p)
    result = gap.execute(Path(__file__).parent / 'graph_unchecked', p,
                         trace_dir=tmp_path / 'trace', max_node_workers=1, checkpoints='off')
    assert result.success, result.error
    assert p.calls == list(stages[:-1]) * 2 + ['cycle', 'finish']
    assert all(row['placement_verified'] is False for row in p.completed)
    graph = json.loads((Path(__file__).parent / 'graph_unchecked/workflow.json').read_text())
    assert not {'verify', 'recover', 'safe_abort', 'diagnose', 'reobserve'} & set(graph['nodes'])


def test_move_plans_once_and_executes_without_vacuum_or_endpoint_gate(tmp_path):
    p = UncheckedWarehousePolicy.__new__(UncheckedWarehousePolicy)
    p.output = tmp_path
    p.q = np.arange(6) / 10
    p.qd = np.ones(6) * .04  # Deliberately not a legacy settled boundary.
    p.completed = []
    p.trajectory_dispatch_count = 0
    p.current = None
    p.observed_source_tops = []
    p.placement_history = []
    p.recipe = {'commissioned_collision_cuboids': []}
    p.last_sensor_state = {'vacuum_ok': False}
    p.motion_records = []
    calls = []
    packet = {'runtime_verification': 'none'}
    def plan(q, goal, rotation, **kwargs):
        calls.append(('plan', q.copy(), kwargs['start_qd'].copy()))
        return {'packet': packet, 'curobo_evidence': {'runtime_verification': 'none'},
                'positions': np.array([q, q + .5]), 'velocities': np.zeros((2, 6)),
                'accelerations': np.zeros((2, 6)), 'jerks': np.zeros((2, 6)),
                'motion_timing': {'commanded_motion_sim_seconds': 1 / 240}}
    p.curobo_planner = SimpleNamespace(plan=plan)
    def request(op, **kwargs):
        calls.append((op, kwargs))
        return {'vacuum_ok': False, 'joint_positions': np.zeros(6), 'joint_velocities': np.ones(6)}
    p.request = request
    p.move([.4, .2, .5], np.eye(3), loaded=False)
    assert [row[0] for row in calls] == ['plan', 'trajectory']
    np.testing.assert_array_equal(calls[0][2], np.ones(6) * .04)
    assert calls[1][1] == {'curobo_v2': packet}
    assert p.motion_records[0]['runtime_verification'] == 'none'


def test_observed_size_pattern_preserves_clearance_and_four_layer_capacity():
    """The old zero-clearance 2x4 grid blocks the fourth loaded descent."""
    pallet = {'name': 'commissioned_target_pallet',
              'pose': [.705, .585, -.778, 1., 0., 0., 0.], 'dims': [.8, 1.2, .144]}
    size = np.array([.39904933499573225, .29904871780768794, .2400694591030419])
    original = json.loads(json.dumps(pallet))
    slots, yaws, pattern = make_destination_grid(pallet, size)
    assert len(slots) == 6
    assert len(set(np.round(yaws, 6))) == 2
    assert pattern['clearance_m'] == .020
    assert pattern['name'] == 'pinwheel_plus_pair'
    assert pallet == original
    np.testing.assert_allclose(slots[:, 2], -.706)
    assert 4 * size[2] < 1.2
    footprints = np.array([np.abs(Rotation.from_euler('z', yaw).as_matrix()[:2, :2])
                           @ size[:2] for yaw in yaws])
    lower, upper = slots[:, :2] - footprints / 2, slots[:, :2] + footprints / 2
    pallet_lower = np.array([.305, -.015])
    pallet_upper = np.array([1.105, 1.185])
    assert np.min(lower - pallet_lower) > .030
    assert np.min(pallet_upper - upper) > .030
    for i in range(6):
        for j in range(i):
            gap = np.maximum(lower[i] - upper[j], lower[j] - upper[i]).max()
            assert gap >= .020 - 1e-12, (i, j, gap)
    distance = np.linalg.norm(slots[:, :2], axis=1)
    assert np.all(np.diff(distance) >= 0)


def test_regular_pattern_also_reserves_clearance_for_other_box_sizes():
    pallet = {'pose': [.6, .6, -.075, 1., 0., 0., 0.], 'dims': [.8, 1.2, .15]}
    slots, yaws, pattern = make_destination_grid(pallet, [.2, .2, .2])
    assert len(slots) == 15  # 3x5 with 20 mm gaps, not the old tight 4x6.
    assert pattern['name'] == 'regular'
    assert pattern['grid_counts'] == [3, 5]
    assert np.all(yaws == 0)


def test_return_plan_contains_commanded_carton_without_any_observation():
    p = UncheckedWarehousePolicy.__new__(UncheckedWarehousePolicy)
    p.release_tcp = np.eye(4)
    p.release_tcp[:3, 3] = [.5, .3, -.1]
    p.desired_top = p.release_tcp.copy()
    p.clearance = .9
    p.current = {'size': [.4, .3, .24]}
    p.q = np.zeros(6)
    p.initial_home_q = p.q.copy()
    p.kin = SimpleNamespace(fk=lambda q: np.eye(4), lower=np.full(6, -2*np.pi),
                            upper=np.full(6, 2*np.pi))
    p.recipe = {'home_tcp': [0., 0., 1.], 'commissioned_collision_cuboids': []}
    p.placement_history, p.observed_source_tops = [], []
    calls = []
    def move(position, rotation, **kwargs):
        calls.append(('move', p.world()))
    def request(op, **kwargs):
        assert op == 'vacuum' and kwargs == {'closed': False}
        calls.append((op, kwargs))
        return {'vacuum_ok': False}
    p.move, p.request = move, request
    result = p.transfer_place()
    assert [entry[0] for entry in calls] == ['move', 'move', 'vacuum', 'move']
    assert len(calls[-1][1]) == 1
    assert calls[-1][1][0]['name'] == 'commanded_target_0'
    np.testing.assert_allclose(calls[-1][1][0]['pose'][:3], [.5, .3, -.22])
    assert result['placement_verified'] is False
    assert p.placement_history[0]['geometry_source'] == 'unverified_release_command'


def test_release_command_clears_cup_cover_without_erasing_expected_resting_carton():
    data = json.loads((Path(__file__).parent / 'fixtures/unchecked_release_contact.json').read_text())
    p = UncheckedWarehousePolicy.__new__(UncheckedWarehousePolicy)
    p.release_tcp = np.array(data['nominal_tcp_pose'])
    box = data['target_box']
    p.desired_top = np.eye(4)
    p.desired_top[:3, :3] = box['rotation']
    p.desired_top[:3, 3] = np.array(box['center']) + [0., 0., box['dims'][2]/2]
    p.current = {'size': box['dims']}
    p.clearance, p.q = .894, np.zeros(6)
    p.initial_home_q = p.q.copy()
    p.kin = SimpleNamespace(fk=lambda q: np.eye(4), lower=np.full(6, -2*np.pi),
                            upper=np.full(6, 2*np.pi))
    p.recipe = {'home_tcp': [0., 0., 1.], 'commissioned_collision_cuboids': []}
    p.placement_history, p.observed_source_tops = [], []
    moves, commands = [], []
    p.move = lambda position, rotation, **kw: moves.append(np.array(position))
    p.request = lambda op, **kw: commands.append((op, kw)) or {'vacuum_ok': False}
    result = p.transfer_place()
    gap = (moves[1][2] - p.release_tcp[2, 3]
           + data['minimum_tool_sphere_gap_at_nominal_release_m'])
    assert gap > .0045, f'HOME would start with cup/placed-box overlap: {gap} m'
    assert len(moves) == 3 and commands == [('vacuum', {'closed': False})]
    obstacle = p.world()[0]
    np.testing.assert_allclose(obstacle['pose'][:3], box['center'])
    np.testing.assert_allclose(obstacle['dims'], box['dims'])
    np.testing.assert_allclose(moves[1][:2], p.release_tcp[:2, 3])
    assert result['placement_verified'] is False


def test_home_avoids_unnecessary_half_turn_of_symmetric_empty_tool():
    from kinematics import Kinematics
    data = json.loads((Path(__file__).parent / 'fixtures/unchecked_home_orientation.json').read_text())
    p = UncheckedWarehousePolicy.__new__(UncheckedWarehousePolicy)
    p.kin, p.q = Kinematics(), np.array(data['start_q'])
    p.initial_home_q = OBSERVED_HOME_Q.copy()
    current = p.kin.fk(p.q)
    p.release_tcp, p.desired_top = current.copy(), current.copy()
    p.clearance = .894
    p.current = {'size': [.4, .3, .24]}
    p.recipe = {'home_tcp': data['goal'], 'commissioned_collision_cuboids': []}
    p.placement_history, p.observed_source_tops = [], []
    calls = []
    p.move = lambda position, rotation, **kw: calls.append((np.array(position), np.array(rotation), kw))
    p.request = lambda op, **kw: {'vacuum_ok': False}
    p.transfer_place()
    angle = Rotation.from_matrix(current[:3, :3].T @ calls[-1][1]).magnitude()
    assert np.rad2deg(angle) < 8., f'Unnecessary HOME turn remains: {np.rad2deg(angle)} degrees'
    assert len(calls) == 3
    expected_q = OBSERVED_HOME_Q.copy()
    expected_q[5] += np.pi
    expected_pose = p.kin.fk(expected_q)
    np.testing.assert_allclose(calls[-1][0], expected_pose[:3, 3], atol=1e-12)
    np.testing.assert_allclose(calls[-1][1], expected_pose[:3, :3], atol=1e-12)
    np.testing.assert_array_equal(calls[-1][2]['goal_q'], expected_q)
    assert calls[-1][2]['orientation_path_weight'] == 1000.
    assert np.linalg.norm(calls[-1][0] - data['goal']) < .0001
    np.testing.assert_array_equal(p.initial_home_q, OBSERVED_HOME_Q)
    np.testing.assert_array_equal(p.q, data['start_q'])


def test_home_joint_family_chooses_nearest_legal_half_turn_without_wrapping_encoders():
    from unchecked_worker import nearest_home_joint_goal
    from kinematics import Kinematics
    kin = Kinematics()
    reference = OBSERVED_HOME_Q.copy()
    reference.setflags(write=False)
    for current_offset, expected_offset in ((-4.8, -np.pi), (.1, 0.), (4.8, np.pi)):
        current = reference.copy()
        current[0] = 4.2  # A measured angle beyond pi must remain unchanged.
        current[5] += current_offset
        before = current.copy()
        selected = nearest_home_joint_goal(reference, current, kin.lower, kin.upper)
        expected = reference.copy()
        expected[5] += expected_offset
        np.testing.assert_array_equal(selected, expected)
        np.testing.assert_array_equal(current, before)
        np.testing.assert_array_equal(reference, OBSERVED_HOME_Q)
        assert not np.shares_memory(selected, reference)
        assert not np.shares_memory(selected, current)

    lower, upper = kin.lower.copy(), kin.upper.copy()
    lower[5], upper[5] = reference[5] - np.pi/2, reference[5] + np.pi/2
    lower_before, upper_before = lower.copy(), upper.copy()
    selected = nearest_home_joint_goal(reference, current, lower, upper)
    np.testing.assert_array_equal(selected, reference)
    np.testing.assert_array_equal(lower, lower_before)
    np.testing.assert_array_equal(upper, upper_before)


def test_home_joint_family_has_one_tcp_position_axis_and_two_yaw_orientations():
    from unchecked_worker import nearest_home_joint_goal
    from kinematics import Kinematics
    kin = Kinematics()
    poses = []
    for offset in (-4.8, 0., 4.8):
        current = OBSERVED_HOME_Q.copy()
        current[5] += offset
        goal = nearest_home_joint_goal(OBSERVED_HOME_Q, current, kin.lower, kin.upper)
        poses.append(kin.fk(goal))
    for pose in poses:
        np.testing.assert_allclose(pose[:3, 3], poses[1][:3, 3], atol=1e-12)
        np.testing.assert_allclose(pose[:3, 2], poses[1][:3, 2], atol=1e-12)
    np.testing.assert_allclose(poses[0][:3, :3], poses[2][:3, :3], atol=1e-12)
    angle = Rotation.from_matrix(poses[0][:3, :3].T @ poses[1][:3, :3]).magnitude()
    assert abs(angle - np.pi) < 1e-12


def test_initial_home_encoders_are_cached_once_from_first_observation():
    p = UncheckedWarehousePolicy.__new__(UncheckedWarehousePolicy)
    p.initial_home_q, p.last_sensor_state = None, {}
    first = {'joint_positions': OBSERVED_HOME_Q.tolist(), 'joint_velocities': [.02]*6}
    later = {'joint_positions': (OBSERVED_HOME_Q + .1).tolist(), 'joint_velocities': [.03]*6}
    replies = iter([first, later, later])
    p.conn = SimpleNamespace(send=lambda message: None,
                            recv=lambda: {'ok': True, 'data': next(replies)})
    p.request('observe')
    np.testing.assert_array_equal(p.initial_home_q, OBSERVED_HOME_Q)
    first['joint_positions'][0] += 1.
    p.q[1] += 1.
    p.request('trajectory')
    p.request('observe')
    np.testing.assert_array_equal(p.initial_home_q, OBSERVED_HOME_Q)
    np.testing.assert_array_equal(p.q, later['joint_positions'])
    np.testing.assert_array_equal(p.qd, later['joint_velocities'])


def test_home_move_forwards_exact_goal_and_actual_start_velocity_once(tmp_path):
    p = UncheckedWarehousePolicy.__new__(UncheckedWarehousePolicy)
    p.output, p.q, p.qd = tmp_path, OBSERVED_HOME_Q + .1, np.arange(6)*.01
    p.completed, p.motion_records, p.trajectory_dispatch_count = [], [], 0
    p.current, p.observed_source_tops, p.placement_history = None, [], []
    p.recipe, p.last_sensor_state = {'commissioned_collision_cuboids': []}, {'vacuum_ok': False}
    initial_q, initial_qd = p.q.copy(), p.qd.copy()
    goal_q = OBSERVED_HOME_Q.copy()
    goal_q[5] += np.pi
    from kinematics import Kinematics
    goal = Kinematics().fk(goal_q)
    calls, packet = [], {'runtime_verification': 'none'}
    def plan(q, position, rotation, **kwargs):
        calls.append(('plan', q.copy(), np.array(position), np.array(rotation), kwargs))
        return {'packet': packet, 'curobo_evidence': {'runtime_verification': 'none'},
                'positions': np.array([q, goal_q]), 'velocities': np.zeros((2, 6)),
                'accelerations': np.zeros((2, 6)), 'jerks': np.zeros((2, 6)),
                'motion_timing': {'commanded_motion_sim_seconds': 1/240}}
    p.curobo_planner = SimpleNamespace(plan=plan)
    p.request = lambda op, **kw: calls.append((op, kw)) or {'vacuum_ok': False}
    p.move(goal[:3, 3], goal[:3, :3], goal_q=goal_q, orientation_path_weight=1000.)
    assert [call[0] for call in calls] == ['plan', 'trajectory']
    np.testing.assert_array_equal(calls[0][1], initial_q)
    np.testing.assert_array_equal(calls[0][4]['start_qd'], initial_qd)
    np.testing.assert_array_equal(calls[0][4]['goal_q'], goal_q)
    np.testing.assert_array_equal(calls[0][2], goal[:3, 3])
    np.testing.assert_array_equal(calls[0][3], goal[:3, :3])
    assert calls[0][4]['orientation_path_weight'] == 1000.
    assert calls[0][4]['payload'] is None and calls[0][4]['linear'] is False
    assert calls[1][1] == {'curobo_v2': packet}
    np.testing.assert_array_equal(p.q, initial_q)
    np.testing.assert_array_equal(p.qd, initial_qd)


def test_select_uses_each_mixed_slot_yaw_and_repeats_supported_layers(tmp_path):
    """A single global yaw would put the rotated slots into neighboring cartons."""
    size = np.array([.39904933499573225, .29904871780768794, .2400694591030419])
    top = np.eye(4); top[:3, 3] = [.5, -.5, .26]
    pick = top.copy(); pick[:3, :3] = Rotation.from_euler('x', np.pi).as_matrix()
    selected = {'selected': {'size': size, 'pose': top, 'top': top[:3, 3]},
                'proposals': [], 'selected_proposal_index': 0, 'grasp_tcp_pose': pick,
                'grasp': {'candidate_id': 0, 'score': 1.}}
    p = UncheckedWarehousePolicy.__new__(UncheckedWarehousePolicy)
    p.output, p.limit, p.completed = tmp_path, 24, []
    p.observation_requests, p.slots = 0, None
    p.selection_events, p.placement_plans = [], []
    p.perception = SimpleNamespace(select=lambda observation: selected)
    p.request = lambda op: {}
    p.recipe = {'commissioned_collision_cuboids': [
        {'name': 'commissioned_target_pallet', 'pose': [.705, .585, -.778, 1., 0., 0., 0.],
         'dims': [.8, 1.2, .144]}]}
    poses = []
    for i in range(24):
        p.select()
        poses.append(p.desired_top.copy())
        p.completed.append({'command_sequence_complete': True})
    expected_yaws = [0., np.pi/2, np.pi/2, 0., np.pi/2, np.pi/2] * 4
    for i, (pose, yaw) in enumerate(zip(poses, expected_yaws, strict=True)):
        np.testing.assert_allclose(np.abs(pose[:2, 0]), np.abs([np.cos(yaw), np.sin(yaw)]), atol=1e-12)
        np.testing.assert_allclose(pose[:2, 3], poses[i % 6][:2, 3])
        assert abs(pose[2, 3] - (-.706 + (i//6+1)*size[2])) < 1e-12
    receipt = json.loads((tmp_path / 'destination_layout.json').read_text())
    assert receipt['capacity_per_layer'] == 6 and receipt['layers_for_request'] == 4
    assert receipt['minimum_commanded_gap_m'] >= .020 - 1e-12
    assert receipt['runtime_verification'] == 'none' and receipt['validation_performed'] is False
    assert len(receipt['slots']) == 6
