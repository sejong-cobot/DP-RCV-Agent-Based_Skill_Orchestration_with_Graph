"""Unchecked simulation dispatch keeps real command/sensor boundaries, no Isaac launch."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from test_camera_topology import plant_class
from test_compact_controller import adapter
from test_step_profile import profiled_plant


def forbidden(*args, **kwargs):
    raise AssertionError('verification or extra capture was invoked')


def test_close_velocity_window_uses_post_step_encoders_without_extra_ticks_or_raw_replacement(tmp_path):
    from unchecked_plant import handle
    measured_velocity = np.array([.02, -.03, .04, -.05, .06, -.07])
    raw_velocity = np.array([.4, -.3, .2, -.1, .08, .06])
    plant = SimpleNamespace(active=0, tick=1200, output=tmp_path, vacuum_ok=lambda: False)
    reads, steps, actions = [], [], []
    def positions():
        reads.append(('q', plant.tick))
        return np.arange(6.) + measured_velocity * (plant.tick / 240)
    def velocities():
        reads.append(('qd', plant.tick))
        return raw_velocity.copy()
    plant.robots = [SimpleNamespace(get_joint_positions=positions, get_joint_velocities=velocities)]
    plant.grippers = [SimpleNamespace(apply_gripper_action=actions.append)]
    plant.contacts = None  # Deliberately no contact/object telemetry.
    plant.evaluator_state = forbidden
    def step(count):
        steps.append(count)
        plant.tick += count
    plant.step = step
    result = handle(plant, {'op': 'vacuum', 'closed': True})
    assert sum(steps) == 100 and plant.tick == 1300 and actions == [[1.]]
    assert steps == [91] + [1]*9
    assert reads == [item for tick in range(1292, 1301) for item in [('q', tick), ('qd', tick)]] + [
        ('q', 1300), ('qd', 1300)]
    np.testing.assert_array_equal(result['joint_velocities'], raw_velocity)
    estimate = result['joint_velocity_estimate']
    np.testing.assert_allclose(estimate['joint_velocities'], measured_velocity, rtol=0, atol=2e-13)
    assert estimate['available'] is True and estimate['added_physics_steps'] == 0
    assert estimate['sample_phase'] == 'after_completed_plant_step_before_next_command'
    assert all(s['raw_joint_velocities'] == raw_velocity.tolist() for s in estimate['samples'])
    assert result['vacuum_ok'] is False  # Estimate does not become a seal approval.
    audit = json.loads((tmp_path/'vacuum_audit.jsonl').read_text())
    assert audit['joint_velocity_estimate'] == estimate
    assert audit['joint_velocities'] == raw_velocity.tolist()
    reads.clear(); steps.clear()
    opened = handle(plant, {'op': 'vacuum', 'closed': False})
    assert steps == [100] and 'joint_velocity_estimate' not in opened
    assert reads == [('q', 1400), ('qd', 1400)]


@pytest.mark.parametrize('damage,reason', [
    ('gap', 'nonconsecutive_physics_timestamps'),
    ('duplicate', 'nonconsecutive_physics_timestamps'),
    ('short', 'incomplete_or_malformed_fixed_window'),
    ('nonfinite', 'nonfinite_fixed_window'),
    ('endpoint', 'window_endpoint_differs_from_response'),
])
def test_close_velocity_invalid_window_reports_raw_fallback(damage, reason):
    from unchecked_plant import close_velocity_estimate
    samples = [{'timestamp_s': i/240, 'joint_positions': [i*.01]*6,
                'raw_joint_velocities': [.07]*6} for i in range(9)]
    actual = {'joint_positions': np.full(6, .08), 'joint_velocities': np.full(6, .07)}
    if damage == 'gap': samples[4]['timestamp_s'] += .001
    if damage == 'duplicate': samples[4]['timestamp_s'] = samples[3]['timestamp_s']
    if damage == 'short': samples.pop(0)
    if damage == 'nonfinite': samples[0]['joint_positions'][2] = float('nan')
    if damage == 'endpoint': actual['joint_positions'][0] += .01
    result = close_velocity_estimate(samples, actual, 8/240)
    assert result['available'] is False and result['joint_velocities'] is None
    assert result['fallback_reason'] == reason
    np.testing.assert_array_equal(actual['joint_velocities'], np.full(6, .07))


def test_none_step_records_contacts_and_encoder_overshoot_without_stopping():
    plant, calls = profiled_plant(video=False, stream=False)
    plant.runtime_verification = 'none'
    plant.contacts = [{'impulse': 3.}]
    plant.robots[0].get_joint_positions = lambda: np.full(6, 99.)
    plant.step(48)
    assert plant.tick == 48
    assert len([x for x in calls if x[0] == 'physics']) == 48
    assert not any(x[0] == 'render' for x in calls)
    assert plant.contacts == [{'impulse': 3.}]


def test_default_step_still_stops_on_contact():
    plant, _ = profiled_plant(video=False, stream=False)
    plant.contacts = [{'impulse': 3.}]
    with pytest.raises(RuntimeError, match='contact'):
        plant.step(48)
    assert plant.tick == 1


def test_none_native_dispatch_preserves_all_q_qd_despite_hash_start_limits_and_vacuum(tmp_path):
    from curobo_v2.trajectory_packet import encode_packet_unchecked
    points = np.array([[6.4, -.8, -1.1, 0., -.6, 0.],
                       [6.41, -.81, -1.1, 0., -.6, 0.],
                       [6.42, -.82, -1.1, 0., -.6, 0.]])
    rates = np.full_like(points, .3)
    data = dict(positions=points, velocities=rates,
                accelerations=np.full_like(points, 99.), jerks=np.full_like(points, 999.))
    packet = encode_packet_unchecked(data, start_q=np.zeros(6), plan_id='direct-test')
    packet['array_sha256'] = {'positions': 'deliberately stale audit'}
    plant, commands = adapter(tmp_path, {'positions': points}, 0, feedforward=True)
    plant.runtime_verification = 'none'
    plant.kin.velocity = np.full(6, .01)
    plant.gravity_model.effort[:] = .001
    plant.evaluator_state = forbidden
    plant._stop_joint_motion = forbidden
    result = plant.handle({'op': 'trajectory', 'curobo_v2': packet, 'require_vacuum': True})
    expected = np.stack([q + plant.gravity_model.holding_torque(q) / 80000 for q in points])
    np.testing.assert_allclose(commands[:3], expected, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(plant.velocity_commands[:3], rates)
    np.testing.assert_array_equal(plant.velocity_commands[-1], np.zeros(6))
    assert plant.tick == 3  # no seal guard or 72-step endpoint settle
    assert result['vacuum_ok'] is False
    assert set(result) == {'joint_positions', 'joint_velocities', 'vacuum_ok'}
    receipt = json.loads((tmp_path / 'motion_audit.jsonl').read_text())
    assert receipt['runtime_verification'] == 'none' and receipt['checks_run'] == []
    assert receipt['steps_executed'] == 3
    assert 'trajectory_positions_sha256' not in receipt


def test_none_gravity_keeps_arithmetic_but_not_software_effort_or_target_gate():
    from robot_control import CalibratedGravity
    model = CalibratedGravity()
    q = np.array([7., -.8, -1.1, 0., -.6, 0.])
    model.effort[:] = .001
    expected = q + model.holding_torque(q) / 80000
    with pytest.raises(RuntimeError):
        model.drive_target(q)
    np.testing.assert_allclose(model.drive_target(q, verify=False), expected, atol=1e-12)
    np.testing.assert_allclose(model.drive_targets([q], verify=False)[0], expected, atol=1e-12)


def test_trajectory_host_timing_excludes_prior_steps_and_stays_outside_policy_telemetry(tmp_path):
    from unchecked_plant import handle
    plant, calls = profiled_plant(video=False, stream=False)
    plant.step(24)  # Startup/idle work must not be charged to the trajectory.
    plant.output, plant.active = tmp_path, 0
    plant.joint_velocity_feedforward = False
    plant.gravity_model = SimpleNamespace(drive_targets=lambda q, **kw: q.copy())
    targets = []
    plant._command_drive_target = lambda *args: targets.append(args[1].copy())
    plant.vacuum_ok = lambda: False
    result = handle(plant, {'op': 'trajectory', 'positions': np.zeros((48, 6))})
    audit = json.loads((tmp_path/'motion_audit.jsonl').read_text())
    assert len(targets) == 49 and plant.tick == 72
    assert audit['host_timing']['world_step']['calls'] == 48
    assert audit['host_timing']['world_step']['wall_seconds'] == pytest.approx(.048)
    assert audit['host_timing']['gui_render_step']['calls'] == 0
    assert audit['executed_simulation_seconds'] == pytest.approx(.2)
    assert audit['real_time_factor'] > 0
    assert set(result) == {'joint_positions', 'joint_velocities', 'vacuum_ok'}


def test_none_sensors_capture_once_without_steps_freshness_or_contract_gate(tmp_path, monkeypatch):
    import unchecked_plant
    calls = []
    monkeypatch.setattr(unchecked_plant, 'render_sensor_pair_once',
                        lambda: calls.append('paired_render_completed'), raising=False)
    cls = plant_class(validate_observation=forbidden)
    plant = cls.__new__(cls)
    plant.runtime_verification = 'none'
    plant.active, plant.tick, plant.output = 0, 17, tmp_path
    plant.bases = [np.array([1., 2., .85])]
    plant.robots = [SimpleNamespace(get_joint_positions=lambda: np.arange(6.),
                                   get_joint_velocities=lambda: np.zeros(6))]
    plant.vacuum_ok = lambda: False
    rgb, depth = np.zeros((2, 2, 3), np.uint8), np.zeros((2, 2), np.float32)
    def capture():
        calls.append('capture')
        return {name: dict(rgb=rgb, depth=depth, intrinsics=np.eye(3), camera_to_world=np.eye(4))
                for name in ('source', 'target')}
    plant.rigs = [SimpleNamespace(capture=capture)]
    plant.world = SimpleNamespace(current_time=17 / 240,
                                  render=lambda: calls.append('render'))
    plant.set_render_products = lambda **kw: calls.append(kw)
    plant.step = plant.native_frame_tags = plant.evaluator_state = forbidden
    result = plant.sensors()
    assert calls == [{'sensor_station': 0}, 'paired_render_completed', 'capture', {}]
    assert result['cameras']['source']['rgb'] is rgb
    assert result['cameras']['target']['depth'] is depth
    np.testing.assert_array_equal(result['cameras']['source']['camera_to_base'][:3, 3], [-1., -2., -.85])
    assert result['timestamp_s'] == 17 / 240
    assert not plant.capture_requested
    assert set(result) == {'cameras', 'joint_positions', 'joint_velocities', 'vacuum_ok',
                           'timestamp_s', 'capture_wall_time_s'}
    assert isinstance(result['capture_wall_time_s'], float)
    receipt = json.loads((tmp_path / 'sensor_captures.jsonl').read_text())
    assert receipt['freshness_checked'] is False and receipt['capture_count'] == 1
    assert receipt['capture_wall_time_s'] == result['capture_wall_time_s']


def test_none_sensor_render_completes_once_without_advancing_time(monkeypatch):
    import sys
    import unchecked_plant
    calls = []
    monkeypatch.setitem(sys.modules, 'omni.replicator.core',
        SimpleNamespace(orchestrator=SimpleNamespace(step=lambda **kw: calls.append(kw))))
    assert hasattr(unchecked_plant, 'render_sensor_pair_once')
    unchecked_plant.render_sensor_pair_once()
    assert calls == [dict(rt_subframes=1, delta_time=0., pause_timeline=False, wait_for_render=True)]


def test_none_sensor_completion_error_cleans_up_without_capture_or_retry(monkeypatch):
    import unchecked_plant
    calls = []
    def fail_render():
        calls.append('render')
        raise RuntimeError('Native producer failed')
    monkeypatch.setattr(unchecked_plant, 'render_sensor_pair_once', fail_render, raising=False)
    plant = SimpleNamespace(active=0, rigs=[SimpleNamespace(capture=forbidden)],
        set_render_products=lambda **kw: calls.append(kw), capture_requested=False,
        world=SimpleNamespace(render=lambda: calls.append('old_render')))
    with pytest.raises(RuntimeError, match='Native producer failed'):
        unchecked_plant.sensors_once(plant)
    assert calls == [{'sensor_station':0}, 'render', {}]
    assert not plant.capture_requested


def test_none_zivid_initialization_sets_actual_optics_without_calibration_audit():
    from zivid_sensor import ZividXL250
    calls = []
    native = SimpleNamespace(set_clipping_range=lambda *args: calls.append(('clip', args)))
    sensor = SimpleNamespace(initialize=lambda: calls.append('init'),
                             set_aperture=lambda value: calls.append(('aperture', value)),
                             get_camera_sensor=lambda: native)
    camera = SimpleNamespace(runtime_verification='none', prim=sensor, camera=sensor,
                             projector=sensor, _audit_effective_calibration=forbidden)
    ZividXL250.initialize(camera)
    assert calls.count('init') == 3
    assert ('aperture', 3.) in calls and ('aperture', 0.) in calls
    assert camera.calibration_audit['checked'] is False


def test_none_background_stream_does_not_wait_for_stale_product(monkeypatch, tmp_path):
    import camera_stream
    from test_camera_stream import streaming_plant
    plant, _, captures, steps, renders, published = streaming_plant(tmp_path, stale_projector=True)
    plant.runtime_verification = 'none'
    monkeypatch.setattr(camera_stream, 'capture_freshness', forbidden)
    monkeypatch.setattr(camera_stream, 'validate_observation', forbidden)
    plant.configure_tracking_stream('selected')
    plant.step(160)
    assert len(steps) == 160 and len(renders) == 10
    assert captures == [16, 144] and len(published) == 2
    assert plant.tracking_stream_stats['unchecked_captures'] == 2
    assert plant.tracking_stream_stats['fresh_captures'] == 0


def test_none_prepared_casing_does_not_read_hash_or_reconvert_source(tmp_path, monkeypatch):
    import zivid_sensor
    target = tmp_path / 'zivid3_xl250_casing.usdc'
    target.write_bytes(b'prepared asset sentinel')
    monkeypatch.setattr(zivid_sensor.hashlib, 'sha256', forbidden)
    assert zivid_sensor.prepare_casing_asset(tmp_path, verify=False) == target


@pytest.mark.parametrize('closed,expected', [(True, 1.), (False, -1.)])
def test_none_vacuum_keeps_real_physical_command_and_ticks_without_seal_decision(tmp_path, closed, expected):
    points = np.array([[0., -.8, -1.1, 0., -.6, 0.]])
    plant, _ = adapter(tmp_path, {'positions': points}, 0)
    plant.runtime_verification = 'none'
    commands = []
    plant.grippers = [SimpleNamespace(apply_gripper_action=commands.append)]
    plant.evaluator_state = forbidden
    result = plant.handle({'op': 'vacuum', 'closed': closed})
    assert commands == [[expected]] and plant.tick == 100
    assert result['vacuum_ok'] is False


@pytest.mark.parametrize('noise', [False, True])
def test_none_sensor_arrays_and_noise_rng_are_identical_without_hashing(monkeypatch, noise):
    import sys
    import zivid_sensor
    from test_calibrated_unprojection import lens
    class Frame:
        def __init__(self, rgb, xyz):
            self.rgb, self.xyz = rgb, xyz
        def get_data_rgb(self, clone=False):
            return self.rgb.copy() if clone else self.rgb
        def get_data_xyz(self):
            return self.xyz
    monkeypatch.setitem(sys.modules, 'isaacsim.zivid.frame', SimpleNamespace(Frame=Frame))
    monkeypatch.setitem(sys.modules, 'isaacsim.zivid.camera._impl.zivid_camera_impl',
        SimpleNamespace(_points_visible=lambda xyz, projector, calibration:
                        np.isfinite(xyz).all(axis=-1) & (xyz[..., 2] < 3.8)))
    model = lens((7, 7))
    depth = np.linspace(1.3, 4.2, 49, dtype=np.float32).reshape(7, 7)
    depth[0, :5] = [np.nan, np.inf, -np.inf, 0., -1.]
    rgb = np.arange(147, dtype=np.uint8).reshape(7, 7, 3)
    reads = []
    def read_depth():
        reads.append('depth')
        return depth
    native = SimpleNamespace(get_data_depth=read_depth, get_lens_model=lambda: model,
                             get_data_rgb=lambda: rgb)
    def camera(mode):
        return SimpleNamespace(camera=native, projector=native, calibration=None,
            resolution=7, strict_range=True, rng=np.random.default_rng(14),
            intrinsics=model.camera_matrix.to_array(), camera_to_world=np.eye(4),
            runtime_verification=mode)
    legacy, direct = camera('full'), camera('none')
    expected = zivid_sensor.ZividXL250.capture(legacy, add_noise=noise)
    monkeypatch.setattr(zivid_sensor.hashlib, 'sha256', forbidden)
    actual = zivid_sensor.ZividXL250.capture(direct, add_noise=noise)
    assert reads == ['depth'] * 4  # one camera and one projector read per capture
    for key in expected:
        assert actual[key].tobytes() == expected[key].tobytes()
    assert direct.rng.bit_generator.state == legacy.rng.bit_generator.state
    assert direct.last_diagnostics['quality_diagnostics_checked'] is False
    assert not any('sha256' in key for key in direct.last_diagnostics)


def test_none_lift_geometry_is_computed_without_stroke_or_load_approval():
    from lift100 import lift100_configuration
    cfg = lift100_configuration(extension_m=1.2, payload_mass_kg=25., verify=False)
    assert cfg['world_from_robot_base'][2][3] == pytest.approx(1.93)
    assert cfg['load_budget']['known_load_kg'] == pytest.approx(102.533)
    assert cfg['configuration_checked'] is False


def test_none_startup_home_uses_one_solve_without_success_pose_or_branch_gate(monkeypatch):
    import initial_posture
    import scipy.optimize
    calls = []
    q = np.full(6, .6)  # Deliberately wrong mirrored branch and HOME pose.
    monkeypatch.setattr(scipy.optimize, 'least_squares', lambda *a, **kw:
        calls.append((a, kw)) or SimpleNamespace(x=q, success=False, nfev=1))
    kin = SimpleNamespace(lower=np.full(6, -3.), upper=np.full(6, 3.),
                          fk=lambda q: np.eye(4), solve=forbidden)
    monkeypatch.setattr(initial_posture, 'endpoint_ik', forbidden)
    actual, receipt = initial_posture.commissioned_home_joints(
        kin, [.5, 0., .894], 'mirrored', verify=False)
    np.testing.assert_array_equal(actual, q)
    assert len(calls) == 1 and receipt['checks_run'] == []


def test_none_contact_callback_records_physics_without_cup_pose_classification():
    cls = plant_class(PhysicsSchemaTools=SimpleNamespace(intToSdfPath=lambda path: path))
    plant = cls.__new__(cls)
    plant.runtime_verification = 'none'
    plant.kin = SimpleNamespace(fk=forbidden)
    plant.robots = [SimpleNamespace(get_joint_positions=lambda: np.zeros(6))]
    plant.tick, plant.contacts = 5, []
    header = SimpleNamespace(actor0='/World/Stations/H1/Robot/link_6',
        actor1='/World/Stations/H1/Cartons/Box0', contact_data_offset=0, num_contact_data=1)
    plant.audit_contact([header], [SimpleNamespace(impulse=np.array([0., 0., .7]),
                                                   position=np.array([1., 2., 3.]))])
    assert plant.contacts == [{'time': 5 / 240, 'bodies': [header.actor0, header.actor1],
                               'impulse_Ns': .7, 'classification': None,
                               'classification_performed': False,
                               'contact_points_world_m': [[1., 2., 3.]],
                               'measured_joint_positions': {'H1': [0.] * 6}}]


@pytest.mark.parametrize('dtype', [np.float32, np.float64])
def test_contact_records_preserve_norm_sum_offsets_and_strict_threshold(dtype):
    from unchecked_plant import record_contacts

    plant = SimpleNamespace(tick=37, contacts=[], robots=[
        SimpleNamespace(get_joint_positions=lambda: np.arange(6.))])
    paths = {1: '/World/Stations/H1/Robot/link_6', 2: '/World/Stations/H1/Cartons/Box0'}
    rng = np.random.default_rng(3)
    impulses = rng.normal(size=(64, 3)).astype(dtype)
    impulses *= np.asarray(.01 / np.linalg.norm(impulses, axis=1), dtype=dtype)[:, None]
    impulses[:3] = [[0., 0., np.nextafter(dtype(.01), dtype(0.))],
                    [0., 0., dtype(.01)], [0., 0., np.nextafter(dtype(.01), dtype(np.inf))]]
    data = [SimpleNamespace(impulse=value, position=rng.normal(size=3).astype(dtype))
            for value in impulses]
    headers = [SimpleNamespace(actor0=1, actor1=2, contact_data_offset=i, num_contact_data=1)
               for i in range(len(data))]
    record_contacts(plant, headers, data, paths.__getitem__)
    expected = [dict(time=37/240, bodies=[paths[1], paths[2]],
        impulse_Ns=float(np.linalg.norm(point.impulse)), classification=None,
        classification_performed=False, measured_joint_positions={'H1': list(np.arange(6.))},
        contact_points_world_m=[np.asarray(point.position, dtype=float).tolist()])
        for point in data if float(np.linalg.norm(point.impulse)) > .01]
    assert plant.contacts == expected
    # Opposite impulses must add their magnitudes, rather than cancel.
    data = [SimpleNamespace(impulse=np.full(3, 99.), position=np.zeros(3)),
            SimpleNamespace(impulse=np.array([.006, 0., 0.]), position=np.ones(3)),
            SimpleNamespace(impulse=np.array([-.006, 0., 0.]), position=np.full(3, 2.))]
    record_contacts(plant, [SimpleNamespace(actor0=1, actor1=2,
        contact_data_offset=1, num_contact_data=2)], data, paths.__getitem__)
    assert plant.contacts[-1]['impulse_Ns'] == .012
    assert plant.contacts[-1]['contact_points_world_m'] == [[1.]*3, [2.]*3]


def test_contact_path_cache_keeps_current_encoders_points_time_and_event_order():
    from unchecked_plant import record_contacts

    reads = []
    q = np.arange(6.)
    paths = {1: '/World/Stations/H1/Robot/link_6', 2: '/World/Stations/H1/Cartons/Box0',
             3: '/World/Floor', 4: '/World/Stations/H1/Cartons/Box1'}
    def resolve(actor):
        reads.append(actor)
        return paths[actor]
    plant = SimpleNamespace(tick=1, contacts=[], robots=[
        SimpleNamespace(get_joint_positions=lambda: q)])
    header = SimpleNamespace(actor0=1, actor1=2, contact_data_offset=0, num_contact_data=1)
    other = SimpleNamespace(actor0=3, actor1=4, contact_data_offset=999, num_contact_data=10)
    point = SimpleNamespace(impulse=np.array([0., 0., .7]), position=np.array([1., 2., 3.]))
    record_contacts(plant, [other, header, header], [point], resolve)
    assert reads == [3, 4, 1, 2] and len(plant.contacts) == 2
    q[:] = 8.
    point.position[:] = 9.
    plant.tick = 25
    reverse = SimpleNamespace(actor0=2, actor1=1, contact_data_offset=0, num_contact_data=1)
    record_contacts(plant, [header, reverse], [point], resolve)
    assert reads == [3, 4, 1, 2, 2, 1]
    assert plant.contacts[0]['measured_joint_positions']['H1'] == list(np.arange(6.))
    assert plant.contacts[0]['contact_points_world_m'] == [[1., 2., 3.]]
    assert plant.contacts[2]['measured_joint_positions']['H1'] == [8.]*6
    assert plant.contacts[2]['contact_points_world_m'] == [[9.]*3]
    assert plant.contacts[2]['time'] == 25/240
    assert plant.contacts[3]['bodies'] == [paths[2], paths[1]]
    assert plant.contacts[0]['bodies'] is not plant.contacts[1]['bodies']


def test_contact_native_vectors_never_enter_numpy_array_protocol():
    from unchecked_plant import record_contacts

    class NativeVector:
        def __init__(self, values): self.values = values
        def __getitem__(self, index): return self.values[index]
        def __array__(self, *args, **kwargs): raise AssertionError('Native vector array conversion')
    plant = SimpleNamespace(tick=3, contacts=[], robots=[
        SimpleNamespace(get_joint_positions=lambda: np.zeros(6))])
    header = SimpleNamespace(actor0='/World/Stations/H1/Robot/link_6',
        actor1='/World/Stations/H1/Cartons/Box0', contact_data_offset=0, num_contact_data=1)
    point = SimpleNamespace(impulse=NativeVector([.3, .4, 0.]), position=NativeVector([1., 2., 3.]))
    record_contacts(plant, [header], [point], lambda actor: actor)
    assert plant.contacts[0]['impulse_Ns'] == .5
    assert plant.contacts[0]['contact_points_world_m'] == [[1., 2., 3.]]


def test_checked_contact_callback_retains_existing_pedestal_filter(monkeypatch):
    import unchecked_plant

    monkeypatch.setattr(unchecked_plant, 'record_contacts', forbidden)
    cls = plant_class(PhysicsSchemaTools=SimpleNamespace(intToSdfPath=lambda path: path))
    plant = cls.__new__(cls)
    plant.runtime_verification = 'full'
    plant.contacts = []
    header = SimpleNamespace(actor0='/World/Stations/H1/Robot/base_link',
        actor1='/World/Stations/H1/Pedestal/Support')
    plant.audit_contact([header], None)
    assert plant.contacts == []


@pytest.mark.parametrize('extension', [.12, .3])
def test_none_constructor_reaches_native_scene_without_lift_footprint_or_datum_gate(
        tmp_path, monkeypatch, extension):
    import sys
    from copy import deepcopy
    from pathlib import Path
    from camera_topology import station_camera_indices
    class NativeConstructionReached(Exception):
        pass
    def world(**kwargs):
        raise NativeConstructionReached()
    monkeypatch.setitem(sys.modules, 'lift100_scene', SimpleNamespace(
        build_lift100=forbidden, bundled_lift100_asset=forbidden))
    cls = plant_class(Path=Path, deepcopy=deepcopy, station_camera_indices=station_camera_indices,
                      Kinematics=lambda: None, CalibratedGravity=lambda: None, World=world)
    plant = cls.__new__(cls)
    asset = tmp_path / 'actual_asset.usda'
    asset.write_text('#usda 1.0\n')
    layout = {'station_index': 0, 'cartons': [{'mass_kg': 3.}],
              'pallet_parts_world': [{'name': 'overlap', 'center_world_m': [1.75, 1.8, .1],
                                      'size_m': [.8, 1.2, .2]}]}
    with pytest.raises(NativeConstructionReached):
        plant.__init__(None, tmp_path, lift100=True, lift100_extension_m=extension,
                       lift100_visual_asset=asset, source_layout=layout, runtime_verification='none')
    assert plant.lift100_metadata['pallet_clearance']['checked'] is False
    with pytest.raises(ValueError):
        plant.__init__(None, tmp_path, lift100=True, lift100_extension_m=extension,
                       lift100_visual_asset=asset, source_layout=layout)


def test_none_camera_setup_does_not_require_installation_envelope_approval(monkeypatch):
    import zivid_sensor
    from test_zivid_geometry import NominalCamera
    monkeypatch.setattr(zivid_sensor, 'enable_zivid_extension', lambda *args: {})
    monkeypatch.setattr(zivid_sensor, 'ZividXL250', NominalCamera)
    rig = zivid_sensor.ZividRig('low', [0., 0., 0.], camera_mount='overhead',
        camera_height_m=1.2, observation_top_z_m=.9, runtime_verification='none')
    assert len(rig.cameras) == 2
    for camera in rig.cameras.values():
        assert camera.camera_to_world[2, 3] == 1.2
    with pytest.raises(ValueError):
        zivid_sensor.ZividRig('low', [0., 0., 0.], camera_height_m=1.2)
