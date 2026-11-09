"""Direct simulation commands and one-shot native sensors without verification.

Only executable array/operation formats remain checked. PhysX drives, limits,
contacts and suction physics are unchanged. No evaluator state enters IPC.
"""
import json
import time

import numpy as np


VACUUM_COMMAND_STEPS = 100
CLOSE_VELOCITY_WINDOW = 9
PHYSICS_DT_S = 1 / 240


def close_velocity_estimate(samples, actual, timestamp_s):
    """Estimate the fixed close boundary from encoder positions, preserving raw qd.

    This is a state estimate, not a seal, settled-motion or command-acceptance
    check. An unusable measurement window leaves the raw velocity available.
    """
    receipt = {'schema': 'vacuum_close_encoder_velocity_v1', 'available': False,
        'method': 'fixed_last9_position_ordinary_least_squares',
        'sample_phase': 'after_completed_plant_step_before_next_command',
        'window_sample_count': CLOSE_VELOCITY_WINDOW, 'sample_count': len(samples),
        'nominal_sample_dt_s': PHYSICS_DT_S, 'added_physics_steps': 0,
        'endpoint_timestamp_s': float(timestamp_s),
        'endpoint_joint_positions': np.asarray(actual['joint_positions']).tolist(),
        'endpoint_raw_joint_velocities': np.asarray(actual['joint_velocities']).tolist(),
        'samples': samples, 'joint_velocities': None,
        'scope': 'Fixed-window encoder velocity estimate for the next loaded lift only; '
                 'raw solver velocity retained. No zero substitution, frame selection or settling gate.'}
    try:
        times = np.asarray([s['timestamp_s'] for s in samples], dtype=float)
        positions = np.asarray([s['joint_positions'] for s in samples], dtype=float)
        raw_velocities = np.asarray([s['raw_joint_velocities'] for s in samples], dtype=float)
        if (times.shape != (CLOSE_VELOCITY_WINDOW,) or
                positions.shape != (CLOSE_VELOCITY_WINDOW, 6) or
                raw_velocities.shape != (CLOSE_VELOCITY_WINDOW, 6)):
            raise ValueError('incomplete_or_malformed_fixed_window')
        if not all(np.isfinite(a).all() for a in (times, positions, raw_velocities)):
            raise ValueError('nonfinite_fixed_window')
        if not np.allclose(np.diff(times), PHYSICS_DT_S, rtol=0., atol=1e-8):
            raise ValueError('nonconsecutive_physics_timestamps')
        if (times[-1] != timestamp_s or
                not np.array_equal(positions[-1], actual['joint_positions']) or
                not np.array_equal(raw_velocities[-1], actual['joint_velocities'])):
            raise ValueError('window_endpoint_differs_from_response')
        # Relative time and centered positions avoid large-epoch/encoder
        # cancellation without rounding or suppressing a nonzero motion.
        relative_time = times - times[-1]
        centered_time = relative_time - relative_time.mean()
        centered_position = positions - positions.mean(axis=0)
        velocity = centered_time @ centered_position / (centered_time @ centered_time)
        fitted = positions.mean(axis=0) + centered_time[:, None] * velocity
        receipt.update(available=True, fallback_reason=None,
            joint_velocities=velocity.tolist(), window_span_s=float(times[-1] - times[0]),
            max_sample_spacing_s=float(np.diff(times).max()),
            fit_max_abs_position_residual_rad=np.abs(positions - fitted).max(axis=0).tolist())
    except (KeyError, TypeError, ValueError) as error:
        receipt['fallback_reason'] = str(error)
    return receipt


DISABLED_CHECKS = (
    'trajectory_hashes', 'trajectory_joint_velocity_acceleration_jerk_bounds',
    'trajectory_joint_position_bounds', 'trajectory_measured_start_pose',
    'gravity_effort_and_biased_target_software_bounds', 'physical_contact_abort',
    'encoder_bounds_abort', 'vacuum_loss_abort', 'trajectory_endpoint_settle',
    'sensor_freshness_barrier_and_retries', 'sensor_rejection_recapture',
    'sensor_observation_contract_audit', 'effective_calibration_audit',
    'sensor_raw_array_hashes_and_quality_diagnostics',
    'startup_home_solution_pose_branch_approval',
    'lift100_stroke_load_datum_footprint_approval', 'cup_contact_pose_classification',
    'camera_installation_envelope_approval',
)


def metadata(mode):
    return {'mode': mode, 'disabled_checks': list(DISABLED_CHECKS) if mode == 'none' else [],
            'simulation_only': True, 'native_physics_unchanged': True,
            'executable_command_format_checks_retained': True,
            'none_sensor_timestamp_scope': 'Encoder/simulation clock at capture; product freshness not checked'}


def _record(plant, filename, value):
    """Passive telemetry must not turn a filesystem failure into a motion abort."""
    try:
        with (plant.output / filename).open('a') as stream:
            stream.write(json.dumps(value) + '\n')
    except (OSError, TypeError, ValueError):
        plant.passive_record_errors = getattr(plant, 'passive_record_errors', 0) + 1


def telemetry(plant):
    robot = plant.robots[plant.active]
    return {'joint_positions': robot.get_joint_positions().copy(),
            'joint_velocities': robot.get_joint_velocities().copy(),
            'vacuum_ok': plant.vacuum_ok()}


def record_contacts(plant, headers, data, resolve_path):
    """Keep every passive contact record while avoiding native vector probing.

    Actor IDs encode immutable SdfPaths within this warehouse's stage. Cache
    only their path/station metadata; impulses, points and encoders are read
    anew for each event. Explicit Float3 components retain NumPy's norm and
    the original strict impulse threshold without implicit array conversion.
    """
    cache = getattr(plant, '_contact_pair_cache', None)
    if cache is None:
        cache = plant._contact_pair_cache = {}
    for header in headers:
        key = (header.actor0, header.actor1)
        pair = cache.get(key)
        if pair is None:
            paths = tuple(str(resolve_path(actor)) for actor in key)
            robot_paths = [p for p in paths if '/Robot/' in p and '/Stations/' in p]
            names = {p.split('/')[3] for p in robot_paths}
            pair = cache[key] = (paths, tuple(names), bool(robot_paths))
        paths, names, is_robot = pair
        if not is_robot:
            continue
        start = header.contact_data_offset
        end = start + header.num_contact_data
        impulse = 0.
        for i in range(start, end):
            vector = data[i].impulse
            impulse += float(np.linalg.norm((vector[0], vector[1], vector[2])))
        if impulse > .01:
            joints = {name: plant.robots[int(name[1:]) - 1].get_joint_positions().tolist()
                      for name in names if name.startswith('H')}
            points = []
            for i in range(start, end):
                vector = data[i].position
                points.append([float(vector[0]), float(vector[1]), float(vector[2])])
            plant.contacts.append(dict(time=plant.tick/240, bodies=list(paths), impulse_Ns=impulse,
                classification=None, classification_performed=False,
                measured_joint_positions=joints, contact_points_world_m=points))


def _host_counters(plant):
    return {name: {'calls': row['calls'], 'wall_seconds': row['wall_seconds']}
            for name, row in getattr(plant, 'step_profile_summary', {}).get('components', {}).items()}


def render_sensor_pair_once():
    """Complete one native render at the current physics time, without data checks."""
    from omni.replicator.core import orchestrator

    # Projectors are idle between captures. Complete their newly enabled
    # render products before combining them with the live RGB camera depth.
    orchestrator.step(rt_subframes=1, delta_time=0., pause_timeline=False,
                      wait_for_render=True)


def sensors_once(plant):
    """Complete paired rendering and capture once; no physics step or recapture."""
    rig = plant.rigs[plant.active]
    if rig is None:
        raise ValueError('Selected station has no camera pair')
    plant.set_render_products(sensor_station=plant.active)
    plant.capture_requested = True
    try:
        from scene_output import publish_scene_output
        publish_scene_output(plant)
        render_sensor_pair_once()
        cameras = rig.capture()
        capture_wall_time_s = time.time()
    finally:
        plant.capture_requested = False
        plant.set_render_products()
    world_to_base = np.eye(4)
    world_to_base[:3, 3] = -plant.bases[plant.active]
    observation = {**telemetry(plant), 'timestamp_s': float(plant.world.current_time),
        'capture_wall_time_s': capture_wall_time_s,
        'cameras': {name: {'rgb': frame['rgb'], 'depth': frame['depth'],
                          'intrinsics': frame['intrinsics'],
                          'camera_to_base': world_to_base @ frame['camera_to_world']}
                    for name, frame in cameras.items()}}
    _record(plant, 'sensor_captures.jsonl', {
        'station': plant.active, 'timestamp_s': observation['timestamp_s'],
        'capture_wall_time_s': capture_wall_time_s,
        'capture_wall_time_scope': 'Host UTC wall clock after rig.capture returned the delivered arrays; native frame age not checked',
        'runtime_verification': 'none', 'freshness_checked': False, 'capture_count': 1,
        'acquisition': 'one_native_paired_render_completion_at_current_physics_time',
        'timestamp_scope': 'Capture simulation/encoder clock; native frame age not checked',
        'checks_run': []})
    return observation


def handle(plant, request):
    op = request['op']
    if op == 'observe':
        return plant.sensors()
    if op == 'trajectory':
        from curobo_v2.trajectory_packet import decode_packet_unchecked

        execution_started = time.perf_counter()
        counters_before = _host_counters(plant)
        if sum(key in request for key in ('positions', 'compact_spline', 'curobo_v2')) != 1:
            raise ValueError('Exactly one trajectory representation is required')
        if 'curobo_v2' in request:
            data = decode_packet_unchecked(request['curobo_v2'])
            points = data['positions']
            rates = data['velocities'] if plant.joint_velocity_feedforward else None
            payload_format = 'curobo_v2'
        elif 'positions' in request:
            points = np.asarray(request['positions'], dtype=float)
            if (points.ndim != 2 or points.shape[1:] != (6,) or len(points) < 1
                    or not np.isfinite(points).all()):
                raise ValueError('Controller requires finite N by 6 joint positions')
            rates, payload_format = None, 'dense'
        else:
            raise ValueError('Unchecked controller supports native cuRobo or dense joint commands')
        preparation_started = time.perf_counter()
        targets = plant.gravity_model.drive_targets(points, verify=False)
        drive_preparation_seconds = time.perf_counter() - preparation_started
        command_seconds = checkpoint_seconds = 0.
        from scene_output import motion_scene_output
        with motion_scene_output(plant):
            for index, (q, target) in enumerate(zip(points, targets, strict=True)):
                intervention = getattr(plant, 'human_intervention', None)
                if intervention is not None:
                    checkpoint_started = time.perf_counter()
                    intervention.checkpoint()
                    checkpoint_seconds += time.perf_counter() - checkpoint_started
                command_started = time.perf_counter()
                plant._command_drive_target(plant.active, q, target,
                                            None if rates is None else rates[index])
                command_seconds += time.perf_counter() - command_started
                plant.step(1)
        # A stationary final target clears residual feedforward without a
        # settling loop, measured-pose comparison, vacuum check or extra step.
        plant._command_drive_target(plant.active, points[-1], targets[-1])
        actual = telemetry(plant)
        elapsed = time.perf_counter() - execution_started
        host_timing = {name: {key: row[key] - counters_before.get(name, {}).get(key, 0)
                             for key in ('calls', 'wall_seconds')}
                       for name, row in _host_counters(plant).items()}
        _record(plant, 'motion_audit.jsonl', {
            'station': plant.active, 'timestamp_s': plant.tick / 240,
            'runtime_verification': 'none', 'checks_run': [], 'steps_executed': len(points),
            'trajectory_payload_format': payload_format, 'trajectory_positions_shape': list(points.shape),
            'joint_velocity_feedforward': rates is not None,
            'execution_wall_seconds': elapsed,
            'executed_simulation_seconds': len(points) / 240,
            'real_time_factor': len(points) / 240 / elapsed if elapsed > 0 else None,
            'host_timing': host_timing,
            'drive_target_preparation_wall_seconds': drive_preparation_seconds,
            'command_dispatch_wall_seconds': command_seconds,
            'intervention_checkpoint_wall_seconds': checkpoint_seconds,
            'host_timing_scope': 'Per completed trajectory; step_total includes GUI renders inside step, '
                                 'so do not add it to component times. Timing never enters policy telemetry.',
            'commanded_joint_positions': points[-1].tolist(),
            'gravity_biased_drive_target': targets[-1].tolist(),
            'measured_joint_positions': actual['joint_positions'].tolist(),
            'measured_joint_velocities': actual['joint_velocities'].tolist(),
            'vacuum_ok': actual['vacuum_ok']})
        return actual
    if op == 'vacuum':
        plant.grippers[plant.active].apply_gripper_action([1. if request['closed'] else -1.])
        samples = []
        if request['closed']:
            # Reuse the last nine of the existing 100 physics ticks. Both
            # encoder fields are read after the same completed step, without
            # consulting contacts, object state or selecting a quiet frame.
            plant.step(VACUUM_COMMAND_STEPS - CLOSE_VELOCITY_WINDOW)
            robot = plant.robots[plant.active]
            for _ in range(CLOSE_VELOCITY_WINDOW):
                plant.step(1)
                samples.append({'timestamp_s': plant.tick / 240,
                    'joint_positions': robot.get_joint_positions().copy().tolist(),
                    'raw_joint_velocities': robot.get_joint_velocities().copy().tolist()})
        else:
            plant.step(VACUUM_COMMAND_STEPS)
        actual = telemetry(plant)
        if request['closed']:
            actual['joint_velocity_estimate'] = close_velocity_estimate(samples, actual, plant.tick / 240)
        _record(plant, 'vacuum_audit.jsonl', {
            'station': plant.active, 'timestamp_s': plant.tick / 240,
            'runtime_verification': 'none', 'checks_run': [],
            'requested_closed': bool(request['closed']), 'vacuum_ok': actual['vacuum_ok'],
            'joint_positions': actual['joint_positions'].tolist(),
            'joint_velocities': actual['joint_velocities'].tolist(),
            'joint_velocity_estimate': actual.get('joint_velocity_estimate')})
        return actual
    if op == 'wait':
        plant.step(min(max(int(request['steps']), 0), 480))
        return telemetry(plant)
    raise ValueError(f'Unsupported command: {op}')
