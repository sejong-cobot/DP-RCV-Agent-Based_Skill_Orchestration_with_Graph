"""Direct simulation commands and one-shot native sensors without verification.

Only executable array/operation formats remain checked. PhysX drives, limits,
contacts and suction physics are unchanged. No evaluator state enters IPC.
"""
import json

import numpy as np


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
        render_sensor_pair_once()
        cameras = rig.capture()
    finally:
        plant.capture_requested = False
        plant.set_render_products()
    world_to_base = np.eye(4)
    world_to_base[:3, 3] = -plant.bases[plant.active]
    observation = {**telemetry(plant), 'timestamp_s': float(plant.world.current_time),
        'cameras': {name: {'rgb': frame['rgb'], 'depth': frame['depth'],
                          'intrinsics': frame['intrinsics'],
                          'camera_to_base': world_to_base @ frame['camera_to_world']}
                    for name, frame in cameras.items()}}
    _record(plant, 'sensor_captures.jsonl', {
        'station': plant.active, 'timestamp_s': observation['timestamp_s'],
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
        targets = plant.gravity_model.drive_targets(points, verify=False)
        for index, (q, target) in enumerate(zip(points, targets, strict=True)):
            plant._command_drive_target(plant.active, q, target,
                                        None if rates is None else rates[index])
            plant.step(1)
        # A stationary final target clears residual feedforward without a
        # settling loop, measured-pose comparison, vacuum check or extra step.
        plant._command_drive_target(plant.active, points[-1], targets[-1])
        actual = telemetry(plant)
        _record(plant, 'motion_audit.jsonl', {
            'station': plant.active, 'timestamp_s': plant.tick / 240,
            'runtime_verification': 'none', 'checks_run': [], 'steps_executed': len(points),
            'trajectory_payload_format': payload_format, 'trajectory_positions_shape': list(points.shape),
            'joint_velocity_feedforward': rates is not None,
            'commanded_joint_positions': points[-1].tolist(),
            'gravity_biased_drive_target': targets[-1].tolist(),
            'measured_joint_positions': actual['joint_positions'].tolist(),
            'measured_joint_velocities': actual['joint_velocities'].tolist(),
            'vacuum_ok': actual['vacuum_ok']})
        return actual
    if op == 'vacuum':
        plant.grippers[plant.active].apply_gripper_action([1. if request['closed'] else -1.])
        plant.step(100)
        actual = telemetry(plant)
        _record(plant, 'vacuum_audit.jsonl', {
            'station': plant.active, 'timestamp_s': plant.tick / 240,
            'runtime_verification': 'none', 'checks_run': [],
            'requested_closed': bool(request['closed']), 'vacuum_ok': actual['vacuum_ok'],
            'joint_positions': actual['joint_positions'].tolist(),
            'joint_velocities': actual['joint_velocities'].tolist()})
        return actual
    if op == 'wait':
        plant.step(min(max(int(request['steps']), 0), 480))
        return telemetry(plant)
    raise ValueError(f'Unsupported command: {op}')
