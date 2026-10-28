"""Forward-only RGB-D policy: commands are issued, never called verified.

This explicit simulation profile has no perception acceptance, preflight,
post-plan approval, in-flight observation/correction, placement verification,
failure detector, or recovery branch. Native model/solver/IPC errors still
propagate when there is no executable output. Simulator object state is not an
input; physical outcomes are evaluated separately after the worker exits.
"""
import copy
import json
import sys
import time
import traceback
from multiprocessing.connection import Client
from pathlib import Path

import numpy as np
from gap_core.tools import ToolRegistry
from scipy.spatial.transform import Rotation
from human_intervention import InterventionRequested, execute_with_interventions

import gap
from kinematics import DOWN, Kinematics
from planning_scene import cuboid

HERE = Path(__file__).resolve().parent
TASK_SKILLS = (
    ('segment', '01', '목표 후보 분할'),
    ('select_target', '02', '대상 선정'),
    ('estimate_pose', '03', '대상 자세 추정'),
    ('estimate_grasp', '04', '파지 자세 추정'),
    ('approach', '05', '접근'),
    ('suction', '06', '흡착'),
    ('lift', '07', '인양'),
    ('transfer', '08', '이송'),
    ('descend', '09', '하강'),
    ('release', '10', '해제'),
    ('home', '11', 'HOME 복귀'),
)
SKILL_METADATA = {name: {'skill_id': number, 'skill_label': label, 'kind': 'task'}
                  for name, number, label in TASK_SKILLS}
SKILL_METADATA.update({name: {'skill_id': None, 'skill_label': label, 'kind': 'control'}
                       for name, label in (('cycle', '작업 횟수 분기'),
                                           ('advance', '명령 수행 횟수 증가'),
                                           ('finish', '종료'))})
STAGES = ('cycle', *(name for name, _, _ in TASK_SKILLS), 'advance', 'finish')


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    return value


def append(path, value):
    with Path(path).open('a') as stream:
        stream.write(json.dumps(jsonable(value), allow_nan=False) + '\n')


def install_skills(policy):
    """Register README 01–11 separately, plus count/exit control nodes."""
    for name in STAGES:
        def invoke(name=name):
            transfer = len(policy.completed)
            started = time.perf_counter()
            base = {'skill': name, **SKILL_METADATA[name], 'transfer': transfer,
                    'runtime_verification': 'none'}
            policy.active_skill, policy.active_operation = name, name
            wall_time_s = time.time()
            recorder = getattr(policy, 'action_recorder', None)
            if recorder is not None and name == 'approach':
                recorder.assert_pre_action(transfer, wall_time_s)
            append(policy.output / 'atomic_events.jsonl',
                   dict(base, event='start', wall_time_s=wall_time_s))
            try:
                if getattr(policy, 'intervention_options', None):
                    policy.request('intervention_checkpoint', skill=name)
                result = getattr(policy, name)()
            except Exception as exc:
                duration = time.perf_counter() - started
                interrupted = isinstance(exc, InterventionRequested)
                failure = dict(base, event='interrupted' if interrupted else 'execution_error', operation=policy.active_operation,
                    wall_time_s=time.time(), error_type=type(exc).__name__, error=str(exc),
                    wall_seconds=duration, task_success_evaluated=False)
                if not interrupted:
                    policy.failed_skill, policy.failure = name, failure
                options = getattr(policy, 'intervention_options', None)
                if options and (interrupted or options.get('trigger', 'both') in ('both', 'error')):
                    policy.intervention_pending = {**failure,
                        'cause': 'user_request' if interrupted else 'execution_error'}
                append(policy.output / 'atomic_events.jsonl', failure)
                append(policy.output / 'stage_timings.jsonl', dict(base, stage=name,
                    operation=policy.active_operation, wall_seconds=duration,
                    command_call_completed=False, placement_verified=False,
                    error_type=type(exc).__name__, error=str(exc)))
                raise
            finally:
                policy.active_skill, policy.active_operation = None, None
            duration = time.perf_counter() - started
            append(policy.output / 'atomic_events.jsonl', dict(base, event='success',
                   wall_time_s=time.time(), wall_seconds=duration,
                   route=result.get('route', 'next'), status_meaning='skill call returned; task not verified'))
            append(policy.output / 'stage_timings.jsonl', dict(base, stage=name,
                   wall_seconds=duration, command_call_completed=True, placement_verified=False))
            return {'route': 'next', **result}
        policy.tool_registry.register_callable('warehouse.unchecked.' + name, invoke,
                                              summary=SKILL_METADATA[name]['skill_label'])
    catalog = {'graph': 'graph_unchecked/workflow.json', 'runtime_verification': 'none',
               'skills': [{'name': name, 'tool': 'warehouse.unchecked.' + name,
                           **SKILL_METADATA[name]} for name in STAGES],
               'failure_semantics': 'Native execution errors by skill; no physical failure detector',
               'disabled': ['candidate_preflight', 'perception_acceptance', 'trajectory_approval',
                            'inflight_reobservation', 'pose_correction', 'placement_verification',
                            'failure_detection', 'recovery'],
               'completion_semantics': 'Number of completed command sequences, not verified placements'}
    (policy.output / 'atomic_skill_catalog.json').write_text(json.dumps(catalog, indent=2) + '\n')


def make_destination_grid(pallet, size, clearance_m=.020):
    """Observed-size regular or mixed layers with an explicit inter-box gap."""
    span = np.asarray(pallet['dims'][:2], float)
    size = np.asarray(size, float)
    gap = float(clearance_m)
    center = np.asarray(pallet['pose'][:3], float)
    deck = center[2] + pallet['dims'][2] / 2
    candidates = []
    for yaw, footprint in ((0., size[:2]), (np.pi / 2, size[:2][::-1])):
        counts = np.floor((span + gap) / (footprint + gap)).astype(int)
        if np.all(counts > 0):
            extent = counts * footprint + (counts - 1) * gap
            xy = np.array([[(ix + .5) * footprint[0] + ix * gap,
                            (iy + .5) * footprint[1] + iy * gap]
                           for iy in range(counts[1]) for ix in range(counts[0])])
            candidates.append((xy - extent / 2, np.full(len(xy), yaw),
                               'regular', counts.tolist()))
    # Four alternating rectangles form a pinwheel; two quarter-turn cartons
    # occupy the remaining strip. This keeps six cartons per layer while
    # leaving real approach space, unlike a tight two-by-four regular grid.
    a, b = sorted(size[:2], reverse=True)
    if a >= b + gap:
        xy = np.array([[a/2, b/2], [a+gap+b/2, a/2],
                       [b+gap+a/2, a+gap+b/2], [b/2, b+gap+a/2],
                       [b/2, a+b+2*gap+a/2], [b+gap+b/2, a+b+2*gap+a/2]])
        extent = np.array([max(a+b+gap, 2*b+gap), 2*a+b+2*gap])
        base_yaw = 0. if size[0] >= size[1] else np.pi / 2
        yaws = base_yaw + np.array([0., 1., 0., 1., 1., 1.]) * np.pi / 2
        for turn in (0, 1):
            rotation = Rotation.from_euler('z', turn*np.pi/2).as_matrix()[:2, :2]
            if np.all(np.abs(rotation) @ extent <= span):
                candidates.append(((xy-extent/2) @ rotation.T,
                                   (yaws+turn*np.pi/2) % np.pi,
                                   'pinwheel_plus_pair', None))
    if not candidates:
        raise ValueError('No pallet slot exists for inferred dimensions and configured clearance')
    xy, yaws, name, counts = max(candidates, key=lambda row: len(row[0]))
    slots = np.c_[xy + center[:2], np.full(len(xy), deck)]
    order = sorted(range(len(slots)), key=lambda i: (float(slots[i, :2] @ slots[i, :2]),
                                                     float(slots[i, 0]), float(slots[i, 1])))
    slots, yaws = slots[order], yaws[order]
    footprints = np.array([np.abs(Rotation.from_euler('z', yaw).as_matrix()[:2, :2])
                           @ size[:2] for yaw in yaws])
    lower, upper = slots[:, :2]-footprints/2, slots[:, :2]+footprints/2
    pair_gaps = [float(np.linalg.norm(np.maximum(
        np.maximum(lower[i]-upper[j], lower[j]-upper[i]), 0.)))
        for i in range(len(slots)) for j in range(i)]
    pattern = {'name': name, 'capacity_per_layer': len(slots), 'grid_counts': counts,
               'clearance_m': gap, 'minimum_commanded_gap_m': min(pair_gaps, default=None),
               'inferred_box_dimensions_m': size.tolist(),
               'pallet_dimensions_xy_m': span.tolist(),
               'minimum_pallet_edge_margin_m': float(min(
                   np.min(lower-(center[:2]-span/2)), np.min(center[:2]+span/2-upper))),
               'slots': [{'deck_position_robot_base_m': xyz.tolist(), 'yaw_rad': float(yaw),
                          'footprint_xy_m': footprint.tolist()}
                         for xyz, yaw, footprint in zip(slots, yaws, footprints, strict=True)],
               'runtime_verification': 'none', 'validation_performed': False,
               'scope': 'Commanded layout arithmetic from commissioned pallet and inferred dimensions; physical outcomes are not evaluated.'}
    return slots, yaws, pattern



def nearest_home_joint_goal(reference, current, lower, upper):
    """Choose a bounded physical HOME endpoint from the tool's half turns."""
    family = np.tile(np.asarray(reference, float), (3, 1))
    family[:, 5] += np.array([-np.pi, 0., np.pi])
    family = family[np.all((family >= lower) & (family <= upper), axis=1)]
    return family[np.argmin(np.sum((family-np.asarray(current))**2, axis=1))].copy()

def speed_zones(start, goal, *, descent=False, near_start=False):
    """One continuous motion with commissioned cruise/contact speed settings."""
    distance = float(np.linalg.norm(np.asarray(goal) - np.asarray(start)))
    if distance < 1e-9:
        return None
    if descent:
        points = [(max(0., distance-.05), .24), (max(0., distance-.01), .05), (distance, .01)]
    elif near_start:
        points = [(min(distance, .05), .05), (distance, .24)]
    else:
        return [{'end_fraction': 1., 'speed_m_s': .24}]
    result = []
    for end, speed in points:
        if end > (result[-1]['end_fraction'] * distance if result else 0.) + 1e-9:
            result.append({'end_fraction': end/distance, 'speed_m_s': speed})
    result[-1]['end_fraction'] = 1.
    return result


class UncheckedWarehousePolicy:
    def __init__(self, conn, output, recipe, limit, station=0):
        from unchecked_perception import UncheckedPerception

        self.conn, self.output, self.recipe = conn, Path(output), recipe
        self.output.mkdir(parents=True, exist_ok=True)
        self.limit, self.station = int(limit), station
        self.action_recorder = None
        if 'action_recording' in recipe:
            if recipe.get('human_intervention'):
                raise ValueError('Action recording does not support intervention retries; use a separate run')
            from action_recording import ActionRecorder
            # Validate the explicit recording contract before loading models.
            self.action_recorder = ActionRecorder(self.output, recipe['action_recording'], recipe)
        self.kin = Kinematics()
        self.tool_registry = ToolRegistry()
        self.completed, self.events, self.motion_records = [], [], []
        self.selection_events, self.placement_plans, self.placement_history = [], [], []
        self.observed_source_tops, self.observation_requests = [], 0
        self.current, self.last_sensor_state, self.cached = None, {}, {}
        self.trajectory_dispatch_count = 0
        self.active_skill, self.active_operation = None, None
        self.failed_skill, self.failure = None, None
        self.intervention_options = recipe.get('human_intervention')
        self.intervention_pending = None
        self.intervention_history = []
        self._cycle_placement_start = 0
        self.initial_home_q = None
        self.clearance = float(recipe['safe_clearance_z'])
        self.slots, self.grid_counts, self.placement_pattern = None, None, None
        self.perception = UncheckedPerception(self.output / 'perception', recipe)
        self.model_residency = recipe.get('model_residency', 'resident')
        self.curobo_planner = None
        self._planner_sessions = 0
        self.model_startup = None
        install_skills(self)
        started = time.perf_counter()
        try:
            perception_ready = self.perception.prewarm_models()
            planner_ready = {'deferred_until_skill': True}
            if self.model_residency != 'phased':
                planner_ready = self._ensure_planner().ready
            self.model_startup = {'wall_seconds': time.perf_counter()-started,
                                  'model_residency': self.model_residency,
                                  'perception': perception_ready,
                                  'curobo_v2': planner_ready,
                                  'scope': 'In phased mode cold startup is charged to each using skill; otherwise included here'}
            (self.output / 'model_startup.json').write_text(json.dumps(jsonable(self.model_startup), indent=2)+'\n')
        except Exception:
            self.close()
            raise

    def _ensure_planner(self):
        if self.curobo_planner is None:
            from curobo_v2.client import CuroboV2Client, DEFAULT_PYTHON

            index = self._planner_sessions
            folder = (self.output / 'curobo_v2' if index == 0 else
                      self.output / 'curobo_sessions' / f'session_{index:04d}')
            started = time.perf_counter()
            self.curobo_planner = CuroboV2Client(
                python=self.recipe.get('curobo_python', DEFAULT_PYTHON),
                output=folder, runtime_verification='none',
                planner_objective=self.recipe.get('planner_objective', 'legacy'),
                cuda_visible_devices=self.recipe.get('curobo_cuda_visible_devices'))
            self._planner_sessions += 1
            append(self.output / 'planner_startups.jsonl', dict(session=index,
                output=str(folder), wall_seconds=time.perf_counter()-started,
                ready=self.curobo_planner.ready))
        return self.curobo_planner

    def _release_planner_for_perception(self):
        if getattr(self, 'model_residency', 'resident') == 'phased' and self.curobo_planner is not None:
            self.curobo_planner.close()
            self.curobo_planner = None

    def request(self, op, **kwargs):
        # A close-boundary estimate is valid only until the next IPC command.
        # Keep qd itself as the original solver telemetry for every response.
        self._close_velocity_estimate = None
        self.conn.send({'op': op, **kwargs})
        response = self.conn.recv()
        if response.get('intervention_requested'):
            raise InterventionRequested(response.get('error', 'User requested intervention'))
        if not response.get('ok'):
            raise RuntimeError(response.get('error', 'Command adapter did not return executable data'))
        value = response['data']
        if 'joint_positions' in value:
            self.q = np.asarray(value['joint_positions'], float)
            if op == 'observe' and getattr(self, 'initial_home_q', None) is None:
                self.initial_home_q = self.q.copy()
                self.initial_home_q.setflags(write=False)
        if 'joint_velocities' in value:
            self.qd = np.asarray(value['joint_velocities'], float)
        if op == 'vacuum' and kwargs.get('closed') is True:
            estimate = value.get('joint_velocity_estimate')
            if isinstance(estimate, dict):
                self._close_velocity_estimate = copy.deepcopy(estimate)
        self.last_sensor_state.update({k: value[k] for k in
            ('joint_positions', 'joint_velocities', 'vacuum_ok', 'timestamp_s') if k in value})
        return value

    def _motion_start_velocity(self, *, operation, loaded, departure_contact):
        """Consume a close estimate once, without altering raw encoder state."""
        raw = self.qd.copy()
        estimate = getattr(self, '_close_velocity_estimate', None)
        self._close_velocity_estimate = None
        receipt = {'source': 'raw_joint_velocities', 'raw_joint_velocities': raw.tolist(),
                   'selected_joint_velocities': raw.tolist(), 'estimator_used': False,
                   'scope': 'Planning boundary state selection; not a motion acceptance check.'}
        if operation != 'lift' or not loaded or not departure_contact:
            receipt['fallback_reason'] = 'not_loaded_source_departure'
            return raw, receipt
        if not isinstance(estimate, dict):
            receipt['fallback_reason'] = 'no_current_close_estimate'
            return raw, receipt
        if estimate.get('available') is not True:
            receipt['fallback_reason'] = str(estimate.get('fallback_reason', 'close_estimate_unavailable'))
            return raw, receipt
        try:
            if (estimate.get('schema') != 'vacuum_close_encoder_velocity_v1' or
                    estimate.get('method') != 'fixed_last9_position_ordinary_least_squares' or
                    estimate.get('sample_count') != 9):
                raise ValueError('unsupported_close_estimate_contract')
            selected = np.asarray(estimate['joint_velocities'], float)
            if selected.shape != (6,) or not np.isfinite(selected).all():
                raise ValueError('malformed_estimated_velocity')
            if (not np.array_equal(estimate['endpoint_joint_positions'], self.q) or
                    not np.array_equal(estimate['endpoint_raw_joint_velocities'], raw)):
                raise ValueError('close_estimate_endpoint_changed')
        except (KeyError, TypeError, ValueError) as error:
            receipt['fallback_reason'] = str(error)
            return raw, receipt
        receipt.update(source='vacuum_close_encoder_window', estimator_used=True,
                       selected_joint_velocities=selected.tolist(), fallback_reason=None,
                       estimate=estimate)
        return selected, receipt

    def world(self):
        world = copy.deepcopy(self.recipe.get('commissioned_collision_cuboids', []))
        deck = float(self.recipe.get('source_pallet_deck_z', -.70))
        selected = getattr(self, 'selected_proposal_index', None)
        for index, item in enumerate(self.observed_source_tops):
            top, dims = np.asarray(item['top'], float), np.asarray(item['size'], float)
            rotation = np.asarray(item['pose'])[:3, :3]
            height = float(top[2] - deck)
            if index == selected and self.current is not None:
                size = np.asarray(self.current['size'], float)
                height -= float(size[2])
                # The hidden stack and the attached box must describe the same
                # contact. FP supplies a top-centred 6D box, while the measured
                # column previously subtracted only its scalar height. Cap the
                # inferred support at that box's lowest bottom corner, without
                # changing the box, known pallet, other columns or real scene.
                pose = np.asarray(self.current['pose'], float)
                bottom = np.array([[x, y, -size[2]]
                                   for x in (-size[0]/2, size[0]/2)
                                   for y in (-size[1]/2, size[1]/2)])
                bottom_z = float((bottom @ pose[:3, :3].T + pose[:3, 3])[:, 2].min())
                xy_rise = float(np.abs(rotation[2, :2]) @ dims[:2]/2)
                contact_height = 2*(bottom_z-deck-xy_rise)/(1+abs(rotation[2, 2]))
                height = min(height, contact_height)
            if height > 0:
                # Geometry from the source capture, not simulator object inventory.
                world.append(cuboid(f'observed_source_{index}', [top[0], top[1], deck+height/2],
                                     [dims[0], dims[1], height], rotation))
        for index, item in enumerate(self.placement_history):
            pose = np.asarray(item['commanded_top_pose'], float)
            dims = np.asarray(item['dimensions_m'], float)
            world.append(cuboid(f'commanded_target_{index}', pose[:3, 3]-pose[:3, 2]*dims[2]/2,
                                 dims, pose[:3, :3]))
        return world

    def payload(self):
        transform = np.asarray(self.grasp_tcp_to_top).copy()
        dims = np.asarray(self.current['size'], float)
        transform[:3, 3] -= transform[:3, 2]*dims[2]/2
        return {'tcp_to_center': transform.tolist(), 'dims': dims.tolist(),
                'mass_kg': float(self.recipe.get('payload_mass_upper_kg', 4.)),
                'attachment_frame_source': getattr(self, 'attachment_frame_source',
                    'commanded_grasp_tcp'),
                'mass_source': self.recipe.get('payload_mass_source',
                    'Commissioned payload mass bound; attachment assumed from command, not verified')}

    def move(self, position, rotation, *, loaded=False, linear=False, speed=.24, zones=None,
             orientation_path_weight=None, goal_q=None, departure_contact=False, operation=None):
        """Exactly one native request and one dispatch; no telemetry acceptance."""
        operation = operation or getattr(self, 'active_skill', None) or 'move'
        skill = getattr(self, 'active_skill', None)
        skill_context = {'skill': skill, **SKILL_METADATA.get(skill, {})}
        self.active_operation = operation + '.prepare'
        started = time.perf_counter()
        start_q = self.q.copy()
        start_qd, velocity_boundary = self._motion_start_velocity(
            operation=operation, loaded=loaded, departure_contact=departure_contact)
        # Save before native planning so failed plans also retain the raw and
        # selected boundary state, tied to the unchanged encoder position.
        append(self.output / 'planning_boundaries.jsonl', {
            'operation': operation, 'sequence': self.trajectory_dispatch_count,
            'transfer': len(self.completed), 'start_q': start_q.tolist(),
            'wall_time_s': time.time(), 'velocity_boundary': velocity_boundary})
        world = self.world()
        payload = self.payload() if loaded else None
        if payload is not None and departure_contact:
            selected_name = f'observed_source_{self.selected_proposal_index}'
            names = {row['name'] for row in world}
            payload['source_support_contact'] = {'world_name':
                selected_name if selected_name in names else 'commissioned_source_pallet'}
        self.active_operation = operation + '.plan'
        plan = self._ensure_planner().plan(start_q, position, rotation, start_qd=start_qd,
            speed_limit_m_s=speed, joint_velocity_fraction=.35, linear=linear,
            speed_zones=zones, world=world, payload=payload,
            orientation_path_weight=orientation_path_weight, goal_q=goal_q)
        planned = time.perf_counter()
        self.active_operation = operation + '.record_trajectory'
        folder = self.output / 'trajectory_commands'
        folder.mkdir(exist_ok=True)
        sequence = self.trajectory_dispatch_count
        file = folder / f'request_{sequence:04d}.npz'
        np.savez(file, **{k: plan[k] for k in ('positions', 'velocities', 'accelerations', 'jerks')},
                 start_q=start_q, start_qd=start_qd, goal=np.asarray(position), rotation=np.asarray(rotation))
        row = {**skill_context, 'operation': operation,
               'sequence': sequence, 'transfer': len(self.completed), 'runtime_verification': 'none',
               'checks_run': [], 'plan_file': str(file.relative_to(self.output)),
               'before_dispatch_wall_time_s': time.time(), 'dispatch_attempted': True,
               'curobo_evidence': plan['curobo_evidence'], 'trajectory_payload_format': 'curobo_v2',
               'velocity_boundary': velocity_boundary,
               'payload_attachment_assumed': loaded, 'cartesian_corridor_requested': linear}
        recorder = getattr(self, 'action_recorder', None)
        if recorder is not None and operation == 'approach.contact':
            row = recorder.bind_contact(row, position=position, rotation=rotation)
        append(folder / 'commands.jsonl', row)
        self.trajectory_dispatch_count += 1
        self.active_operation = operation + '.execute'
        response = self.request('trajectory', curobo_v2=plan['packet'])
        elapsed = time.perf_counter() - started
        timing = {**row, 'planning_wall_seconds': planned-started,
                  'execution_and_recording_wall_seconds': time.perf_counter()-planned,
                  'wall_seconds': elapsed, **plan.get('motion_timing', {}),
                  'observed_vacuum_ok': response.get('vacuum_ok'),
                  'telemetry_used_for_acceptance': False, 'finished_wall_time_s': time.time()}
        self.motion_records.append(timing)
        self.active_operation = operation + '.record_timing'
        append(self.output / 'motion_timings.jsonl', timing)
        return response

    def cycle(self):
        """Count gate only: completion never means a verified placement."""
        self._cycle_placement_start = len(getattr(self, 'placement_history', []))
        if len(self.completed) >= self.limit:
            return {'route': 'done', 'commands_completed': len(self.completed)}
        return {'route': 'next', 'commands_completed': len(self.completed)}

    def segment(self):
        self._release_planner_for_perception()
        self.active_operation = 'observe.source_rgbd'
        self.cached = self.request('observe')
        available_wall_time_s = time.time()
        recorder = getattr(self, 'action_recorder', None)
        if recorder is not None:
            recorder.begin_observation(len(self.completed), self.cached, available_wall_time_s)
        self.observation_requests += 1
        self.active_operation = 'sam3.segment_text'
        return self.perception.segment(self.cached)

    def select_target(self):
        self.active_operation = 'carton.fixed_top_nearest'
        return self.perception.select_target()

    def estimate_pose(self):
        self.active_operation = 'foundationpose.register_unchecked'
        return self.perception.estimate_pose()

    def estimate_grasp(self):
        self.active_operation = 'graspgen.suction_pose_unchecked'
        selected = self.perception.estimate_grasp()
        self.active_operation = 'grasp.prepare_destination'
        return self._prepare_selected_target(selected)

    def select(self):
        """Legacy Python helper; the graph registers four independent skills."""
        gate = self.cycle()
        if gate['route'] == 'done':
            return gate
        self._release_planner_for_perception()
        self.cached = self.request('observe')
        available_wall_time_s = time.time()
        recorder = getattr(self, 'action_recorder', None)
        if recorder is not None:
            recorder.begin_observation(len(self.completed), self.cached, available_wall_time_s)
        self.observation_requests += 1
        return self._prepare_selected_target(self.perception.select(self.cached))

    def _prepare_selected_target(self, selected):
        self.current = selected['selected']
        self.observed_source_tops = selected['proposals']
        self.selected_proposal_index = selected['selected_proposal_index']
        self.pick_tcp = np.asarray(selected['grasp_tcp_pose'], float)
        self.grasp_tcp_to_top = np.linalg.inv(self.pick_tcp) @ np.asarray(self.current['pose'], float)
        self.grasp = selected['grasp']
        if self.slots is None:
            pallet = next(row for row in self.recipe['commissioned_collision_cuboids']
                          if row['name'] == 'commissioned_target_pallet')
            self.slots, self.slot_yaws, self.placement_pattern = make_destination_grid(
                pallet, self.current['size'], self.recipe.get('placement_clearance_m', .020))
            self.grid_counts = self.placement_pattern['grid_counts']
            self.placement_pattern.update(requested_transfers=self.limit,
                layers_for_request=int(np.ceil(self.limit/len(self.slots))),
                commanded_load_height_m=float(np.ceil(self.limit/len(self.slots))*self.current['size'][2]))
            (self.output / 'destination_layout.json').write_text(
                json.dumps(jsonable(self.placement_pattern), indent=2) + '\n')
        index = len(self.completed)
        layer, slot_index = divmod(index, len(self.slots))
        self.destination = self.slots[slot_index].copy()
        self.destination[2] += (layer+1)*float(self.current['size'][2])
        desired = np.eye(4)
        desired[:3, :3] = Rotation.from_euler('z', self.slot_yaws[slot_index]).as_matrix()
        desired[:3, 3] = self.destination
        alternatives = [desired, desired @ np.diag([-1., -1., 1., 1.])]
        self.desired_top = min(alternatives, key=lambda top: Rotation.from_matrix(
            self.pick_tcp[:3, :3].T @ (top @ np.linalg.inv(self.grasp_tcp_to_top))[:3, :3]).magnitude())
        self.release_tcp = self.desired_top @ np.linalg.inv(self.grasp_tcp_to_top)
        event = {'transfer': index, 'source_top': np.asarray(self.current['top']).tolist(),
                 'selected_proposal_index': self.selected_proposal_index,
                 'source_rule': 'highest_visible_layer_then_nearest_robot_xy',
                 'grasp_candidate_id': self.grasp.get('candidate_id'),
                 'grasp_model_score': self.grasp.get('score'),
                 'pick_tcp_pose': self.pick_tcp.tolist(),
                 'destination_top_pose': self.desired_top.tolist(),
                 'target_rule': 'observed_size_clearance_pattern_then_nearest_base_xy_then_layers',
                 'slot_yaw_rad': float(self.slot_yaws[slot_index]),
                 'placement_clearance_m': self.placement_pattern['clearance_m'],
                 'destination_inventory_source': 'command count, not verified placements',
                 'validation_performed': False, 'wall_time_s': time.time()}
        self.selection_events.append(event)
        self.placement_plans.append(event)
        append(self.output / 'selection_events.jsonl', event)
        recorder = getattr(self, 'action_recorder', None)
        if recorder is not None:
            recorder.record_decision(index, selected_pose=self.pick_tcp,
                                     **selected['recording_candidates'])
        return {'selected_proposal_index': self.selected_proposal_index,
                'grasp_candidate_id': self.grasp.get('candidate_id'), 'validation_performed': False}

    def approach(self):
        recorder = getattr(self, 'action_recorder', None)
        if recorder is not None:
            # Also protect the direct/legacy helper, which bypasses graph
            # skill registration. Never move toward a missing/stale decision.
            recorder.assert_pre_action(len(self.completed), time.time())
        pregrasp = self.pick_tcp[:3, 3].copy()
        pregrasp[2] += .08
        self.move(pregrasp, self.pick_tcp[:3, :3], operation='approach.pregrasp')
        self.move(self.pick_tcp[:3, 3], self.pick_tcp[:3, :3], linear=True, speed=.05,
                  operation='approach.contact')
        return {'approach_commanded': True, 'contact_verified': False}

    def suction(self):
        self.active_operation = 'vacuum_on'
        self.request('vacuum', closed=True)
        return {'close_vacuum_commanded': True, 'seal_verified': False}

    def lift(self):
        self.active_operation = 'lift.bind_observed_payload'
        # Closing returns the actual encoder state already used by planning.
        # Express the same observed box in that TCP frame, rather than mixing
        # an ideal grasp command with the measured start of the loaded motion.
        # Attachment is still assumed: no new observation or seal/pose gate.
        actual_close_tcp = self.kin.fk(self.q)
        self.grasp_tcp_to_top = np.linalg.inv(actual_close_tcp) @ np.asarray(self.current['pose'], float)
        self.release_tcp = self.desired_top @ np.linalg.inv(self.grasp_tcp_to_top)
        self.attachment_frame_source = 'same_observed_box_in_close_encoder_tcp'
        append(self.output/'payload_attachment_model.jsonl', {
            'transfer': len(self.completed), 'frame_source': self.attachment_frame_source,
            'actual_close_joint_positions': self.q.tolist(),
            'commanded_pick_tcp_pose': self.pick_tcp.tolist(),
            'actual_close_tcp_pose': actual_close_tcp.tolist(),
            'unchanged_observed_box_top_pose': np.asarray(self.current['pose']).tolist(),
            'tcp_to_observed_box_top': self.grasp_tcp_to_top.tolist(),
            'release_tcp_pose': self.release_tcp.tolist(),
            'verification_performed': False})
        lifted = self.pick_tcp[:3, 3].copy()
        lifted[2] = self.clearance
        start = self.kin.fk(self.q)[:3, 3]
        self.move(lifted, self.pick_tcp[:3, :3], loaded=True, linear=True, departure_contact=True,
                  zones=speed_zones(start, lifted, near_start=True), operation='lift')
        return {'lift_commanded': True, 'payload_attachment_verified': False}

    def _release_position(self):
        # Release just above the nominal resting pose so the cup contact cover
        # starts clear of the full placed-box obstacle during the return move.
        # This changes the real command; no box geometry is removed or shrunk.
        # Gravity settling is assumed here and evaluated only after the run.
        release_gap = float(self.recipe.get('release_gap_m', .010))
        release = self.release_tcp[:3, 3].copy()
        release[2] += release_gap
        return release, release_gap

    def transfer(self):
        above, _ = self._release_position()
        above[2] = self.clearance
        self.move(above, self.release_tcp[:3, :3], loaded=True, operation='transfer')
        return {'transfer_commanded': True, 'payload_attachment_verified': False}

    def descend(self):
        release, release_gap = self._release_position()
        start = self.kin.fk(self.q)[:3, 3]
        self.move(release, self.release_tcp[:3, :3], loaded=True, linear=True,
                  zones=speed_zones(start, release, descent=True), operation='descend')
        return {'descent_commanded': True, 'release_gap_m': release_gap, 'placement_verified': False}

    def release(self):
        self.active_operation = 'vacuum_off'
        self.request('vacuum', closed=False)
        self.active_operation = 'release.record_commanded_placement'
        _, release_gap = self._release_position()
        # The return planner uses the commanded release pose as an assumed
        # obstacle immediately. This is not a measurement or placement verdict.
        self.placement_history.append({
            'commanded_top_pose': self.desired_top.tolist(),
            'dimensions_m': np.asarray(self.current['size']).tolist(),
            'placement_verified': False,
            'geometry_source': 'unverified_release_command',
            'release_gap_m': release_gap,
            'resting_pose_assumed_after_gravity_settling': True,
        })
        return {'release_commanded': True, 'release_gap_m': release_gap,
                'placement_verified': False}

    def home(self):
        self.active_operation = 'home.select_joint_branch'
        # Physically return to one of the commissioned HOME joint branches.
        # The two tool yaw symmetries stay available, without accumulating full
        # wrist turns at the native joint boundary across pick/place cycles.
        home_q = nearest_home_joint_goal(self.initial_home_q, self.q,
                                        self.kin.lower, self.kin.upper)
        home = self.kin.fk(home_q)
        self.move(home[:3, 3], home[:3, :3], orientation_path_weight=1000., goal_q=home_q,
                  operation='home')
        return {'home_commanded': True}

    def pick(self):
        """Legacy Python helper, not a registered graph skill."""
        self.approach()
        result = self.suction()
        self.lift()
        return result

    def transfer_place(self):
        """Legacy Python helper, not a registered graph skill."""
        self.transfer()
        self.descend()
        result = self.release()
        self.home()
        return result

    def advance(self):
        row = {'transfer': len(self.completed), 'command_sequence_complete': True,
               'placement_verified': False, 'wall_time_s': time.time(),
               'commanded_top_pose': self.desired_top.tolist(),
               'commanded_payload_pose': self.desired_top.tolist(),
               'dimensions_m': np.asarray(self.current['size']).tolist()}
        self.completed.append(row)
        self._cycle_placement_start = len(self.placement_history)
        self.events.append(row)
        append(self.output / 'command_completions.jsonl', row)
        return {'commands_completed': len(self.completed), 'placement_verified': False}

    def finish(self):
        return {'commands_completed': len(self.completed), 'runtime_verified_placements': 0,
                'task_success_evaluated': False}

    def reset_after_intervention(self):
        """Operator restored the interrupted cycle; invalidate all its planning inputs."""
        if getattr(self, 'action_recorder', None) is not None:
            raise ValueError('Action recording does not support intervention retries; use a separate run')
        self.cached = {}
        self.current = None
        self.observed_source_tops = []
        self.selected_proposal_index = None
        self.placement_history = self.placement_history[:self._cycle_placement_start]
        self.perception._selection_context = None
        for name in ('pick_tcp', 'release_tcp', 'grasp_tcp_to_top', 'desired_top', 'destination', 'grasp'):
            self.__dict__.pop(name, None)
        self.failed_skill, self.failure = None, None
        self.intervention_pending = None

    def close(self):
        if getattr(self, 'curobo_planner', None) is not None:
            self.curobo_planner.close()
        if getattr(self, 'perception', None) is not None:
            self.perception.close()


def run_unchecked(args, recipe):
    """Worker entry point separate from legacy commissioning/report assertions."""
    output = Path(args.output)
    conn = Client(args.address, family='AF_UNIX')
    policy = None
    report = {'success': False, 'success_semantics': 'Graph command execution only; no physical task claim',
              'runtime_verification': 'none', 'runtime_verified_placements': 0,
              'task_success_evaluated': False, 'failed_skill': None, 'failure': None,
              'recipe': recipe, 'station': args.station,
              'requested_transfers': args.limit, 'full_pallet_complete': False, 'events': [],
              'capture_rejections': [], 'payload_alignment_events': [], 'placement_corrections': [],
              'commissioning_events': [], 'preplacement_captures': [], 'verification_captures': [],
              'motion_settling_events': [], 'recovery_events': [], 'tracking_lifetimes': []}
    try:
        policy = UncheckedWarehousePolicy(conn, output, recipe, args.limit, args.station)
        if policy.intervention_options:
            result, phases = execute_with_interventions(policy,
                lambda attempt: gap.execute(HERE / 'graph_unchecked', policy,
                    trace_dir=output / f'transfer_attempt_{attempt:03d}',
                    max_node_workers=1, checkpoints='off'))
        else:
            result = gap.execute(HERE / 'graph_unchecked', policy, trace_dir=output / 'transfer',
                                 max_node_workers=1, checkpoints='off')
            phases = None
        report.update(success=result.success, phases=[{'mode': 'forward_command_sequence',
                      'success': result.success, 'seconds': result.duration_s,
                      'error': str(result.error) if result.error else None}])
        if phases is not None:
            report['phases'] = phases
            report['intervention_history'] = policy.intervention_history
        if result.error:
            report['error'] = str(result.error)
    except Exception as exc:
        report['error'] = str(exc)
        traceback.print_exc()
    finally:
        if policy is not None:
            try:
                policy.close()
            except Exception as exc:
                report['shutdown_error'] = str(exc)
                report['success'] = False
            report.update(events=policy.events, command_sequences_completed=len(policy.completed),
                          failed_skill=policy.failed_skill, failure=policy.failure,
                          grid_counts=jsonable(policy.grid_counts),
                          placement_pattern=jsonable(policy.placement_pattern), model_startup=policy.model_startup,
                          observation_requests=policy.observation_requests,
                          trajectory_dispatch_count=policy.trajectory_dispatch_count,
                          selection_events=policy.selection_events, placement_plans=policy.placement_plans,
                          placement_history=policy.placement_history, motion_records=policy.motion_records,
                          pose_backend='foundationpose', grasp_backend='graspgen', semantic_backend='sam3')
            report.update(observation_fields=sorted(policy.cached),
                camera_fields=sorted(next(iter(policy.cached.get('cameras', {}).values()), {})),
                simulator_modules_loaded=[name for name in sys.modules
                    if name.startswith(('isaacsim', 'omni.', 'pxr.', 'plant', 'environment'))],
                tool_calls=getattr(policy.perception, 'calls', {}),
                tool_timings=getattr(policy.perception, 'timings', []))
        (output / 'policy_result.json').write_text(json.dumps(jsonable(report), indent=2) + '\n')
        conn.send({'op': 'done', 'success': report['success'], 'result': report})
        conn.recv()
        conn.close()
    return 0 if report['success'] else 1
