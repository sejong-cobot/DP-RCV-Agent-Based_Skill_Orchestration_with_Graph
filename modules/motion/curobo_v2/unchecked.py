"""Native planning and nominal command generation without external approval.

Native solver constraints remain part of planning. No independent geometry,
pose, derivative, source/hash, gravity or acceptance checks run in this mode.
"""
import copy
import json
import os
from functools import partial
from pathlib import Path
import time

import numpy as np

from .trajectory_packet import DT, FIELDS, _executable_arrays

NATIVE_TIME_MARGIN = .01
NATIVE_MAXIMUM_DT = .25
NATIVE_IK_SEEDS = 64
NATIVE_TRAJOPT_SEEDS = 1
LOADED_POST_OPTIMIZATION_TIME_FACTOR = 1.20
UNIFORM_SAMPLING_TIME_RESERVE = 1.01
IK_GOAL_SEED_POLICY = 'nearest_legal_revolute_equivalent_to_measured_start'


class NativePostOptimizationTimingReserve:
    """Reserve loaded-motion time inside native optimization and its metrics.

    Native retiming accounts for velocity, acceleration and jerk, but not
    payload effort. Keep its initial seed timing unchanged and add a fixed
    reserve after optimization, before native dynamics/feasibility evaluation.
    No metrics are inspected here and no additional solve or retry is made.
    """
    def __init__(self, solver):
        self.solver = solver
        self.native_compute_dt = solver.compute_trajectory_dt
        self.native_optimize = solver.optimizer.optimize
        solver.compute_trajectory_dt = self.compute_trajectory_dt
        solver.optimizer.optimize = self.optimize
        self.begin(loaded=False)

    def begin(self, *, loaded):
        self.loaded = bool(loaded)
        self.optimization_completed = False
        self.post_optimization_dt_calls = 0

    def optimize(self, *args, **kwargs):
        result = self.native_optimize(*args, **kwargs)
        self.optimization_completed = True
        return result

    def compute_trajectory_dt(self, *args, **kwargs):
        dt = self.native_compute_dt(*args, **kwargs)
        if self.loaded and self.optimization_completed:
            self.post_optimization_dt_calls += 1
            return (dt*LOADED_POST_OPTIMIZATION_TIME_FACTOR).clamp(
                min=self.solver.config.minimum_trajectory_dt,
                max=self.solver.config.maximum_trajectory_dt)
        return dt

    def receipt(self):
        return {'policy': 'fixed_loaded_post_optimization_time_reserve',
                'requested_factor': LOADED_POST_OPTIMIZATION_TIME_FACTOR if self.loaded else 1.,
                'clamp_policy': 'unchanged_native_trajectory_dt_bounds',
                'initial_seed_dt_unchanged': True,
                'post_optimization_dt_calls': self.post_optimization_dt_calls}


def nearest_revolute_goal_seed(seed, current_q, joint_limits):
    """Choose winding for the six revolute H2017 goal joints, never encoders.

    Native IK can return an equivalent wrist angle one revolution away. Its
    implicit trajectory endpoint pins that angle, forcing an avoidable fold.
    Select only integer turns inside the native limits; do not clip a goal or
    modify the measured start. Native trajectory constraints remain in charge.
    """
    import torch
    turn = 2*np.pi
    lower = torch.ceil((joint_limits[0] - seed)/turn)
    upper = torch.floor((joint_limits[1] - seed)/turn)
    winding = torch.round((current_q.unsqueeze(-2) - seed)/turn)
    winding = torch.minimum(torch.maximum(winding, lower), upper)
    return torch.where(lower <= upper, seed + winding*turn, seed)


def solve_pose_with_nearest_seed(native_solve, joint_limits, goal, current, *, receipt=None, **kwargs):
    """Adapt the IK goal seed inside the existing single native planning call."""
    seed = kwargs['seed_config']
    kwargs['seed_config'] = nearest_revolute_goal_seed(seed, current.position, joint_limits)
    if receipt is not None:
        receipt.update(policy=IK_GOAL_SEED_POLICY,
            input_goal_q=seed.detach().cpu().reshape(-1, 6).tolist(),
            selected_goal_q=kwargs['seed_config'].detach().cpu().reshape(-1, 6).tolist())
    return native_solve(goal, current, **kwargs)



def solve_lm_with_nearest_seeds(native_solve, joint_limits, *, receipt=None, **kwargs):
    """Present the existing LM seed bank in consistent winding before IK ranks it.

    Native IK recomputes all costs and constraints on these same candidates.
    No seed is added, removed, filtered or chosen by this representation step.
    """
    result = native_solve(**kwargs)
    current = kwargs['current_state'].position
    original = result.js_solution.position
    seeds = original.reshape(current.shape[0], -1, current.shape[-1])
    selected = nearest_revolute_goal_seed(seeds, current, joint_limits)
    adapted = copy.copy(result)
    adapted.js_solution = result.js_solution.clone()
    adapted.js_solution.position = selected.reshape(original.shape)
    adapted.solution = selected.reshape(result.solution.shape)
    if receipt is not None:
        delta = selected-seeds
        receipt.update(policy=IK_GOAL_SEED_POLICY,
            seed_count_per_batch=int(seeds.shape[1]),
            changed_joint_count=int((delta.abs() > 1.).sum().item()),
            maximum_abs_turn_change_rad=float(delta.abs().max().item()))
    return adapted

def solve_native_once(backend, goal, state, *, goal_q=None, native_pose_solve=None):
    if goal_q is None:
        result = backend.plan_pose(goal, state, max_attempts=1)
    else:
        # HOME is a physical joint endpoint within the existing pose solver's
        # implicit-goal mode. Bypass IK and its equivalent-winding adapter.
        # Every native trajectory candidate must retain the intentional HOME
        # endpoint; otherwise spare seeds can introduce a different joint goal.
        seeds = goal_q.repeat(1, backend.trajopt_solver.config.num_seeds, 1)
        result = native_pose_solve(goal, state, seed_config=seeds,
            use_implicit_goal=True, finetune_attempts=1, finetune_dt_scale=.55)
    if result is None or not bool(result.success.all().item()):
        # Explain the solver's existing failure, without running another solve,
        # collision computation, acceptance gate or retry. Successful plans do
        # not inspect these metrics at all.
        details = {}
        if result is not None:
            for name in ('position_error', 'rotation_error'):
                value = getattr(result, name, None)
                if value is not None:
                    details[name] = float(value.max().item())
            for name in ('metrics', 'interpolated_metrics'):
                metrics = getattr(result, name, None)
                if metrics is not None:
                    constraints = metrics.costs_and_constraints.constraints
                    details[name] = {key: float(value.max().item())
                        for key, value in zip(constraints.names, constraints.values, strict=True)}
        suffix = ': ' + json.dumps(details) if details else ''
        raise RuntimeError('Native MotionPlanner produced no successful trajectory' + suffix)
    return result


def command_time_scale(data, *, tcp_speed, fraction, speed_limit, zones,
                       joint_velocity_limits):
    """Set a uniform nominal clock from sampled command rates, without a gate."""
    speeds = np.full(len(tcp_speed), float(speed_limit))
    if zones:
        ends = np.asarray([z['end_fraction'] for z in zones])
        values = np.asarray([z['speed_m_s'] for z in zones])
        index = np.minimum(np.searchsorted(ends, fraction, side='left'), len(values)-1)
        speeds = np.minimum(speeds, values[index])
    return max(1., float(np.max(np.abs(data['velocities'])/joint_velocity_limits)),
               float(np.sqrt(np.max(np.abs(data['accelerations']))/2.)),
               float(np.cbrt(np.max(np.abs(data['jerks']))/10.)),
               float(np.max(tcp_speed/speeds)))


def spatial_command_clock(*, knots, start, start_qd, end, knot_dt, request, kin):
    """Generate a local clock on the native curve, retaining its request start.

    The free-space native clock fixes the four starting controls, including
    supplied velocity. Keep its first span's duration so the initial commanded
    velocity is preserved. Timing bounds drive clock generation here; no pose,
    collision, tracking or task approval is added to unchecked execution.
    """
    from spline_motion import _fk_jacobian_batch
    from .zone_retime import retime_zones

    start = np.asarray(start, np.float32).astype(float)
    end = np.asarray(end, np.float32).astype(float)
    qd = np.asarray(start_qd, np.float32).astype(float)
    padded = np.vstack([start + np.arange(-1, 3)[:, None]*qd*knot_dt,
                        np.asarray(knots, float)[:-1], np.tile(end, (4, 1))])
    reaches = np.array([sum(np.linalg.norm(t[:3, 3]) for t in kin.origins[i+1:])+.18
                        for i in range(6)])
    result = retime_zones(knots=knots, start_q=start, end_q=end, native_knot_dt=knot_dt,
        native_controls=padded, preserve_start_clock=True, probe_count=33,
        zones=request['speed_zones'], speed_limit_m_s=request['speed_limit_m_s'],
        joint_velocity_limits=kin.velocity*request['joint_velocity_fraction'], reaches=reaches,
        fk_batch=lambda values: _fk_jacobian_batch(kin, values)[:2], goal=request['goal'])
    result['native_controls'] = padded
    return result


def apply_canonical_inertials_unchecked(planner, urdf):
    from .inertial_calibration import canonical_inertials, native_dynamics_rollouts
    import torch
    rows = canonical_inertials(urdf)
    roles = native_dynamics_rollouts(planner)
    for _, rollout in roles:
        dynamics = rollout.transition_model.robot_dynamics
        params = dynamics.kinematics_config
        for name in params.link_name_to_idx_map:
            row = rows[name]
            dynamics.update_link_inertial(name, row['mass'],
                torch.as_tensor(row['com'], device=params.link_masses_com.device,
                                dtype=params.link_masses_com.dtype),
                torch.as_tensor(row['inertia'], device=params.link_inertias.device,
                                dtype=params.link_inertias.dtype))
    return roles


class NativeLoadedLinearOrientation:
    """Scale the native rotation cost, with unit orientation axis factors.

    The pinned axis-angle implementation applies axis factors before atan2;
    large factors saturate the angle instead of scaling its squared penalty.
    The existing scalar weight scales its value and gradient together. Only
    trajectory optimizer cost weights change; IK and convergence retain their
    native weights and every new request resets the fixed backing tensors.
    """
    def __init__(self, planner, *, rollouts=None):
        if rollouts is None:
            from .attachments import native_rollouts
            rollouts = native_rollouts(planner)
        self.stores = []
        seen = set()
        for role, rollout in rollouts:
            manager = getattr(rollout, 'cost_manager', None)
            if not role.startswith('trajopt/') or manager is None or not manager.has_cost('tool_pose'):
                continue
            weight = manager.get_cost('tool_pose')._weight
            if weight.data_ptr() in seen:
                continue
            seen.add(weight.data_ptr())
            self.stores.append((weight, weight.clone()))

    def begin(self, factor):
        for weight, original in self.stores:
            weight.copy_(original)
            weight[1].copy_(original[1]*float(factor))


class LeanNativePlanner:
    def __init__(self, output, robot_config=None, *, planner_objective='legacy'):
        if planner_objective not in ('legacy', 'cycle_time'):
            raise ValueError('Unknown native planner objective')
        import torch
        import curobo.runtime as runtime
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.types import JointState, GoalToolPose
        from curobo._src.geom.types import SceneCfg
        from curobo._src.cost.tool_pose_criteria import ToolPoseCriteria
        from kinematics import Kinematics
        from .attachments import NativeAttachments
        from .native_payload_rollout import NativePayloadWorldRollout
        from .native_self_collision import native_self_collision_builder
        from .robot_config import build_robot_config, PAYLOAD

        began = time.perf_counter()
        runtime.cache_dir = '@@CACHE_ROOT@@/curobo-v080'
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.torch, self.JointState = torch, JointState
        self.GoalToolPose, self.SceneCfg = GoalToolPose, SceneCfg
        self.Criteria = ToolPoseCriteria
        self.kin = Kinematics()
        self.planner_objective = planner_objective
        self.sequence = 0
        config_path = Path(robot_config) if robot_config else build_robot_config(
            self.output/'robot', runtime_verification='none')
        self.robot_config = json.loads(config_path.read_text())
        self.native_self_collision = {}
        with native_self_collision_builder(self.native_self_collision):
            cfg = MotionPlannerCfg.create(robot=self.robot_config,
                scene_model={'cuboid': {'warmup_far': {'dims': [.01]*3, 'pose': [0,0,-10,1,0,0,0]}}},
                collision_cache={'obb': 64}, num_ik_seeds=NATIVE_IK_SEEDS,
                num_trajopt_seeds=NATIVE_TRAJOPT_SEEDS,
                position_tolerance=.0003, orientation_tolerance=.003,
                use_cuda_graph=True, self_collision_check=True, random_seed=123,
                optimizer_collision_activation_distance=.005)
        # The default .2 s retiming cap can clip the time needed by a slow,
        # orientation-guided HOME curve while physical acceleration stays 2.
        cfg.trajopt_solver_config.maximum_trajectory_dt = NATIVE_MAXIMUM_DT
        cfg.trajopt_solver_config.interpolation_dt = DT
        cfg.trajopt_solver_config.interpolation_buffer_size = 5000
        self.native_collision_batches = {}
        self._restore_collision_batches = None
        if cfg.trajopt_solver_config.num_seeds > 1:
            from .native_collision_batches import install_collision_batch_adapter
            self._restore_collision_batches = install_collision_batch_adapter(
                receipt=self.native_collision_batches)
        self.planner = MotionPlanner(cfg)
        # Install before CUDA capture so the same native solve optimizes and
        # enforces the complete payload box against every world cuboid.
        self.payload_world = NativePayloadWorldRollout(self.planner)
        self.native_orientation = NativeLoadedLinearOrientation(self.planner)
        self.native_motion_objective = None
        if planner_objective == 'cycle_time':
            from .native_motion_objective import NativeMotionTimeObjective
            self.native_motion_objective = NativeMotionTimeObjective(self.planner)
            self.native_motion_objective.update(joint_velocity_limits=self.kin.velocity*.35,
                                                speed_limit_m_s=.24)
        self.attachments = NativeAttachments(self.planner, PAYLOAD)
        self.dynamics_rollouts = apply_canonical_inertials_unchecked(
            self.planner, self.robot_config['robot_cfg']['kinematics']['urdf_path'])
        from .native_convergence import NativeConvergenceStopping
        self.native_stopping = NativeConvergenceStopping(self.planner.trajopt_solver)
        self.planner.warmup(enable_graph=False, num_warmup_iterations=1)
        torch.cuda.synchronize()
        # Native retiming needs a small reserve when measured start velocity
        # changes the cubic boundary knots. Keep all native limits and one solve.
        self.planner.trajopt_solver.compute_trajectory_dt = partial(
            self.planner.trajopt_solver.compute_trajectory_dt, epsilon=NATIVE_TIME_MARGIN)
        self.native_timing = NativePostOptimizationTimingReserve(self.planner.trajopt_solver)
        # Keep MotionPlanner's one IK + one TrajOpt call and existing CUDA graph
        # shape. Only its copied IK goal seed gets a nearby equivalent winding.
        self.native_goal_seed = {}
        self.native_lm_seed = {}
        limits = self.planner.ik_solver.kinematics.get_joint_limits().position
        for name in ('solve_single', 'solve_batch'):
            lm = self.planner.ik_solver.seed_ik_solver
            setattr(lm, name, partial(solve_lm_with_nearest_seeds, getattr(lm, name),
                                     limits, receipt=self.native_lm_seed))
        self.native_pose_solve = self.planner.trajopt_solver.solve_pose
        self.planner.trajopt_solver.solve_pose = partial(solve_pose_with_nearest_seed,
            self.planner.trajopt_solver.solve_pose,
            self.planner.ik_solver.kinematics.get_joint_limits().position,
            receipt=self.native_goal_seed)
        self.ready = {'status': 'ready', 'planner': 'curobo.motion_planner.MotionPlanner',
            'runtime_verification': 'none', 'checks_run': [], 'pid': os.getpid(),
            'model_load_count': 1, 'warmup_wall_seconds': time.perf_counter()-began,
            'robot_config': str(config_path), 'native_warmup_completed': True,
            'canonical_urdf_inertials_applied': True,
            'ik_goal_seed_policy': IK_GOAL_SEED_POLICY,
            'native_time_margin_epsilon': NATIVE_TIME_MARGIN,
            'native_maximum_trajectory_dt': NATIVE_MAXIMUM_DT,
            'native_ik_seeds': self.planner.ik_solver.config.num_seeds,
            'native_trajopt_seeds': self.planner.trajopt_solver.config.num_seeds,
            'native_collision_batching_enabled': self._restore_collision_batches is not None,
            'native_collision_batch_warmup': self.native_collision_batches,
            'native_self_collision_builds': self.native_self_collision,
            'native_convergence_stopping': self.native_stopping.receipt(),
            'planner_objective': planner_objective,
            'native_motion_objective': (None if self.native_motion_objective is None else
                                        self.native_motion_objective.receipt()),
            'scope': 'Native model initialization and warmup only; no independent acceptance or source verification.'}
        (self.output/'ready.json').write_text(json.dumps(self.ready, indent=2)+'\n')

    def tensor(self, value):
        return self.torch.as_tensor(value, device='cuda', dtype=self.torch.float32)

    def state(self, q, qd=None):
        from .robot_config import JOINT_NAMES
        state = self.JointState.from_position(self.tensor(q).reshape(1,6), joint_names=JOINT_NAMES)
        if qd is not None:
            state.velocity = self.tensor(qd).reshape(1,6)
        return state

    def _world_payload(self, request):
        from .robot_config import PAYLOAD, interior_box_search_spheres
        world = {row['name']: {'dims': row['dims'], 'pose': row['pose']} for row in request['world']}
        self.planner.update_world(self.SceneCfg.create({'cuboid': world}))
        self.payload_world.update(request)
        self.attachments.detach()
        payload = request['payload']
        mass, com, inertia = 0., np.zeros(3), np.zeros(6)
        sphere_count = 0
        if payload is not None:
            dims, transform = np.asarray(payload['dims']), np.asarray(payload['tcp_to_center'])
            spheres = interior_box_search_spheres(dims, .05)
            spheres[:,:3] = spheres[:,:3]@transform[:3,:3].T+transform[:3,3]
            sphere_count = len(spheres)
            for store in self.attachments.stores.values():
                store['manager'].update(self.tensor(spheres),
                    self.state(request['start_q'], request.get('start_qd')), link_name=PAYLOAD)
            mass, com = float(payload['mass_kg']), transform[:3,3]
            diagonal = mass/12*np.array([dims[1]**2+dims[2]**2,
                                        dims[0]**2+dims[2]**2, dims[0]**2+dims[1]**2])
            matrix = transform[:3,:3]@np.diag(diagonal)@transform[:3,:3].T
            inertia = np.array([matrix[0,0],matrix[1,1],matrix[2,2],matrix[0,1],matrix[0,2],matrix[1,2]])
        for _, rollout in self.dynamics_rollouts:
            rollout.transition_model.update_link_inertial(PAYLOAD, mass, self.tensor(com), self.tensor(inertia))
        return {'attached': payload is not None, 'mass_kg': mass, 'sphere_count': sphere_count,
                'inertial_update_applied': True, 'runtime_verification': 'none', 'checks_run': [],
                'world_geometry': dict(self.payload_world.receipt),
                'scope': 'Native interior payload spheres plus exact box/world SAT inside native rollouts; existing robot/self collision remains unchanged.'}

    def _sample(self, raw, current, goal_state, steps):
        from curobo._src.util.trajectory import get_batch_interpolated_trajectory, TrajInterpolationType
        from .robot_config import JOINT_NAMES
        count = (raw.knot.shape[1]+4)*steps+1
        raw.knot_dt = self.tensor([steps*DT-DT*.1])
        sampled, last = get_batch_interpolated_trajectory(raw, self.tensor([DT]),
            kind=TrajInterpolationType.BSPLINE_KNOTS_CUDA,
            out_traj_state=self.JointState.zeros((1,count,6), self.planner.config.device_cfg,
                                                joint_names=JOINT_NAMES),
            device_cfg=self.planner.config.device_cfg, current_state=current, goal_state=goal_state,
            start_idx=self.torch.zeros(1,device='cuda',dtype=self.torch.int32),
            goal_idx=self.torch.zeros(1,device='cuda',dtype=self.torch.int32),
            use_implicit_goal_state=self.torch.ones(1,device='cuda',dtype=self.torch.uint8))
        count = int(last.reshape(-1)[0].item())
        return {name: getattr(sampled, field).detach().cpu().numpy().reshape(-1,6)[:count].astype(float)
                for name, field in zip(FIELDS, ('position','velocity','acceleration','jerk'), strict=True)}

    def plan(self, request):
        from scipy.spatial.transform import Rotation
        from spline_motion import _fk_jacobian_batch
        from .client import linear_axis_spec
        from .robot_config import TOOL
        begin, started = time.perf_counter(), time.time()
        plan_id = f'plan_{self.sequence:05d}'
        self.sequence += 1
        request_path = self.output/(plan_id+'.request.json')
        request_path.write_text(json.dumps(request, indent=2)+'\n')
        attachment = self._world_payload(request)
        start, goal, rotation = np.asarray(request['start_q']), np.asarray(request['goal']), np.asarray(request['rotation'])
        first = self.kin.fk(start)
        direction = goal-first[:3,3]
        criteria = self.Criteria()
        axis, linear_scale, rotation_scalar_factor = None, None, 1.
        rotation_axis_factors = [0., 0., 0.]
        if request['linear']:
            spec = linear_axis_spec(direction, rotation)
            if spec is not None:
                axis, projected = spec
                # Loaded lifts must preserve their narrow departure corridor.
                # Long lifts need the stronger native Cartesian path cost to
                # avoid dipping the carton into its unchanged support geometry.
                linear_scale = ((100. if np.linalg.norm(direction) >= 1. else 10.)
                                if request['payload'] is not None else 1.)
                if request['payload'] is not None:
                    factors = [linear_scale if name != axis else 0. for name in ('x', 'y', 'z')]
                    criteria = self.Criteria(non_terminal_pose_axes_weight_factor=factors+[1., 1., 1.],
                        project_distance_to_goal=projected)
                    # This matches the intended near-zero squared cost of the
                    # former axis factor, without its large-angle saturation.
                    rotation_scalar_factor = linear_scale**2
                    rotation_axis_factors = [1., 1., 1.]
                else:
                    criteria = self.Criteria.linear_motion(axis=axis,
                        non_terminal_scale=linear_scale, project_distance_to_goal=projected)
                    rotation_axis_factors = [linear_scale]*3
        else:
            # An unconstrained empty approach can fold the elbow into the
            # base. Guide its downward axis while leaving the grasp yaw free.
            # Loaded transport retains its original orientation cost.
            weight = 1 if request['payload'] is not None else 1000
            criteria = self.Criteria(non_terminal_pose_axes_weight_factor=[0,0,0,weight,weight,0])
            rotation_axis_factors = [weight, weight, 0.]
        if request.get('orientation_path_weight') is not None:
            axis, linear_scale = None, None
            rotation_scalar_factor = 1.
            weight = float(request['orientation_path_weight'])
            criteria = self.Criteria(non_terminal_pose_axes_weight_factor=[0,0,0,weight,weight,weight])
            rotation_axis_factors = [weight]*3
        self.planner.update_tool_pose_criteria({TOOL: criteria})
        self.native_orientation.begin(rotation_scalar_factor)
        quaternion = Rotation.from_matrix(rotation).as_quat()[[3,0,1,2]]
        native_goal = self.GoalToolPose(tool_frames=[TOOL], position=self.tensor(goal).reshape(1,1,1,1,3),
                                       quaternion=self.tensor(quaternion).reshape(1,1,1,1,4))
        current = self.state(start, request.get('start_qd'))
        joint_goal = request.get('goal_q')
        self.native_goal_seed.clear()
        self.native_lm_seed.clear()
        options = {} if joint_goal is None else {
            'goal_q': self.tensor(joint_goal).reshape(1,1,6),
            'native_pose_solve': self.native_pose_solve}
        self.native_timing.begin(loaded=request['payload'] is not None)
        motion_objective = getattr(self, 'native_motion_objective', None)
        if motion_objective is not None:
            motion_objective.update(
                joint_velocity_limits=self.kin.velocity*request['joint_velocity_fraction'],
                speed_limit_m_s=request['speed_limit_m_s'], active=not request['linear'])
        if getattr(self, 'native_stopping', None) is not None:
            self.native_stopping.begin()
        result = solve_native_once(self.planner, native_goal, current, **options)
        native = result.get_interpolated_plan()
        end = (native.position.detach().cpu().numpy().reshape(-1,6)[-1]
               if joint_goal is None else np.asarray(joint_goal, float))
        raw = result.js_solution.clone().view(1,-1,6)
        raw.knot = raw.knot.reshape(1,-1,6)
        raw.control_space = self.planner.trajopt_solver.auxiliary_rollout.transition_model.control_space
        native_dt = float(raw.knot_dt.reshape(-1)[0].item())
        steps = max(1,int(np.ceil(native_dt/DT)))
        data = self._sample(raw, current, self.state(end), steps)
        # Local timing pays off when a later slow zone would stretch the
        # complete path. Keep the existing generator for increasing lift
        # zones: their native plans already approach the response deadline.
        zone_speeds = [min(request['speed_limit_m_s'], z['speed_m_s'])
                       for z in (request['speed_zones'] or [])]
        spatial_zones = (bool(np.any(np.diff(zone_speeds) < 0)) and
                         np.linalg.norm(direction) >= 1e-7)
        poses, jacobian, _ = _fk_jacobian_batch(self.kin, data['positions'])
        tcp_speed = np.linalg.norm(np.einsum('nij,nj->ni',jacobian,data['velocities']),axis=1)
        fraction = np.clip((poses[:,:3,3]-first[:3,3])@direction/max(float(direction@direction),1e-20),0,1)
        scale = command_time_scale(data, tcp_speed=tcp_speed, fraction=fraction,
            speed_limit=request['speed_limit_m_s'], zones=None if spatial_zones else request['speed_zones'],
            joint_velocity_limits=self.kin.velocity*request['joint_velocity_fraction'])
        uniform_time_reserve = 1.
        if scale > 1.:
            if not spatial_zones:
                # Native resampling rebuilds the boundary controls from the
                # measured start velocity. Its rates therefore do not scale
                # exactly as an unchanged zero-velocity curve would. Reserve
                # 1% on this nominal clock; keep the same single resampling
                # call, measured boundary, and all requested limits.
                uniform_time_reserve = UNIFORM_SAMPLING_TIME_RESERVE
                scale *= uniform_time_reserve
            steps = int(np.ceil(steps*scale))
            data = self._sample(raw, current, self.state(end), steps)
        zoned, clock_fallback = None, None
        if spatial_zones:
            try:
                zoned = spatial_command_clock(knots=raw.knot.detach().cpu().numpy().reshape(-1,6),
                    start=start, start_qd=request.get('start_qd', [0.]*6), end=end,
                    knot_dt=steps*DT, request=request, kin=self.kin)
            except ValueError as error:
                # A clock that cannot retain the measured start uses the
                # existing native uniform generator, without another solve.
                clock_fallback = str(error)
                poses, jacobian, _ = _fk_jacobian_batch(self.kin, data['positions'])
                tcp_speed = np.linalg.norm(np.einsum('nij,nj->ni',jacobian,data['velocities']),axis=1)
                fraction = np.clip((poses[:,:3,3]-first[:3,3])@direction/max(float(direction@direction),1e-20),0,1)
                zone_scale = command_time_scale(data, tcp_speed=tcp_speed, fraction=fraction,
                    speed_limit=request['speed_limit_m_s'], zones=request['speed_zones'],
                    joint_velocity_limits=self.kin.velocity*request['joint_velocity_fraction'])
                if zone_scale > 1.:
                    uniform_time_reserve = UNIFORM_SAMPLING_TIME_RESERVE
                    zone_scale *= uniform_time_reserve
                    steps = int(np.ceil(steps*zone_scale))
                    data = self._sample(raw, current, self.state(end), steps)
                scale *= zone_scale
            else:
                data = zoned['data']
        data = _executable_arrays(data)
        path = self.output/(plan_id+'.npz')
        np.savez(path, **data)
        controls_path = self.output/(plan_id+'.controls.npz')
        control_arrays = dict(knots=raw.knot.detach().cpu().numpy().reshape(-1,6),
            start_q=start, start_qd=request.get('start_qd',[0.]*6), goal_q=end,
            native_knot_dt=native_dt, effective_knot_dt=steps*DT, steps_per_span=steps)
        if zoned is not None:
            control_arrays.update({key: zoned[key] for key in
                ('native_controls', 'composite_controls', 'clock_controls', 'cell_ticks', 'spatial_controls')})
        np.savez(controls_path, **control_arrays)
        evidence = {'planner': 'curobo.motion_planner.MotionPlanner', 'plan_id': plan_id,
            'runtime_verification': 'none', 'checks_run': [], 'native_plan_success': True,
            'native_plan_pose_calls': int(joint_goal is None),
            'native_ik_calls': int(joint_goal is None), 'native_trajopt_solve_pose_calls': 1,
            'native_entrypoint': ('MotionPlanner.plan_pose' if joint_goal is None else 'TrajOptSolver.solve_pose'),
            'native_ik_seed_count': self.planner.ik_solver.config.num_seeds if joint_goal is None else 0,
            'native_trajopt_seed_count': self.planner.trajopt_solver.config.num_seeds,
            'native_collision_batching_policy': (None if self.planner.trajopt_solver.config.num_seeds == 1 else
                'Native kernel batch axis only; all time samples, spheres and obstacles preserved.'),
            'native_max_attempts': 1 if joint_goal is None else None,
            'native_joint_goal': joint_goal,
            'joint_goal_policy': None if joint_goal is None else 'bounded_initial_home_half_turn_family',
            'pid': os.getpid(),
            'native_time_margin_epsilon': NATIVE_TIME_MARGIN,
            'native_maximum_trajectory_dt': NATIVE_MAXIMUM_DT,
            'native_timing_reserve': self.native_timing.receipt(),
            'planner_objective': getattr(self, 'planner_objective', 'legacy'),
            'native_motion_objective': None if motion_objective is None else motion_objective.receipt(),
            'native_convergence_stopping': (self.native_stopping.receipt()
                if getattr(self, 'native_stopping', None) is not None else None),
            'ik_goal_seed_policy': IK_GOAL_SEED_POLICY,
            'native_ik_goal_seed': dict(self.native_goal_seed),
            'native_lm_seed_representation': dict(self.native_lm_seed),
            'started_wall_time_s': started, 'finished_wall_time_s': time.time(),
            'wall_seconds': time.perf_counter()-begin, 'request_file': str(request_path),
            'controls_file': str(controls_path), 'payload': attachment,
            'sample_count': len(data['positions']), 'sample_dt_s': DT,
            'native_linear_axis': axis,
            'native_linear_non_terminal_scale': linear_scale,
            'native_rotation_cost_scalar_factor': rotation_scalar_factor,
            'native_nonterminal_rotation_axis_factors': rotation_axis_factors,
            'native_rotation_cost_scalar_scope': 'Trajectory optimizer terminal and nonterminal cost; IK and convergence weights unchanged.',
            'native_loaded_linear_orientation_axis_factors': ([1., 1., 1.]
                if axis is not None and request['payload'] is not None else None),
            'control_sampling_backend': ('native_CUDA_uniform_cubic' if zoned is None else
                                         'CPU_quintic_clock_on_native_cubic'),
            'orientation_path_weight': request.get('orientation_path_weight'),
            'orientation_path_weight_semantics': 'Legacy request applies native quaternion axis factors before angle calculation; not a scalar cost multiplier.',
            'orientation_path_policy': ('full_orientation_guidance' if request.get('orientation_path_weight') is not None else
                'linear_motion' if request['linear'] else
                'roll_pitch_guidance_yaw_free'),
            'nominal_clock_scale': scale if zoned is None else None,
            'uniform_sampling_time_reserve_factor': uniform_time_reserve if zoned is None else None,
            'speed_zone_policy': ('sampled_spatial_zones_uniform_clock_generation' if zoned is None else
                                  'spatial_zones_local_clock_generation'),
            'spatial_clock_generation_bounds': None if zoned is None else zoned['certificate'],
            'spatial_clock_fallback_reason': clock_fallback,
            'start_velocity_policy': 'Request start_qd supplied to native optimization and command boundary; worker planning-boundary records identify raw or estimated velocity. Local clock retains the first native span duration. No settle or continuity approval.',
            'geometry_scope': 'Native inherited robot/tool search geometry; fixed-base omitted, payload interior spheres plus exact box/world native rollout geometry, no external approval.',
            'scope': 'One native planning call followed by command generation. Zoned curves use explicit CPU time parameterization with generation bounds. No independent pose, collision, tracking, gravity, hash or task approval.'}
        response = {'status': 'success', 'plan_id': plan_id, 'plan_file': str(path),
            'start_position': first[:3,3].tolist(), 'motion_timing': {
                'effective_speed_limit_m_s': request['speed_limit_m_s'],
                'planner_objective': getattr(self, 'planner_objective', 'legacy'),
                'joint_velocity_fraction': request['joint_velocity_fraction'], 'planner_mode': 'curobo_v2',
                'runtime_verification': 'none', 'commanded_motion_sim_seconds': len(data['positions'])*DT},
            'evidence': evidence}
        (self.output/(plan_id+'.json')).write_text(json.dumps(response,indent=2)+'\n')
        return response
