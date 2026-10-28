"""Optional path-time guidance inside the existing native trajectory solve.

The cost is a differentiable proxy in seconds, not a cycle-time prediction or
a time-optimal solver. Native constraints and downstream timing remain in
charge. It favors less joint/TCP travel at the requested speed limits without
raising those limits or making another planning call.
"""
from functools import partial

import numpy as np
import torch


# An initial tuning coefficient, one tenth of the pinned native velocity
# regularization weight (1000). Different cost units prevent a dominance or
# success guarantee from that numeric comparison; simulation must measure it.
PATH_TIME_WEIGHT = 100.
SMOOTHING_SECONDS = 1.e-4


def path_time_terms(joint_positions, tcp_positions, joint_speed, tcp_speed):
    """Smooth L4 norm of per-segment joint/TCP travel divided by speed.

    Return one nonnegative seconds-valued term per native state. Zero travel
    has zero cost and finite zero gradient; the first state has no segment.
    Only positions are used, so retiming cannot lower the objective by making
    the same geometric path slower. Spatial contact zones remain the command
    clock's responsibility, not an estimated duration in this geometry cost.
    """
    dq = joint_positions[..., 1:, :] - joint_positions[..., :-1, :]
    dx = tcp_positions[..., 1:, :] - tcp_positions[..., :-1, :]
    joint_squared = (dq / joint_speed).square()
    tcp_squared = dx.square().sum(-1, keepdim=True) / tcp_speed.square()
    squared = torch.cat((joint_squared, tcp_squared), dim=-1)
    seconds = (squared.square().sum(-1) + SMOOTHING_SECONDS**4).pow(.25) - SMOOTHING_SECONDS
    # Smooth arithmetic is analytically nonnegative; clamp a possible roundoff
    # residual at the zero-motion origin, without affecting finite motion.
    seconds = seconds.clamp_min(0.)
    return torch.cat((torch.zeros_like(joint_positions[..., :1, 0]), seconds), dim=-1)


class NativeMotionTimeObjective:
    """Append a geometric time proxy to TrajOpt optimizer cost managers only.

    Install before CUDA capture. Per-request limits use fixed backing tensors;
    IK, graph, native metrics and feasibility/constraint managers are untouched.
    """
    def __init__(self, planner, *, optimizer_rollouts=None):
        device = planner.config.device_cfg.device
        self.joint_speed = torch.ones(6, device=device)
        self.tcp_speed = torch.ones((), device=device)
        self.enabled = torch.zeros((), device=device)
        self._active = False
        self._limits = None
        self._managers = []
        if optimizer_rollouts is None:
            optimizer_rollouts = planner.trajopt_solver.core.optimizer_rollouts
        seen = set()
        for index, rollout in enumerate(optimizer_rollouts):
            manager = rollout.cost_manager
            if manager is None or id(manager) in seen:
                continue
            seen.add(id(manager))
            manager.compute_costs = partial(self._compute_costs, native_compute=manager.compute_costs)
            self._managers.append(index)
        if not self._managers:
            raise ValueError('Cycle-time objective requires a native trajectory optimizer cost manager')

    def update(self, *, joint_velocity_limits, speed_limit_m_s, active=True):
        joint = np.asarray(joint_velocity_limits, dtype=float)
        speed = float(speed_limit_m_s)
        if (joint.shape != (6,) or not np.isfinite(joint).all() or np.any(joint <= 0)
                or not np.isfinite(speed) or speed <= 0):
            raise ValueError('Path-time objective requires finite positive requested speed limits')
        self.joint_speed.copy_(torch.as_tensor(joint, device=self.joint_speed.device,
                                             dtype=self.joint_speed.dtype))
        self.tcp_speed.fill_(speed)
        self.enabled.fill_(float(active))
        self._active = bool(active)
        self._limits = dict(joint_speed_rad_s=joint.tolist(), tcp_speed_m_s=speed)

    def _compute_costs(self, state, *args, native_compute, **kwargs):
        collection = native_compute(state, *args, **kwargs)
        poses = state.tool_poses
        index = poses.tool_frames.index('six_cup_tcp')
        cost = path_time_terms(state.joint_state.position, poses.position[..., index, :],
                               self.joint_speed, self.tcp_speed) * (self.enabled * PATH_TIME_WEIGHT)
        collection.add(cost.unsqueeze(-1), 'path_time_proxy')
        return collection

    def receipt(self):
        return dict(name='cycle_time', policy='native_optimizer_normalized_joint_and_tcp_path_time',
            surrogate='sum_of_smoothed_L4_segment_travel_over_requested_speed',
            surrogate_units='seconds_proxy_not_predicted_execution_seconds',
            weight=PATH_TIME_WEIGHT, smoothing_seconds=SMOOTHING_SECONDS,
            active_for_request=self._active,
            activation_policy='free_space_only_linear_contact_lift_descent_unchanged',
            tuning_status='initial_coefficient_requires_matched_simulation',
            requested_limits=self._limits, optimizer_manager_count=len(self._managers),
            limits_changed=False, native_constraints_changed=False,
            spatial_zone_handling='unchanged downstream command clock',
            scope='Geometry guidance inside one native solve; no shortest-time or physical-speedup guarantee. '
                  'Native IK, feasibility, contact speeds, payload reserve and command timing are unchanged.')
