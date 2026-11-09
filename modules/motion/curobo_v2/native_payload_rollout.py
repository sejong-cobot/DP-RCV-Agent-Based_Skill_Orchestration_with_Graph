"""Exact payload/world geometry inside the existing native solver rollouts.

This adds an optimizer term and native feasibility constraint, not a second
planning call or a post-plan acceptance check. Native robot, tool and interior
payload sphere checks remain enabled. The complement covers world cuboids;
it does not claim additional exact payload/robot or continuous-time coverage.
"""
from copy import copy
from functools import partial

import torch

from .native_payload_world import obb_signed_separation


def quaternion_matrix(quaternion):
    """Differentiable native wxyz quaternion to an orthonormal matrix."""
    q = quaternion / torch.linalg.vector_norm(quaternion, dim=-1, keepdim=True).clamp_min(1e-12)
    w, x, y, z = q.unbind(-1)
    return torch.stack((1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                        2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                        2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)), -1).reshape(q.shape[:-1]+(3, 3))


def source_contact_center(center, rotation, dims, tcp_rotation,
                          support_center, support_rotation, support_dims, enabled):
    """Quasi-static unilateral compression of the existing suction joint.

    The commissioned six-cup joints have local transZ limits +/-3 mm,
    stiffness 20000 N/m and damping 200 N s/m per cup (assets.py).
    Only the compression branch against the designated source support is
    represented here. Vertical departure over the support is continuous at
    separation; lateral edge departure does not model spring transients.
    World queries use this same displacement for the box and its interior
    spheres. Inertia and self-collision retain the nominal rigid attachment;
    this geometric term does not simulate spring forces.
    """
    up = -tcp_rotation[..., :, 2]
    delta = center-support_center
    axes_a, axes_b = rotation.unbind(-1), support_rotation.unbind(-1)
    axes = [*axes_a, *axes_b]
    for a in axes_a:
        for b in axes_b:
            left, right = torch.broadcast_tensors(a, b)
            axes.append(torch.linalg.cross(left, right, dim=-1))
    separation = torch.full_like(center[..., 0], -torch.inf)
    exit_distance = torch.full_like(separation, torch.inf)
    exit_rate = torch.zeros_like(separation)
    for axis in axes:
        norm2 = axis.square().sum(-1)
        nonzero = norm2 > 0
        norm = torch.where(nonzero, norm2, torch.ones_like(norm2)).sqrt()
        projected = (delta*axis).sum(-1)
        radius = ((rotation*axis.unsqueeze(-1)).sum(-2).abs()*dims*.5).sum(-1)
        radius = radius+((support_rotation*axis.unsqueeze(-1)).sum(-2).abs()*support_dims*.5).sum(-1)
        gap = torch.where(nonzero, (projected.abs()-radius)/norm, -torch.inf)
        separation = torch.maximum(separation, gap)
        velocity = (up*axis).sum(-1)
        valid = nonzero & (velocity.abs() > 0)
        denominator = torch.where(valid, velocity.abs(), torch.ones_like(velocity))
        distance = torch.where(valid, (radius-velocity.sign()*projected)/denominator, torch.inf)
        better = distance < exit_distance
        exit_rate = torch.where(better, velocity.abs()/norm, exit_rate)
        exit_distance = torch.minimum(exit_distance, distance)
    # An infinite support plane would incorrectly compress boxes outside its
    # footprint. All 15 axes establish actual finite OBB intersection first.
    # A source top contact only permits compression on the support's upper side.
    upper_side = (delta*support_rotation[:, 2]).sum(-1) > 0
    contact = (separation < 0) & upper_side
    deflection = torch.where(contact, exit_distance.clamp(0., .003)*enabled,
                             torch.zeros_like(separation))
    moved = center+up*deflection.unsqueeze(-1)
    # This reuses the known separating axis analytically. Resolved contact is
    # exactly tangent; no world geometry or numerical tolerance is changed.
    # Past 3 mm the negative residual remains a native feasibility constraint.
    support_gap = torch.where(contact, (deflection-exit_distance)*exit_rate, separation)
    return moved, deflection, support_gap


class NativePayloadWorldRollout:
    """Fixed-address geometry shared by optimizer and native metric managers."""

    def __init__(self, planner, *, rollouts=None, capacity=64):
        if rollouts is None:
            from .attachments import native_rollouts
            rollouts = native_rollouts(planner)
        self.capacity = capacity
        device = planner.config.device_cfg.device
        self.enabled = torch.zeros((), device=device)
        self.payload_dims = torch.ones(3, device=device)
        self.payload_translation = torch.zeros(3, device=device)
        self.payload_rotation = torch.eye(3, device=device)
        self.world_center = torch.zeros(capacity, 3, device=device)
        self.world_rotation = torch.eye(3, device=device).repeat(capacity, 1, 1)
        self.world_dims = torch.ones(capacity, 3, device=device)
        self.world_active = torch.zeros(capacity, device=device)
        self.support_enabled = torch.zeros((), device=device)
        self.support_center = torch.zeros(3, device=device)
        self.support_rotation = torch.eye(3, device=device)
        self.support_dims = torch.ones(3, device=device)
        self.support_mask = torch.zeros(capacity, dtype=torch.bool, device=device)
        self.receipt = {'policy': 'exact_payload_obb_world_inside_native_rollouts',
            'arithmetic': 'Explicit FP32 component products and sums; unaffected by native TF32 matmul policy.',
            'capacity': capacity, 'managers': [], 'world_obstacle_count': 0,
            'scope': 'All world cuboids at each native evaluated state; existing robot/self checks retained; no external acceptance or retry.'}
        seen, scene_stores = set(), {}
        for role, rollout in rollouts:
            params = rollout.transition_model.robot_model.config.kinematics_config
            payload_index = params.link_name_to_idx_map['attached_object']
            sphere_mask = params.link_sphere_idx_map == payload_index
            for manager in rollout._cost_manager_list:
                if not manager.has_cost('scene_collision'):
                    continue
                scene_cost = manager.get_cost('scene_collision')
                # Resolve static membership before CUDA capture. Scene costs
                # can be shared across managers, but their sphere ordering
                # must agree before reusing this wrapper and fixed mask.
                if id(scene_cost) in scene_stores:
                    if not torch.equal(scene_stores[id(scene_cost)], sphere_mask):
                        raise ValueError('Shared native scene cost has inconsistent payload sphere ordering')
                else:
                    if sphere_mask.numel() != scene_cost.config.num_spheres:
                        raise ValueError('Native payload sphere mask differs from scene cost capacity')
                    scene_stores[id(scene_cost)] = sphere_mask
                    scene_cost.forward = partial(self._scene_forward,
                        native_forward=scene_cost.forward, payload_mask=sphere_mask)
                if id(manager) in seen:
                    continue
                seen.add(id(manager))
                manager.compute_costs = partial(self._compute_costs,
                    native_compute=manager.compute_costs, scene_cost=scene_cost)
                self.receipt['managers'].append({'role': role,
                    'payload_sphere_capacity': int(sphere_mask.sum().item()),
                    'native_scene_activation_distance': scene_cost.config.activation_distance.detach().cpu().tolist()})
        self.receipt['sphere_world_geometry'] = {
            'policy': 'same_source_contact_translation_as_full_payload_obb',
            'unique_native_scene_costs': len(scene_stores),
            'scope': 'Only active attached_object world-query sphere centers translate; radii, robot/tool '
                     'spheres, native scene weights and all world obstacles are unchanged. '
                     'Self-collision and dynamics retain nominal rigid attachment.'}

    def storage_pointers(self):
        return {name: value.data_ptr() for name, value in vars(self).items()
                if isinstance(value, torch.Tensor)}

    def update(self, request):
        """Copy request geometry before the one native solve, without judging it."""
        world = request['world']
        if len(world) > self.capacity:
            raise ValueError('Native payload world exceeds configured obstacle capacity')
        self.world_active.zero_()
        n = len(world)
        if n:
            data = torch.as_tensor([row['pose'] for row in world],
                device=self.world_center.device, dtype=self.world_center.dtype)
            self.world_center[:n].copy_(data[:, :3])
            self.world_rotation[:n].copy_(quaternion_matrix(data[:, 3:]))
            self.world_dims[:n].copy_(torch.as_tensor([row['dims'] for row in world],
                device=self.world_dims.device, dtype=self.world_dims.dtype))
            self.world_active[:n].fill_(1.)
        payload = request.get('payload')
        if payload is not None:
            transform = torch.as_tensor(payload['tcp_to_center'],
                device=self.payload_rotation.device, dtype=self.payload_rotation.dtype)
            self.payload_rotation.copy_(transform[:3, :3])
            self.payload_translation.copy_(transform[:3, 3])
            self.payload_dims.copy_(torch.as_tensor(payload['dims'],
                device=self.payload_dims.device, dtype=self.payload_dims.dtype))
        self.enabled.fill_(float(payload is not None))
        self.support_enabled.zero_()
        self.support_mask.zero_()
        contact = payload.get('source_support_contact') if payload is not None else None
        evidence = None
        if contact is not None:
            index = next((i for i, row in enumerate(world)
                          if row['name'] == contact['world_name']), None)
            if index is None:
                raise ValueError('Designated source support is absent from native world')
            self.support_center.copy_(self.world_center[index])
            self.support_rotation.copy_(self.world_rotation[index])
            self.support_dims.copy_(self.world_dims[index])
            self.support_mask[index] = True
            self.support_enabled.fill_(1.)
            evidence = {'world_name': contact['world_name'],
                'policy': 'finite_support_sat_quasi_static_compression_along_negative_tool_z',
                'trans_z_limits_m': [-.003, .003],
                'stiffness_per_cup_n_m': 20000., 'damping_per_cup_n_s_m': 200.,
                'asset_source': 'isaac_h2017_palletizing/assets.py suction_point transZ',
                'continuity_scope': 'Vertical source departure; no lateral-edge spring transient simulation.',
                'scope': 'Same full OBB and interior-sphere translation for every world obstacle; '
                         'nominal rigid inertia and self-collision unchanged; no spring-force simulation.'}
        self.receipt.update(world_obstacle_count=n, payload_enabled=payload is not None,
                            source_support_contact=evidence, support_contact_allowance=None)

    def _payload_geometry(self, state):
        poses = state.tool_poses
        index = poses.tool_frames.index('six_cup_tcp')
        tcp_rotation = quaternion_matrix(poses.quaternion[..., index, :])
        # The native seed solver enables TF32 globally. Geometry must retain
        # FP32 precision: rounded matrix products corrupt nearly parallel SAT
        # axes. Explicit component products avoid changing native math policy.
        center = poses.position[..., index, :] + (tcp_rotation*self.payload_translation).sum(-1)
        rotation = (tcp_rotation.unsqueeze(-1)*self.payload_rotation).sum(-2)
        center, deflection, support_gap = source_contact_center(center, rotation, self.payload_dims,
            tcp_rotation, self.support_center, self.support_rotation, self.support_dims,
            self.support_enabled)
        shift = -tcp_rotation[..., :, 2]*deflection.unsqueeze(-1)
        return center, rotation, shift, support_gap

    def _scene_forward(self, state, *args, native_forward, payload_mask, **kwargs):
        """Use one compliant world geometry without mutating the native state.

        The unchanged native scene query sees every obstacle once. Its
        autograd input retains both native FK and compression derivatives.
        Self-collision and dynamics never receive this shallow query copy.
        """
        _, _, shift, _ = self._payload_geometry(state)
        spheres = state.robot_spheres
        active_payload = payload_mask & (spheres[..., 3] > 0)
        centers = torch.where(active_payload.unsqueeze(-1),
                              spheres[..., :3]+shift.unsqueeze(-2), spheres[..., :3])
        query = copy(state)
        query.robot_spheres = torch.cat((centers, spheres[..., 3:]), dim=-1)
        return native_forward(query, *args, **kwargs)

    def _compute_costs(self, state, *args, native_compute, scene_cost, **kwargs):
        collection = native_compute(state, *args, **kwargs)
        center, rotation, _, support_gap = self._payload_geometry(state)
        separation = obb_signed_separation(center, rotation, self.payload_dims,
            self.world_center, self.world_rotation, self.world_dims)
        separation = torch.where(self.support_mask,
            torch.maximum(separation, support_gap.unsqueeze(-1)), separation)
        eta = scene_cost.config.activation_distance.reshape(-1)[0]
        penetration = torch.relu(eta-separation)
        # Same C1 activation as the native sphere collision term. Constraint
        # managers use eta=0, so exact tangency has zero penalty.
        smooth = torch.where(penetration > eta, penetration-.5*eta,
            .5*penetration.square()/eta.clamp_min(1e-12))
        cost = (smooth*self.world_active).sum(-1)*self.enabled*scene_cost._weight.reshape(-1)[0]
        collection.add(cost.unsqueeze(-1), 'payload_world')
        return collection
