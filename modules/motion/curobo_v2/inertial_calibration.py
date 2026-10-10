"""Canonical URDF inertials for pinned V2 parser defects; bounds stay intact.

The pinned parser applies origin translation twice and discards its parsed
inertia array. Override native backing stores through the dynamics API. This
corrects the declared URDF model, not unmeasured PhysX tensor equivalence.
"""
import hashlib
from pathlib import Path
import xml.etree.ElementTree as ET
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation


def _vector(element, attribute, default):
    value = np.fromstring(element.get(attribute, default), sep=' ') if element is not None else np.fromstring(default, sep=' ')
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError('URDF requires three finite ' + attribute + ' values')
    return value


def canonical_inertials(urdf):
    rows = {}
    for link in ET.parse(urdf).getroot().findall('link'):
        name = link.get('name')
        if not name or name in rows:
            raise ValueError('Unique URDF link names required')
        inertial = link.find('inertial')
        if inertial is None:
            rows[name] = {'mass': 0., 'com': np.zeros(3), 'inertia': np.zeros(6)}
            continue
        mass = float(inertial.find('mass').get('value'))
        origin = inertial.find('origin')
        com = _vector(origin, 'xyz', '0 0 0')
        rotation = Rotation.from_euler('xyz', _vector(origin, 'rpy', '0 0 0')).as_matrix()
        raw = inertial.find('inertia')
        a, b, c, d, e, f = [float(raw.get(key)) for key in ('ixx', 'iyy', 'izz', 'ixy', 'ixz', 'iyz')]
        matrix = np.array([[a, d, e], [d, b, f], [e, f, c]])
        if not np.isfinite(mass) or mass < 0 or not np.isfinite(matrix).all():
            raise ValueError('Finite nonnegative mass and finite inertia required')
        if np.linalg.eigvalsh(matrix).min() < -1e-12:
            raise ValueError('Inertia must be positive semidefinite')
        matrix = rotation @ matrix @ rotation.T
        rows[name] = {'mass': mass, 'com': com,
                      'inertia': np.array([matrix[0,0], matrix[1,1], matrix[2,2], matrix[0,1], matrix[0,2], matrix[1,2]])}
    return rows


def _array_sha(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def native_dynamics_rollouts(planner):
    from .attachments import native_rollouts
    return [(role + '/' + name, SimpleNamespace(transition_model=getattr(rollout, name)))
            for role, rollout in native_rollouts(planner)
            for name in ('transition_model', 'metrics_transition_model')]


def native_cspace_configuration(planner):
    """Read actual initialized cost objects, separating costs and constraints."""
    from .attachments import native_rollouts
    rows = []
    for role, rollout in native_rollouts(planner):
        for name in ('cost_manager', 'constraint_manager', 'metrics_cost_manager', 'metrics_constraint_manager'):
            manager = getattr(rollout, name)
            if manager is None or not manager.has_cost('cspace'):
                continue
            cost = manager.get_cost('cspace')
            config = cost.config
            activation = config.activation_distance.detach().cpu().numpy()
            effort = config.joint_limits.effort.detach().cpu().numpy()
            eta = activation[1] if config.cost_type.name == 'POSITION' else activation[4]
            effective = effort.copy()
            effective[0] += eta * (effort[1] - effort[0])
            effective[1] -= eta * (effort[1] - effort[0])
            rows.append({'role': role, 'manager': name, 'cost_type': config.cost_type.name,
                'activation_distance': activation.tolist(), 'weight': cost._weight.detach().cpu().tolist(),
                'urdf_effort_bounds_nm': effort.tolist(), 'effective_effort_bounds_nm': effective.tolist()})
    return rows


def apply_inertial_calibration(rollouts, urdf):
    """Update and byte-check each actual native dynamics backing store."""
    import torch
    canonical = canonical_inertials(urdf)
    stores = []
    for role, rollout in rollouts:
        dynamics = rollout.transition_model.robot_dynamics
        if dynamics is None:
            raise ValueError('Native dynamics required for calibrated inertials: ' + role)
        params = dynamics.kinematics_config
        limits = {key: getattr(params.joint_limits, key).clone() for key in
                  ('position', 'velocity', 'acceleration', 'jerk', 'effort')}
        names = params.link_name_to_idx_map
        unknown = set(names) - set(canonical)
        if unknown:
            raise ValueError('Unknown native inertial links: ' + str(sorted(unknown)))
        before_mass = params.link_masses_com.detach().cpu().numpy().copy()
        before_inertia = params.link_inertias.detach().cpu().numpy().copy()
        expected_mass = params.link_masses_com.clone()
        expected_inertia = params.link_inertias.clone()
        for name, index in names.items():
            row = canonical[name]
            com = torch.as_tensor(row['com'], device=expected_mass.device, dtype=expected_mass.dtype)
            inertia = torch.as_tensor(row['inertia'], device=expected_inertia.device, dtype=expected_inertia.dtype)
            dynamics.update_link_inertial(name, mass=row['mass'], com=com, inertia=inertia)
            expected_mass[index, :3] = com
            expected_mass[index, 3] = row['mass']
            expected_inertia[index, :6] = inertia
        if not torch.equal(params.link_masses_com, expected_mass) or not torch.equal(params.link_inertias, expected_inertia):
            raise ValueError('Native inertial override backing store mismatch: ' + role)
        if any(not torch.equal(value, getattr(params.joint_limits, key)) for key, value in limits.items()):
            raise ValueError('Native joint bounds changed during inertial calibration')
        stores.append({'role': role, 'link_names': names,
            'mass_com_pointer': params.link_masses_com.data_ptr(), 'inertia_pointer': params.link_inertias.data_ptr(),
            'before_mass_com': before_mass.tolist(), 'before_inertia': before_inertia[:, :6].tolist(),
            'after_mass_com': expected_mass.detach().cpu().tolist(),
            'after_inertia': expected_inertia[:, :6].detach().cpu().tolist(),
            'unchanged_joint_limits': {key: value.detach().cpu().tolist() for key, value in limits.items()},
            'after_mass_com_sha256': _array_sha(expected_mass.detach().cpu().numpy()),
            'after_inertia_sha256': _array_sha(expected_inertia.detach().cpu().numpy())})
    if not stores:
        raise ValueError('No native inertial stores were verified')
    return {'passed': True, 'urdf_file': str(Path(urdf).resolve()),
            'urdf_sha256': hashlib.sha256(Path(urdf).read_bytes()).hexdigest(), 'stores': stores,
            'adapter_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'pinned_parser_defects': ['COM origin composed with its own translation',
                                     'parsed inertia_array not assigned to returned link_inertia'],
            'unique_mass_com_stores': len({row['mass_com_pointer'] for row in stores}),
            'scope': 'Canonical generated-URDF COM once and inertia rotated into link frame; no change to joint bounds, collision geometry, payload mass or vendor source. Not resolved PhysX tensor parity.'}


def reference_gravity(urdf, configurations, joint_names, overrides=None):
    """Independent CPU point-mass moments from URDF tree and joint axes."""
    root = ET.parse(urdf).getroot()
    rows = canonical_inertials(urdf)
    if overrides:
        if set(overrides) - set(rows):
            raise ValueError('Unknown gravity override link')
        rows.update(overrides)
    q = np.asarray(configurations, dtype=float)
    if q.ndim != 2 or q.shape[1] != len(joint_names) or not np.isfinite(q).all():
        raise ValueError('Finite configurations with named joint ordering required')
    joints = list(root.findall('joint'))
    children = {joint.find('child').get('link') for joint in joints}
    bases = set(rows) - children
    if len(bases) != 1:
        raise ValueError('One URDF tree root required')
    result = []
    for values in q:
        transforms = {next(iter(bases)): np.eye(4)}
        ancestors = {next(iter(bases)): []}
        joint_geometry = {}
        pending = joints.copy()
        while pending:
            progress = False
            for joint in pending.copy():
                parent = joint.find('parent').get('link')
                if parent not in transforms:
                    continue
                child = joint.find('child').get('link')
                origin = joint.find('origin')
                T = np.eye(4)
                T[:3, 3] = _vector(origin, 'xyz', '0 0 0')
                T[:3, :3] = Rotation.from_euler('xyz', _vector(origin, 'rpy', '0 0 0')).as_matrix()
                T = transforms[parent] @ T
                lineage = ancestors[parent].copy()
                if joint.get('type') != 'fixed':
                    name = joint.get('name')
                    if joint.get('type') not in ('revolute', 'continuous') or name not in joint_names:
                        raise ValueError('Unsupported or unnamed dynamic joint')
                    index = joint_names.index(name)
                    axis = _vector(joint.find('axis'), 'xyz', '1 0 0')
                    if np.linalg.norm(axis) <= 0:
                        raise ValueError('Nonzero joint axis required')
                    axis /= np.linalg.norm(axis)
                    joint_geometry[index] = (T[:3, 3].copy(), T[:3, :3] @ axis)
                    turn = np.eye(4)
                    turn[:3, :3] = Rotation.from_rotvec(axis * values[index]).as_matrix()
                    T = T @ turn
                    lineage.append(index)
                transforms[child] = T
                ancestors[child] = lineage
                pending.remove(joint)
                progress = True
            if not progress:
                raise ValueError('URDF tree is disconnected or cyclic')
        torque = np.zeros(len(joint_names))
        for name, row in rows.items():
            T = transforms[name]
            center = T[:3, :3] @ row['com'] + T[:3, 3]
            force = np.array([0., 0., -9.81]) * row['mass']
            for index in ancestors[name]:
                position, axis = joint_geometry[index]
                torque[index] -= axis @ np.cross(center - position, force)
        result.append(torque)
    return np.asarray(result)


def verify_static_gravity(rollouts, urdf, configurations, joint_names, overrides=None):
    """Compare independent moments against each distinct native dynamics store."""
    import torch
    from curobo._src.robot.dynamics.dynamics import Dynamics
    from curobo.types import JointState
    q = np.asarray(configurations, dtype=np.float32)
    reference = reference_gravity(urdf, q.astype(float), joint_names, overrides)
    rows = []
    checked = set()
    for role, rollout in rollouts:
        native = rollout.transition_model.robot_dynamics
        pointer = native.kinematics_config.link_masses_com.data_ptr()
        if pointer in checked:
            continue
        checked.add(pointer)
        # Separate buffers leave native solver/CUDA graph buffers untouched.
        probe = Dynamics(native.config)
        probe.setup_batch_size(len(q))
        tensor = torch.as_tensor(q, device=native.kinematics_config.link_masses_com.device)
        actual = probe.compute_inverse_dynamics(JointState.from_position(tensor, joint_names=joint_names)).detach().cpu().numpy().copy()
        if (actual.shape != reference.shape or actual.shape != q.shape
                or not np.isfinite(actual).all() or not np.isfinite(reference).all()):
            raise ValueError('Native/reference gravity requires the same finite configuration shape')
        error = float(np.max(np.abs(actual - reference)))
        if error > .002:
            raise ValueError(f'Native static gravity differs from canonical URDF ({role}): {error} Nm')
        rows.append({'representative_role': role, 'max_error_nm': error, 'native_torque_nm': actual.tolist()})
    if not rows:
        raise ValueError('No native gravity stores checked')
    return {'passed': True, 'q_float32': q.tolist(), 'reference_torque_nm': reference.tolist(),
            'stores': rows, 'absolute_tolerance_nm': .002,
            'scope': 'Static zero-velocity/acceleration native RNEA versus independent URDF point-mass moments; not dynamic torque or PhysX parity.'}
