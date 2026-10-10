"""Explicit initial robot configuration; never switch branches during a task.

The mirrored seed was commissioned from the calibrated URDF at the unchanged
HOME TCP and checked against the workstation geometry. It is a setup choice,
not sensor evidence or a model-generated grasp. Task motions continue from
actual measured encoders using the existing single endpoint IK solver.
"""
import numpy as np
from kinematics import DOWN
from spline_motion import endpoint_ik

MIRRORED_HOME_SEED = np.array([
    3.161993518, .279475243, -1.798018300,
    -.000407908, -1.623253353, .0201758034,
])


def commissioned_home_joints(kin, home_tcp, branch, *, verify=True):
    if branch not in ('standard', 'mirrored'):
        raise ValueError('Unknown initial HOME branch')
    home = np.asarray(home_tcp, dtype=float)
    if home.shape != (3,) or not np.isfinite(home).all():
        raise ValueError('Initial HOME requires a finite 3D TCP')
    if not verify:
        from scipy.optimize import least_squares
        from scipy.spatial.transform import Rotation

        seed = (np.array([0., .3, 1.6, 0., 1.2, 0.]) if branch == 'standard'
                else MIRRORED_HOME_SEED.copy())
        def residual(q):
            pose = kin.fk(q)
            return np.r_[pose[:3, 3] - home,
                         .4 * Rotation.from_matrix(DOWN.T @ pose[:3, :3]).as_rotvec()]
        result = least_squares(residual, seed, bounds=(kin.lower, kin.upper),
                               max_nfev=120, ftol=1e-10, xtol=1e-10, gtol=1e-10)
        q = result.x
        return q, {'branch': branch, 'joints_rad': q.tolist(), 'tcp_m': home.tolist(),
                   'runtime_verification': 'none', 'checks_run': [],
                   'endpoint_ik': {'ik_calls': 1, 'ik_nfev': result.nfev},
                   'scope': 'Initial scene joint construction from one solve; no solution/pose/branch approval'}
    solver = None
    if branch == 'standard':
        q = kin.solve(home, np.array([0., .3, 1.6, 0., 1.2, 0.]))
    else:
        q, solver = endpoint_ik(kin, home, DOWN, MIRRORED_HOME_SEED.copy())
    actual = kin.fk(q)
    position_error = float(np.linalg.norm(actual[:3, 3] - home))
    rotation_error = float(np.linalg.norm(actual[:3, :3] - DOWN))
    if (not np.isfinite(q).all() or np.any(q < kin.lower) or np.any(q > kin.upper)
            or position_error > 1e-5 or rotation_error > 2.5e-5
            or (branch == 'mirrored' and q[2] >= 0)):
        raise ValueError('Commissioned initial HOME failed pose/branch/joint checks')
    return q, {'branch': branch, 'joints_rad': q.tolist(), 'tcp_m': home.tolist(),
               'position_error_m': position_error, 'rotation_matrix_error': rotation_error,
               'endpoint_ik': solver,
               'scope': 'Initial simulation setup only; no in-task reset or alternative seed restart'}


def station_home_joints(kin, home_tcp, count, selected_indices, branch, *, verify=True):
    indices = list(selected_indices)
    if (type(count) is not int or count <= 0 or not indices
            or any(type(i) is not int or not 0 <= i < count for i in indices)
            or len(set(indices)) != len(indices) or branch not in ('standard', 'mirrored')):
        raise ValueError('Valid unique operating station indices and HOME branch required')
    standard, legacy_evidence = commissioned_home_joints(kin, home_tcp, 'standard', verify=verify)
    homes = [standard.copy() for _ in range(count)]
    requested, requested_evidence = ((standard, legacy_evidence) if branch == 'standard'
                                     else commissioned_home_joints(kin, home_tcp, branch, verify=verify))
    for index in indices:
        homes[index] = requested.copy()
    return homes, {'requested_branch': branch, 'selected_station_indices': indices,
                   'selected_posture': requested_evidence, 'idle_posture': legacy_evidence,
                   'station_joints_rad': [q.tolist() for q in homes],
                   'scope': 'Only selected stations change initial joint configuration; bases, pallets and HOME TCP are unchanged'}
