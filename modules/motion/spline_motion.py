"""One warm-start endpoint IK followed by a continuously timed joint spline.

No simulator/model imports and no intermediate IK targets.  Endpoint Jacobian
derivatives initialize a quintic joint curve for the old Cartesian corridor.
Long curves may receive one global degree-nine control fit; every control is
optimized together and the endpoint IK solution remains fixed. FK checks may
reject the result; there is no fallback to repeated waypoint IK.

Acceleration/jerk bounds below are simulation rehearsal limits, not Doosan
manufacturer ratings.  Corridor checks preserve the existing tool/payload
path assumption; they are not a new full-arm obstacle planner.
"""

import time
from math import comb

import numpy as np
from scipy.integrate import cumulative_simpson
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

PHYSICS_HZ = 240
TCP_OFFSET = np.array([0., 0., .180])


class SplinePlanningError(RuntimeError):
    """A one-solve path failed before any trajectory was dispatched."""

    def __init__(self, message, evidence=None):
        super().__init__(message)
        self.evidence = evidence or {}


def fk_batch(kin, configurations):
    """Vectorized URDF FK, including the same calibrated TCP as Kinematics."""
    q = np.asarray(configurations, dtype=float)
    if q.ndim != 2 or q.shape[1] != 6 or not np.isfinite(q).all():
        raise ValueError("FK requires finite N by 6 joint positions")
    poses = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
    for index, origin in enumerate(kin.origins):
        rotations = np.broadcast_to(np.eye(4), poses.shape).copy()
        c, s = np.cos(q[:, index]), np.sin(q[:, index])
        rotations[:, 0, 0], rotations[:, 1, 1] = c, c
        rotations[:, 0, 1], rotations[:, 1, 0] = -s, s
        poses = poses @ origin @ rotations
    poses[:, :3, 3] += poses[:, :3, :3] @ TCP_OFFSET
    return poses


def geometric_jacobian(kin, q):
    pose = np.eye(4)
    centers, axes = [], []
    for origin, angle in zip(kin.origins, q, strict=True):
        pose = pose @ origin
        centers.append(pose[:3, 3].copy())
        axes.append(pose[:3, 2].copy())
        rotation = np.eye(4)
        c, s = np.cos(angle), np.sin(angle)
        rotation[:2, :2] = [[c, -s], [s, c]]
        pose = pose @ rotation
    tcp = pose[:3, 3] + pose[:3, :3] @ TCP_OFFSET
    axes = np.asarray(axes)
    return np.vstack((np.cross(axes, tcp - centers).T, axes.T))


def _fk_jacobian_batch(kin, q):
    poses = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
    centers, axes = [], []
    for index, origin in enumerate(kin.origins):
        poses = poses @ origin
        centers.append(poses[:, :3, 3].copy())
        axes.append(poses[:, :3, 2].copy())
        rotations = np.broadcast_to(np.eye(4), poses.shape).copy()
        c, s = np.cos(q[:, index]), np.sin(q[:, index])
        rotations[:, 0, 0], rotations[:, 1, 1] = c, c
        rotations[:, 0, 1], rotations[:, 1, 0] = -s, s
        poses = poses @ rotations
    poses[:, :3, 3] += poses[:, :3, :3] @ TCP_OFFSET
    axes, centers = np.asarray(axes).transpose(1, 0, 2), np.asarray(centers).transpose(1, 0, 2)
    position_jacobian = np.cross(axes, poses[:, None, :3, 3] - centers).transpose(0, 2, 1)
    rotation_jacobian = np.cross(axes[:, :, :, None], poses[:, None, :3, :3], axisa=2, axisb=2, axisc=2)
    return poses, position_jacobian, rotation_jacobian.transpose(0, 2, 3, 1)


def _global_spline_fit(kin, coefficients, start_pose, goal, rotation, *, time_limit_s=.5):
    """Fit all spline controls together using FK/Jacobians, never waypoint IK.

    The endpoint IK solution remains fixed. This is one bounded global path
    optimization, not a sequence of pose solves or motion segments.
    """
    degree = 9
    u = np.linspace(0., 1., 41)
    basis = np.column_stack([comb(degree, i)*u**i*(1-u)**(degree-i) for i in range(degree+1)])
    control = np.zeros((degree+1, 6))
    for i in range(degree+1):
        for j in range(min(i+1, len(coefficients))):
            control[i] += coefficients[j] * comb(i, j) / comb(degree, j)
    start, end = control[0].copy(), control[-1].copy()
    initialization = "endpoint_jacobian_hermite"
    if np.any(control < kin.lower) or np.any(control > kin.upper):
        # Near a wrist singularity, endpoint Jacobian derivatives can create
        # enormous Hermite controls despite valid, nearby endpoint joints.
        # Seed this same global fit inside the joint-limit convex hull instead
        # of asking LM to unwind many revolutions. Endpoints and the Cartesian
        # target corridor remain unchanged; this performs no additional IK.
        control = start + np.linspace(0., 1., degree+1)[:, None] * (end-start)
        initialization = "bounded_endpoint_joint_line"
    difference = goal - start_pose[:3, 3]
    local_rotation = Rotation.from_matrix(start_pose[:3, :3].T @ rotation).as_rotvec()
    expected_xyz = start_pose[:3, 3] + u[:, None]*difference
    expected_rotation = start_pose[:3, :3] @ Rotation.from_rotvec(u[:, None]*local_rotation).as_matrix()
    weight = .4 / np.sqrt(2)
    started = time.perf_counter()
    cached = {}

    def evaluate(values):
        if time.perf_counter()-started > time_limit_s:
            raise SplinePlanningError("Global spline fit exceeded its planning time limit", {
                "global_fit_time_limit_s": time_limit_s,
                "global_fit_wall_seconds": time.perf_counter()-started})
        if cached.get("values") is not None and np.array_equal(values, cached["values"]):
            return cached["residual"], cached["jacobian"]
        current = np.vstack((start, values.reshape(degree-1, 6), end))
        poses, jac_position, jac_rotation = _fk_jacobian_batch(kin, basis @ current)
        error = np.concatenate((poses[:, :3, 3]-expected_xyz,
                                weight*(poses[:, :3, :3]-expected_rotation).reshape(len(u), 9)), axis=1)
        jacobian_q = np.concatenate((jac_position, weight*jac_rotation.reshape(len(u), 9, 6)), axis=1)
        jacobian = np.einsum('nkj,ni->nkij', jacobian_q, basis[:, 1:-1]).reshape(-1, (degree-1)*6)
        cached.update(values=values.copy(), residual=error.ravel(), jacobian=jacobian)
        return cached["residual"], cached["jacobian"]

    solution = least_squares(lambda x: evaluate(x)[0], control[1:-1].ravel(),
                             jac=lambda x: evaluate(x)[1], method="lm", max_nfev=30,
                             ftol=1e-9, xtol=1e-9, gtol=1e-9)
    control[1:-1] = solution.x.reshape(degree-1, 6)
    result = np.zeros((degree+1, 6))
    for power in range(degree+1):
        for index in range(power+1):
            result[power] += (comb(degree, index)*comb(degree-index, power-index)
                              * (-1)**(power-index)*control[index])
    return result, {"global_fit_calls": 1, "global_fit_nfev": solution.nfev,
                    "global_fit_initialization": initialization,
                    "global_fit_wall_seconds": time.perf_counter()-started,
                    "global_fit_control_points": degree+1,
                    "global_fit_scope": "all internal joint spline controls optimized jointly with fixed IK endpoints; FK residuals only, no waypoint IK"}


def endpoint_ik(kin, position, rotation, seed):
    """Exactly one bounded numerical solve, using only the supplied warm start."""
    def residual(q):
        pose = fk_batch(kin, q[None])[0]
        return np.r_[pose[:3, 3] - position,
                     .4 * Rotation.from_matrix(rotation.T @ pose[:3, :3]).as_rotvec()]

    result = least_squares(residual, seed, bounds=(kin.lower, kin.upper),
                           max_nfev=120, ftol=1e-10, xtol=1e-10, gtol=1e-10)
    error = residual(result.x)
    if not result.success or np.linalg.norm(error) >= 1e-5:
        raise SplinePlanningError("Warm-start endpoint IK failed", {
            "ik_calls": 1, "ik_nfev": result.nfev,
            "residual_norm": float(np.linalg.norm(error)), "solver_message": result.message,
        })
    return result.x, {"ik_calls": 1, "ik_seed": seed.tolist(),
                      "ik_nfev": result.nfev, "ik_residual_norm": float(np.linalg.norm(error)),
                      "ik_seed_policy": "measured_or_explicit_start_only_no_restarts"}


def _boundary_derivatives(kin, q, twist):
    jacobian = geometric_jacobian(kin, q)
    condition = float(np.linalg.cond(jacobian))
    if not np.isfinite(condition) or condition > 1e5:
        raise SplinePlanningError("Spline endpoint Jacobian is ill-conditioned", {
            "jacobian_condition": condition})
    first = np.linalg.solve(jacobian, twist)
    step = 1e-5 / max(1., float(np.linalg.norm(first)))
    derivative = (geometric_jacobian(kin, q + step * first)
                  - geometric_jacobian(kin, q - step * first)) / (2 * step)
    second = np.linalg.solve(jacobian, -derivative @ first)
    return first, second, condition


def _coefficients(q0, q1, first0, first1, second0, second1):
    result = np.zeros((6, 6))
    result[:3] = q0, first0, second0 / 2
    residual = np.array([q1 - result[:3].sum(axis=0),
                         first1 - first0 - second0, second1 - second0])
    result[3:] = np.linalg.solve(np.array([[1, 1, 1], [3, 4, 5], [6, 12, 20]]), residual)
    return result


def _evaluate(coefficients, u, derivative=0):
    values = np.asarray(coefficients)
    for _ in range(derivative):
        values = np.arange(1, len(values))[:, None] * values[1:]
    return np.polynomial.polynomial.polyval(np.asarray(u), values).T


def _extreme_abs(coefficients, derivative=0):
    """Polynomial extrema from derivative roots on the normalized interval."""
    result = []
    for column in coefficients.T:
        polynomial = np.polynomial.Polynomial(column).deriv(derivative)
        roots = polynomial.deriv().roots()
        candidates = [0., 1.] + [float(root.real) for root in roots
                                 if abs(root.imag) < 1e-9 and 0 < root.real < 1]
        result.append(max(abs(polynomial(candidates))))
    return np.asarray(result)


def _guard_points(radius):
    # Sphere-bound representatives give a conservative rotational displacement
    # bound analytically below; only the calibrated enclosing radius is needed.
    return max(float(radius), float(np.linalg.norm([.235 / 2, .160 / 2, .180])))


def _smooth_cruise_progress(t, ramp):
    """Continuous cruise with quintic velocity ramps and zero endpoint jerk."""
    t = np.asarray(t)
    distance = np.minimum(t, 1-t)
    x = np.minimum(distance/ramp, 1.)
    rising = ramp*(2.5*x**4-3*x**5+x**6)/(1-ramp)
    first_half = np.where(distance < ramp, rising, (distance-ramp/2)/(1-ramp))
    return np.where(t <= .5, first_half, 1-first_half)


def _smooth_cruise_velocity(t, ramp):
    x = np.minimum(np.minimum(t, 1-t)/ramp, 1.)
    return x**3*(10-15*x+6*x*x)/(1-ramp)


def _zone_caps(u, zones, distance, *, smooth):
    ends = np.array([zone["end_fraction"] for zone in zones])
    speeds = np.array([zone["speed_m_s"] for zone in zones])
    caps = speeds[np.minimum(np.searchsorted(ends, u, side="left"), len(speeds)-1)].copy()
    if not smooth:
        return caps
    starts = np.r_[0., ends[:-1]]
    for index, boundary in enumerate(ends[:-1]):
        a, b = speeds[index:index+2]
        if a == b:
            continue
        span = boundary-starts[index] if b < a else ends[index+1]-boundary
        width = min(.20*(max(a, b)/.24)**1.5/max(distance, 1e-6), .45*span)
        begin = boundary-width if b < a else boundary
        end = boundary if b < a else boundary+width
        selected = (u >= begin) & (u <= end)
        fraction = (u[selected]-begin)/width
        blend = fraction**3*(10-15*fraction+6*fraction*fraction)
        caps[selected] = a+(b-a)*blend
    return caps


def _speed_zone_timewarp(coefficients, zones, distance):
    """C2 time warp; derivative bounds apply to every continuous spline piece."""
    u = np.linspace(0., 1., 4097)
    caps = _zone_caps(u, zones, distance, smooth=True)
    integral = cumulative_simpson(1/caps, x=u, initial=0.)
    total = integral[-1]
    w = integral/total
    inverse = CubicSpline(w, u, bc_type=((1, total*caps[0]), (1, total*caps[-1])))
    # Exact extrema of the inverse cubic's first three derivatives on each
    # interval. Positive first derivative proves monotonicity continuously.
    width = np.diff(w)
    c = inverse.c
    vertex = np.clip(-c[1]/np.where(abs(c[0]) > 1e-30, 3*c[0], np.inf), 0., width)
    first_values = np.vstack((c[2], 3*c[0]*width**2+2*c[1]*width+c[2],
                              3*c[0]*vertex**2+2*c[1]*vertex+c[2]))
    if first_values.min() <= 0:
        raise SplinePlanningError("Speed-zone inverse spline is not monotone")
    warp1 = np.max(np.abs(first_values), axis=0)
    warp2 = np.maximum(abs(2*c[1]), abs(6*c[0]*width+2*c[1]))
    warp3 = abs(6*c[0])
    midpoint, halfspan = (u[1:]+u[:-1])/2, np.diff(u)/2
    # Mean-value bounds around each interval midpoint, using independently
    # bounded next derivatives of the spatial joint polynomial.
    joint_bounds = [np.abs(_evaluate(coefficients, midpoint, order))
                    + halfspan[:, None]*_extreme_abs(coefficients, order+1)
                    for order in (1, 2, 3)]
    q1, q2, q3 = joint_bounds
    first = np.max(q1*warp1[:, None], axis=0)
    second = np.max(q2*warp1[:, None]**2+q1*warp2[:, None], axis=0)
    third = np.max(q3*warp1[:, None]**3 + 3*q2*warp1[:, None]*warp2[:, None]
                   + q1*warp3[:, None], axis=0)
    return inverse, (first, second, third), {"timewarp_u_knots": u,
                                            "timewarp_w_knots": w,
                                            "timewarp_coefficients": c}


def plan_single_ik_spline(kin, start_q, goal, rotation, *, speed_limit_m_s,
                          joint_velocity_fraction, linear=True, payload_radius_m=0.,
                          corridor_m=.002, rotation_corridor_deg=.5,
                          acceleration_limit_rad_s2=2., jerk_limit_rad_s3=10.,
                          speed_zones=None, bound_mode="legacy_global"):
    """Return 240 Hz joint commands plus independently reviewable acceptance data."""
    if bound_mode not in ("legacy_global", "interval_correlated"):
        raise ValueError("Unknown continuous derivative bound mode")
    start_q, goal, rotation = (np.asarray(value, dtype=float) for value in (start_q, goal, rotation))
    parameters = [speed_limit_m_s, joint_velocity_fraction, corridor_m,
                  rotation_corridor_deg, acceleration_limit_rad_s2, jerk_limit_rad_s3]
    if (start_q.shape != (6,) or goal.shape != (3,) or rotation.shape != (3, 3)
            or not np.isfinite(np.r_[start_q, goal, rotation.ravel(), parameters, payload_radius_m]).all()
            or min(parameters) <= 0 or joint_velocity_fraction > 1 or payload_radius_m < 0
            or np.any(start_q < kin.lower) or np.any(start_q > kin.upper)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(rotation), 1., atol=1e-6)):
        raise ValueError("Invalid single-IK spline configuration")
    if speed_zones is not None:
        ends = np.asarray([zone["end_fraction"] for zone in speed_zones], dtype=float)
        speeds = np.asarray([zone["speed_m_s"] for zone in speed_zones], dtype=float)
        if (len(ends) < 1 or not np.isfinite(np.r_[ends, speeds]).all()
                or ends[0] <= 0 or not np.all(np.diff(ends) > 0) or ends[-1] != 1.
                or np.any(speeds <= 0) or np.any(speeds > speed_limit_m_s)):
            raise ValueError("Invalid spatial speed zones")
    start_pose = fk_batch(kin, start_q[None])[0]
    q1, evidence = endpoint_ik(kin, goal, rotation, start_q.copy())
    difference = goal - start_pose[:3, 3]
    local_rotation = Rotation.from_matrix(start_pose[:3, :3].T @ rotation).as_rotvec()
    twist = np.r_[difference, start_pose[:3, :3] @ local_rotation]
    first0, second0, condition0 = _boundary_derivatives(kin, start_q, twist)
    first1, second1, condition1 = _boundary_derivatives(kin, q1, twist)
    coefficients = _coefficients(start_q, q1, first0, first1, second0, second1)
    # Dense spatial sampling does no IK; the entire curve has just one endpoint
    # optimization.  Also check every actual dispatched sample below.
    parameter = np.linspace(0., 1., 513)
    q_spatial = _evaluate(coefficients, parameter)
    poses = fk_batch(kin, q_spatial)
    expected_xyz = start_pose[:3, 3] + parameter[:, None] * difference
    expected_rotation = start_pose[:3, :3] @ Rotation.from_rotvec(parameter[:, None] * local_rotation).as_matrix()
    positional_error = np.linalg.norm(poses[:, :3, 3] - expected_xyz, axis=1)
    angular_error = Rotation.from_matrix(expected_rotation.transpose(0, 2, 1) @ poses[:, :3, :3]).magnitude()
    radius = _guard_points(payload_radius_m)
    occupied_deviation = positional_error + 2 * radius * np.sin(angular_error / 2)
    evidence["global_fit_calls"] = 0
    if occupied_deviation.max() > corridor_m or np.rad2deg(angular_error.max()) > rotation_corridor_deg:
        try:
            coefficients, fit_evidence = _global_spline_fit(kin, coefficients, start_pose, goal, rotation)
        except SplinePlanningError as exc:
            exc.evidence.update(evidence)
            raise
        evidence.update(fit_evidence)
        q_spatial = _evaluate(coefficients, parameter)
        poses = fk_batch(kin, q_spatial)
        positional_error = np.linalg.norm(poses[:, :3, 3]-expected_xyz, axis=1)
        angular_error = Rotation.from_matrix(expected_rotation.transpose(0, 2, 1) @ poses[:, :3, :3]).magnitude()
        occupied_deviation = positional_error + 2*radius*np.sin(angular_error/2)
    evidence.update({"trajectory_mode": "single_ik_spline", "spline_degree": len(coefficients)-1,
                     "time_law": "continuous_cruise_with_quintic_velocity_ramps",
                     "path_geometry": ("endpoint_Jacobian_Hermite_with_global_control_fit_no_intermediate_IK"
                                       if evidence["global_fit_calls"] else "endpoint_Jacobian_Hermite_no_intermediate_IK"),
                     "fk_spatial_samples": len(parameter),
                     "max_tcp_corridor_error_m": float(positional_error.max()),
                     "max_rotation_corridor_error_deg": float(np.rad2deg(angular_error.max())),
                     "max_tool_payload_corridor_error_m": float(occupied_deviation.max()),
                     "tool_payload_bound_radius_m": radius, "corridor_limit_m": corridor_m,
                     "rotation_corridor_limit_deg": rotation_corridor_deg,
                     "endpoint_jacobian_conditions": [condition0, condition1],
                     "corridor_scope": "sampled tool/payload deviation from existing commissioned path; not full-arm collision certification",
                     "requested_cartesian_linear": bool(linear)})
    if (occupied_deviation.max() > corridor_m
            or np.rad2deg(angular_error.max()) > rotation_corridor_deg):
        raise SplinePlanningError("Single-IK spline leaves the certified Cartesian corridor", evidence)
    # Exact joint extrema, including any between-grid polynomial overshoot.
    for joint, column in enumerate(coefficients.T):
        polynomial = np.polynomial.Polynomial(column)
        roots = polynomial.deriv().roots()
        u = [0., 1.] + [float(r.real) for r in roots if abs(r.imag) < 1e-9 and 0 < r.real < 1]
        values = polynomial(u)
        if values.min() < kin.lower[joint] or values.max() > kin.upper[joint]:
            raise SplinePlanningError("Single-IK spline exceeds a joint position limit", evidence)
    first_bound, second_bound, third_bound = (_extreme_abs(coefficients, d) for d in (1, 2, 3))
    timewarp = None
    warp_arrays = {"timewarp_u_knots": np.array([]), "timewarp_w_knots": np.array([]),
                   "timewarp_coefficients": np.empty((4, 0))}
    if speed_zones is not None:
        timewarp, derivative_bounds, warp_arrays = _speed_zone_timewarp(
            coefficients, speed_zones, float(np.linalg.norm(difference)))
        first_bound, second_bound, third_bound = derivative_bounds
        evidence.update({"speed_zones": speed_zones,
                         "speed_zone_timewarp": "C2_cubic_inverse_integral_of_quintic_smoothed_spatial_caps",
                         "timewarp_intervals": len(timewarp.x)-1,
                         "timewarp_derivative_bound_method": "exact_inverse_cubic_extrema_and_spatial_polynomial_mean_value_bounds"})
    joint_velocity = np.asarray(kin.velocity) * joint_velocity_fraction
    bound_started = time.perf_counter()
    progress_bounds = None
    if bound_mode == "interval_correlated":
        from spline_bounds import continuous_joint_bounds, prepare_progress_bounds

        progress_bounds = prepare_progress_bounds(coefficients, timewarp)
        evidence.update({"derivative_bound_method": progress_bounds["method"],
                         "derivative_bound_progress_intervals": progress_bounds["interval_count"]})
    evidence["derivative_bound_mode"] = bound_mode
    # Chain-rule upper bounds apply continuously, not just at sampled commands.
    # Bound Cartesian progress with sampled spatial derivatives, then verify
    # every dispatched sample's TCP speed after time scaling.
    tcp_derivative = np.linalg.norm(np.gradient(poses[:, :3, 3], parameter, axis=0), axis=1)
    choices = []
    for ramp in (.04, .06, .08, .10, .125, .16, .20, .25, .32, .40, .50):
        time_first = 1/(1-ramp)
        time_second = 1.875/(ramp*(1-ramp))
        time_third = (10/np.sqrt(3))/(ramp*ramp*(1-ramp))
        velocity_bound = first_bound * time_first
        acceleration_bound = second_bound*time_first**2 + first_bound*time_second
        jerk_bound = (third_bound*time_first**3 + 3*second_bound*time_first*time_second
                      + first_bound*time_third)
        if progress_bounds is not None:
            velocity_bound, acceleration_bound, jerk_bound = continuous_joint_bounds(progress_bounds, ramp)
        seconds = max(.11, float(np.max(velocity_bound/joint_velocity)),
                      float(np.sqrt(np.max(acceleration_bound)/acceleration_limit_rad_s2)),
                      float(np.cbrt(np.max(jerk_bound)/jerk_limit_rad_s3)),
                      float(tcp_derivative.max()*time_first/speed_limit_m_s*1.01))
        if timewarp is not None:
            test_time = np.linspace(0., 1., 4097)
            w = _smooth_cruise_progress(test_time, ramp)
            spatial_progress = timewarp(w)
            speed_per_normalized_second = (np.interp(spatial_progress, parameter, tcp_derivative)
                                           * timewarp(w, 1) * _smooth_cruise_velocity(test_time, ramp))
            caps = _zone_caps(spatial_progress, speed_zones, np.linalg.norm(difference), smooth=False)
            seconds = max(seconds, float(np.max(speed_per_normalized_second/caps))*1.01)
        choices.append((seconds, ramp, velocity_bound, acceleration_bound, jerk_bound))
    seconds, ramp, velocity_bound, acceleration_bound, jerk_bound = min(choices, key=lambda item: item[0])
    if progress_bounds is not None:
        evidence["continuous_bound_wall_seconds"] = time.perf_counter()-bound_started
    for _ in range(3):
        steps = max(3, int(np.ceil(seconds * PHYSICS_HZ)) + 1)
        actual_seconds = (steps - 1) / PHYSICS_HZ
        t = np.linspace(0., 1., steps)
        w = _smooth_cruise_progress(t, ramp)
        u = w if timewarp is None else timewarp(w)
        u[0], u[-1] = 0., 1.
        positions = _evaluate(coefficients, u)
        positions[0], positions[-1] = start_q, q1
        sampled_poses = fk_batch(kin, positions)
        tcp_speed = np.linalg.norm(np.diff(sampled_poses[:, :3, 3], axis=0), axis=1) * PHYSICS_HZ
        caps = np.full(len(tcp_speed), speed_limit_m_s)
        if speed_zones is not None:
            distance_squared = float(difference @ difference)
            zone_progress = (np.clip((sampled_poses[:, :3, 3]-start_pose[:3, 3]) @ difference
                                     / distance_squared, 0., 1.) if distance_squared > 1e-16 else u)
            cap_at_samples = _zone_caps(zone_progress, speed_zones, np.linalg.norm(difference), smooth=False)
            caps = np.minimum(cap_at_samples[1:], cap_at_samples[:-1])
        ratio = float(np.max(tcp_speed/caps))
        if ratio <= 1 + 1e-10:
            break
        seconds = actual_seconds * ratio * 1.01
    else:
        raise SplinePlanningError("Spline TCP speed retiming failed", evidence)
    actual_error = np.linalg.norm(sampled_poses[:, :3, 3] - (start_pose[:3, 3] + u[:, None]*difference), axis=1)
    expected = start_pose[:3, :3] @ Rotation.from_rotvec(u[:, None]*local_rotation).as_matrix()
    actual_angle = Rotation.from_matrix(expected.transpose(0, 2, 1) @ sampled_poses[:, :3, :3]).magnitude()
    if np.max(actual_error + 2*radius*np.sin(actual_angle/2)) > corridor_m:
        raise SplinePlanningError("A dispatched spline sample leaves the certified corridor", evidence)
    evidence.update({"duration_seconds": actual_seconds,
                     "velocity_ramp_fraction": ramp,
                     "joint_velocity_fraction": joint_velocity_fraction,
                     "joint_acceleration_limit_rad_s2": acceleration_limit_rad_s2,
                     "joint_jerk_limit_rad_s3": jerk_limit_rad_s3,
                     "max_joint_velocity_bound_rad_s": float(np.max(velocity_bound / actual_seconds)),
                     "max_joint_acceleration_bound_rad_s2": float(np.max(acceleration_bound / actual_seconds**2)),
                     "max_joint_jerk_bound_rad_s3": float(np.max(jerk_bound / actual_seconds**3)),
                     "max_sampled_tcp_speed_m_s": float(tcp_speed.max()),
                     "max_sampled_tcp_speed_to_zone_limit_ratio": ratio,
                     "dispatched_fk_samples": steps,
                     "bounds_scope": "URDF joint velocity fractions plus explicitly declared simulation acceleration/jerk bounds"})
    return {"positions": positions, "goal": goal, "rotation": rotation,
            "spatial_coefficients": coefficients, "sampled_progress_u": u, **warp_arrays,
            "start_position": start_pose[:3, 3], "spline_evidence": evidence}
