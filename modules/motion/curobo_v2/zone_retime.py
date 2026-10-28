"""Smooth spatial speed zones on the exact native cubic, without another IK.

Every native span is subdivided geometrically with de Casteljau. A monotone
quintic clock composes each subspan into a degree-15 Bezier curve. Positive
clock velocity and shared velocity/zero acceleration at cell boundaries give
C2 timing. Bernstein derivative hulls certify the complete curve, rather than
just controller samples. Geometry still belongs to native cuRobo; this module
is explicit CPU time parameterization, not native CUDA interpolation.
"""
from math import comb
from time import perf_counter

import numpy as np

from .certificate import controls
from .trajectory_packet import DT, array_sha


def evaluate_bezier(control, u):
    u = np.asarray(u, float).reshape(-1)
    values = np.broadcast_to(np.asarray(control, float), (len(u), *np.shape(control))).copy()
    for _ in range(len(control)-1):
        values = values[:, :-1]*(1-u[:, None, None]) + values[:, 1:]*u[:, None, None]
    return values[:, 0]


def split_bezier(control, fraction):
    rows = [np.asarray(control, float)]
    while len(rows[-1]) > 1:
        rows.append((1-fraction)*rows[-1][:-1] + fraction*rows[-1][1:])
    return np.asarray([x[0] for x in rows]), np.asarray([x[-1] for x in rows[::-1]])


def subcurve(control, lower, upper):
    left, _ = split_bezier(control, upper)
    if lower == 0:
        return left
    _, result = split_bezier(left, lower/upper)
    return result


def multiply_bernstein(a, b):
    a, b = np.asarray(a), np.asarray(b)
    m, n = len(a)-1, len(b)-1
    output = np.zeros((m+n+1, *a.shape[1:]))
    for i in range(m+1):
        for j in range(n+1):
            output[i+j] += comb(m, i)*comb(n, j)/comb(m+n, i+j)*a[i]*b[j]
    return output


def compose_clock(cubic, first_speed, last_speed, duration, parameter_width):
    beta = np.array([first_speed, last_speed])*duration/parameter_width
    if np.any(beta <= 0) or np.any(beta > 1+1e-12):
        raise ValueError('Positive endpoint clock speeds no larger than cell mean required')
    # Clock derivative controls are [b0,b0,5-2*b0-2*b1,b1,b1] > 0.
    clock = np.array([0., beta[0]/5, 2*beta[0]/5,
                      1-2*beta[1]/5, 1-beta[1]/5, 1.])[:, None]
    pieces = [np.asarray([row]) for row in cubic]
    for _ in range(3):
        pieces = [multiply_bernstein(a, 1-clock)+multiply_bernstein(b, clock)
                  for a, b in zip(pieces[:-1], pieces[1:], strict=True)]
    return pieces[0], clock


def derivative_controls(control, duration):
    result = [control]
    for _ in range(3):
        result.append((len(result[-1])-1)*np.diff(result[-1], axis=0)/duration)
    return result


def _spatial_cells(knots, start, end, subdivisions, native_controls=None, whole_first_span=False):
    c = controls(knots, start, end) if native_controls is None else np.asarray(native_controls, float)
    if c.shape != (len(knots)+7, 6) or not np.isfinite(c).all():
        raise ValueError('Finite padded native cubic controls required')
    cells = []
    for span in range(len(c)-3):
        p = c[span:span+4]
        cubic = np.array([(p[0]+4*p[1]+p[2])/6, (2*p[1]+p[2])/3,
                          (p[1]+2*p[2])/3, (p[1]+4*p[2]+p[3])/6])
        count = 1 if whole_first_span and span == 0 else subdivisions
        for part in range(count):
            cells.append(subcurve(cubic, part/count, (part+1)/count))
    return np.asarray(cells)


def _smooth_cell_ticks(ticks, ratio=1.12, widths=None):
    """Only slow cells down to bound adjacent mean-clock changes.

    The two monotone passes form an integer upper envelope. They do not alter
    spatial controls, impose no new physical assumption, and grant no acceptance:
    every resulting clock must still pass the unchanged derivative/TCP bounds.
    """
    result=np.asarray(ticks,dtype=int).copy()
    widths = np.ones(len(result)) if widths is None else np.asarray(widths, float)
    for i in range(1,len(result)):
        result[i]=max(result[i],int(np.ceil(result[i-1]*widths[i]/widths[i-1]/ratio)))
    for i in range(len(result)-2,-1,-1):
        result[i]=max(result[i],int(np.ceil(result[i+1]*widths[i]/widths[i+1]/ratio)))
    return result


def retime_zones(*, knots, start_q, end_q, native_knot_dt, zones, speed_limit_m_s,
                 joint_velocity_limits, reaches, fk_batch, goal, acceleration_limit=2.,
                 jerk_limit=10., subdivisions=4, max_samples=50000, max_iterations=16,
                 clock_mode='fastest_certified', native_controls=None, preserve_start_clock=False,
                 probe_count=9):
    """Select the fastest eligible clock from four independently checked candidates.

    Uniform timing avoids introducing clock jerk on short native moves. A
    smoothed local clock can retain faster free-space sections on longer zoned
    moves. Speed-matched initial guesses with either the original or tighter
    adjacent smoothing avoid making the 1.4x initialization margin permanent
    on long contact/lift moves. The original three candidates remain available.
    This only changes a candidate's starting clock, never its acceptance bounds.
    A candidate is eligible only after its full continuous certificate
    and exact spatial parity checks pass. This is not a time-optimality claim.
    Explicit modes remain available for reproducible comparison.
    """
    arguments = dict(knots=knots, start_q=start_q, end_q=end_q, native_knot_dt=native_knot_dt,
                     zones=zones, speed_limit_m_s=speed_limit_m_s,
                     joint_velocity_limits=joint_velocity_limits, reaches=reaches,
                     fk_batch=fk_batch, goal=goal, acceleration_limit=acceleration_limit,
                     jerk_limit=jerk_limit, subdivisions=subdivisions,
                     max_samples=max_samples, max_iterations=max_iterations,
                     native_controls=native_controls, preserve_start_clock=preserve_start_clock,
                     probe_count=probe_count)
    if clock_mode != 'fastest_certified':
        return _retime_zones_candidate(**arguments, clock_mode=clock_mode)
    comparison=[]
    chosen=None
    for mode in ('uniform_zone_aware','smoothed_local_clock','speed_matched_local_clock',
                 'speed_matched_smoothed_clock'):
        started=perf_counter()
        try:
            candidate=_retime_zones_candidate(**arguments,clock_mode=mode)
        except ValueError as error:
            comparison.append({'clock_mode':mode,'status':'rejected','reason':str(error),
                               'cpu_seconds':perf_counter()-started})
            continue
        comparison.append({'clock_mode':mode,'status':'certified',
                           'motion_seconds':candidate['motion_seconds'],
                           'iterations':candidate['wall_clock_iterations'],
                           'cpu_seconds':perf_counter()-started})
        if chosen is None or candidate['motion_seconds'] < chosen['motion_seconds']:
            chosen=candidate
    if chosen is None:
        raise ValueError('No bounded certified native timing candidate: '+str(comparison))
    chosen['certificate']['clock_candidate_comparison']=comparison
    chosen['certificate']['clock_candidate_count']=len(comparison)
    chosen['certificate']['clock_certified_candidate_count']=sum(
        row['status']=='certified' for row in comparison)
    chosen['certificate']['clock_selection']='minimum_duration_of_fully_certified_candidates'
    return chosen


def _retime_zones_candidate(*, knots, start_q, end_q, native_knot_dt, zones, speed_limit_m_s,
                 joint_velocity_limits, reaches, fk_batch, goal, acceleration_limit=2.,
                 jerk_limit=10., subdivisions=4, max_samples=50000, max_iterations=16,
                 clock_mode='uniform_zone_aware', native_controls=None, preserve_start_clock=False,
                 probe_count=9):
    """Return q/qd/qdd/jerk, continuous certificate, controls, and timing evidence.

    fk_batch(q) returns poses[N,4,4], translational Jacobians[N,3,6]. ``reaches``
    conservatively bounds each revolute joint's downstream TCP radius. Zone
    fractions are projection onto measured start TCP -> requested goal.
    """
    start_q, end_q = np.asarray(start_q, float), np.asarray(end_q, float)
    knots = np.asarray(knots, float)
    reaches, joint_limits = np.asarray(reaches, float), np.asarray(joint_velocity_limits, float)
    if (reaches.shape != (6,) or joint_limits.shape != (6,)
            or not np.isfinite(np.r_[reaches, joint_limits, native_knot_dt, speed_limit_m_s,
                                    acceleration_limit, jerk_limit]).all()
            or np.any(reaches <= 0) or np.any(joint_limits <= 0)
            or np.any(np.diff(reaches) > 1e-12)
            or min(native_knot_dt, speed_limit_m_s, acceleration_limit, jerk_limit) <= 0
            or type(subdivisions) is not int or not 1 <= subdivisions <= 16
            or type(probe_count) is not int or not 9 <= probe_count <= 65):
        raise ValueError('Finite positive motion limits and bounded subdivisions required')
    if clock_mode not in ('uniform_zone_aware', 'local_clock', 'smoothed_local_clock',
                          'speed_matched_local_clock', 'speed_matched_smoothed_clock'):
        raise ValueError('Unknown native curve timing mode')
    smoothing_ratio = {'smoothed_local_clock': 1.12, 'speed_matched_local_clock': 1.05,
                       'speed_matched_smoothed_clock': 1.12}.get(clock_mode)
    seed_factor = 1. if clock_mode in ('speed_matched_local_clock', 'speed_matched_smoothed_clock') else 1.4
    zones = zones or [{'end_fraction': 1., 'speed_m_s': speed_limit_m_s}]
    ends = np.asarray([z['end_fraction'] for z in zones], float)
    speeds = np.minimum(speed_limit_m_s, np.asarray([z['speed_m_s'] for z in zones], float))
    if (not np.isfinite(np.r_[ends, speeds]).all() or np.any(np.diff(np.r_[0, ends]) <= 0)
            or abs(ends[-1]-1) > 1e-12 or np.any(speeds <= 0)):
        raise ValueError('Zones must increase strictly to fraction one with positive speeds')
    if preserve_start_clock and abs(native_knot_dt/DT-round(native_knot_dt/DT)) > 1e-8:
        raise ValueError('A preserved start clock requires whole native spans on controller ticks')
    spatial = _spatial_cells(knots, start_q, end_q, subdivisions, native_controls,
                             whole_first_span=preserve_start_clock)
    # Convex de Casteljau/composition arithmetic has <1024 sequential rounding
    # operations per coefficient (including subdivision and evaluation). All
    # weights are nonnegative and sum to one. Four gamma_1024 envelopes cover
    # stored controls, sampled values and their independent replay. Derivative
    # differences propagate this position envelope explicitly below.
    unit_roundoff = np.finfo(float).eps/2
    gamma_1024 = 1024*unit_roundoff/(1-1024*unit_roundoff)
    numerical_position = 4*gamma_1024*max(1., float(np.max(np.abs(spatial))))
    # Include both original and composed curve arithmetic in zone association.
    # The additional1e-10m is an explicit float64 FK/Jacobian arithmetic budget;
    # it is not a claim about physical calibration or encoder uncertainty.
    numerical_tcp_position = 2*float(np.sum(reaches))*numerical_position+1e-10
    span_width = np.full(len(spatial), 1/subdivisions)
    if preserve_start_clock:
        span_width[0] = 1.
    starts = np.r_[0., ends[:-1]]
    first_pose = fk_batch(start_q[None])[0][0]
    direction = np.asarray(goal, float)-first_pose[:3, 3]
    distance = float(np.linalg.norm(direction))
    if not np.isfinite(distance) or distance < 1e-7:
        raise ValueError('Spatial zoning requires nonzero finite TCP translation')
    direction /= distance
    u_probe = np.linspace(0, 1, probe_count)
    half_probe_gap = 1/(2*(probe_count-1))
    space_q = np.concatenate([evaluate_bezier(c, u_probe) for c in spatial])
    poses, jacobians = fk_batch(space_q)
    poses = poses.reshape(len(spatial), len(u_probe), 4, 4)
    jacobians = jacobians.reshape(len(spatial), len(u_probe), 3, 6)
    cell_speeds, path_speed_bounds, projection_bounds = [], [], []
    for i, cubic in enumerate(spatial):
        deriv = derivative_controls(cubic, 1.)
        v = np.max(np.abs(deriv[1]), axis=0)
        a = np.max(np.abs(deriv[2]), axis=0)
        tcp_acc = float(reaches@a+np.sum(v)*(reaches@v))
        qdu = evaluate_bezier(deriv[1], u_probe)
        actual = np.einsum('nij,nj->ni', jacobians[i], qdu)
        speed_bound = float(np.max(np.linalg.norm(actual, axis=1))+tcp_acc*half_probe_gap)
        progress = (poses[i, :, :3, 3]-first_pose[:3, 3])@direction/distance
        margin = (speed_bound*half_probe_gap+numerical_tcp_position)/distance
        interval = [float(progress.min()-margin), float(progress.max()+margin)]
        overlapping = (ends >= interval[0]) & (starts <= interval[1])
        # End-point rest plateaus can have tiny FK roundoff beyond [0,1].
        overlapping[0] |= interval[0] < 0
        overlapping[-1] |= interval[1] > 1
        cell_speeds.append(float(np.min(speeds[overlapping])))
        path_speed_bounds.append(speed_bound)
        projection_bounds.append(interval)
    cell_speeds = np.asarray(cell_speeds)
    # All cells stay in the same spatial order. Only their elapsed times change.
    ticks = (np.maximum(2, np.ceil(native_knot_dt*span_width/DT)).astype(int)
             if clock_mode == 'uniform_zone_aware' else np.maximum(2, np.ceil(np.maximum(
                 native_knot_dt*span_width, seed_factor*np.asarray(path_speed_bounds)/cell_speeds)/DT)).astype(int))
    if smoothing_ratio is not None:
        ticks=_smooth_cell_ticks(ticks, ratio=smoothing_ratio, widths=span_width)
    if preserve_start_clock:
        ticks[0] = int(round(native_knot_dt/DT))
    last_violation = None
    for iteration in range(max_iterations):
        if int(ticks.sum())+1 > max_samples:
            raise ValueError('Zoned native curve exceeds bounded output packet')
        duration = ticks*DT
        means = span_width/duration
        boundary_speeds = np.r_[means[0], np.minimum(means[:-1], means[1:]), means[-1]]
        composite, clocks, derivatives, bounds, tcp_bounds, scales = [], [], [], [], [], []
        numerical_velocity = []
        for i, cubic in enumerate(spatial):
            control, clock = compose_clock(cubic, boundary_speeds[i], boundary_speeds[i+1],
                                           duration[i], span_width[i])
            ds = derivative_controls(control, duration[i])
            error = [numerical_position]
            for degree in (15, 14, 13):
                error.append(error[-1]*2*degree/duration[i])
            bound = [np.max(np.abs(ds[k]), axis=0)+error[k] for k in (1, 2, 3)]
            numerical_velocity.append(error[1])
            composite.append(control)
            clocks.append(clock)
            derivatives.append(ds)
            bounds.append(bound)
        sample_q = np.concatenate([evaluate_bezier(c, u_probe) for c in composite])
        _, jacobians = fk_batch(sample_q)
        jacobians = jacobians.reshape(len(spatial), len(u_probe), 3, 6)
        for i, ds in enumerate(derivatives):
            v, a, j = bounds[i]
            tcp_acc = float(reaches@a+np.sum(v)*(reaches@v))
            qd = evaluate_bezier(ds[1], u_probe)
            measured = np.linalg.norm(np.einsum('nij,nj->ni', jacobians[i], qd), axis=1)
            speed_roundoff = (np.sum(reaches)*numerical_velocity[i]
                              + 12*numerical_position*float(reaches@v) + 1e-10)
            tcp_speed = float(measured.max()+tcp_acc*duration[i]*half_probe_gap+speed_roundoff)
            tcp_bounds.append(tcp_speed)
            scales.append(max(1., float(np.max(v/joint_limits)),
                              float(np.sqrt(np.max(a)/acceleration_limit)),
                              float(np.cbrt(np.max(j)/jerk_limit)), tcp_speed/cell_speeds[i]))
        scales = np.asarray(scales)
        if np.max(scales) <= 1.00000001:
            break
        if preserve_start_clock and scales[0] > 1.00000001:
            raise ValueError('Spatial clock cannot preserve the native start within motion limits')
        last_violation = float(scales.max())
        # A few local refinements retain fast free-space cells. Subsequently
        # scale the entire established clock: endpoint speed ratios then remain
        # unchanged, avoiding a wave of new jerk violations in neighboring cells.
        factor = (np.where(scales > 1., scales*1.03, 1.)
                  if ((clock_mode == 'local_clock' and iteration < 3)
                      or (smoothing_ratio is not None and iteration < 6))
                  else scales.max()*1.03)
        ticks = np.maximum(ticks, np.ceil(ticks*factor).astype(int))
        if smoothing_ratio is not None:
            ticks=_smooth_cell_ticks(ticks, ratio=smoothing_ratio, widths=span_width)
        if preserve_start_clock:
            ticks[0] = int(round(native_knot_dt/DT))
    else:
        raise ValueError(f'Zoned native clock failed to converge within bounded iterations: {last_violation}')
    values = {name: [] for name in ('positions', 'velocities', 'accelerations', 'jerks')}
    curve_parity = 0.
    for i, ds in enumerate(derivatives):
        u = np.arange(ticks[i]+1)/ticks[i]
        if i < len(spatial)-1:
            u = u[:-1]
        for name, derivative in zip(values, ds, strict=True):
            values[name].append(evaluate_bezier(derivative, u))
        clock_u = evaluate_bezier(clocks[i], u)[:, 0]
        reference = evaluate_bezier(spatial[i], clock_u)
        curve_parity = max(curve_parity, float(np.max(np.abs(reference-values['positions'][-1]))))
    values = {name: np.concatenate(rows) for name, rows in values.items()}
    if curve_parity > numerical_position:
        raise ValueError('CPU clock composition differs from exact native spatial curve')
    b = np.asarray(bounds)
    certificate = {
        'method': 'native_cubic_monotone_quintic_clock_bernstein_hulls_v1',
        'boundary_mode': ('native_measured_start_implicit_rest_goal' if native_controls is not None
                          else 'native_rest_start_implicit_rest_goal'),
        'velocity_bound_rad_s': b[:, 0].max(axis=0).tolist(),
        'acceleration_bound_rad_s2': b[:, 1].max(axis=0).tolist(),
        'jerk_bound_rad_s3': b[:, 2].max(axis=0).tolist(),
        'max_joint_acceleration_bound_rad_s2': float(b[:, 1].max()),
        'position_numerical_error_bound_rad': [numerical_position]*6,
        'joint_position_lower_bound_rad': (np.min(composite, axis=(0, 1))-numerical_position).tolist(),
        'joint_position_upper_bound_rad': (np.max(composite, axis=(0, 1))+numerical_position).tolist(),
        'native_knots_sha256': array_sha(knots),
        'native_controls_sha256': array_sha(controls(knots, start_q, end_q)
                                          if native_controls is None else native_controls),
        'composite_controls_sha256': array_sha(np.asarray(composite)),
        'continuous_tcp_speed_bounds_m_s': tcp_bounds,
        'cell_zone_speed_limits_m_s': cell_speeds.tolist(),
        'cell_projected_fraction_intervals': projection_bounds,
        'cell_ticks': ticks.tolist(), 'sample_dt_s': DT,
        'cell_parameter_widths': span_width.tolist(),
        'tcp_bound_probe_count': probe_count,
        'clock_mode': clock_mode,
        'native_start_clock_preserved': bool(preserve_start_clock),
        'clock_initial_speed_duration_factor': (None if clock_mode == 'uniform_zone_aware' else seed_factor),
        'clock_adjacent_duration_ratio': smoothing_ratio,
        'numerical_arithmetic': {'dtype': 'float64', 'coefficient_operation_depth_budget': 1024,
                                'coefficient_gamma_multiplier': 4,
                                'zone_tcp_position_envelope_m': numerical_tcp_position,
                                'fk_jacobian_arithmetic_budget_m': 1e-10,
                                'assumption': 'Finite calibrated six-revolute-joint FK; nonincreasing downstream reach bounds.'},
        'exact_spatial_curve_parity_max_abs_rad': curve_parity,
        'time_parameterization': 'CPU Bernstein composition of native cubic; no additional IK or spatial replan',
        'scope': 'Continuous reference-curve bounds plus explicit floating-point allowance; not servo tracking bounds.',
    }
    return {'data': values, 'certificate': certificate,
            'composite_controls': np.asarray(composite), 'clock_controls': np.asarray(clocks),
            'cell_ticks': ticks, 'spatial_controls': spatial,
            'wall_clock_iterations': iteration+1,
            'motion_seconds': float(ticks.sum()*DT)}
