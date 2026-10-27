"""Independent replay of the generated spatial clock and its non-rest boundary."""
import numpy as np
import pytest
from scipy.interpolate import BPoly, BSpline

from curobo_v2.trajectory_packet import DT
from curobo_v2.zone_retime import retime_zones


def fixture():
    start, goal = np.zeros(6), np.array([0., 0., -1.1, 0., 0., 0.])
    qd = np.array([0., 0., -.001, 0., 0., 0.])
    knots = np.zeros((16, 6))
    knots[:, 2] = np.linspace(-.025, -1.1, 16)
    h = .4
    padded = np.vstack([start + np.arange(-1, 3)[:, None]*qd*h,
                        knots[:-1], np.tile(goal, (4, 1))])

    def fk(q):
        poses = np.broadcast_to(np.eye(4), (len(q), 4, 4)).copy()
        poses[:, :3, 3] = q[:, :3]
        jacobian = np.broadcast_to(np.eye(3, 6), (len(q), 3, 6)).copy()
        return poses, jacobian

    return dict(knots=knots, start_q=start, end_q=goal, native_knot_dt=h,
        zones=[{'end_fraction': 1-.05/1.1, 'speed_m_s': .24},
               {'end_fraction': 1-.01/1.1, 'speed_m_s': .05},
               {'end_fraction': 1., 'speed_m_s': .01}], speed_limit_m_s=.24,
        joint_velocity_limits=np.ones(6), reaches=np.ones(6), fk_batch=fk, goal=goal[:3],
        native_controls=padded, preserve_start_clock=True, probe_count=33)


def test_spatial_clock_preserves_native_curve_start_and_continuous_limits():
    args = fixture()
    result = retime_zones(**args)
    cert = result['certificate']
    controls = result['composite_controls']
    durations = result['cell_ticks']*DT
    times = np.r_[0., np.cumsum(durations)]
    timed = BPoly(controls.transpose(1, 0, 2), times)
    # Independent SciPy polynomial derivatives, including both sides of every
    # cell boundary. These are not the parameterizer's derivative evaluator.
    for order, field in enumerate(('positions', 'velocities', 'accelerations', 'jerks')):
        samples = np.arange(len(result['data'][field]))*DT
        np.testing.assert_allclose(timed.derivative(order)(samples), result['data'][field],
                                   atol=2e-9, rtol=2e-8)
    for order in (0, 1, 2):
        sides = np.array([times[1:-1]-1e-10, times[1:-1]+1e-10])
        np.testing.assert_allclose(timed.derivative(order)(sides[0]),
                                   timed.derivative(order)(sides[1]), atol=1e-8)
    np.testing.assert_allclose(timed.derivative()(0), [0, 0, -.001, 0, 0, 0], atol=1e-12)
    np.testing.assert_allclose(timed.derivative()(times[-1]), np.zeros(6), atol=1e-12)
    np.testing.assert_allclose(timed(times[-1]), args['end_q'], atol=1e-12)
    assert durations[0] == args['native_knot_dt']
    assert len(set(result['cell_ticks'][1:])) > 1
    assert cert['native_start_clock_preserved'] is True
    assert cert['exact_spatial_curve_parity_max_abs_rad'] < 1e-12

    # Replay the composed clock against SciPy's original uniform B-spline.
    native = BSpline(np.arange(len(args['native_controls'])+4)-3,
                     args['native_controls'], 3)
    parameter_starts = np.r_[0., np.cumsum(cert['cell_parameter_widths'])]
    u = np.linspace(0., 1., 65)
    for i, (clock, width) in enumerate(zip(result['clock_controls'],
                                         cert['cell_parameter_widths'], strict=True)):
        phase = BPoly(clock[:, None, :], [0., 1.])(u)[:, 0]
        np.testing.assert_allclose(timed(times[i]+u*durations[i]),
            native(parameter_starts[i]+width*phase), atol=2e-12)

    dense = np.unique(np.r_[np.linspace(0., times[-1], 20001), times])
    q = timed(dense)
    v = timed.derivative()(dense)
    assert np.max(np.abs(v)) <= 1.+1e-9
    assert np.max(np.abs(timed.derivative(2)(dense))) <= 2.+1e-9
    assert np.max(np.abs(timed.derivative(3)(dense))) <= 10.+1e-9
    fraction = np.clip(-q[:, 2]/1.1, 0, 1)
    limits = np.array([.24, .05, .01])[np.minimum(np.searchsorted(
        [1-.05/1.1, 1-.01/1.1, 1.], fraction), 2)]
    assert np.max(np.linalg.norm(v[:, :3], axis=1)/limits) <= 1.+1e-8
    assert np.max(np.array(cert['continuous_tcp_speed_bounds_m_s']) /
                  cert['cell_zone_speed_limits_m_s']) <= 1.00000001


def test_legacy_rest_clock_remains_available():
    args = fixture()
    for name in ('native_controls', 'preserve_start_clock', 'probe_count'):
        args.pop(name)
    result = retime_zones(**args)
    assert result['certificate']['boundary_mode'] == 'native_rest_start_implicit_rest_goal'
    assert result['certificate']['tcp_bound_probe_count'] == 9
    np.testing.assert_allclose(result['data']['velocities'][0], np.zeros(6), atol=1e-10)


@pytest.mark.parametrize('change', [
    {'native_knot_dt': .4001}, {'native_controls': np.zeros((4, 6))},
    {'probe_count': 8}, {'probe_count': 66}, {'subdivisions': 0},
    {'joint_velocity_limits': np.zeros(6)},
])
def test_invalid_clock_inputs_do_not_generate_a_motion(change):
    args = fixture()
    args.update(change, clock_mode='smoothed_local_clock')
    with pytest.raises(ValueError):
        retime_zones(**args)
