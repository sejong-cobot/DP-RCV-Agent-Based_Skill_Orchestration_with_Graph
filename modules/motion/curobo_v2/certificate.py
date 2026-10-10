"""Independent cubic derivative bounds for pinned V2 rest-boundary controls.

The pinned CUDA kernel has four fixed controls at either end, ignores the
last learned knot for an implicit goal, and rounds each knot span to an
integer number of controller ticks. This module certifies that same curve;
it never generates the dispatched motion in place of the native evaluator.
"""
import numpy as np
from .trajectory_packet import array_sha


def controls(knots, start, goal):
    knots=np.asarray(knots,dtype=float)
    start,goal=np.asarray(start,float),np.asarray(goal,float)
    if (knots.ndim!=2 or knots.shape[1]!=6 or len(knots)<4 or start.shape!=(6,)
            or goal.shape!=(6,) or not np.isfinite(np.r_[knots.ravel(),start,goal]).all()):
        raise ValueError('Finite six-axis native cubic controls required')
    return np.vstack([np.tile(start,(4,1)),knots[:-1],np.tile(goal,(4,1))])


def cubic_certificate(knots,start,goal,knot_dt):
    if not np.isfinite(knot_dt) or knot_dt<=0:raise ValueError('Positive knot dt required')
    control=controls(knots,start,goal)
    bounds=[np.max(np.abs(np.diff(control,n=n,axis=0)),axis=0)/knot_dt**n for n in (1,2,3)]
    return {'method':'native_uniform_cubic_derivative_control_convex_hull_v1',
            'boundary_mode':'rest_start_implicit_rest_goal','degree':3,
            'control_points_sha256':array_sha(control),'effective_knot_dt_s':float(knot_dt),
            'velocity_bound_rad_s':bounds[0].tolist(),
            'acceleration_bound_rad_s2':bounds[1].tolist(),
            'jerk_bound_rad_s3':bounds[2].tolist(),
            'max_joint_acceleration_bound_rad_s2':float(bounds[1].max()),
            'scope':'Continuous polynomial curve derivative bounds, with no claim about arbitrary servo tracking error.'}


def evaluate_cubic(knots,start,goal,knot_dt,steps_per_span):
    control=controls(knots,start,goal)
    spans=len(control)-3
    step=np.arange(spans*steps_per_span+1)
    index=np.minimum(step//steps_per_span,spans-1)
    u=step/steps_per_span-index
    c=np.stack([control[index+i] for i in range(4)],axis=1)
    basis=np.stack([(1-u)**3,3*u**3-6*u*u+4,-3*u**3+3*u*u+3*u+1,u**3],axis=1)/6
    d1=np.stack([-(1-u)**2/2,1.5*u*u-2*u,-1.5*u*u+u+.5,.5*u*u],axis=1)/knot_dt
    d2=np.stack([1-u,3*u-2,-3*u+1,u],axis=1)/knot_dt**2
    d3=np.broadcast_to([-1,3,-3,1],basis.shape)/knot_dt**3
    return {name:np.einsum('ni,nij->nj',b,c) for name,b in zip(
        ('positions','velocities','accelerations','jerks'),(basis,d1,d2,d3),strict=True)}


def native_float32_error_budget(knots,start,goal,knot_dt):
    """Absolute forward-error envelope of the pinned cubic FACTORED kernel.

    Inputs must first be quantized to the native float32 values. Unit roundoff
    is 2^-24. The polynomial absolute monomial sums are bounded by 6,9,12,8;
    gamma32 covers factored basis, four-term dot and context arithmetic.
    Phase uses float(h_idx)/steps - integer span (at most spans+1); knot time
    multiplication, context h powers and division get an additional gamma.
    Subnormal/overflow arithmetic is excluded by finite bounded robot inputs.
    """
    if not np.isfinite(knot_dt) or knot_dt<=0:raise ValueError('Positive native knot dt required')
    control=controls(knots,start,goal)
    magnitude=np.max(np.abs(control),axis=0)
    unit=float(np.finfo(np.float32).eps/2)
    def gamma(n):return n*unit/(1-n*unit)
    phase=gamma(2)*(len(control)-3+1)
    monomial=[6.,9.,12.,8.]
    next_derivative=[9.,12.,8.,0.]
    result={}
    for order,name in enumerate(('positions','velocities','accelerations','jerks')):
        allowance=(gamma(32)*monomial[order]*(1+phase)**3
                   +phase*next_derivative[order]*(1+phase)**3
                   +gamma(2*order+2)*monomial[order])
        result[name]=(magnitude*allowance/knot_dt**order+np.finfo(np.float32).tiny).tolist()
    return result
