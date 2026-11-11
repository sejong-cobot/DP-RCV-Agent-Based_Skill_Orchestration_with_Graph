"""Isolated exact saved native geometry retiming and sampled inverse-dynamics check."""
import numpy as np
from spline_motion import _fk_jacobian_batch
from . import zone_retime
from .trajectory_packet import DT

def native_controls(knots,start,goal,qd,h):
    prefix=np.asarray(start)+np.array([-1.,0.,1.,2.])[:,None]*np.asarray(qd)*h
    return np.vstack([prefix,np.asarray(knots)[:-1],np.tile(goal,(4,1))])

def candidate(kin,request,knots,start,goal,boundary_dt,native_dt,mode):
    C=native_controls(knots,start,goal,request.get('start_qd',[0.]*6),boundary_dt)
    reaches=np.array([sum(np.linalg.norm(t[:3,3]) for t in kin.origins[i+1:])+.18 for i in range(6)])
    result=zone_retime.retime_zones(knots=knots,start_q=start,end_q=goal,native_knot_dt=native_dt,zones=request['speed_zones'],speed_limit_m_s=request['speed_limit_m_s'],joint_velocity_limits=kin.velocity*request['joint_velocity_fraction'],reaches=reaches,fk_batch=lambda q:_fk_jacobian_batch(kin,q)[:2],goal=request['goal'],clock_mode=mode,start_clock_speed=1/boundary_dt,native_controls=C)
    result['certificate']['native_nonzero_start_velocity_preserved']=True
    result['certificate']['native_boundary_knot_dt_s']=boundary_dt
    result['certificate']['scope']='Same native spatial cubic including measured-start-velocity controls; continuous kinematic bounds; sampled dynamics must be checked separately.'
    return result

def torque_check(planner,data):
    import torch
    from curobo._src.robot.dynamics.dynamics import Dynamics
    from curobo.types import JointState
    native=planner.dynamics_rollouts[0][1].transition_model.robot_dynamics
    probe=Dynamics(native.config);chunk=1024;probe.setup_batch_size(chunk)
    peaks=np.zeros(6);minimum=np.full(6,np.inf);maximum=np.full(6,-np.inf);series=[]
    for start in range(0,len(data['positions']),chunk):
        arrays={k:np.asarray(data[k][start:start+chunk]) for k in ['positions','velocities','accelerations']};count=len(arrays['positions'])
        arrays={k:np.pad(v,((0,chunk-count),(0,0)),mode='edge') for k,v in arrays.items()}
        state=JointState.from_position(torch.as_tensor(arrays['positions'],device='cuda',dtype=torch.float32),joint_names=[f'joint_{i}' for i in range(1,7)])
        state.velocity=torch.as_tensor(arrays['velocities'],device='cuda',dtype=torch.float32);state.acceleration=torch.as_tensor(arrays['accelerations'],device='cuda',dtype=torch.float32)
        tau=probe.compute_inverse_dynamics(state).detach().cpu().numpy()[:count].copy();series.append(tau);peaks=np.maximum(peaks,np.abs(tau).max(0));minimum=np.minimum(minimum,tau.min(0));maximum=np.maximum(maximum,tau.max(0))
    result=dict(passed=bool(np.all(peaks<=planner.kin.effort+1e-3)),peak_abs_nm=peaks.tolist(),limits_nm=planner.kin.effort.tolist(),samples=len(data['positions']),dt_s=DT,scope='Native canonical inverse dynamics checked at every 240Hz command sample; not continuous torque or PhysX/hardware parity certification')
    return result,np.concatenate(series)
