"""Isolated direct timing, without whole-trajectory command_time_scale."""
import json,time
import numpy as np
from spline_motion import _fk_jacobian_batch
from .timing_support import candidate,torque_check
DT=1/240

def sampled_check(planner,request,data):
 arrays=[np.asarray(data[k]) for k in ('positions','velocities','accelerations','jerks')]
 if any(a.ndim!=2 or a.shape[1]!=6 or len(a)<2 or not np.isfinite(a).all() for a in arrays) or len({a.shape for a in arrays})!=1:
  raise ValueError('Timing candidates require matching finite Nx6 arrays with at least two samples')
 poses,J,_=_fk_jacobian_batch(planner.kin,data['positions']);speed=np.linalg.norm(np.einsum('nij,nj->ni',J,data['velocities']),axis=1)
 direction=np.asarray(request['goal'])-poses[0,:3,3];fraction=np.clip((poses[:,:3,3]-poses[0,:3,3])@direction/max(float(direction@direction),1e-20),0,1);limits=np.full(len(speed),request['speed_limit_m_s'])
 if request['speed_zones']:
  ends=np.array([z['end_fraction'] for z in request['speed_zones']]);vs=np.array([z['speed_m_s'] for z in request['speed_zones']]);limits=np.minimum(limits,vs[np.minimum(np.searchsorted(ends,fraction,side='left'),len(ends)-1)])
 vlimit=planner.kin.velocity*request['joint_velocity_fraction']
 checks=dict(joint_position=bool(np.all(data['positions']>=planner.kin.lower-1e-5) and np.all(data['positions']<=planner.kin.upper+1e-5)),joint_velocity=bool(np.all(np.abs(data['velocities'])<=vlimit+1e-4)),acceleration=bool(np.max(np.abs(data['accelerations']))<=2+1e-3),jerk=bool(np.max(np.abs(data['jerks']))<=10+1e-3),tcp_speed=bool(np.max(speed/limits)<=1+1e-4),start_velocity=bool(np.max(np.abs(data['velocities'][0]-request.get('start_qd',[0.]*6)))<1e-5))
 torque,tau=torque_check(planner,data);checks['torque']=torque['passed']
 return dict(passed=all(checks.values()),checks=checks,torque=torque,max_tcp_m_s=float(speed.max()),max_tcp_ratio=float(np.max(speed/limits)),max_acceleration=float(np.abs(data['accelerations']).max()),max_jerk=float(np.abs(data['jerks']).max()),scope='Every240Hz sample; native collision feasibility retained; local clock also has continuous kinematic bounds'),tau

def select_timing(planner,request,raw,start,end,native_dt,steps,native_data):
 receipt=dict(mode='direct',original_global_scaling_called=False,native_candidate_seconds=len(native_data['positions'])*DT,candidates=[])
 checked,tau=sampled_check(planner,request,native_data);row=dict(timing_mode='native_direct',seconds=len(native_data['positions'])*DT,**checked);receipt['candidates'].append(row);chosen=(native_data,tau,'native_direct',None) if checked['passed'] else None
 # Native direct already respects native constraints. Local candidates may improve longer moves.
 for mode in ('speed_matched_local_clock','smoothed_local_clock'):
  began=time.perf_counter()
  try:
   p=candidate(planner.kin,request,raw.knot.detach().cpu().numpy().reshape(-1,6),start,end,float(raw.knot_dt.reshape(-1)[0].item()),native_dt,mode)
   checked,tau=sampled_check(planner,request,p['data']);row=dict(timing_mode=mode,seconds=len(p['data']['positions'])*DT,**checked)
   if checked['passed'] and (chosen is None or len(p['data']['positions'])<len(chosen[0]['positions'])):chosen=(p['data'],tau,mode,p)
  except (ValueError,RuntimeError) as exc:row=dict(timing_mode=mode,passed=False,error=str(exc))
  row['compute_s']=time.perf_counter()-began;receipt['candidates'].append(row)
 if chosen is None:raise ValueError('No timing candidate respects unchanged limits: '+json.dumps(receipt))
 data,tau,name,p=chosen;receipt.update(selected=name,selected_command_seconds=len(data['positions'])*DT,geometry_scope='Native curve; no original global time enlargement; no hardware guarantee')
 stem=f'plan_{planner.sequence-1:05d}'
 np.savez(planner.output/(stem+'.final_torque.npz'),tau=tau)
 if p is not None:
  (planner.output/(stem+'.retime_certificate.json')).write_text(json.dumps(p['certificate'],indent=2));np.savez(planner.output/(stem+'.retime_controls.npz'),**{k:p[k] for k in ('composite_controls','clock_controls','cell_ticks','spatial_controls')})
 return dict(data=data,receipt=receipt)
