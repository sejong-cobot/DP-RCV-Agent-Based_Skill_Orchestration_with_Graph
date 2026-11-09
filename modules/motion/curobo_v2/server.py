"""Pinned native MotionPlanner process. No simulator imports or world queries."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parents[1]/'isaac_h2017_palletizing'))

import numpy as np
from scipy.spatial.transform import Rotation
from curobo_v2.client import validate_request, linear_axis_spec, orientation_path_weights, linear_pose_cost_factor
from curobo_v2.provenance import native_provenance
from curobo_v2.attachments import NativeAttachments
from curobo_v2.certificate import cubic_certificate, evaluate_cubic, native_float32_error_budget
from curobo_v2.robot_config import build_robot_config, interior_box_search_spheres, JOINT_NAMES, TOOL, PAYLOAD
from curobo_v2.trajectory_packet import DT, array_sha, encode_packet
from kinematics import Kinematics
from spline_motion import _fk_jacobian_batch

PIN = '4ea77366ca48ee453e7df139e39fa6532af49f3b'
REPO = Path('@@CUROBO_REPOSITORY@@')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class NativePlanner:
    def __init__(self, output, robot_config=None):
        began=time.perf_counter()
        import torch
        import curobo.runtime as runtime
        runtime.cache_dir='@@CACHE_ROOT@@/curobo-v080'
        import warp
        warp.config.kernel_cache_dir='@@CACHE_ROOT@@/warp-curobo'
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.types import JointState, GoalToolPose
        from curobo._src.geom.types import SceneCfg
        from curobo._src.cost.tool_pose_criteria import ToolPoseCriteria
        commit=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()
        if commit!=PIN:raise ValueError('Unapproved cuRobo revision')
        import curobo
        if curobo.__version__!='0.8.0':raise ValueError('Native V2 release mismatch')
        self.output=Path(output);self.torch=torch;self.JointState=JointState
        source_proof=self.output/'native_source_provenance.json'
        source_proof.write_text(json.dumps(native_provenance(REPO,curobo,PIN),indent=2)+'\n')
        self.GoalToolPose=GoalToolPose;self.SceneCfg=SceneCfg;self.Criteria=ToolPoseCriteria
        self.kin=Kinematics();self.sequence=0;self.attached=False
        config_path=Path(robot_config) if robot_config else build_robot_config(self.output/'robot')
        self.robot_config=json.loads(config_path.read_text())
        sphere_count=sum(len(rows) for rows in self.robot_config['robot_cfg']['kinematics']['collision_spheres'].values())+768
        launch_extent=1*5000*sphere_count*64
        if launch_extent>=2**31:raise ValueError('Native dense collision launch exceeds Warp int32 limit')
        cfg=MotionPlannerCfg.create(robot=self.robot_config,
                scene_model={'cuboid':{'warmup_far':{'dims':[.01,.01,.01],'pose':[0,0,-10,1,0,0,0]}}},
                collision_cache={'obb':64},num_ik_seeds=32,num_trajopt_seeds=1,
                position_tolerance=.0003,orientation_tolerance=.003,
                use_cuda_graph=True,self_collision_check=True,random_seed=123,
                optimizer_collision_activation_distance=.005)
        cfg.trajopt_solver_config.interpolation_dt=DT
        cfg.trajopt_solver_config.interpolation_buffer_size=5000
        self.planner=MotionPlanner(cfg)
        self.attachments=NativeAttachments(self.planner,PAYLOAD)
        from curobo_v2.inertial_calibration import (
            apply_inertial_calibration, native_cspace_configuration,
            native_dynamics_rollouts, verify_static_gravity,
        )
        self.dynamics_rollouts=native_dynamics_rollouts(self.planner)
        self.canonical_urdf=self.robot_config['robot_cfg']['kinematics']['urdf_path']
        inertial_proof=apply_inertial_calibration(self.dynamics_rollouts,self.canonical_urdf)
        native_max_samples=(self.planner.trajopt_solver.action_horizon+4)*int(np.ceil(
            (cfg.trajopt_solver_config.maximum_trajectory_dt*self.planner.trajopt_solver.interpolation_steps+DT)/DT))+1
        if native_max_samples>5000:raise ValueError('Configured native time horizon exceeds fixed safe dense buffer')
        if self.planner.joint_names!=JOINT_NAMES or self.planner.tool_frames!=[TOOL]:
            raise ValueError('Native joint/TCP ordering differs')
        parity=[]
        home=np.asarray(self.robot_config['robot_cfg']['kinematics']['cspace']['default_joint_position'])
        calibration_poses=np.asarray([home,*np.random.default_rng(9).uniform(self.kin.lower,self.kin.upper,(8,6))])
        for q in calibration_poses:
            native=self.planner.compute_kinematics(self.state(q)).tool_poses.get_link_pose(TOOL)
            position=native.position.detach().cpu().numpy().reshape(3)
            quat=native.quaternion.detach().cpu().numpy().reshape(4)
            matrix=Rotation.from_quat(quat[[1,2,3,0]]).as_matrix()
            reference=self.kin.fk(q)
            error=max(np.max(np.abs(reference[:3,3]-position)),np.max(np.abs(reference[:3,:3]-matrix)))
            if error>2e-5:raise ValueError('Native FK disagrees with independent official URDF: '+str(error))
            parity.append(float(error))
        inertial_proof['static_gravity_parity']=verify_static_gravity(
            self.dynamics_rollouts,self.canonical_urdf,calibration_poses,JOINT_NAMES)
        inertial_proof['actual_native_cspace_configuration']=native_cspace_configuration(self.planner)
        inertial_file=self.output/'native_inertial_calibration.json'
        inertial_file.write_text(json.dumps(inertial_proof,indent=2)+'\n')
        self.planner.warmup(enable_graph=False,num_warmup_iterations=1)
        torch.cuda.synchronize()
        self.ready={'status':'ready','planner':'curobo.motion_planner.MotionPlanner','version':'0.8.0',
                    'upstream_commit':PIN,'pid':os.getpid(),'model_load_count':1,
                    'native_resource_bounds':{'trajopt_seeds':1,'interpolation_buffer_samples':5000,
                    'robot_and_reserved_payload_spheres':sphere_count,'obstacle_cache_capacity':64,
                    'dense_collision_launch_extent':launch_extent,'warp_tid_limit':2**31,
                    'native_maximum_requested_samples_bound':native_max_samples},
                    'joint_names':JOINT_NAMES,'tool_frames':[TOOL],'interpolation_dt_s':DT,
                    'cuda_device':torch.cuda.get_device_name(0),'torch_version':torch.__version__,
                    'robot_config':str(config_path),'robot_config_sha256':sha(config_path),
                    'native_source_provenance_file':str(source_proof),'native_source_provenance_sha256':sha(source_proof),
                    'native_inertial_calibration_file':str(inertial_file),'native_inertial_calibration_sha256':sha(inertial_file),
                    'max_independent_fk_error':max(parity),'warmup_wall_seconds':time.perf_counter()-began,
                    'scope':'Resident native V2 planner, FK parity and CUDA warmup completed; no native robot task success inferred.'}
        (self.output/'ready.json').write_text(json.dumps(self.ready,indent=2)+'\n')

    def tensor(self,value):return self.torch.as_tensor(value,device='cuda',dtype=self.torch.float32)

    def state(self,q):
        return self.JointState.from_position(self.tensor(q).reshape(1,6),joint_names=JOINT_NAMES)

    def _world_payload(self,request):
        if len(request['world'])>64:raise ValueError('Observed world exceeds fixed native64-cuboid cache')
        world={b['name']:{'dims':b['dims'],'pose':b['pose']} for b in request['world']}
        self.planner.update_world(self.SceneCfg.create({'cuboid':world}))
        payload=request['payload']
        self.attachments.detach();self.attached=False
        if payload is None:
            inertial_binding=self.attachments.inertia(mass=0.,com=self.tensor([0.,0.,0.]),inertia=self.tensor(np.zeros(6)))
            return {'attached':False,'native_inertial_binding':inertial_binding}
        dims=np.asarray(payload['dims']);transform=np.asarray(payload['tcp_to_center'])
        spheres=interior_box_search_spheres(dims,.05)
        spheres[:,:3]=spheres[:,:3]@transform[:3,:3].T+transform[:3,3]
        if len(spheres)>768:raise ValueError('Payload exceeds fixed sphere allocation')
        attachment_binding=self.attachments.attach(self.tensor(spheres),self.state(request['start_q']))
        self.attached=True
        mass=float(payload['mass_kg'])
        diag=mass/12*np.array([dims[1]**2+dims[2]**2,dims[0]**2+dims[2]**2,dims[0]**2+dims[1]**2])
        inertia=transform[:3,:3]@np.diag(diag)@transform[:3,:3].T
        packed_inertia=[inertia[0,0],inertia[1,1],inertia[2,2],inertia[0,1],inertia[0,2],inertia[1,2]]
        inertial_binding=self.attachments.inertia(mass=mass,com=self.tensor(transform[:3,3]),inertia=self.tensor(packed_inertia))
        from curobo_v2.inertial_calibration import verify_static_gravity
        payload_gravity=verify_static_gravity(self.dynamics_rollouts,self.canonical_urdf,
            np.asarray(request['start_q'])[None],JOINT_NAMES,
            overrides={PAYLOAD:{'mass':mass,'com':transform[:3,3],
                                'inertia':np.asarray(packed_inertia)}})
        return {'attached':True,'link':PAYLOAD,'sphere_count':len(spheres),'spheres_sha256':array_sha(spheres),
                'native_search_sphere_interior_inset_m':.001,
                'native_attachment_binding':attachment_binding,'mass_kg':mass,'mass_source':payload['mass_source'],'tcp_to_center':transform.tolist(),
                'inertia_about_com_kg_m2':inertia.tolist(),
                'native_inertial_binding':inertial_binding,
                'static_gravity_parity_at_start':payload_gravity,
                'scope':'Interior native sphere search aid plus separate inertia update; complete box collision acceptance is delegated to required exact continuous world/self guards. No torque-limit compliance claim.'}

    def plan(self,request):
        self.last_native_result_summary=None
        self.last_candidate_evidence=None
        validate_request(request);begin=time.perf_counter();started_wall=time.time();index=self.sequence;self.sequence+=1
        plan_id=f'plan_{index:05d}';request_path=self.output/(plan_id+'.request.json')
        request_path.write_text(json.dumps(request,indent=2)+'\n')
        attachment=self._world_payload(request)
        start=np.asarray(request['start_q']);goal=np.asarray(request['goal']);rotation=np.asarray(request['rotation'])
        first=self.kin.fk(start);direction=goal-first[:3,3]
        rotation_delta=Rotation.from_matrix(first[:3,:3].T@rotation).as_rotvec()
        criteria=self.Criteria()
        linear_axis=None
        linear_cost_factor=None
        if request['linear'] and np.linalg.norm(direction)>1e-6:
            axis_spec=linear_axis_spec(direction,rotation)
            if axis_spec is not None:
                axis_name,project=axis_spec;axis='xyz'.index(axis_name)
                linear_axis=('goal_' if project else 'base_')+axis_name
                axes=[1.,1.,1.,*orientation_path_weights(rotation_delta,loaded=request['payload'] is not None)]
                axes[axis]=0.
                linear_cost_factor=linear_pose_cost_factor(float(np.linalg.norm(direction)))
                axes=[linear_cost_factor*value for value in axes]
                criteria=self.Criteria(non_terminal_pose_axes_weight_factor=axes,project_distance_to_goal=project)
            else:
                # General directions still must pass the exact same independent
                # Cartesian corridor check below; no alternate IK fallback.
                criteria=self.Criteria(non_terminal_pose_axes_weight_factor=[0,0,0,1,1,0])
        elif request['payload'] is not None:
            criteria=self.Criteria(non_terminal_pose_axes_weight_factor=[0,0,0,1,1,0])
        self.planner.update_tool_pose_criteria({TOOL:criteria})
        actual_criteria=criteria.non_terminal_pose_axes_weight_factor.detach().cpu().numpy().tolist()
        quat=Rotation.from_matrix(rotation).as_quat()[[3,0,1,2]]
        native_goal=self.GoalToolPose(tool_frames=[TOOL],position=self.tensor(goal).reshape(1,1,1,1,3),
                                     quaternion=self.tensor(quat).reshape(1,1,1,1,4))
        result=self.planner.plan_pose(native_goal,self.state(start),max_attempts=3)
        self.last_native_result_summary={'returned_result':result is not None}
        if result is not None:
            for field in ('success','feasible','position_error','rotation_error'):
                value=getattr(result,field,None)
                if value is not None:
                    self.last_native_result_summary[field]=value.detach().cpu().numpy().tolist()
            constraints=[]
            for metrics_name in ('metrics','interpolated_metrics'):
                metrics=getattr(result,metrics_name,None)
                if metrics is None:continue
                costs=metrics.costs_and_constraints
                for group in ('constraints','hybrid_costs_constraints'):
                    collection=getattr(costs,group)
                    for name,value in zip(collection.names,collection.values,strict=True):
                        array=value.detach().cpu().numpy()
                        constraints.append({'metrics':metrics_name,'group':group,'name':name,
                            'shape':list(array.shape),'minimum':float(np.min(array)),
                            'maximum':float(np.max(array)),'positive_entries':int(np.count_nonzero(array>0)),
                            'maximum_index':list(map(int,np.unravel_index(np.argmax(array),array.shape)))})
            self.last_native_result_summary['constraint_summary']=constraints
        if result is None or not bool(result.success.all().item()):
            if result is not None:
                arrays={}
                for prefix,state in [('solution',result.js_solution),('interpolated',result.interpolated_trajectory)]:
                    if state is None:continue
                    for field in ('position','velocity','acceleration','jerk','knot','dt','knot_dt'):
                        value=getattr(state,field,None)
                        if value is not None:arrays[prefix+'_'+field]=value.detach().cpu().numpy()
                if result.interpolated_last_tstep is not None:
                    arrays['interpolated_last_tstep']=result.interpolated_last_tstep.detach().cpu().numpy()
                path=self.output/(plan_id+'.native_failure.npz');np.savez(path,**arrays)
                self.last_native_result_summary.update(native_failed_arrays_file=str(path),
                    native_failed_arrays_sha256=sha(path),scope='Failed native result only; not accepted or dispatched.')
            raise ValueError('Native MotionPlanner found no feasible trajectory')
        native=result.get_interpolated_plan()
        # Shape and endpoint come from the returned selected native seed.
        end=native.position.detach().cpu().numpy().reshape(-1,6)[-1]
        raw=result.js_solution.clone()
        raw=raw.view(1,-1,6)
        raw.knot=raw.knot.reshape(1,-1,6)
        knots=raw.knot.detach().cpu().numpy().reshape(-1,6)
        native_start=start.astype(np.float32).astype(float)
        native_end=end.astype(np.float32).astype(float)
        raw.control_space=self.planner.trajopt_solver.auxiliary_rollout.transition_model.control_space
        if raw.control_space.value!=3:raise ValueError('Only certified native cubic control space supported')
        speed=request['speed_limit_m_s']
        h=float(raw.knot_dt.reshape(-1)[0].item())
        steps=max(1,int(np.ceil(h/DT)))
        # Bound Cartesian speed with joint reach radii. Then tighten using the
        # independent sampled Jacobian plus a continuous acceleration allowance.
        reaches=np.array([sum(np.linalg.norm(t[:3,3]) for t in self.kin.origins[i+1:])+.18 for i in range(6)])
        for attempt in range(5):
            effective_h=steps*DT
            expected=(len(knots)+4)*steps+1
            if expected>50000:raise ValueError('Retimed native curve exceeds bounded50000-sample packet')
            cert=cubic_certificate(knots,native_start,native_end,effective_h)
            numeric=native_float32_error_budget(knots,native_start,native_end,effective_h)
            for key,field in [('velocity_bound_rad_s','velocities'),('acceleration_bound_rad_s2','accelerations'),('jerk_bound_rad_s3','jerks')]:
                cert[key]=(np.asarray(cert[key])+np.asarray(numeric[field])).tolist()
            cert['max_joint_acceleration_bound_rad_s2']=max(cert['acceleration_bound_rad_s2'])
            cert['native_float32_absolute_error_budget']=numeric
            cert['native_start_quantization_error_rad']=(native_start-start).tolist()
            velocity=np.asarray(cert['velocity_bound_rad_s']);acc=np.asarray(cert['acceleration_bound_rad_s2']);jerk=np.asarray(cert['jerk_bound_rad_s3'])
            scale=max(1.,float(np.max(velocity/(self.kin.velocity*request['joint_velocity_fraction']))),
                      float(np.sqrt(np.max(acc)/2)),float(np.cbrt(np.max(jerk)/10)))
            raw.knot_dt=self.tensor([effective_h-DT*.1])
            from curobo._src.util.trajectory import get_batch_interpolated_trajectory, TrajInterpolationType
            native,last=get_batch_interpolated_trajectory(
                raw,self.tensor([DT]),kind=TrajInterpolationType.BSPLINE_KNOTS_CUDA,
                out_traj_state=self.JointState.zeros((1,50000,6),self.planner.config.device_cfg,joint_names=JOINT_NAMES),
                device_cfg=self.planner.config.device_cfg,current_state=self.state(start),goal_state=self.state(end),
                start_idx=self.torch.zeros(1,device='cuda',dtype=self.torch.int32),
                goal_idx=self.torch.zeros(1,device='cuda',dtype=self.torch.int32),
                use_implicit_goal_state=self.torch.ones(1,device='cuda',dtype=self.torch.uint8))
            count=int(last.reshape(-1)[0].item())
            expected=(len(knots)+4)*steps+1
            if count!=expected:raise ValueError(f'Native knot-clock mismatch: {count} != {expected}')
            data={name:getattr(native,field).detach().cpu().numpy().reshape(-1,6)[:count].astype(float)
                  for name,field in [('positions','position'),('velocities','velocity'),('accelerations','acceleration'),('jerks','jerk')]}
            cpu=evaluate_cubic(knots,native_start,native_end,effective_h,steps)
            parity={k:float(np.max(np.abs(data[k]-cpu[k]))) for k in data}
            if any(np.any(np.max(np.abs(data[k]-cpu[k]),axis=0)>np.asarray(numeric[k])+1e-12) for k in data):
                raise ValueError('Native derivative/independent cubic exceeds dtype-aware error budget: '+str(parity))
            poses,jacobian,_=_fk_jacobian_batch(self.kin,data['positions'])
            linear_velocity=np.einsum('nij,nj->ni',jacobian,data['velocities'])
            # v_TCP derivative <= sum r*a + (sum |qd|)*(sum r*|qd|).
            tcp_acc_bound=float(reaches@acc+np.sum(velocity)*(reaches@velocity))
            tcp_speed_bound=float(np.linalg.norm(linear_velocity,axis=1).max()+tcp_acc_bound*DT/2)
            scale=max(scale,tcp_speed_bound/speed)
            if scale<=1.00001:break
            steps=int(np.ceil(steps*scale*1.015))
        else:raise ValueError('Native derivative-preserving retime did not meet bounded limits')
        zoned=None
        if request['speed_zones']:
            from curobo_v2.zone_retime import retime_zones
            zoned=retime_zones(knots=knots,start_q=native_start,end_q=native_end,
                native_knot_dt=h,zones=request['speed_zones'],speed_limit_m_s=speed,
                joint_velocity_limits=self.kin.velocity*request['joint_velocity_fraction'],
                reaches=reaches,fk_batch=lambda values:_fk_jacobian_batch(self.kin,values)[:2],goal=goal)
            data=zoned['data'];cert=zoned['certificate']
            cert['reference_native_cuda_derivative_parity_max_abs']=parity
            cert['native_start_quantization_error_rad']=(native_start-start).tolist()
            numeric={'positions':cert['position_numerical_error_bound_rad']}
            count=len(data['positions'])
            poses,_,_=_fk_jacobian_batch(self.kin,data['positions'])
            tcp_speed_bound=max(cert['continuous_tcp_speed_bounds_m_s'])
            if (np.any(np.asarray(cert['joint_position_lower_bound_rad'])<self.kin.lower)
                    or np.any(np.asarray(cert['joint_position_upper_bound_rad'])>self.kin.upper)):
                raise ValueError('Zoned native spatial curve exceeds continuous joint limits')
        positions=data['positions']
        # Preserve the actual native candidate even when an independent guard
        # rejects it. An NPZ alone is never an accepted plan or dispatch receipt.
        archive=self.output/(plan_id+'.npz');np.savez(archive,**data)
        controls_path=self.output/(plan_id+'.controls.npz')
        control_arrays={'knots':knots,'start_q':start,'goal_q':end,'native_start_q':native_start,
                        'native_goal_q':native_end,'native_knot_dt':h}
        if zoned is None:
            control_arrays.update(effective_knot_dt=effective_h,steps_per_span=steps)
        else:
            control_arrays.update({key:zoned[key] for key in
                ('composite_controls','clock_controls','cell_ticks','spatial_controls')})
        np.savez(controls_path,**control_arrays)
        self.last_candidate_evidence={'status':'candidate_not_yet_accepted',
            'trajectory_file':str(archive),'trajectory_sha256':sha(archive),
            'controls_file':str(controls_path),'controls_sha256':sha(controls_path),
            'continuous_derivative_certificate':cert,'native_linear_axis':linear_axis,
            'native_nonterminal_pose_weights':actual_criteria,'sample_count':count,
            'linear_pose_cost_factor':linear_cost_factor,
            'requested_cartesian_distance_m':float(np.linalg.norm(direction))}
        if np.any(positions<self.kin.lower) or np.any(positions>self.kin.upper):raise ValueError('Native command exceeds joint limits')
        if np.linalg.norm(poses[-1,:3,3]-goal)>.001 or Rotation.from_matrix(rotation.T@poses[-1,:3,:3]).magnitude()>.005:
            raise ValueError('Native endpoint outside commissioned tolerance')
        corridor=0.;angle=0.
        if request['linear']:
            den=float(direction@direction)
            fraction=np.clip((poses[:,:3,3]-first[:3,3])@direction/max(den,1e-20),0,1)
            error=np.linalg.norm(poses[:,:3,3]-(first[:3,3]+fraction[:,None]*direction),axis=1)
            expected_rotation=first[:3,:3]@Rotation.from_rotvec(fraction[:,None]*rotation_delta).as_matrix()
            angles=Rotation.from_matrix(np.einsum('nji,njk->nik',expected_rotation,poses[:,:3,:3])).magnitude()
            radius=0. if request['payload'] is None else float(np.linalg.norm(request['payload']['dims']))
            corridor=float(np.max(error+2*radius*np.sin(angles/2)));angle=float(np.max(angles))
            raw_fraction=(poses[:,:3,3]-first[:3,3])@direction/max(den,1e-20)
            perpendicular=poses[:,:3,3]-(first[:3,3]+raw_fraction[:,None]*direction)
            self.last_candidate_evidence['corridor']={
                'maximum_error_m':corridor,'maximum_orientation_error_rad':angle,
                'maximum_perpendicular_error_m':float(np.linalg.norm(perpendicular,axis=1).max()),
                'projected_fraction_min':float(raw_fraction.min()),
                'projected_fraction_max':float(raw_fraction.max()),
                'start_goal_rotation_delta_rad':rotation_delta.tolist()}
            if corridor>.002 or angle>np.deg2rad(.5):raise ValueError('Native path leaves the existing Cartesian corridor')
        from curobo_v2.fixed_base_guard import validate_fixed_base_path
        fixed_base_guard=validate_fixed_base_path(positions,dt=DT,
                max_joint_acceleration_bound_rad_s2=cert['acceleration_bound_rad_s2'],
                payload=request['payload'],sample_position_error_bound_rad=numeric['positions'])
        if fixed_base_guard.get('passed') is not True:
            raise ValueError('Continuous fixed-base CAD guard did not pass')
        payload_guard=None
        if request['payload'] is not None:
            from curobo_v2.payload_acceptance import validate_payload_acceptance
            payload_guard=validate_payload_acceptance(positions,dt=DT,
                max_joint_acceleration_bound_rad_s2=cert['acceleration_bound_rad_s2'],
                payload=request['payload'],world=request['world'],
                sample_position_error_bound_rad=numeric['positions'],
                support_contact=request.get('support_contact'),
                policy_observation_receipt_sha256=request.get('policy_observation_receipt_sha256'))
            if payload_guard.get('passed') is not True:raise ValueError('Exact continuous payload guard did not pass')
        if zoned is None:cert['native_derivative_parity_max_abs']=parity
        cert['native_knots_sha256']=array_sha(knots)
        encode_packet(data,start_q=start,plan_id=plan_id)
        evidence={'planner':'curobo.motion_planner.MotionPlanner','upstream_commit':PIN,'pid':os.getpid(),
                  'plan_id':plan_id,'started_wall_time_s':started_wall,'request_file':str(request_path),'request_sha256':sha(request_path),
                  'robot_config_sha256':self.ready['robot_config_sha256'],'native_plan_success':True,
                  'continuous_derivative_certificate':cert,'fixed_base_guard':fixed_base_guard,'payload_world_guard':payload_guard,
                  'max_joint_acceleration_bound_rad_s2':cert['max_joint_acceleration_bound_rad_s2'],
                  'tcp_speed_bound_m_s':tcp_speed_bound,'cartesian_corridor_error_m':corridor,
                  'rotation_corridor_error_rad':angle,'native_linear_axis':linear_axis,
                  'native_nonterminal_pose_weights':actual_criteria,
                  'linear_pose_cost_policy':{'cartesian_distance_m':float(np.linalg.norm(direction)),
                      'factor':linear_cost_factor,'long_path_threshold_m':1.,
                      'short_factor':10.,'long_factor':100.,
                      'scope':'Native soft pose guide only; unchanged independent corridor, collision and payload gates. Original optimizer iteration budget retained.'},
                  'speed_zone_policy':('none_uniform_native_retime' if zoned is None else
                      'continuous_spatial_zone_certificate_on_exact_native_curve'),
                  'control_sampling_backend':('native_CUDA_uniform_cubic' if zoned is None else
                      'CPU_Bernstein_time_parameterization_of_native_cubic'),
                  'time_parameterization_source_sha256':None if zoned is None else sha(HERE/'zone_retime.py'),
                  'world_obstacle_count':len(request['world']),'payload':attachment,
                  'sample_count':count,'sample_dt_s':DT,'wall_seconds':time.perf_counter()-begin,
                  'native_motion_time_before_retime_s':float(result.motion_time().reshape(-1)[0].item()),
                  'boundary_velocity_policy':'Caller supplies measured dispatch or explicitly hypothetical preflight seed; supplied velocity <.01 rad/s and commanded rest boundary.',
                  'scope':'Native V2 IK/graph/trajectory optimization. Uniform paths use native CUDA interpolation; spatial zones use explicitly identified CPU time parameterization of the same native curve. Independent continuous derivative and sampled FK corridor checks; existing physical/observed collision guards remain required.'}
        # Preserve controls for an independent replay of the certificate.
        evidence['controls_file']=str(controls_path);evidence['controls_sha256']=sha(controls_path)
        evidence['finished_wall_time_s']=time.time()
        response={'status':'success','plan_id':plan_id,'plan_file':str(archive),'plan_file_sha256':sha(archive),
                  'start_position':first[:3,3].tolist(),'motion_timing':{'effective_speed_limit_m_s':speed,
                  'joint_velocity_fraction':request['joint_velocity_fraction'],'planner_mode':'curobo_v2',
                  'commanded_motion_sim_seconds':count*DT},'evidence':evidence}
        (self.output/(plan_id+'.json')).write_text(json.dumps(response,indent=2)+'\n')
        return response


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',required=True);parser.add_argument('--robot-config')
    parser.add_argument('--runtime-verification',choices=['full','none'],default='full')
    parser.add_argument('--planner-objective',choices=['legacy','cycle_time'],default='legacy')
    args=parser.parse_args();output=Path(args.output);output.mkdir(parents=True,exist_ok=True)
    if args.planner_objective!='legacy' and args.runtime_verification!='none':
        parser.error('--planner-objective cycle_time requires --runtime-verification none')
    protocol=os.fdopen(os.dup(sys.stdout.fileno()),'w',buffering=1)
    os.dup2(sys.stderr.fileno(),sys.stdout.fileno())
    def emit(value):protocol.write(json.dumps(value)+'\n');protocol.flush()
    try:
        if args.runtime_verification=='none':
            from curobo_v2.unchecked import LeanNativePlanner
            planner=LeanNativePlanner(output,args.robot_config,planner_objective=args.planner_objective)
        else:planner=NativePlanner(output,args.robot_config)
        emit(planner.ready)
        for line in sys.stdin:
            item=json.loads(line)
            if item['op']=='close':break
            request_started=time.time()
            request_index=planner.sequence
            try:emit(planner.plan(item['request']))
            except Exception as exc:
                traceback.print_exc()
                failure={'status':'failed','error':str(exc),'evidence':{'native_exception':type(exc).__name__,
                    'planner':'curobo_v2','plan_id':f'plan_{request_index:05d}',
                    'started_wall_time_s':request_started,'finished_wall_time_s':time.time(),
                    'guard_evidence':getattr(exc,'evidence',None),
                    'native_solver_result':getattr(planner,'last_native_result_summary',None),
                    'rejected_candidate':getattr(planner,'last_candidate_evidence',None)}}
                if args.runtime_verification=='none':
                    failure['evidence'].update(runtime_verification='none',checks_run=[])
                request_file=output/f'plan_{request_index:05d}.request.json'
                if request_file.exists():
                    failure['evidence']['request_file']=str(request_file)
                    if args.runtime_verification!='none':failure['evidence']['request_sha256']=sha(request_file)
                (output/f'plan_{request_index:05d}.failure.json').write_text(json.dumps(failure,indent=2)+'\n')
                emit(failure)
    except Exception as exc:
        traceback.print_exc();emit({'status':'failed','error':str(exc)})
        raise


if __name__=='__main__':main()
