"""Resident native V2 planner process; the policy never imports CUDA cuRobo."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import select
import time

import numpy as np
from .trajectory_packet import decode_packet, encode_packet, encode_packet_unchecked

DEFAULT_PYTHON = '@@CUROBO_PYTHON@@'


class CuroboPlanningError(RuntimeError):
    def __init__(self, message, evidence=None):
        super().__init__(message)
        self.evidence = evidence or {}


def _rigid(rotation):
    value=np.asarray(rotation,float)
    if (value.shape!=(3,3) or not np.isfinite(value).all()
            or not np.allclose(value.T@value,np.eye(3),atol=1e-5)
            or not np.isclose(np.linalg.det(value),1,atol=1e-5)):
        raise ValueError('Planner requires a calibrated rigid orientation')


def linear_axis_spec(direction, rotation):
    """Choose the actual base-axis corridor before a goal-frame alternative."""
    direction=np.asarray(direction,float);rotation=np.asarray(rotation,float)
    for vector,project in [(direction,False),(rotation.T@direction,True)]:
        index=int(np.argmax(np.abs(vector)))
        perpendicular=vector.copy();perpendicular[index]=0
        if np.linalg.norm(perpendicular)<=.001:return 'xyz'[index],project
    return None


def orientation_path_weights(rotation_delta, *, loaded=False):
    """Keep native orientation costs across small endpoint settling residuals.

    Larger intended yaw allows yaw to change while retaining roll/pitch. The
    independent existing Slerp corridor and loaded-upright guards still decide
    acceptance; these weights only guide native optimization.
    """
    delta=np.asarray(rotation_delta,float)
    if delta.shape!=(3,) or not np.isfinite(delta).all():
        raise ValueError('Finite relative rotation vector required')
    corridor=np.deg2rad(.5)
    if np.linalg.norm(delta)<=corridor:return [1.,1.,1.]
    if loaded or np.linalg.norm(delta[:2])<=corridor:return [1.,1.,0.]
    return [0.,0.,0.]


def linear_pose_cost_factor(distance_m):
    """Guide long native Cartesian paths; independent acceptance stays intact.

    The 1 m threshold leaves the commissioned four source legs at the original
    factor. Long release/retract paths use the native cost that passed the
    unchanged corridor and collision gates in the recorded five-leg replay.
    This is an optimization weight, not a new tolerance or a success guarantee.
    """
    from numbers import Real
    if (isinstance(distance_m, bool) or not isinstance(distance_m, Real)
            or not np.isfinite(distance_m) or distance_m < 0):
        raise ValueError('Finite nonnegative Cartesian path length required')
    return 100. if distance_m >= 1.0 else 10.


def validate_request(request):
    expected={'start_q','start_qd','goal','rotation','speed_limit_m_s','joint_velocity_fraction',
              'linear','speed_zones','world','payload'}
    optional={'support_contact','policy_observation_receipt_sha256'}
    if set(request)!=expected and set(request)!=expected|optional:
        raise ValueError('Unexpected planner input; sensor/calibration contract only')
    for name,shape in [('start_q',(6,)),('start_qd',(6,)),('goal',(3,))]:
        value=np.asarray(request[name],float)
        if value.shape!=shape or not np.isfinite(value).all():raise ValueError('Invalid '+name)
    if np.max(np.abs(request['start_qd']))>=.01:
        raise ValueError('Planning requires the measured settled boundary below .01 rad/s')
    _rigid(request['rotation'])
    if (not 0<float(request['speed_limit_m_s'])<=1
            or not 0<float(request['joint_velocity_fraction'])<=1 or type(request['linear']) is not bool):
        raise ValueError('Invalid commissioned motion limits')
    zones=request['speed_zones']
    if zones is not None:
        ends=[float(row['end_fraction']) for row in zones]
        if (not ends or ends[-1]!=1 or not np.all(np.diff([0,*ends])>0)
                or any(not 0<float(row['speed_m_s'])<=1 for row in zones)):
            raise ValueError('Invalid spatial speed zones')
    if not isinstance(request['world'],list) or len(request['world'])>1024:
        raise ValueError('Bounded calibrated/observed world list required')
    names=set()
    for box in request['world']:
        if set(box)!={'name','pose','dims'} or not isinstance(box['name'],str) or box['name'] in names:
            raise ValueError('Unique approved obstacle fields required')
        names.add(box['name']);pose=np.asarray(box['pose'],float);dims=np.asarray(box['dims'],float)
        if (pose.shape!=(7,) or dims.shape!=(3,) or not np.isfinite(np.r_[pose,dims]).all()
                or np.any(dims<=0) or abs(np.linalg.norm(pose[3:])-1)>1e-5):
            raise ValueError('Invalid observed cuboid')
    payload=request['payload']
    if payload is not None:
        if set(payload)!={'tcp_to_center','dims','mass_kg','mass_source'}:
            raise ValueError('Payload requires measured attachment and commissioned mass bound')
        transform=np.asarray(payload['tcp_to_center'],float);dims=np.asarray(payload['dims'],float)
        if (transform.shape!=(4,4) or not np.isfinite(transform).all()
                or not np.array_equal(transform[3],[0,0,0,1]) or dims.shape!=(3,)
                or not np.isfinite(dims).all() or np.any(dims<=0)
                or not 0<float(payload['mass_kg'])<=20 or not payload['mass_source']):
            raise ValueError('Invalid measured payload contract')
        _rigid(transform[:3,:3])
    contact=request.get('support_contact');authority=request.get('policy_observation_receipt_sha256')
    if contact is None:
        if authority is not None:raise ValueError('Support receipt requires explicit contact intent')
    else:
        from .support_contact import _validate_contact, support_contact_bindings
        if payload is None:raise ValueError('Support contact requires the full attached payload')
        _validate_contact(contact,authority)
        supports=[row for row in request['world'] if row['name']==contact['support_name']]
        if len(supports)!=1:raise ValueError('Explicit support must occur once in original native world')
        bindings=support_contact_bindings(payload,supports[0])
        if any(contact[key]!=value for key,value in bindings.items()):
            raise ValueError('Support request geometry binding changed')


def _jsonable(value):
    if isinstance(value,np.ndarray):return value.tolist()
    if isinstance(value,dict):return {k:_jsonable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [_jsonable(v) for v in value]
    return value


class CuroboV2Client:
    def __init__(self, python=DEFAULT_PYTHON, output=None, robot_config=None,
                 startup_timeout_s=600., plan_timeout_s=30., runtime_verification='full',
                 cuda_visible_devices=None, planner_objective='legacy', **kwargs):
        if kwargs:raise ValueError('Unknown native planner configuration: '+str(list(kwargs)))
        if runtime_verification not in ('full','none'):raise ValueError('Unknown runtime verification mode')
        if planner_objective not in ('legacy','cycle_time'):raise ValueError('Unknown planner objective')
        if planner_objective!='legacy' and runtime_verification!='none':
            raise ValueError('Cycle-time planner objective requires runtime_verification=none')
        self.runtime_verification=runtime_verification
        self.planner_objective=planner_objective
        self.output=Path(output).resolve();self.output.mkdir(parents=True,exist_ok=True)
        if not 0<startup_timeout_s<=900 or not 0<plan_timeout_s<=120:
            raise ValueError('Finite bounded planner timeouts required')
        self.plan_timeout_s=float(plan_timeout_s);self._protocol_buffer=b''
        self.lock=threading.Lock();self.closed=False
        self.log=(self.output/'process.log').open('a')
        server=Path(__file__).with_name('server.py')
        args=[str(python),'-u',str(server),'--output',str(self.output)]
        if runtime_verification=='none':args+=['--runtime-verification','none']
        if planner_objective!='legacy':args+=['--planner-objective',planner_objective]
        if robot_config:args+=['--robot-config',str(robot_config)]
        env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1',
                 XDG_CACHE_HOME='@@CACHE_ROOT@@',
                 WARP_CACHE_PATH='@@CACHE_ROOT@@/warp-curobo',
                 TORCHINDUCTOR_CACHE_DIR='@@CACHE_ROOT@@/torchinductor-curobo')
        if cuda_visible_devices is not None:
            env['CUDA_VISIBLE_DEVICES'] = str(cuda_visible_devices)
        self.process=subprocess.Popen(args,stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,
                                      text=True,bufsize=1,env=env)
        try:self.ready=self._read(timeout_s=startup_timeout_s)
        except BaseException:
            self.close();raise
        if self.ready.get('status')!='ready':
            self.close();raise CuroboPlanningError('Native planner startup failed',self.ready)

    def _read(self, *, timeout_s):
        deadline=time.monotonic()+timeout_s
        while b'\n' not in self._protocol_buffer:
            remaining=deadline-time.monotonic()
            if remaining<=0 or not select.select([self.process.stdout],[],[],max(0,remaining))[0]:
                raise CuroboPlanningError('Native planner response deadline exceeded',
                                          {'timeout_seconds':timeout_s,'fallback_used':False})
            chunk=os.read(self.process.stdout.fileno(),65536)
            if not chunk:raise CuroboPlanningError('Native planner process closed; see '+str(self.output/'process.log'))
            self._protocol_buffer+=chunk
            if len(self._protocol_buffer)>2_000_000:raise CuroboPlanningError('Oversized native planner protocol response')
        line,self._protocol_buffer=self._protocol_buffer.split(b'\n',1)
        return json.loads(line)

    def prewarm(self):
        return dict(self.ready)

    def plan(self,start_q,goal,rotation,*,speed_limit_m_s,joint_velocity_fraction,
             linear=False,speed_zones=None,world=None,payload=None,start_qd=None,
             support_contact=None,policy_observation_receipt_sha256=None,
             orientation_path_weight=None,goal_q=None):
        request=_jsonable(dict(start_q=start_q,start_qd=np.zeros(6) if start_qd is None else start_qd,
                              goal=goal,rotation=rotation,speed_limit_m_s=speed_limit_m_s,
                              joint_velocity_fraction=joint_velocity_fraction,linear=linear,
                              speed_zones=speed_zones,world=[] if world is None else world,payload=payload,
                              support_contact=support_contact,
                              policy_observation_receipt_sha256=policy_observation_receipt_sha256))
        if orientation_path_weight is not None:
            request['orientation_path_weight']=float(orientation_path_weight)
        if goal_q is not None:
            request['goal_q']=_jsonable(goal_q)
        unchecked=getattr(self,'runtime_verification','full')=='none'
        if not unchecked:validate_request(request)
        with self.lock:
            if self.closed:raise CuroboPlanningError('Native planner is closed')
            self.process.stdin.write(json.dumps({'op':'plan','request':request})+'\n');self.process.stdin.flush()
            try:
                response=self._read(timeout_s=self.plan_timeout_s)
            except BaseException:
                # A timed-out response cannot be mistaken for the next request.
                # Stop only this owned process and fail closed without fallback.
                self.process.terminate()
                try:self.process.wait(timeout=2)
                except subprocess.TimeoutExpired:self.process.kill();self.process.wait()
                self.close()
                raise
        if response.get('status')!='success':
            raise CuroboPlanningError(response.get('error','Native plan failed'),response.get('evidence',response))
        path=Path(response['plan_file']).resolve()
        if not unchecked and (not path.is_relative_to(self.output) or hashlib.sha256(path.read_bytes()).hexdigest()!=response['plan_file_sha256']):
            raise CuroboPlanningError('Native planner result file binding changed')
        with np.load(path,allow_pickle=False) as archive:arrays={k:archive[k] for k in archive.files}
        if unchecked:packet=encode_packet_unchecked(arrays,start_q=start_q,plan_id=response['plan_id'])
        else:
            packet=encode_packet(arrays,start_q=start_q,plan_id=response['plan_id']);decode_packet(packet)
        return {**arrays,'goal':np.asarray(goal),'rotation':np.asarray(rotation),
                'start_position':np.asarray(response['start_position']),
                'motion_timing':response['motion_timing'],'curobo_evidence':response['evidence'],'packet':packet}

    def close(self):
        if getattr(self,'closed',False):return
        self.closed=True
        process=getattr(self,'process',None)
        if process and process.poll() is None:
            try:
                process.stdin.write('{"op":"close"}\n');process.stdin.flush();process.wait(timeout=10)
            except (BrokenPipeError,subprocess.TimeoutExpired):
                process.terminate()
                try:process.wait(timeout=5)
                except subprocess.TimeoutExpired:process.kill();process.wait()
        if getattr(self,'log',None):self.log.close()
