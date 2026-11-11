import copy
import importlib
import os
from pathlib import Path
import sys
import unittest
import tempfile
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'modules/motion'))
from curobo_v2.timing_options import timing_options, scaled_request
from curobo_v2.unchecked import LeanNativePlanner


class TimingTests(unittest.TestCase):
    def test_legacy_default(self):
        self.assertEqual(timing_options({}), ('legacy', 10.))

    def test_invalid_settings(self):
        for value in ('nan', 'inf', '0', '-1'):
            with self.assertRaises(ValueError):
                timing_options({'GAP_MOTION_SPEED_FACTOR':value})

    def test_caps_and_input_preserved(self):
        r=dict(speed_limit_m_s=.24, joint_velocity_fraction=.3,
               speed_zones=[dict(end_fraction=.9,speed_m_s=.12),dict(end_fraction=1.,speed_m_s=.01)],
               payload={'mass':3}, start_qd=[.1]*6)
        before=copy.deepcopy(r);s=scaled_request(r,10)
        self.assertEqual(r,before)
        self.assertEqual(s['speed_limit_m_s'],1.)
        self.assertEqual(s['joint_velocity_fraction'],1.)
        self.assertEqual(s['speed_zones'][1]['speed_m_s'],.1)
        self.assertEqual(s['payload'],r['payload'])
        self.assertEqual(s['start_qd'],r['start_qd'])

    def test_legacy_uses_original_once(self):
        from types import SimpleNamespace
        calls=[]
        fake=SimpleNamespace(_plan_once=lambda req: calls.append(req) or 'legacy')
        with patch.dict(os.environ, {'GAP_MOTION_TIMING':'legacy'}):
            self.assertEqual(LeanNativePlanner.plan(fake, {'payload':None}), 'legacy')
        self.assertEqual(len(calls),1)

    def test_local_clock_accepts_explicit_controls_without_global_mutation(self):
        from curobo_v2 import zone_retime as z
        knots=np.zeros((4,6));start=np.zeros(6);end=np.ones(6)*.01
        controls=z.controls(knots,start,end)
        original=z.controls
        cells=z._spatial_cells(knots,start,end,4,controls)
        self.assertGreater(len(cells),0)
        self.assertIs(z.controls,original)

    def test_retries_are_bounded_and_reserve_restored(self):
        from types import SimpleNamespace
        calls=[]
        def reject(*args, **kwargs):
            calls.append(kwargs)
            raise ValueError('scene_collision')
        with tempfile.TemporaryDirectory() as temp:
            fake=SimpleNamespace(_plan_once=reject,native_timing=SimpleNamespace(),output=Path(temp))
            request=dict(payload={}, speed_limit_m_s=.1,joint_velocity_fraction=.2,speed_zones=None)
            with patch.dict(os.environ, {'GAP_MOTION_TIMING':'optimized','GAP_MOTION_SPEED_FACTOR':'10'}):
                with self.assertRaisesRegex(RuntimeError,'No validated timing'):
                    LeanNativePlanner.plan(fake,request)
            self.assertEqual(len(calls),12)
            self.assertFalse(hasattr(fake.native_timing,'requested_factor'))

    def test_shorter_candidate_must_pass_checks(self):
        from types import SimpleNamespace
        from curobo_v2 import direct_timing as d
        native={'positions':np.zeros((20,6))}
        shorter={'positions':np.zeros((5,6))}
        raw=SimpleNamespace(knot=SimpleNamespace(detach=lambda:None))
        # Mock GPU-independent candidate boundary; retain real selection logic.
        raw.knot=SimpleNamespace(detach=lambda:SimpleNamespace(cpu=lambda:SimpleNamespace(numpy=lambda:np.zeros((4,6)))))
        raw.knot_dt=np.array([.1])
        def checked(planner,request,data):
            return {'passed':data is native},np.zeros((len(data['positions']),6))
        with tempfile.TemporaryDirectory() as temp:
            planner=SimpleNamespace(kin=None,sequence=1,output=Path(temp))
            with patch.object(d,'sampled_check',side_effect=checked),patch.object(d,'candidate',return_value={'data':shorter}):
                # numpy scalar has item(), matching the tensor interface used here.
                result=d.select_timing(planner,{},raw,np.zeros(6),np.zeros(6),.1,24,native)
            self.assertIs(result['data'],native)
            self.assertEqual(result['receipt']['selected'],'native_direct')

    def test_torque_rejection_blocks_candidate(self):
        from types import SimpleNamespace
        from curobo_v2 import direct_timing as d
        data={key:np.zeros((2,6)) for key in ('positions','velocities','accelerations','jerks')}
        poses=np.repeat(np.eye(4)[None],2,axis=0)
        kin=SimpleNamespace(velocity=np.ones(6),lower=-np.ones(6),upper=np.ones(6))
        request=dict(goal=[0,0,0],speed_limit_m_s=.1,speed_zones=None,joint_velocity_fraction=1,start_qd=[0]*6)
        with patch.object(d,'_fk_jacobian_batch',return_value=(poses,np.zeros((2,3,6)),None)),patch.object(d,'torque_check',return_value=({'passed':False},np.zeros((2,6)))):
            checked,_=d.sampled_check(SimpleNamespace(kin=kin),request,data)
        self.assertFalse(checked['passed'])
        self.assertFalse(checked['checks']['torque'])

    def test_nonfinite_candidate_rejected_before_dynamics(self):
        from curobo_v2.direct_timing import sampled_check
        data={key:np.zeros((2,6)) for key in ('positions','velocities','accelerations','jerks')}
        data['jerks'][0,0]=np.nan
        with self.assertRaisesRegex(ValueError,'finite'):
            sampled_check(None,{},data)


if __name__=='__main__':unittest.main()
