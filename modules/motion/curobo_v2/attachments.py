"""Pinned V2 attachment updates across IK, optimizer, metrics and graph stores."""
import hashlib
import math
import numpy as np


def native_rollouts(planner):
    result=[]
    for role,solver in [('ik',planner.ik_solver),('trajopt',planner.trajopt_solver)]:
        result.extend((role+f'/rollout_{i}',r) for i,r in enumerate(solver.core.get_all_rollout_instances()))
        result.extend((role+'/'+name,r) for name,r in solver.core.additional_metrics_rollouts.items())
    if planner.graph_planner is not None:
        result.extend((f'graph/rollout_{i}',r) for i,r in enumerate(planner.graph_planner.get_all_rollout_instances()))
    return result


class NativeAttachments:
    def __init__(self,planner,link):
        from curobo._src.collision.attachment_manager import AttachmentManager
        self.link=link;self.rollouts=native_rollouts(planner);self.stores={}
        for role,rollout in self.rollouts:
            kin=rollout.transition_model.robot_model
            params=kin.config.kinematics_config
            pointer=params.link_spheres.data_ptr()
            if pointer not in self.stores:
                self.stores[pointer]={'roles':[],'params':params,
                    'manager':AttachmentManager(kin,device_cfg=planner.config.device_cfg)}
            self.stores[pointer]['roles'].append(role)

    def detach(self):
        for store in self.stores.values():store['manager'].detach(self.link)

    def inertia(self,mass,com,inertia):
        """Explicitly update/verify every dynamics store, including metrics."""
        import torch

        mass = float(mass)
        com, inertia = torch.as_tensor(com), torch.as_tensor(inertia)
        if not math.isfinite(mass) or mass < 0:
            raise ValueError('Payload mass must be finite and nonnegative')
        if com.shape != (3,) or inertia.shape != (6,):
            raise ValueError('Payload COM/inertia shape must be3/6')
        if not torch.isfinite(com).all() or not torch.isfinite(inertia).all():
            raise ValueError('Payload COM/inertia must be finite')

        def raw(tensor):
            return np.ascontiguousarray(tensor.detach().cpu().numpy()).tobytes()

        rows = []
        for role, rollout in self.rollouts:
            for name in ('transition_model', 'metrics_transition_model'):
                transition = getattr(rollout, name, None)
                dynamics = getattr(transition, 'robot_dynamics', None)
                if dynamics is None:
                    raise ValueError('Native payload dynamics required: ' + role + '/' + name)
                params = dynamics.kinematics_config
                index = params.link_name_to_idx_map.get(self.link)
                if index is None:
                    raise ValueError('Native payload inertial link missing: ' + self.link)
                bounds = {key: getattr(params.joint_limits, key).clone() for key in
                          ('position', 'velocity', 'acceleration', 'jerk', 'effort')}
                expected_mass = params.link_masses_com.clone()
                expected_inertia = params.link_inertias.clone()
                local_com = com.to(device=expected_mass.device, dtype=expected_mass.dtype)
                local_inertia = inertia.to(device=expected_inertia.device, dtype=expected_inertia.dtype)
                expected_mass[index, :3] = local_com
                expected_mass[index, 3] = mass
                expected_inertia[index, :6] = local_inertia
                transition.update_link_inertial(self.link, mass, local_com, local_inertia)
                actual_mass_bytes = raw(params.link_masses_com)
                actual_inertia_bytes = raw(params.link_inertias)
                if (actual_mass_bytes != raw(expected_mass)
                        or actual_inertia_bytes != raw(expected_inertia)):
                    raise ValueError('Native payload inertial backing store mismatch: ' + role + '/' + name)
                if any(raw(value) != raw(getattr(params.joint_limits, key))
                       for key, value in bounds.items()):
                    raise ValueError('Native joint bounds changed during payload inertial update')
                rows.append({
                    'role': role + '/' + name, 'link': self.link, 'link_index': index,
                    'mass_com_pointer': params.link_masses_com.data_ptr(),
                    'inertia_pointer': params.link_inertias.data_ptr(),
                    'mass_com_sha256': hashlib.sha256(actual_mass_bytes).hexdigest(),
                    'inertia_sha256': hashlib.sha256(actual_inertia_bytes).hexdigest(),
                    'payload_mass_com': expected_mass[index].detach().cpu().tolist(),
                    'payload_inertia': expected_inertia[index, :6].detach().cpu().tolist(),
                    'unchanged_joint_limits': {key: value.detach().cpu().tolist() for key, value in bounds.items()},
                })
        if not rows:
            raise ValueError('No native payload inertial stores were verified')
        return {'passed': True, 'stores': rows,
                'unique_mass_com_stores': len({r['mass_com_pointer'] for r in rows}),
                'unique_inertia_stores': len({r['inertia_pointer'] for r in rows}),
                'scope': 'All native transition and metrics dynamics stores explicitly updated; full mass/COM and inertia tensors byte-checked, joint bounds unchanged. Includes zero-mass reset. No dynamic torque or PhysX parity claim.'}

    def attach(self,spheres,state):
        import torch
        rows=[]
        for store in self.stores.values():
            store['manager'].update(spheres,state,link_name=self.link)
            params=store['params'];idx=params.get_sphere_index_from_link_name(self.link)
            actual=params.link_spheres[0,idx,:]
            expected=torch.zeros_like(actual);expected[:,3]=-100.
            expected[:len(spheres)]=spheres
            if not torch.equal(actual,expected):raise ValueError('Native attachment backing store differs')
            raw=np.ascontiguousarray(actual.detach().cpu().numpy())
            rows.append({'roles':store['roles'],'slot_count':len(actual),'dtype':str(raw.dtype),
                         'loaded_spheres_sha256':hashlib.sha256(raw.tobytes()).hexdigest()})
        return {'unique_native_sphere_stores':len(rows),'stores':rows,
                'scope':'Actual native IK, TrajOpt, interpolated metrics and graph kinematics backing stores updated and byte-checked.'}
