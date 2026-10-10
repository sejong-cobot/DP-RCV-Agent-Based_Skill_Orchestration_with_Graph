"""Persistent selected six-cup inference service; model sees observed points only."""
import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

# Absolute script invocation from the policy must not depend on its cwd.
REPO=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(REPO))
from examples.isaac_warehouse.adaptive_suction.providers import (  # noqa: E402
    DEFAULT_TRAINING_RUN,
    approved_profile,
    sha,
    validate_profile_binding,
    validate_result,
    verify_training_profile,
)
from examples.isaac_warehouse.graspgen_infer import (  # noqa: E402
    resident_parameter_devices,
    serve,
    validate_request,
    write_artifacts,
)


class TrainedProviderRuntime:
    """Lazily load the approved pair once and preserve a private IPC channel."""

    def __init__(self,training_run,*,runtime_factory=None,validation_mode="checked"):
        self.validation_mode=validation_mode
        self.profile=approved_profile('finetuned_six_cup_v1')
        self.training_run=Path(training_run).resolve()
        self.binding=(verify_training_profile(self.profile,self.training_run,validation_mode='none')
                      if validation_mode == 'none' else verify_training_profile(self.profile,self.training_run))
        self.factory=runtime_factory
        self.runtime=None
        self.model_load_count=0
        self.ids=set()
        self.requests=0
        self.closed=False
        folder=Path(__file__).parent
        self.source_hashes={str(p):sha(p) for p in (Path(__file__),folder/'providers.py',
                            folder.parent/'graspgen_training/infer.py')}

    def _ensure_runtime(self):
        if self.closed:
            raise ValueError('Closed provider cannot load models')
        if self.runtime is None:
            if self.factory is None:
                from examples.isaac_warehouse.graspgen_training.infer import (
                    FineTunedGraspGenRuntime,
                )
                self.factory=FineTunedGraspGenRuntime
            options={'validation_mode':'none'} if self.validation_mode == 'none' else {}
            runtime=self.factory(self.training_run,device='cuda',variant='finetuned',**options)
            try:
                if self.validation_mode != 'none':
                    validate_profile_binding(self.profile,runtime.binding)
                    resident_parameter_devices({'generator':runtime.generator,
                                                'discriminator':runtime.discriminator},'cuda')
            except Exception:
                runtime.close()
                raise
            self.runtime=runtime
            self.model_load_count+=1

    def prewarm(self):
        """Load and attest the actual selected pair; never infer dummy points."""
        self._ensure_runtime()
        runtime=self.runtime
        devices=resident_parameter_devices({'generator':runtime.generator,
                                             'discriminator':runtime.discriminator},'cuda',
                                             validation_mode=self.validation_mode)
        forbidden=sorted(name for name in sys.modules if name.split('.')[0] in {'omni','isaacsim','pxr'})
        for path,expected in self.source_hashes.items():
            if self.validation_mode != 'none' and sha(path)!=expected:
                raise ValueError('Provider source changed during prewarm')
        metadata=dict(models_resident=True,worker_pid=os.getpid(),model_load_count=self.model_load_count,
            model_initial_load_seconds=runtime.load_seconds,inference_request_count=runtime.requests,
            resident_parameter_devices=devices,device=runtime.device,
            model_profile=self.profile['id'],profile_sha256=self.profile['profile_sha256'],
            tool_geometry_sha256=self.profile['tool_geometry_sha256'],
            contact_frame_convention=self.profile['contact_frame_convention'],
            gripper_name=self.profile['gripper_name'],single_cup=False,
            active_cup_mask=[True]*6,base_to_contact=np.eye(4).tolist(),
            training_binding=runtime.binding,model_provenance=runtime.provenance,
            forbidden_simulator_modules_present=forbidden,provider_source_sha256=self.source_hashes)
        metadata.update(validation_mode=self.validation_mode, validation_performed=self.validation_mode != 'none')
        if self.validation_mode != 'none':
            validate_result(self.profile,metadata)
        return metadata

    def infer(self,input_path,output_path,*,seed,num_grasps,num_points,request_id,
              validation_mode="checked"):
        validate_request(num_grasps,num_points,seed)
        if self.closed or not isinstance(request_id,str) or not request_id or request_id in self.ids:
            raise ValueError('Closed provider or missing/repeated request ID')
        self.ids.add(request_id)
        input_path,output_path=Path(input_path).resolve(),Path(output_path).resolve()
        if output_path.exists() or output_path.with_suffix('.json').exists():
            raise FileExistsError('Inference output already exists')
        input_hash=sha(input_path)
        with np.load(input_path,allow_pickle=False) as data:
            if data.files!=['points']:
                raise ValueError('Trained service accepts only observed points; no sensor/state fields')
            points=data['points'].copy()
        minimum = 1 if validation_mode == 'none' else 64
        if (points.dtype!=np.float32 or points.ndim!=2 or points.shape[1]!=3
                or len(points)<minimum or not np.isfinite(points).all()):
            raise ValueError('Expected at least64 finite float32 observed XYZ samples')
        already_resident = self.runtime is not None
        self._ensure_runtime()
        arrays,metadata=self.runtime.infer_points(points,seed=seed,num_grasps=num_grasps,num_points=num_points)
        if already_resident:
            metadata.update(load_seconds=0.0,model_reused=True)
        if validation_mode != 'none' and sha(input_path)!=input_hash:
            raise ValueError('Model input changed during inference')
        for path,expected in self.source_hashes.items():
            if validation_mode != 'none' and sha(path)!=expected:
                raise ValueError('Provider source changed during execution')
        metadata.update(model_profile=self.profile['id'],profile_sha256=self.profile['profile_sha256'],
            tool_geometry_sha256=self.profile['tool_geometry_sha256'],active_cup_mask=[True]*6,
            profile=self.profile,provider_source_sha256=self.source_hashes,
            request_id=request_id,input_sha256=input_hash,model_input_file=str(input_path),
            model_points_array_sha256=hashlib.sha256(np.ascontiguousarray(points).tobytes()).hexdigest(),
            score_min=float(arrays['scores'].min()),score_max=float(arrays['scores'].max()),
            weights_hashes={mode:value['sha256'] for mode,value in self.binding['weights'].items()},
            config_sha256=self.binding['config_sha256'],weights_verified_sha256=self.validation_mode != 'none',
            execution_mode='persistent_worker',worker_request_index=self.requests,worker_pid=os.getpid())
        metadata.update(validation_mode=validation_mode, validation_performed=validation_mode != 'none')
        if validation_mode != 'none':
            validate_result(self.profile,metadata)
        write_artifacts(output_path,arrays,metadata)
        self.requests+=1
        return metadata

    def close(self):
        self.closed=True
        if self.runtime is not None:
            self.runtime.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--serve',action='store_true',required=True)
    parser.add_argument('--response-fd',type=int,required=True)
    parser.add_argument('--training-run',type=Path,default=DEFAULT_TRAINING_RUN)
    parser.add_argument('--validation-mode',choices=['checked','none'],default='checked')
    args=parser.parse_args()
    os.environ.setdefault('HF_HOME','@@CACHE_ROOT@@/huggingface-graspgen')
    os.environ.setdefault('TORCH_HOME','@@CACHE_ROOT@@/torch')
    os.environ.setdefault('XDG_CACHE_HOME','@@CACHE_ROOT@@')
    import torch
    torch.set_num_threads(4)
    runtime=TrainedProviderRuntime(args.training_run,validation_mode=args.validation_mode)
    try:
        serve(runtime,args.response_fd)
    finally:
        runtime.close()


if __name__=='__main__':
    main()
