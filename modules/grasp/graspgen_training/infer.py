"""Isolated points-only inference for a validation-selected six-cup model pair.

This does not modify the production GaP model selection. Input is exactly one
NPZ array named points (observed metric XYZ); outputs retain that input frame.
No object labels, simulator poses or fabricated/CAD points are accepted.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from examples.isaac_warehouse.graspgen_infer import validate_request, write_artifacts

from .model import GRIPPER_NAME, build_model, prepare_points, sha256
from .train import seed_everything, validate_evaluation_binding


def load_points_input(path):
    with np.load(path,allow_pickle=False) as payload:
        if set(payload.files)!={"points"}:
            raise ValueError("trained inference accepts only the observed points array")
        points=np.asarray(payload["points"],dtype=np.float32)
    return points


def selected_training_run(training_run,*,validation_mode="checked"):
    if validation_mode == 'none':
        from examples.isaac_warehouse.adaptive_suction.providers import read_training_binding
        return read_training_binding(training_run)
    folder=Path(training_run).resolve()
    protocol=json.loads((folder/"protocol.json").read_text())
    settings=protocol["evaluation_settings"]
    args=SimpleNamespace(output=folder,vendor=Path(protocol["arguments"]["vendor"]),
                         config=Path(protocol["arguments"]["config"]),**settings)
    completed=validate_evaluation_binding(args)
    return {"training_run":str(folder),"vendor":str(args.vendor),"config":str(args.config),
            "config_sha256":protocol["official_config_sha256"],
            "protocol_sha256":sha256(folder/"protocol.json"),
            "training_complete_sha256":sha256(folder/"training_complete.json"),
            "weights":{row["mode"]:{"path":row["checkpoint"],"sha256":row["checkpoint_sha256"]}
                       for row in completed["models"]}}


def validate_loaded_provenance(binding,loaded):
    for mode in ("generator","discriminator"):
        if (loaded[mode]["loaded_sha256"]!=binding["weights"][mode]["sha256"]
                or loaded[mode]["official_config_sha256"]!=binding["config_sha256"]):
            raise ValueError(f"actually loaded {mode} checkpoint/config differs from selected binding")


class FineTunedGraspGenRuntime:
    """Load the selected generator/discriminator once; serve observed point sets."""

    def __init__(self,training_run,*,device="cuda",variant="finetuned",validation_mode="checked"):
        self.validation_mode=validation_mode
        if device not in {"cuda","cpu"}:
            raise ValueError("device must be cuda/cpu")
        if variant not in {"pretrained","finetuned"}:
            raise ValueError("variant must be pretrained/finetuned")
        self.binding=(selected_training_run(training_run,validation_mode='none')
                      if validation_mode == 'none' else selected_training_run(training_run))
        self.device=device
        self.variant=variant
        started=time.perf_counter()
        options={'validation_mode':'none'} if validation_mode == 'none' else {}
        self.generator,self.cfg,gen_provenance=build_model("generator",
            vendor=self.binding["vendor"],config=self.binding["config"],device=device,
            checkpoint=self.binding["weights"]["generator"]["path"] if variant=="finetuned" else None, **options)
        self.discriminator,_,dis_provenance=build_model("discriminator",
            vendor=self.binding["vendor"],config=self.binding["config"],device=device,
            checkpoint=self.binding["weights"]["discriminator"]["path"] if variant=="finetuned" else None, **options)
        self.generator.eval()
        self.discriminator.eval()
        loaded={"generator":gen_provenance,"discriminator":dis_provenance}
        expected=self.binding if variant=="finetuned" else {**self.binding,"weights":{
            mode:{"sha256":value["official_initial_sha256"]} for mode,value in loaded.items()}}
        if validation_mode != 'none':
            validate_loaded_provenance(expected,loaded)
        if validation_mode != 'none' and selected_training_run(training_run)!=self.binding:
            raise ValueError("selected training run changed while loading models")
        self.load_seconds=time.perf_counter()-started
        self.requests=0
        self.closed=False
        self.provenance={"generator":gen_provenance,"discriminator":dis_provenance}

    @torch.inference_mode()
    def infer_points(self,points,*,seed=0,num_grasps=512,num_points=2048):
        validate_request(num_grasps,num_points,seed)
        if self.closed:
            raise RuntimeError("trained inference runtime has been closed")
        points=np.asarray(points,dtype=np.float32)
        prepared=prepare_points(points,seed=seed,num_points=num_points,
            kappa=self.cfg.diffusion.kappa,grid=self.cfg.diffusion.ptv3.grid_size,
            validation_mode=self.validation_mode)
        centered=torch.as_tensor(prepared["points"],device=self.device)
        selected=prepared["point_indices"]
        # Match exact device voxel arithmetic; retain actual input indices.
        while True:
            scaled=centered*self.cfg.diffusion.kappa
            cells=torch.div(scaled-scaled.min(0).values,self.cfg.diffusion.ptv3.grid_size,
                            rounding_mode="trunc").long().cpu().numpy()
            _,keep=np.unique(cells,axis=0,return_index=True)
            if len(keep)==len(centered):
                break
            centered=centered[torch.as_tensor(keep,device=self.device)]
            selected=selected[keep]
        if self.validation_mode != 'none' and len(centered)<64:
            raise ValueError("too few unique observed voxels on inference device")
        seed_everything(seed)
        self.generator.num_grasps_per_object=num_grasps
        if self.device=="cuda":
            torch.cuda.synchronize()
        started=time.perf_counter()
        generated,_,_=self.generator.infer({"points":centered[None]})
        scored,_,_=self.discriminator({"points":centered[None],"grasps":generated["grasps_pred"]})
        if self.device=="cuda":
            torch.cuda.synchronize()
        inference_seconds=time.perf_counter()-started
        poses=generated["grasps_pred"][0].cpu().numpy().copy()
        poses[:,:3,3]+=prepared["center"]
        poses[:,3,3]=1.
        scores=scored["grasp_confidence"][0,:,0].cpu().numpy().copy()
        if self.validation_mode != 'none' and (not np.isfinite(poses).all() or not np.isfinite(scores).all()):
            raise RuntimeError("trained GraspGen returned nonfinite poses/scores")
        forbidden=sorted(name for name in sys.modules if name.split(".")[0] in {"omni","isaacsim","pxr"})
        if self.validation_mode != 'none' and forbidden:
            raise RuntimeError(f"simulator modules present in isolated model process: {forbidden}")
        metadata={"backend":("official GraspGen architecture, validation-selected six-cup training-run weights"
                             if self.variant=="finetuned" else "official pretrained single-cup GraspGen weights"),
            "variant":self.variant,
            "gripper_name":GRIPPER_NAME if self.variant=="finetuned" else "single_suction_cup_30mm",
            "single_cup":self.variant=="pretrained",
            "auxiliary_tool_calibration":GRIPPER_NAME,
            "contact_frame_convention":"seal_origin_z_outward",
            "base_to_contact":np.eye(4).tolist(),"training_binding":self.binding,
            "model_provenance":self.provenance,"seed":seed,"num_grasps":len(poses),
            "input_point_count":len(points),"used_point_count":len(selected),
            "input_frame":"caller-provided metric frame; unchanged by output",
            "points_source":"observed input rows only; no mesh completion or simulator state",
            "score_semantics":"uncalibrated learned rank score for analytic six-cup geometry; not physical success probability",
            "postprocessing":"none; no plane projection, geometric candidate rejection or IK",
            "device":self.device,"torch":torch.__version__,
            "inference_seconds":inference_seconds,"model_initial_load_seconds":self.load_seconds,
            "load_seconds":self.load_seconds if self.requests==0 else 0.,
            "model_reused":self.requests>0,"model_load_count":1,"worker_pid":os.getpid(),
            "forbidden_simulator_modules_present":forbidden,"adapter_sha256":sha256(__file__),
            "validation_mode":self.validation_mode,"validation_performed":self.validation_mode != 'none'}
        self.requests+=1
        return {"poses":poses,"contact_poses":poses,"scores":scores,
                "points_used":points[selected],"selected_input_indices":selected},metadata

    def infer(self,input_path,output_path,*,seed=0,num_grasps=512,num_points=2048):
        input_path,output_path=Path(input_path),Path(output_path)
        if output_path.exists() or output_path.with_suffix('.json').exists():
            raise FileExistsError("inference output already exists; use a fresh path")
        digest=sha256(input_path)
        arrays,metadata=self.infer_points(load_points_input(input_path),seed=seed,
                                         num_grasps=num_grasps,num_points=num_points)
        if self.validation_mode != 'none' and sha256(input_path)!=digest:
            raise ValueError("input changed during inference")
        metadata["input_sha256"]=digest
        write_artifacts(output_path,arrays,metadata)
        return metadata

    def close(self):
        if not self.closed:
            self.generator=None
            self.discriminator=None
            self.closed=True
            if self.device=="cuda":
                torch.cuda.empty_cache()

    def __enter__(self):
        return self

    def __exit__(self,*_):
        self.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--training-run',type=Path,required=True)
    parser.add_argument('--num-grasps',type=int,default=512)
    parser.add_argument('--num-points',type=int,default=2048)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    parser.add_argument('--variant',choices=['pretrained','finetuned'],default='finetuned')
    args=parser.parse_args()
    validate_request(args.num_grasps,args.num_points,args.seed)
    # Reject wrong input before allocating/loading the neural networks.
    prepare_points(load_points_input(args.input),seed=args.seed,num_points=args.num_points,kappa=3.764,grid=.01)
    with FineTunedGraspGenRuntime(args.training_run,device=args.device,variant=args.variant) as runtime:
        report=runtime.infer(args.input,args.output,seed=args.seed,
                             num_grasps=args.num_grasps,num_points=args.num_points)
    print(json.dumps({"output":str(args.output),"num_grasps":report['num_grasps'],
                      "inference_seconds":report['inference_seconds']}))


if __name__=='__main__':
    main()
