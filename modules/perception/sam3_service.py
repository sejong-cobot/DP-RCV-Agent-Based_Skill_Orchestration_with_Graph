"""One persistent SAM3 process, with original-resolution image evidence.

The worker uses a separate pinned Python environment. No torch import occurs in
the policy process, whose FoundationPose upstream changes torch global defaults.
Each response is one actual image/text inference; prediction is never a mask.
"""
import argparse
import contextlib
import hashlib
import json
import os
import select
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

import numpy as np

SOURCE_COMMIT = '0570b3a5be9c4e694f23d85232fb55f4a6f1f7fc'
CHECKPOINT_REVISION = '3c879f39826c281e95690f02c7821c4de09afae7'
CHECKPOINT_SHA256 = '9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e'


def validate_residency(ready, worker_pid):
    if (ready['worker_pid'] != worker_pid or not ready['models_resident']
            or ready['source_commit'] != SOURCE_COMMIT
            or ready['checkpoint_sha256'] != CHECKPOINT_SHA256
            or ready['model_load_count'] != 1 or not ready['resident_parameter_devices']
            or any(not str(d).startswith('cuda') for d in ready['resident_parameter_devices'])):
        raise RuntimeError('SAM3 prewarm CUDA/model identity was not established')


def array_hash(value):
    value = np.ascontiguousarray(value)
    return hashlib.sha256(memoryview(value).cast('B') if value.size else b'').hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def normalize_output(output, image_shape, *, validation_mode="checked"):
    """Validate the official API and retain instance order, including empties."""
    def numpy(value):
        if hasattr(value, 'detach'):
            value = value.detach()
            if value.is_floating_point():
                value = value.float()
            return value.cpu().numpy()
        return np.asarray(value)
    boxes, scores, masks = (numpy(output[key]) for key in ('boxes', 'scores', 'masks'))
    h, w = image_shape
    count = len(boxes)
    if validation_mode != 'none' and (boxes.shape != (count, 4) or scores.shape != (count,)
            or masks.shape != (count, 1, h, w)):
        raise ValueError('SAM3 instance count or original image resolution differs')
    if validation_mode != 'none' and (not np.isfinite(boxes).all() or not np.isfinite(scores).all()
            or np.any((scores < 0) | (scores > 1))
            or not np.isin(masks, (False, True)).all()
            or np.any(boxes[:, 2:] < boxes[:, :2])):
        raise ValueError('SAM3 returned invalid boxes, scores, or binary masks')
    return dict(boxes=boxes.astype(np.float32), scores=scores.astype(np.float32),
                masks=masks[:, 0].astype(np.uint8) * 255)


class Sam3Service:
    def __init__(self, output, *, python, repo, checkpoint, confidence_threshold=.5, timeout_s=180.,
                 validation_mode="checked"):
        self.validation_mode = validation_mode
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        # Resolving the executable symlink bypasses its virtual environment.
        self.python = str(Path(python).absolute())
        self.repo, self.checkpoint = (str(Path(p).resolve()) for p in (repo, checkpoint))
        if not 0 < confidence_threshold < 1:
            raise ValueError('SAM3 confidence threshold must be between zero and one')
        self.confidence_threshold, self.timeout_s = float(confidence_threshold), float(timeout_s)
        self.process = None
        self.ready = None
        self._log = None
        self._index = 1 + max((int(p.stem.split('_')[0]) for p in self.output.glob('*_input.npz')), default=-1)
        self._lock = threading.RLock()
        self._closed = False

    def _reply(self):
        if not select.select([self.process.stdout], [], [], self.timeout_s)[0]:
            raise TimeoutError('SAM3 worker response timed out')
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError('SAM3 worker exited; see ' + str(self.output/'worker.log'))
        reply = json.loads(line)
        if not reply.get('ok'):
            raise RuntimeError('SAM3 worker rejected request: ' + reply.get('error', 'unknown'))
        return reply

    def prewarm(self):
        with self._lock:
            if self._closed:
                raise RuntimeError('SAM3 service is closed; create an explicit new model session')
            if self.process is None:
                self._log = (self.output/'worker.log').open('a')
                env = os.environ.copy()
                env.pop('PYTHONPATH', None)
                env['PYTHONNOUSERSITE'] = '1'
                env['PYTHONUNBUFFERED'] = '1'
                command = [self.python, str(Path(__file__).resolve()), '--worker', '--repo', self.repo,
                           '--checkpoint', self.checkpoint, '--threshold', str(self.confidence_threshold)]
                if self.validation_mode == 'none':
                    command += ['--validation-mode', 'none']
                try:
                    self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                    stderr=self._log, text=True, bufsize=1, env=env)
                    self.ready = self._reply()['ready']
                    if self.validation_mode != 'none':
                        validate_residency(self.ready, self.process.pid)
                    startup = self.output/'startup.json'
                    if startup.exists():
                        startup = self.output/f'startup_{self.process.pid}.json'
                    startup.write_text(json.dumps(self.ready, indent=2)+'\n')
                except Exception:
                    self.close()
                    raise
            if self.process.poll() is not None:
                raise RuntimeError('SAM3 resident worker is no longer running')
            return dict(self.ready)

    def segment_text(self, *, image, prompt, validation_mode="checked"):
        if (not isinstance(image, np.ndarray) or image.dtype != np.uint8
                or image.ndim != 3 or image.shape[2] != 3 or not isinstance(prompt, str) or not prompt.strip()):
            raise ValueError('SAM3 requires uint8 RGB and a nonempty text prompt')
        with self._lock:
            ready = self.prewarm()
            index = self._index
            self._index += 1
            input_path, output_path = (self.output/f'{index:06d}_{kind}.npz' for kind in ('input', 'output'))
            np.savez(input_path, rgb=image)
            request = dict(op='infer', index=index, input=str(input_path.resolve()),
                           output=str(output_path.resolve()), prompt=prompt)
            if validation_mode == 'none':
                request['validation_mode'] = 'none'
            started = time.time()
            try:
                self.process.stdin.write(json.dumps(request)+'\n')
                self.process.stdin.flush()
                receipt = self._reply()['receipt']
            except Exception:
                # A timed-out or interrupted protocol must not deliver its old
                # result as the next request, nor silently reload the model.
                self.close()
                raise
            if validation_mode != 'none' and (receipt['worker_pid'] != ready['worker_pid'] or receipt['model_cache_id'] != ready['model_cache_id']
                    or receipt['inference_index'] != index or receipt['input_rgb_sha256'] != array_hash(image)
                    or receipt['model_load_count'] != 1):
                raise RuntimeError('SAM3 inference identity differs from the request or resident model')
            with np.load(output_path, allow_pickle=False) as archive:
                result = {key: archive[key].copy() for key in ('boxes', 'masks', 'scores')}
            if validation_mode != 'none' and any(array_hash(value) != receipt['output_hashes'][key] for key, value in result.items()):
                raise RuntimeError('SAM3 output evidence hash differs')
            receipt.update(input_file=input_path.name, output_file=output_path.name,
                           rpc_started_wall_time_s=started, rpc_finished_wall_time_s=time.time())
            with (self.output/'inference.jsonl').open('a') as stream:
                stream.write(json.dumps(receipt, allow_nan=False)+'\n')
            return {**result, 'receipt': receipt}

    def close(self):
        with self._lock:
            self._closed = True
            if self.process is not None:
                if self.process.poll() is None:
                    try:
                        self.process.stdin.write('{"op":"close"}\n')
                        self.process.stdin.flush()
                        self.process.wait(timeout=10)
                    except (BrokenPipeError, subprocess.TimeoutExpired):
                        self.process.terminate()
                        try:
                            self.process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            self.process.kill()
                            self.process.wait()
                self.process.stdin.close()
                self.process.stdout.close()
                self.process = None
            if self._log is not None:
                self._log.close()
                self._log = None


def serve(args):
    validation_mode = getattr(args, 'validation_mode', 'checked')
    protocol = sys.stdout
    def send(payload):
        protocol.write(json.dumps(payload, allow_nan=False)+'\n')
        protocol.flush()
    with contextlib.redirect_stdout(sys.stderr):
        try:
            import torch
            from PIL import Image
            sys.path.insert(0, str(Path(args.repo).resolve()))
            from sam3.model.sam3_image_processor import Sam3Processor
            from sam3.model_builder import build_sam3_image_model
            commit = subprocess.check_output(['git', '-C', args.repo, 'rev-parse', 'HEAD'], text=True).strip()
            if validation_mode != 'none' and commit != SOURCE_COMMIT:
                raise ValueError('SAM3 source differs from the commissioned pin')
            started = time.perf_counter()
            checkpoint_hash = file_hash(args.checkpoint)
            if validation_mode != 'none' and checkpoint_hash != CHECKPOINT_SHA256:
                raise ValueError('SAM3 checkpoint differs from the commissioned pin')
            model = build_sam3_image_model(checkpoint_path=args.checkpoint, load_from_HF=False,
                                           device='cuda', eval_mode=True)
            processor = Sam3Processor(model, confidence_threshold=args.threshold, device='cuda')
            devices = sorted({str(p.device) for p in (*model.parameters(), *model.buffers())})
            if validation_mode != 'none' and (not devices or any(not d.startswith('cuda') for d in devices)):
                raise RuntimeError('SAM3 parameters and buffers must be resident on CUDA')
            torch.cuda.synchronize()
            ready = dict(worker_pid=os.getpid(), models_resident=True, model_load_count=1,
                         model_cache_id=id(model), processor_cache_id=id(processor),
                         resident_parameter_devices=devices, source_commit=commit,
                         checkpoint_revision=CHECKPOINT_REVISION if validation_mode != 'none' else None,
                         checkpoint_sha256=checkpoint_hash,
                         tokenizer_sha256=file_hash(Path(args.repo)/'sam3/assets/bpe_simple_vocab_16e6.txt.gz'),
                         torch_version=torch.__version__, cuda_version=torch.version.cuda,
                         numpy_version=np.__version__, confidence_threshold=args.threshold,
                         model_initial_load_seconds=time.perf_counter()-started,
                         validation_mode=validation_mode, validation_performed=validation_mode != 'none')
            send(dict(ok=True, ready=ready))
        except Exception as exc:
            traceback.print_exc()
            send(dict(ok=False, error=str(exc)))
            return
        for line in sys.stdin:
            request = json.loads(line)
            if request.get('op') == 'close':
                return
            try:
                if request.get('op') != 'infer':
                    raise ValueError('Unknown SAM3 request')
                with np.load(request['input'], allow_pickle=False) as archive:
                    rgb = archive['rgb'].copy()
                started_wall = time.time()
                torch.cuda.synchronize()
                started = time.perf_counter()
                with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                    state = processor.set_image(Image.fromarray(rgb))
                    raw = processor.set_text_prompt(prompt=request['prompt'], state=state)
                torch.cuda.synchronize()
                elapsed = time.perf_counter()-started
                validation_mode = request.get('validation_mode', 'checked')
                result = normalize_output(raw, rgb.shape[:2], validation_mode=validation_mode)
                receipt = dict(backend='sam3.segment_text', inference_index=request['index'],
                               worker_pid=os.getpid(), model_cache_id=id(model), model_load_count=1,
                               model_reused=True, source_commit=commit,
                               checkpoint_sha256=ready['checkpoint_sha256'], prompt=request['prompt'],
                               confidence_threshold=args.threshold, input_rgb_sha256=array_hash(rgb),
                               input_shape=list(rgb.shape), instance_count=len(result['boxes']),
                               mask_pixels=[int(np.count_nonzero(mask)) for mask in result['masks']],
                               output_hashes={key: array_hash(value) for key, value in result.items()},
                               inference_seconds=elapsed, started_wall_time_s=started_wall,
                               finished_wall_time_s=time.time(), precision='autocast_bfloat16',
                               output_semantics='joint_text_conditioned_boxes_and_original_resolution_binary_masks')
                receipt.update(validation_mode=validation_mode,
                               validation_performed=validation_mode != 'none')
                np.savez(request['output'], **result)
                send(dict(ok=True, receipt=receipt))
            except Exception as exc:
                traceback.print_exc()
                send(dict(ok=False, error=str(exc)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true', required=True)
    parser.add_argument('--repo', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--threshold', type=float, default=.5)
    parser.add_argument('--validation-mode', choices=['checked', 'none'], default='checked')
    serve(parser.parse_args())
