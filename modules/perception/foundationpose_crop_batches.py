"""Bound native FoundationPose crop preparation without splitting inference.

The pinned score crop helper reconstructs each observed crop at full camera
resolution before projecting XYZ back into the crop. Only this preparation is
partitioned: all poses and crops still reach the original model together.
"""
import copy
import functools
import importlib
import inspect


def _wrap_crop(original, batch_size):
    signature = inspect.signature(original)
    # Native refiner crops carry one shared K; score crops carry a K per pose.
    # The explicit xyz_map input distinguishes the two pinned helper contracts,
    # including the otherwise ambiguous case of single-pose microbatches.
    refiner_intrinsics = 'xyz_map' in signature.parameters
    stats = dict(helper_calls=0, native_crop_calls=0, pose_count=0,
                 maximum_native_batch=0, last_chunk_sizes=[])

    @functools.wraps(original)
    def bounded(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        poses = bound.arguments['ob_in_cams']
        count = len(poses)
        stats['helper_calls'] += 1
        stats['pose_count'] += count
        stats['last_chunk_sizes'] = []

        def call(size, call_args, call_kwargs):
            stats['native_crop_calls'] += 1
            stats['maximum_native_batch'] = max(stats['maximum_native_batch'], size)
            stats['last_chunk_sizes'].append(size)
            return original(*call_args, **call_kwargs)

        if count <= batch_size:
            return call(count, args, kwargs)

        chunks = []
        for start in range(0, count, batch_size):
            bound.arguments['ob_in_cams'] = poses[start:start + batch_size]
            chunks.append(call(len(bound.arguments['ob_in_cams']), bound.args, bound.kwargs))

        import torch

        merged = copy.copy(chunks[0])
        for name, value in vars(chunks[0]).items():
            if value is None:
                continue
            if name == 'Ks' and (refiner_intrinsics or value.shape[0] != batch_size):
                # This is a shared matrix, not an extra pose to concatenate.
                continue
            setattr(merged, name, torch.cat([getattr(chunk, name) for chunk in chunks], dim=0))
        return merged

    bounded._foundationpose_crop_batch_size = batch_size
    bounded._foundationpose_crop_batch_receipt = stats
    return bounded


def install_crop_batching(*, batch_size=32, modules=None):
    """Install once in this process and return passive, live JSON-safe counters.

    Models, candidate count/order, register/refinement calls, scoring attention,
    data precision, native exceptions and observation policy remain unchanged.
    No memory probe, conditional retry, pose filtering or disk patch is used.
    """
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError('FoundationPose crop batch size must be a positive integer')
    if modules is None:
        modules = {
            'refiner': importlib.import_module('learning.training.predict_pose_refine'),
            'scorer': importlib.import_module('learning.training.predict_score'),
        }
    receipt = dict(policy='fixed_native_crop_microbatches', batch_size=batch_size,
                   model_forward_batch_unchanged=True, candidate_order_unchanged=True,
                   observation_retry=False, helpers={})
    for name, module in modules.items():
        function = module.make_crop_data_batch
        installed = getattr(function, '_foundationpose_crop_batch_size', None)
        if installed is None:
            function = _wrap_crop(function, batch_size)
            module.make_crop_data_batch = function
        elif installed != batch_size:
            raise ValueError('FoundationPose crop batching is already configured differently')
        receipt['helpers'][name] = function._foundationpose_crop_batch_receipt
    return receipt
