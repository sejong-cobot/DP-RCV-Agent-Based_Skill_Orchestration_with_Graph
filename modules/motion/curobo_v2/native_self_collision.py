"""Build the native ordered collision-pair table without Python scalar loops."""
from contextlib import contextmanager
from time import perf_counter


@contextmanager
def native_self_collision_builder(receipt=None, *, native_type=None):
    """Temporarily replace only native table construction, retaining every pair.

    cuRobo's original constructor scans the CPU matrix in row-major order and
    selects upper-triangular entries unequal to negative infinity. ``nonzero``
    produces the same ordered indices; radii, padding, ignores and CUDA collision
    evaluation remain native. Restore the descriptor even if setup fails.
    """
    import torch

    if native_type is None:
        from curobo._src.robot.types.self_collision_params import SelfCollisionKinematicsCfg
        native_type = SelfCollisionKinematicsCfg
    name = 'create_from_sphere_pair_distances'
    previous = native_type.__dict__[name]
    original = getattr(native_type, name)

    def create(distances, padding):
        # Delegate validation and uncommon input types to the native function.
        if (not isinstance(distances, torch.Tensor) or not isinstance(padding, torch.Tensor)
                or padding.ndim != 1 or distances.shape != (padding.shape[0], padding.shape[0])
                or distances.layout != torch.strided or distances.dtype not in (torch.float32, torch.float64)
                or not 2 <= padding.shape[0] <= 32768):
            return original(distances, padding)
        started = perf_counter()
        mask = distances.detach().cpu().ne(-torch.inf)
        if not bool(mask[:-1].any()):
            # Preserve the native zero-denominator/error behavior for this case.
            return original(distances, padding)
        mask.triu_(diagonal=1)
        pairs = mask.nonzero(as_tuple=False).to(dtype=torch.int16, device=distances.device).contiguous()
        result = native_type(num_spheres=padding.shape[0], sphere_padding=padding, collision_pairs=pairs)
        if receipt is not None:
            receipt.setdefault('builds', []).append(dict(
                method='vectorized_cpu_upper_triangle', num_spheres=padding.shape[0],
                collision_pairs=pairs.shape[0], wall_seconds=perf_counter()-started,
                pair_order='native_row_major', native_collision_evaluation_unchanged=True))
        return result

    setattr(native_type, name, staticmethod(create))
    try:
        yield
    finally:
        setattr(native_type, name, previous)
