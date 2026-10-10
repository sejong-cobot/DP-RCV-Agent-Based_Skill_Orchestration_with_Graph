"""Batch large native collision launches without changing their geometry.

No sphere, obstacle, time sample, collision weight, or gradient is removed.
Native swept kernels and all in-range native calls are untouched. Import-safe.
"""
import inspect

NATIVE_INT32_MAX = 2**31-1


def collision_batch_ranges(batch, horizon, spheres, max_obstacles, extent_limit=NATIVE_INT32_MAX):
    per_batch = horizon*spheres*max_obstacles
    if per_batch == 0 or batch*per_batch <= extent_limit:
        return None
    if per_batch > extent_limit:
        return None  # Preserve native failure for an unsupported single-batch shape.
    chunk = extent_limit//per_batch
    return [(start, min(batch, start+chunk)) for start in range(0, batch, chunk)]


def make_chunked_collision_forward(original, wp, kernel, get_stream,
                                    extent_limit=NATIVE_INT32_MAX, receipt=None):
    if type(extent_limit) is not int or extent_limit < 1:
        raise ValueError('extent_limit must be a positive integer')

    def forward(ctx, query_spheres, buffer, scene, weight, activation_distance,
                max_distance, env_query_idx, use_multi_env, return_loss=False):
        batch, horizon, spheres, _ = query_spheres.shape
        data_sets = list(scene.get_valid_data())
        maximum_obstacles = max((data.max_n for data in data_sets), default=0)
        chunks = collision_batch_ranges(batch, horizon, spheres, maximum_obstacles, extent_limit)
        if chunks is None:
            return original(ctx, query_spheres, buffer, scene, weight, activation_distance,
                            max_distance, env_query_idx, use_multi_env, return_loss)
        buffer.zero_()
        device, stream = get_stream(query_spheres)
        weight_wp = wp.from_torch(weight)
        eta_wp = wp.from_torch(activation_distance)
        multi_env_wp = wp.uint8(use_multi_env)
        launches = []
        for data in data_sets:
            data_wp, max_n = data.to_warp(), data.max_n
            for start, stop in chunks:
                query = query_spheres[start:stop]
                distance = buffer.distance[start:stop]
                gradient = buffer.gradient[start:stop]
                env = env_query_idx[start:stop] if use_multi_env else env_query_idx
                size = stop-start
                extent = size*horizon*spheres*max_n
                wp.launch(kernel=kernel, dim=extent,
                    inputs=[data_wp,
                        wp.from_torch(query.detach().view(-1, 4), dtype=wp.vec4),
                        weight_wp, eta_wp, wp.from_torch(env.view(-1), dtype=wp.int32),
                        wp.from_torch(distance.detach().view(-1)),
                        wp.from_torch(gradient.detach().view(-1), dtype=wp.float32),
                        size, horizon, spheres, max_n, multi_env_wp],
                    stream=stream, device=device)
                launches.append({'batch_slice': [start, stop],
                                 'shape': [size, horizon, spheres, max_n], 'extent': extent})
        ctx.return_loss = return_loss
        ctx.save_for_backward(buffer.gradient)
        if receipt is not None:
            receipt['chunked_forward_calls'] = receipt.get('chunked_forward_calls', 0)+1
            entry = {'input_shape': list(query_spheres.shape), 'extent_limit': extent_limit,
                     'original_extents': [batch*horizon*spheres*data.max_n for data in data_sets],
                     'launches': launches,
                     'all_pairs_original': sum(batch*horizon*spheres*data.max_n for data in data_sets),
                     'all_pairs_launched': sum(item['extent'] for item in launches),
                     'time_sphere_obstacle_axes_unchanged': True,
                     'output_aliases_original_buffer': True, 'backward_uses_full_original_gradient': True}
            # Keep bounded metadata even across a long resident probe sequence.
            signatures = receipt.setdefault('launch_signatures', [])
            if entry not in signatures:
                signatures.append(entry)
        return buffer.distance

    return forward


def install_collision_batch_adapter(extent_limit=NATIVE_INT32_MAX, receipt=None):
    """Install only in this process; return a function restoring its descriptor."""
    from curobo._src.geom.collision import wp_autograd as native
    cls = native.SphereObstacleCollision
    descriptor = inspect.getattr_static(cls, 'forward')
    adapted = make_chunked_collision_forward(cls.forward, native.wp,
        native.sphere_obstacle_collision_kernel, native.get_warp_device_stream,
        extent_limit=extent_limit, receipt=receipt)
    cls.forward = staticmethod(adapted)

    def restore():
        cls.forward = descriptor

    return restore
