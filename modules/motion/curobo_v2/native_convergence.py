"""Use native stagnation stopping without changing a solver limit or criterion."""


class NativeConvergenceStopping:
    """Enable the existing native stop flag and passively count graph batches.

    Only the trajectory optimizer's fixed-iteration flag changes. Native best
    tracking, thresholds, iteration budgets, best-action selection, CUDA graph
    bodies and subsequent feasibility evaluation remain under native control.
    Each optimizer call records its own budget, including native finetuning.
    """

    def __init__(self, solver):
        self._configurations = []
        self._runs = []
        for index, optimizer in enumerate(solver.optimizer.optimizers):
            core = getattr(optimizer, '_core', None)
            config = getattr(core, 'config', None)
            if config is None or not hasattr(config, 'fixed_iters'):
                continue
            original_fixed = config.fixed_iters
            config.fixed_iters = False
            self._configurations.append(dict(
                optimizer_index=index, original_fixed_iters=original_fixed,
                fixed_iters=False, maximum_iterations=config.num_iters,
                inner_iterations=config.inner_iters,
                cost_delta_threshold=config.cost_delta_threshold,
                cost_relative_threshold=config.cost_relative_threshold,
                convergence_iteration=config.convergence_iteration,
                converged_ratio=config.converged_ratio,
                return_best_action=config.return_best_action))
            counter = [0]
            native_dispatch = core._dispatch
            native_optimize = optimizer.optimize

            def dispatch(method, *args, _native=native_dispatch, _counter=counter, **kwargs):
                if method == '_opt_iters':
                    _counter[0] += 1
                return _native(method, *args, **kwargs)

            def optimize(*args, _native=native_optimize, _counter=counter,
                         _config=config, _index=index, **kwargs):
                start = _counter[0]
                row = dict(optimizer_index=_index,
                           maximum_iterations=_config.num_iters,
                           inner_iterations=_config.inner_iters,
                           returned=False)
                self._runs.append(row)
                try:
                    result = _native(*args, **kwargs)
                    row['returned'] = True
                    return result
                finally:
                    row['graph_batches_executed'] = _counter[0]-start
                    row['iterations_executed'] = row['graph_batches_executed']*row['inner_iterations']

            core._dispatch = dispatch
            optimizer.optimize = optimize
        if not self._configurations:
            raise ValueError('Native trajectory gradient optimizer required for convergence stopping')

    def begin(self):
        """Start passive telemetry for one request; never change native state."""
        self._runs = []

    def receipt(self):
        return dict(policy='native_stagnation_stopping_with_unchanged_thresholds',
                    configurations=[row.copy() for row in self._configurations],
                    optimizer_calls=[row.copy() for row in self._runs],
                    scope='Native optimizer termination and passive iteration counts only; '
                          'native constraints and result.success remain authoritative.')
