"""Shared explicit options for the isolated SAM3/cuRoboV2 migration."""
from pathlib import Path


def add_options(parser):
    parser.add_argument('--semantic-backend', choices=('grounding_dino_sam2', 'sam3'), default='sam3')
    parser.add_argument('--sam3-python', type=Path)
    parser.add_argument('--sam3-repo', type=Path)
    parser.add_argument('--sam3-checkpoint', type=Path)
    parser.add_argument('--sam3-confidence-threshold', type=float, default=.5)
    parser.add_argument('--curobo-python', type=Path)
    parser.add_argument('--curobo-cuda-visible-devices',
                        help='CUDA_VISIBLE_DEVICES for the planner child process only')
    parser.add_argument('--curobo-candidate-budget-seconds', type=float, default=20.)
    parser.add_argument('--planner-objective', choices=('legacy', 'cycle_time'), default='legacy',
                        help='Native path cost: original or an additional travel-time surrogate (simulation experiment)')
    parser.add_argument('--graph-profile', choices=('legacy', 'atomic', 'unchecked'), default='atomic')
    parser.add_argument('--runtime-verification', choices=('full', 'none'), default='full')
    parser.add_argument('--model-residency', choices=('resident', 'phased'), default='resident',
                        help='Keep models loaded or release them between unchecked graph phases')
    parser.add_argument('--tracking-foreground-registration-reserve', type=int, default=2)


def recipe_options(args):
    result = {'semantic_backend': args.semantic_backend,
              'sam3_confidence_threshold': args.sam3_confidence_threshold,
              'graph_profile': args.graph_profile,
              'runtime_verification': getattr(args, 'runtime_verification', 'full'),
              'model_residency': getattr(args, 'model_residency', 'resident'),
              'planner_objective': getattr(args, 'planner_objective', 'legacy'),
              'curobo_candidate_budget_seconds': getattr(args, 'curobo_candidate_budget_seconds', 20.),
              'tracking_foreground_registration_reserve': args.tracking_foreground_registration_reserve}
    if not 0. < args.sam3_confidence_threshold < 1.:
        raise ValueError('SAM3 confidence threshold must be in (0,1)')
    if not 0 <= args.tracking_foreground_registration_reserve <= 6:
        raise ValueError('Foreground registration reserve must be between0 and6')
    if not 0 < result['curobo_candidate_budget_seconds'] <= 60:
        raise ValueError('Native candidate selection soft deadline must be positive and at most60seconds')
    if result['model_residency'] == 'phased' and (
            args.graph_profile != 'unchecked' or result['runtime_verification'] != 'none'):
        raise ValueError('Phased model residency requires the unchecked graph and runtime-verification none')
    if result['planner_objective'] not in ('legacy', 'cycle_time'):
        raise ValueError('Unknown planner objective')
    if result['planner_objective'] != 'legacy' and (
            args.graph_profile != 'unchecked' or result['runtime_verification'] != 'none'
            or getattr(args, 'trajectory_mode', 'curobo_v2') != 'curobo_v2'):
        raise ValueError('cycle_time objective requires the unchecked graph, runtime-verification none and curobo_v2')
    for key in ('sam3_python', 'sam3_repo', 'sam3_checkpoint', 'curobo_python'):
        value = getattr(args, key)
        if value is not None:
            # Keep the venv's lexical interpreter path (resolving it loses its environment).
            result[key] = str(value.absolute())
    if getattr(args, 'curobo_cuda_visible_devices', None) is not None:
        result['curobo_cuda_visible_devices'] = args.curobo_cuda_visible_devices
    return result


def worker_arguments(args):
    result = []
    for key, value in recipe_options(args).items():
        result += ['--' + key.replace('_', '-'), str(value)]
    return result
