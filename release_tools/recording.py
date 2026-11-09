"""Validate opt-in action logging before any simulator or model is launched."""
import argparse


def validate_launch(config, *, run, arguments, intervention=None):
    if config is None:
        return None
    from modules.policy.action_recording import validate_config
    value = validate_config(config)
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    parser.add_argument('--stations', type=int, nargs='+', default=[1, 2, 3])
    parser.add_argument('--graph-profile', default='atomic')
    parser.add_argument('--runtime-verification', default='full')
    parser.add_argument('--capture-only', action='store_true')
    parser.add_argument('--human-intervention-config')
    parser.add_argument('--action-recording-config')
    try:
        profile, _ = parser.parse_known_args(arguments)
    except argparse.ArgumentError as exc:
        raise ValueError(f'Invalid action recording launch profile: {exc}') from exc
    if (len(profile.stations) != 1 or profile.stations[0] not in (1, 2, 3)
            or profile.graph_profile != 'unchecked' or profile.runtime_verification != 'none'
            or profile.capture_only):
        raise ValueError('Action recording requires one station, unchecked graph, and runtime-verification none')
    if intervention or profile.human_intervention_config:
        raise ValueError('Action recording does not support intervention/retry attempt identities')
    if profile.action_recording_config:
        raise ValueError('Pass action recording config through the public option, not the profile')
    expected = f'{run.name}/h{profile.stations[0]}'
    if value['run_id'] != expected:
        raise ValueError(f'Action recording run_id must be {expected!r}')
    if value['data_origin'] != 'recorded':
        raise ValueError('Simulator launch action recording requires data_origin=recorded')
    return value
