#!/usr/bin/env python3
"""Build a policy graph, visualize it, and run H2017 palletizing in Isaac Sim."""
import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
import tempfile
import os
import webbrowser

from release_tools import doctor, graphs
from release_tools.project import configure, launch, load_config, read_json, write_json, runtime_environment, runtime_links, preview_launch
from release_tools.materialize import materialize
from release_tools.resources import prepare_resources


ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    build = sub.add_parser('build-graph', help='Build and structurally validate the bundled GaP workflow')
    build.add_argument('--output', type=Path, default=ROOT / '.local/graph')
    viz = sub.add_parser('visualize-graph', help='Render the built workflow and subgraphs as HTML/SVG')
    viz.add_argument('--graph', type=Path, default=ROOT / '.local/graph')
    viz.add_argument('--open', action='store_true', help='Open the HTML in the local default browser')
    setup = sub.add_parser('configure', help='Save local resource bindings; no model downloads')
    setup.add_argument('--bindings', type=Path)
    setup.add_argument('--reuse-data-root', type=Path)
    setup.add_argument('--data-root', type=Path, help='External folder for snapshots, runs and reports')
    setup.add_argument('--zivid-repo', type=Path)
    setup.add_argument('--skills-repo', type=Path)
    check = sub.add_parser('doctor', help='Check dependencies and assembled imports without GPU inference')
    check.add_argument('--hash-assets', action='store_true', help='Also hash weights and assets')
    sub.add_parser('check-policy', help='CPU regression tests for the graph, target packing and native adapter')
    run = sub.add_parser('run-in-simulator', aliases=['run'], help='Execute the built graph in a fresh Isaac Sim run')
    run.add_argument('--boxes', type=int, default=24)
    run.add_argument('--name', default=None)
    run.add_argument('--profile', type=Path)
    run.add_argument('--scene-profile', choices=('warehouse', 'h1-debug'),
                     help='Override scene assets; h1-debug requires the H1 active-pair profile')
    run.add_argument('--planner-objective', choices=('legacy', 'cycle_time'),
                     help='Override native path objective for the unchecked cuRobo simulation')
    run.add_argument('--graph', type=Path, help='Built graph directory; default .local/graph for run-in-simulator')
    run.add_argument('--headless', action='store_true', help='Run without the Isaac Sim window (GUI is enabled by default)')
    run.add_argument('--dry-run', action='store_true', help='Print launch paths/command without starting the simulator or checking dependencies')
    run.add_argument('--record-video', action=argparse.BooleanOptionalAction, default=None,
                     help='Override profile recording; --no-record-video disables video and view recording')
    run.add_argument('--action-recording-config', type=Path,
                     help='Opt-in pre-action RGB-D, candidates and contact command logging configuration')
    handover = run.add_mutually_exclusive_group()
    handover.add_argument('--vr-intervention', action='store_true', help='Enable same-scene Quest handover')
    handover.add_argument('--keyboard-intervention', action='store_true', help='Enable same-scene keyboard handover (GUI required)')
    run.add_argument('--vr-teleop-repo', type=Path, help='Sibling DP-RCV-VR_Teleoperation checkout by default')
    run.add_argument('--vr-xr-experience', type=Path, help='Installed IsaacLab OpenXR .kit experience')
    run.add_argument('--intervention-trigger', choices=('both', 'request', 'error'), default='both')
    run.add_argument('--intervention-timeout', type=float, default=900., help='Manual session wall seconds')
    run.add_argument('--vr-controller', choices=('virtual', 'existing', 'ros'), default='virtual')
    run.add_argument('--vr-host', default='127.0.0.1')
    run.add_argument('--vr-port', type=int, default=12345)
    run.add_argument('--vr-namespace', default='dsr01')
    human = sub.add_parser('intervene', help='Request manual control, resume from fresh observation, or abort')
    human.add_argument('--run', type=Path, required=True)
    human.add_argument('--action', dest='action_command', choices=('request', 'resume', 'abort', 'status'), default='status')
    human.add_argument('--reason', default='')
    human.add_argument('--scene-restored', action='store_true', help='Declare rollback of the interrupted cycle and unchanged prior target inventory')
    human.add_argument('--session-id', help='Reject commands for a different handover session')
    evaluate = sub.add_parser('evaluate', help='Offline physical assessment of a closed run')
    evaluate.add_argument('--run', type=Path, required=True)
    evaluate.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        if args.action == 'build-graph':
            print(json.dumps(graphs.build_graph(ROOT, args.output), indent=2))
            return 0
        if args.action == 'visualize-graph':
            result = graphs.visualize_graph(ROOT, args.graph)
            print(json.dumps(result, indent=2))
            if args.open:
                webbrowser.open(Path(result['html']).as_uri())
            return 0
        if args.action == 'configure':
            result = configure(ROOT, bindings_file=args.bindings, reuse_data=args.reuse_data_root,
                               data_root=args.data_root, zivid_repo=args.zivid_repo, skills_repo=args.skills_repo)
            print(json.dumps({'configured': True, 'artifact_root': result['artifact_root'],
                              'next': 'python3 palletizing.py doctor --hash-assets'}))
            return 0
        if args.action == 'intervene':
            from modules.intervention.human_intervention import issue_command
            print(json.dumps(issue_command(args.run, args.action_command,
                reason=args.reason, scene_restored=args.scene_restored, session_id=args.session_id), indent=2))
            return 0
        config = load_config(ROOT)
        if args.action == 'check-policy':
            folder = Path(config['artifact_root']) / 'policy-checks'
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(prefix='cpu-', dir=folder) as temporary:
                temp = Path(temporary)
                view = prepare_resources(temp / 'resources', config['bindings'])
                bindings = view['bindings']
                runtime = temp / 'graph-as-policy'
                materialize(ROOT, runtime, bindings, runtime_links=runtime_links(bindings))
                warehouse = runtime / 'examples/isaac_warehouse'
                env = runtime_environment(runtime, bindings)
                env['PYTEST_DISABLE_PLUGIN_AUTOLOAD'] = '1'
                env['PYTHONPATH'] = os.pathsep.join([str(warehouse),
                    str(runtime / 'examples/isaac_h2017_palletizing'),
                    str(runtime / 'examples/isaac_h2017_vision'), env['PYTHONPATH']])
                result = subprocess.run([bindings['FOUNDATIONPOSE_PYTHON'], '-m', 'pytest',
                    '-q', '-c', '/dev/null', '-p', 'no:cacheprovider',
                    str(warehouse / 'test_unchecked_worker.py'),
                    str(warehouse / 'test_payload_commissioning.py'),
                    str(warehouse / 'test_runtime_verification_none.py'),
                    str(warehouse / 'test_step_profile.py'),
                    str(warehouse / 'test_camera_topology.py'),
                    str(warehouse / 'test_model_residency.py'),
                    str(warehouse / 'test_scene_output.py'),
                    str(warehouse / 'test_action_recording.py'),
                    str(warehouse / 'test_action_recording_bridge.py'),
                    str(warehouse / 'test_evaluation_metadata.py'),
                    str(warehouse / 'test_debug_scene.py'),
                    str(warehouse / 'test_scene_evaluation.py'),
                    str(warehouse / 'curobo_v2/test_unchecked.py'),
                    str(warehouse / 'curobo_v2/test_native_motion_objective.py'),
                    str(warehouse / 'curobo_v2/test_zone_retime.py'),
                    str(warehouse / 'curobo_v2/test_native_collision_batches.py'),
                    str(warehouse / 'curobo_v2/test_native_self_collision.py'),
                    str(warehouse / 'curobo_v2/test_native_payload_world.py'),
                    str(warehouse / 'curobo_v2/test_native_payload_rollout.py'),
                    str(warehouse / 'test_pose_depth_fitting.py'),
                    str(warehouse / 'test_foundationpose_crop_batches.py'),
                    str(warehouse / 'test_foundation_pose.py'),
                    str(warehouse / 'test_unchecked_perception.py') +
                    '::test_fp_register_fits_depth_once_without_reference_or_pose_acceptance',
                    str(warehouse / 'test_unchecked_perception.py') +
                    '::test_select_uses_one_source_semantic_call_and_rule_then_one_fp_gg'], env=env, cwd=runtime)
                return result.returncode
        if args.action == 'doctor':
            result = doctor.inspect(ROOT, config, hash_assets=args.hash_assets)
            report = Path(config['artifact_root']) / 'doctor/latest.json'
            write_json(report, result)
            failures = [r for r in result.get('checks', []) if not r['passed']]
            print(json.dumps({'passed': result['passed'], 'report': str(report),
                              'missing_bindings': result.get('missing_bindings', []), 'failures': failures}, indent=2))
            return 0 if result['passed'] else 1
        if args.action in ('run', 'run-in-simulator'):
            from release_tools.intervention import from_args
            intervention = from_args(ROOT, args)
            recording = read_json(args.action_recording_config) if args.action_recording_config else None
            name = args.name or datetime.now().strftime('organized24_%Y%m%d_%H%M%S')
            graph = args.graph or (ROOT / '.local/graph' if args.action == 'run-in-simulator' else None)
            if args.dry_run:
                print(json.dumps(preview_launch(ROOT, name=name, boxes=args.boxes,
                    profile_path=args.profile, graph_path=graph, gui=not args.headless,
                    intervention=intervention, record_video=args.record_video,
                    action_recording=recording, scene_profile=args.scene_profile,
                    planner_objective=args.planner_objective), indent=2))
                return 0
            code, output = launch(ROOT, name=name, boxes=args.boxes, profile_path=args.profile,
                                  graph_path=graph, gui=not args.headless, intervention=intervention,
                                  record_video=args.record_video, action_recording=recording,
                                  scene_profile=args.scene_profile, planner_objective=args.planner_objective)
            print(json.dumps({'returncode': code, 'run': str(output),
                              'next': f'python3 palletizing.py evaluate --run {output}'}))
            return code
        output = args.output or Path(config['artifact_root']) / 'reports' / (args.run.name + '.json')
        command = [config['bindings']['ISAAC_PYTHON'], str(ROOT / 'release_tools/offline_summary.py'),
                   '--run', str(args.run.absolute()), '--output', str(output.absolute())]
        process = subprocess.run(command, cwd=ROOT)
        if process.returncode:
            return process.returncode
        result = read_json(output)
        station = result['evaluation']['stations'][0]
        complete = (result['native_returncode'] == 0 and result['offline_placement_outcome_pass'] is True
                    and result['command_sequences_completed'] == result['requested_transfers']
                    and result.get('independent_source_fidelity_pass') is True)
        print(json.dumps({'requested': result['requested_transfers'], 'completed': complete,
                          'physical_valid_placements': result['physical_valid_placements'],
                          'remaining_on_source': result['remaining_on_source'],
                          'h1_physical_full_pallet_complete': station['physical_full_pallet_complete'],
                          'source_layout_fidelity': result.get('independent_source_fidelity_pass'),
                          'runtime_verification': result['runtime_verification'], 'report': str(output)}))
        return 0 if complete else 1
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f'Error: {error}\n')


if __name__ == '__main__':
    raise SystemExit(main())
