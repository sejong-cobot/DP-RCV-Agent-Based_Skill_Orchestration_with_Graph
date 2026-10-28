"""Build warehouse and run each H2017 through an isolated GaP worker."""

# ruff: noqa: E402 -- Isaac extension imports require an initialized SimulationApp.

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
import uuid
from multiprocessing.connection import Listener
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
parser = argparse.ArgumentParser()
from migration_options import add_options, recipe_options, worker_arguments
add_options(parser)
parser.add_argument('--lift100', action=argparse.BooleanOptionalAction, default=True)
parser.add_argument('--lift100-extension-m', type=float, default=.120)
parser.add_argument("--output", default="outputs/isaac_warehouse/trial")
parser.add_argument('--policy-worker-launcher', type=Path,
                    help='Executable receiving the complete worker command for an external compute host')
parser.add_argument('--human-intervention-config', type=Path,
                    help='Opt-in same-scene keyboard/VR handover configuration')
parser.add_argument('--action-recording-config', type=Path,
                    help='Opt-in pre-action logging for one unchecked station')
parser.add_argument("--stations", type=int, nargs="+", default=[1, 2, 3])
parser.add_argument("--limit", type=int, default=16)
parser.add_argument("--source-layout", type=Path,
                    help="Original Pallet Studio JSON for H1 source; simulator/evaluator only")
parser.add_argument("--source-transform", choices=("align_warehouse", "translation_only"),
                    default="align_warehouse", help="Original pallet axes or legacy whole-layout rotation")
parser.add_argument("--source-contract", choices=("commissioned_single", "web_catalog"),
                    default="commissioned_single", help="Opt in to exact heterogeneous website exports")
parser.add_argument("--source-offset-xy-m", nargs=2, type=float, default=[0.,0.],
                    help="Commissioned source pallet/camera shift; source relative poses stay exact")
parser.add_argument("--h1-pallet-offset-xy-m", nargs=2, type=float, default=[0., 0.],
                    help="Common H1 source/target pallet and camera translation; robot remains fixed")
parser.add_argument("--sensor-resolution", type=int, default=1408)
parser.add_argument("--camera-mount", choices=("overhead", "oblique"), default="overhead")
parser.add_argument("--camera-height-m", type=float, default=3.2,
                    help="Optical centre height above the floor, in metres")
parser.add_argument("--payload-observation-height-m", type=float,
                    help="Optional held-carton inspection height after reaching the destination")
parser.add_argument("--transfer-clearance-height-m", type=float, default=None,
                    help="Optional commissioned transfer TCP height above the floor; HOME stays unchanged")
parser.add_argument("--payload-mass-kg", type=float, default=None,
                    help="Explicit workpiece mass bound for planning; does not change scene carton mass")
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--physics-threads", type=int, default=0)
parser.add_argument('--scene-updates', choices=('physics', 'render'), default='physics',
                    help='Publish USD every physics step or at render/motion boundaries in unchecked execution')
parser.add_argument('--scene-profile', choices=('warehouse', 'h1-debug'), default='warehouse',
                    help='Full warehouse or H1 only, with the same H1 inventory and room collision geometry')
parser.add_argument("--capture-only", action="store_true")
parser.add_argument("--video", action="store_true")
parser.add_argument("--record-views", action="store_true",
                    help="Record synchronized robot video and delivered policy RGB-D (one station)")
parser.add_argument("--gui", action="store_true")
parser.add_argument("--pose-backend", choices=("foundationpose", "geometry"), default="foundationpose")
parser.add_argument("--grasp-backend", choices=("graspgen", "top_center"), default="graspgen")
parser.add_argument("--graspgen-num-grasps", type=int, default=4096)
parser.add_argument("--graspgen-model-profile", choices=("legacy_single_cup", "finetuned_six_cup_v1"),
                    default="legacy_single_cup", help="Explicit model identity; no automatic fallback")
parser.add_argument("--graspgen-training-run", type=Path,
                    help="Hash-validated selected training run, for the trained profile only")
parser.add_argument("--motion-profile", choices=("conservative", "transit_fast"), default="conservative",
                    help="Opt-in transit timing rehearsal; slower contact/inspection timing is preserved")
parser.add_argument("--trajectory-mode", choices=("segmented_ik", "single_ik_spline", "curobo_v2"),
                    default="curobo_v2")
parser.add_argument("--perception-fast", action="store_true",
                    help="Bounded asynchronous evidence and exact-output perception optimizations")
parser.add_argument("--source-selection-policy", choices=("legacy", "fixed_top_row_major", "fixed_top_nearest"),
                    default="legacy", help="Rank sensor-observed tops by legacy, fixed rows, or nearest distance")
parser.add_argument("--transport-pose-policy", choices=("visual_alignment", "source_pose_prediction"),
                    default="visual_alignment", help="Observe/correct held payload or predict from source pose and seal encoders")
parser.add_argument("--known-target-stack-guard", action="store_true",
                    help="Check source-motion robot geometry against previously verified target cartons")
parser.add_argument("--initial-home-branch", choices=("standard", "mirrored"), default="standard",
                    help="Commission the initial joint configuration of selected robots at the same HOME TCP")
parser.add_argument("--camera-topology", choices=("all", "active-pair"), default="all",
                    help="Allocate all historical views or only the active robot's two Zivid devices")
parser.add_argument("--spline-bound-mode", choices=("legacy_global", "interval_correlated"),
                    default="legacy_global", help="Continuous derivative bound method; same physical limits")
parser.add_argument("--trajectory-payload-format", choices=("dense", "compact_spline", "curobo_v2"), default="curobo_v2",
                    help="Send sampled joints or a hash-checked curve for controller-side interpolation")
parser.add_argument("--persistent-pose-tracking", action="store_true",
                    help="Keep a live object tracker fed by bounded fresh RGB-D during task motion")
parser.add_argument("--tracking-stream-hz", type=float, default=2.,
                    help="Maximum background RGB-D publications per simulated second")
parser.add_argument("--prewarm-models", action="store_true",
                    help="Initialize persistent perception models before task stages")
parser.add_argument("--joint-velocity-feedforward", action="store_true",
                    help="Track the compact curve with position and analytic velocity drive targets")
parser.add_argument("--alignment-fine-damping", action="store_true",
                    help="Damp small observed angular corrections; retain final pose gates")
parser.add_argument("--placement-strategy", choices=("anchors", "shelf_current_size"),
                    default="anchors", help="Generate destinations from the currently observed size")
parser.add_argument("--inspection-volume", choices=("sphere", "upright_yaw"), default="sphere")
parser.add_argument("--inspection-missing-depth-policy", choices=("strict", "diagnostic_only"),
                    default="strict", help="Whether missing inspection coverage can reject a motion")
parser.add_argument("--adaptive-inspection-height", action="store_true",
                    help="Raise loaded inspection above the observed placement top")
parser.add_argument("--inspection-recovery-clearance-m", type=float, default=0.,
                    help="Reserve vertical clearance for the existing held-view recovery sweep")
parser.add_argument("--source-staging-y-m", type=float, default=0.)
parser.add_argument("--source-staging-recovery-y-m", type=float, nargs="*", default=[])
parser.add_argument("--inspection-background-memory", action="store_true",
                    help="Reuse measured background only under the controlled static-scene contract")
parser.add_argument("--capture-profile", choices=("standard", "adaptive"), default="standard",
                    help="Adaptive freshness polling retains all four native-product freshness checks")
parser.add_argument("--pose-model-manifest", type=Path)
parser.add_argument("--fault-case", default=None,
                    help="Adapter-side recovery experiment; omitted for an unmodified normal run")
parser.add_argument("--fault-sensor-trigger", choices=("observation_2", "graph_select", "graph_transport"),
                    default="observation_2", help="Harness-only timing: graph_select preserves commissioning; graph_transport is for held_view_once")
args = parser.parse_args()
recording_options = None
if args.action_recording_config:
    from action_recording import validate_config
    try:
        recording_options = validate_config(json.loads(args.action_recording_config.read_text()))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if (len(args.stations) != 1 or args.graph_profile != 'unchecked'
            or args.runtime_verification != 'none' or args.capture_only):
        parser.error('Action recording requires one unchecked station with runtime-verification none')
    if args.human_intervention_config:
        parser.error('Action recording does not support intervention/retry attempt identities')
    if recording_options['run_id'] != f'{Path(args.output).name}/h{args.stations[0]}':
        parser.error('Action recording run_id must match output run name and station')
    if recording_options['data_origin'] != 'recorded':
        parser.error('Simulator action recording requires data_origin=recorded')
if args.policy_worker_launcher and not (args.policy_worker_launcher.is_file()
                                       and os.access(args.policy_worker_launcher, os.X_OK)):
    parser.error('--policy-worker-launcher must be an executable file')
human_options = None
if args.human_intervention_config:
    human_options = json.loads(args.human_intervention_config.read_text())
    if len(args.stations) != 1 or args.graph_profile != 'unchecked' or args.runtime_verification != 'none':
        parser.error('Human handover requires one station and the unchecked graph profile')
    human_backend = human_options.get('backend', 'vr')
    if human_backend not in ('vr', 'keyboard'):
        parser.error('Human intervention backend must be vr or keyboard')
    if human_backend == 'keyboard' and not args.gui:
        parser.error('Keyboard handover requires --gui')
    if human_backend == 'vr' and not Path(human_options['xr_experience']).is_file():
        parser.error('VR OpenXR experience not found; install the VR repository IsaacLab revision')
if args.payload_mass_kg is not None and not 0. < args.payload_mass_kg < float('inf'):
    parser.error("--payload-mass-kg must be finite and positive")
if args.record_views and (not args.video or len(args.stations) != 1):
    parser.error("--record-views requires --video and exactly one --stations value")
if args.camera_topology == "active-pair" and len(args.stations) != 1:
    parser.error("--camera-topology active-pair requires one active station")
if args.scene_profile == 'h1-debug' and (args.stations != [1] or args.camera_topology != 'active-pair'):
    parser.error('--scene-profile h1-debug requires --stations 1 and --camera-topology active-pair')
try:
    recipe_options(args)
except ValueError as error:
    parser.error(str(error))
if args.persistent_pose_tracking and (len(args.stations) != 1 or args.pose_backend != "foundationpose"):
    parser.error("Persistent tracking requires one station and FoundationPose")
if not 0.1 <= args.tracking_stream_hz <= 2.:
    parser.error("Tracking stream must be bounded between 0.1 and 2 Hz")
if not 0. <= args.inspection_recovery_clearance_m <= .05:
    parser.error("Inspection recovery clearance must be finite and between 0 and 50mm")
if args.trajectory_payload_format == "compact_spline" and args.trajectory_mode != "single_ik_spline":
    parser.error("Compact controller interpolation requires single_ik_spline")
if (args.trajectory_mode == 'curobo_v2') != (args.trajectory_payload_format == 'curobo_v2'):
    parser.error('cuRoboV2 mode requires its native trajectory packet')
if args.joint_velocity_feedforward and args.trajectory_payload_format not in ("compact_spline", 'curobo_v2'):
    parser.error("Joint velocity feedforward requires a derivative-preserving trajectory")
if any(i not in (1, 2, 3) for i in args.stations):
    parser.error("Stations must be1,2,3")
if args.grasp_backend == "graspgen" and args.pose_backend != "foundationpose":
    parser.error("--grasp-backend graspgen requires --pose-backend foundationpose")
if args.graspgen_training_run and args.graspgen_model_profile != "finetuned_six_cup_v1":
    parser.error("--graspgen-training-run requires the finetuned_six_cup_v1 profile")
if args.graspgen_model_profile != "legacy_single_cup" and args.grasp_backend != "graspgen":
    parser.error("A trained GraspGen profile requires --grasp-backend graspgen")
if not 32 <= args.graspgen_num_grasps <= 4096:
    parser.error("--graspgen-num-grasps must be between32 and4096")
if not 0 <= args.physics_threads <= 32:
    parser.error("Physics thread count must be between 0 and 32 (0 = single-threaded)")
if args.scene_updates == 'render' and (args.graph_profile != 'unchecked' or args.runtime_verification != 'none'):
    parser.error('--scene-updates render requires the unchecked graph and runtime-verification none')
if args.inspection_background_memory and (
        args.inspection_volume != "upright_yaw" or len(args.stations) != 1 or args.fault_case):
    parser.error("Static inspection background requires upright volume, one active station and no injected faults")
out = Path(args.output).resolve()
out.mkdir(parents=True, exist_ok=True)
from layout import configure_h1_pallet_offset
try:
    configure_h1_pallet_offset(args.h1_pallet_offset_xy_m)
except ValueError as error:
    parser.error(str(error))
source_layout = None
if args.source_layout:
    from source_layout import load_source_layout

    try:
        source_layout = load_source_layout(args.source_layout, station_index=0,
                                           transform_mode=args.source_transform,
                                           contract=args.source_contract,
                                           source_offset_xy_m=args.source_offset_xy_m,
                                           runtime_verification=args.runtime_verification)
    except (ValueError, OSError) as error:
        parser.error(f"Source layout rejected before simulation: {error}")
    source_bytes = args.source_layout.read_bytes()
    if (args.runtime_verification != 'none' and
            hashlib.sha256(source_bytes).hexdigest() != source_layout["source_sha256"]):
        parser.error("Source layout changed during validation")
    (out / "source_layout.original.json").write_bytes(source_bytes)
    (out / "source_layout.json").write_text(json.dumps(source_layout, indent=2) + "\n")
declared_counts = {station: source_layout["carton_count"]
                   if source_layout and station == 1 else 16 for station in (1, 2, 3)}
if not 1 <= args.limit <= min(declared_counts[station] for station in args.stations):
    parser.error("Transfer limit exceeds the declared source inventory or is not positive")
os.environ.setdefault("OMNI_KIT_ACCEPT_EULA", "YES")
os.environ.setdefault("HF_HOME", "@@HF_CACHE@@")
os.environ.setdefault("XDG_CACHE_HOME", "@@CACHE_ROOT@@")
from isaacsim import SimulationApp

app_settings = {"headless": not args.gui, "width": 1280, "height": 960, "anti_aliasing": 3}
app = (SimulationApp(app_settings, experience=human_options['xr_experience'])
       if human_options and human_options.get('backend', 'vr') == 'vr' else SimulationApp(app_settings))
import carb
import omni.kit.app
import omni.physx

# Benchmarking this 48-carton room showed lower dispatch overhead with zero
# worker threads. This changes CPU scheduling, not the solver or 240 Hz step.
carb.settings.get_settings().set_int("/persistent/physics/numThreads", args.physics_threads)
omni.physx.get_physx_interface().set_thread_count(args.physics_threads)

manager = omni.kit.app.get_app().get_extension_manager()
for ext in [
    "isaacsim.core.api",
    "isaacsim.core.prims",
    "isaacsim.core.utils",
    "isaacsim.robot.surface_gripper",
    "isaacsim.sensors.camera",
]:
    manager.set_extension_enabled_immediate(ext, True)
# Sharedgeometryandstrictsensorcontract; newplant/scene retainimportpriority.
sys.path.extend(
    [str(HERE.parent / "isaac_h2017_vision"), str(HERE.parent / "isaac_h2017_palletizing")]
)
import numpy as np
from ipc_contract import adapter_error_response
from layout import layout
from PIL import Image
from plant import WarehousePlant
from runtime_measurements import RuntimeMeasurements
from human_intervention import InterventionCoordinator, InterventionRequested
from zivid_sensor import sensor_capture_profile

plant = worker = injector = recorder = None
intervention = None
tracking_writer = None
tracking_descriptor_path = None
runtime_measurements = RuntimeMeasurements()
report = {
    **recipe_options(args),
    "success": False,
    "process_lifecycle_required": True,
    "seed": args.seed,
    "physics_worker_threads": args.physics_threads,
    "physics_solver": {
        "type": "TGS",
        "collision_system": "SAT",
        "carton_collider": "convexHull of the exact visible cuboid",
        "max_depenetration_velocity_override": False,
        "velocity_iterations": 1,
        "external_forces_every_iteration": True,
        "stabilization": False,
        "carton_position_iterations": 24,
        "articulation_position_iterations": 32,
    },
    "robot_servo": {
        "stiffness_Nm_per_rad": 80000.0,
        "damping_Nms_per_rad": 5000.0,
        "usd_angular_gain_conversion": "per-radian gain * pi / 180",
        "gravity_compensation": "pinned URDF + configured 1.2kg tool; no payload or scene state",
        "implementation": "position spring target bias; original drive effort limits preserved",
        "joint_effort_limits_Nm": [372, 372, 372, 163, 96, 50],
        "scope": "simulation servo approximation, not proprietary Doosan controller",
    },
    "numpy_runtime": {"version": np.__version__, "file": np.__file__},
    "requested_stations": args.stations,
    "transfers_per_station": args.limit,
    "layout": layout(),
    "station_results": [],
    "settling_audit_required": not args.capture_only and args.runtime_verification != 'none',
    "settling_audits": [],
    "policy_boundary": "RGB-D + calibration + encoder + vacuum; separateprocess",
    "pose_backend": args.pose_backend,
    "grasp_backend": args.grasp_backend,
    "graspgen_model_profile": args.graspgen_model_profile,
    "graspgen_num_grasps": args.graspgen_num_grasps,
    "trajectory_mode": args.trajectory_mode,
    "perception_fast": args.perception_fast,
    "source_selection_policy": args.source_selection_policy,
    "transport_pose_policy": args.transport_pose_policy,
    "known_target_stack_guard": args.known_target_stack_guard,
    "initial_home_branch": args.initial_home_branch,
    "camera_topology": args.camera_topology,
    "spline_bound_mode": args.spline_bound_mode,
    "trajectory_payload_format": args.trajectory_payload_format,
    "joint_velocity_feedforward": args.joint_velocity_feedforward,
    "persistent_pose_tracking": args.persistent_pose_tracking,
    "tracking_stream_hz": args.tracking_stream_hz,
    "prewarm_models": args.prewarm_models,
    "alignment_fine_damping": args.alignment_fine_damping,
    "placement_strategy": args.placement_strategy,
    "inspection_volume": args.inspection_volume,
    "inspection_missing_depth_policy": args.inspection_missing_depth_policy,
    "adaptive_inspection_height": args.adaptive_inspection_height,
    "inspection_recovery_clearance_m": args.inspection_recovery_clearance_m,
    "source_staging_y_m": args.source_staging_y_m,
    "source_staging_recovery_y_m": args.source_staging_recovery_y_m,
    "inspection_background_memory": args.inspection_background_memory,
    "static_scene_contract": ("only_controlled_robot_and_verified_carton_changes_v1"
                              if args.inspection_background_memory else None),
    "motion_configuration": {
        "motion_profile": args.motion_profile,
        "transit_requested_speed_threshold_m_s": 0.12,
        "transit_speed_limit_m_s": 0.24 if args.motion_profile == "transit_fast" else 0.12,
        "transit_joint_velocity_fraction": 0.35 if args.motion_profile == "transit_fast" else 0.22,
        "protected_requested_speed_scope": "All requested speeds below 0.12 m/s retain original timing",
        "protected_joint_velocity_fraction": 0.22,
        "joint_duration_factor": (None if args.trajectory_mode == 'curobo_v2' else
                                  1.0 if args.trajectory_mode == "single_ik_spline" else 1.8),
        "trajectory_mode": args.trajectory_mode,
        "retiming": ('native_cubic_with_continuous_derivative_certificate' if args.trajectory_mode == 'curobo_v2' else
                     "continuous_velocity_acceleration_jerk_bounds" if args.trajectory_mode == "single_ik_spline"
                     else "per_waypoint_cubic_duration_factor"),
        "scope": "Nominal simulation timing parameters; no manufacturer acceleration certification",
    },
    "fault_case": args.fault_case,
    "fault_sensor_trigger": args.fault_sensor_trigger,
    "camera_mount": args.camera_mount,
    "camera_height_m": args.camera_height_m,
    "payload_observation_height_m": args.payload_observation_height_m,
    "transfer_clearance_height_m": args.transfer_clearance_height_m,
    "sensor_capture_barrier": (sensor_capture_profile(args.capture_profile)
                               if args.runtime_verification != 'none' else None),
}
if args.transfer_clearance_height_m is not None:
    report['layout']['tcp_clearance_world_z_m'] = args.transfer_clearance_height_m
if args.runtime_verification == 'none':
    report.update(
        success_semantics='Graph command execution only; no physical task claim',
        task_success_evaluated=False,
        runtime_verified_placements=0,
        placement_strategy='observed_size_clearance_pattern',
        inspection_volume=None,
        inspection_missing_depth_policy=None,
        source_staging_y_m=None,
        source_staging_recovery_y_m=None,
        motion_configuration={
            'motion_profile': 'forward_only_native_curobo_v2',
            'joint_velocity_fraction': .35,
            'cruise_speed_limit_m_s': .24,
            'contact_speed_limit_m_s': .05,
            'descent_final_50mm_speed_limit_m_s': .05,
            'descent_final_10mm_speed_limit_m_s': .01,
            'trajectory_mode': 'curobo_v2',
            'retiming': 'sample_based_native_cubic_time_scaling_no_certificate',
            'independent_trajectory_acceptance': False,
            'scope': 'Nominal sampled simulation timing; no runtime acceptance or physical success claim',
        },
    )
if source_layout:
    report["layout"]["source_layout"] = source_layout
    report["layout"]["cartons_per_station_by_index"] = [declared_counts[i] for i in (1, 2, 3)]
    report["layout"]["audit"]["source_cartons"] = sum(declared_counts.values())
    report["layout"]["audit"]["source_layout_override"] = (
        'H1 declared geometry imported without runtime validation; H2/H3 nominal'
        if args.runtime_verification == 'none' else
        'H1 poses/count checked by source_layout validation; H2/H3 nominal')
report["runtime_sha256"] = hashlib.sha256(
    b"".join(p.read_bytes() for p in sorted(HERE.glob("*.py")))
).hexdigest()
started = time.monotonic()
try:
    plant = WarehousePlant(
        app, out, video=args.video, seed=args.seed, sensor_resolution=args.sensor_resolution,
        camera_mount=args.camera_mount, camera_height_m=args.camera_height_m,
        observation_top_z_m=(max(1.344, args.payload_observation_height_m + 0.01)
                            if args.payload_observation_height_m is not None else 1.754),
        source_layout=source_layout,
        capture_profile=args.capture_profile,
        initial_home_branch=args.initial_home_branch,
        initial_home_station_indices=[station - 1 for station in args.stations],
        camera_topology=args.camera_topology,
        camera_station_indices=[station - 1 for station in args.stations],
        joint_velocity_feedforward=args.joint_velocity_feedforward,
        lift100=args.lift100,
        lift100_extension_m=args.lift100_extension_m,
        runtime_verification=args.runtime_verification,
        gui=args.gui,
        scene_updates=args.scene_updates,
        scene_profile=args.scene_profile,
    )
    report['scene_profile'] = plant.scene_profile_metadata
    report['layout']['instantiated_station_indices'] = plant.scene_profile_metadata['instantiated_station_indices']
    report['motion_configuration']['planner_objective'] = args.planner_objective
    report['runtime_verification'] = args.runtime_verification
    report['presentation_configuration'] = {
        'gui': args.gui, 'gui_refresh_hz': 20. if args.gui else 0.,
        'video': args.video, 'record_views': args.record_views,
        'gui_render_policy': 'shared_wall_clock_budget_reuses_plant_renders',
        'automatic_motion_scene_updates': args.scene_updates,
    }
    if human_options:
        intervention = InterventionCoordinator(plant, out, human_options)
        plant.human_intervention = intervention
        intervention.open_input()
    report['runtime_verification_metadata'] = plant.runtime_verification_metadata
    report['lift100'] = plant.lift100_metadata
    report["initial_home_posture"] = plant.initial_home_posture
    if args.record_views:
        from record_views import ViewRecorder

        plant.active = args.stations[0] - 1
        recorder = ViewRecorder(plant, out)
        plant.video = recorder.video_proxy(plant.video)
        recorder.configure_camera()
    for i in plant.camera_station_indices:
        plant.active = i
        obs = plant.sensors()
        folder = out / f"h{i + 1}"
        folder.mkdir(exist_ok=True)
        for name, frame in obs["cameras"].items():
            Image.fromarray(frame["rgb"]).save(folder / f"zivid_{name}.png")
            np.savez_compressed(folder / f"zivid_{name}.npz", **frame)
    report["scene_created"] = True
    (out / "zivid_metadata.json").write_text(
        json.dumps([rig.metadata() for rig in plant.rigs if rig is not None], indent=2)
    )
    report["initial_contacts"] = list(plant.contacts)
    if args.persistent_pose_tracking and not args.capture_only:
        from latest_rgbd_bridge import LatestRGBDWriter

        tracking_writer = LatestRGBDWriter()
        tracking_descriptor_path = out / "tracking_stream_descriptor.json"
        tracking_descriptor_path.write_text(json.dumps(tracking_writer.descriptor, indent=2) + "\n")
        plant.enable_tracking_stream(tracking_writer, hz=args.tracking_stream_hz)
    if args.fault_case:
        from fault_injection import FaultInjector

        injector = FaultInjector(plant, args.fault_case, out, sensor_trigger=args.fault_sensor_trigger)
    if not args.capture_only:
        for station in args.stations:
            plant.select_station(station - 1)
            folder = out / f"h{station}"
            workspace = {}
            recipe_file = folder / 'commissioned_workspace.json'
            if source_layout and station == 1 and args.source_transform == "translation_only":
                if args.source_contract == "web_catalog":
                    workspace["placement_mode"] = "observed_online"
            from layout import H2017_BASES, PALLET_SIZE, source_workspace_recipe, station_pallets_local
            from planning_scene import commissioned_room, cuboid
            base = np.asarray(H2017_BASES[station - 1], dtype=float)
            local = station_pallets_local(station - 1)
            source_size = np.asarray(source_layout['pallet_size_m'] if source_layout and station == 1
                                     else PALLET_SIZE, dtype=float)
            source_offset = (source_layout['source_offset_xy_m']
                             if source_layout and station == 1 else (0., 0.))
            workspace.update(source_workspace_recipe(source_size, source_offset, station_index=station - 1))
            source_center = np.asarray(local['source'], dtype=float).copy()
            source_center[:2] += np.asarray(source_offset)
            source_center[2] = source_size[2] / 2 - base[2]
            target_center = np.asarray(local['destination'], dtype=float).copy()
            target_half_size = np.asarray(PALLET_SIZE[:2]) / 2 + .02
            workspace['destination_zone_xy'] = [(target_center[:2] - target_half_size).tolist(),
                                                (target_center[:2] + target_half_size).tolist()]
            target_center[2] = PALLET_SIZE[2] / 2 - base[2]
            obstacles = commissioned_room(base) + [
                cuboid('commissioned_source_pallet', source_center, source_size),
                cuboid('commissioned_target_pallet', target_center, PALLET_SIZE)]
            if station == 1 and args.lift100:
                obstacles += [{key: value[key] for key in ('name', 'pose', 'dims')}
                              for value in plant.lift100_metadata['planner_obstacles']]
                workspace['lift100'] = plant.lift100_metadata
            workspace['commissioned_collision_cuboids'] = obstacles
            workspace['source_pallet_deck_z'] = float(source_size[2] - base[2])
            if args.transfer_clearance_height_m is not None:
                workspace['safe_clearance_z'] = float(args.transfer_clearance_height_m - base[2])
            if args.payload_mass_kg is not None:
                workspace['payload_mass_upper_kg'] = args.payload_mass_kg
                workspace['payload_mass_source'] = 'explicit_workpiece_specification'
            workspace['calibration_source'] = 'Commissioned fixed cell/pallet/Lift100 geometry, no carton state'
            if human_options:
                workspace['human_intervention'] = human_options
            if recording_options is not None:
                workspace['action_recording'] = recording_options
            recipe_file.write_text(json.dumps(workspace, indent=2) + '\n')
            recipe_args = ['--recipe', str(recipe_file)]
            address = f"/tmp/warehouse-{uuid.uuid4().hex[:12]}.sock"
            with (
                open(folder / "policy.log", "w") as log,
                Listener(address, family="AF_UNIX") as listener,
            ):
                worker = subprocess.Popen(
                    [
                        *([str(args.policy_worker_launcher.absolute())]
                          if args.policy_worker_launcher else []),
                        str(ROOT / (".venv-foundationpose" if args.pose_backend == "foundationpose"
                                    else ".venv-perception") / "bin/python"),
                        str(HERE / "worker.py"),
                        "--address",
                        address,
                        "--output",
                        str(folder),
                        "--station",
                        str(station - 1),
                        "--limit",
                        str(args.limit),
                        "--expected-count", str(declared_counts[station]),
                        *recipe_args,
                        *worker_arguments(args),
                        "--pose-backend", args.pose_backend,
                        "--grasp-backend", args.grasp_backend,
                        "--graspgen-num-grasps", str(args.graspgen_num_grasps),
                        "--graspgen-model-profile", args.graspgen_model_profile,
                        *(["--graspgen-training-run", str(args.graspgen_training_run.resolve())]
                          if args.graspgen_training_run else []),
                        "--motion-profile", args.motion_profile,
                        "--trajectory-mode", args.trajectory_mode,
                        "--source-selection-policy", args.source_selection_policy,
                        "--transport-pose-policy", args.transport_pose_policy,
                        "--spline-bound-mode", args.spline_bound_mode,
                        "--trajectory-payload-format", args.trajectory_payload_format,
                        *(["--prewarm-models"] if args.prewarm_models else []),
                        *(["--tracking-stream-descriptor", str(tracking_descriptor_path)]
                          if tracking_descriptor_path is not None else []),
                        *(["--known-target-stack-guard"] if args.known_target_stack_guard else []),
                        *(["--perception-fast"] if args.perception_fast else []),
                        *(["--alignment-fine-damping"] if args.alignment_fine_damping else []),
                        "--placement-strategy", args.placement_strategy,
                        "--inspection-volume", args.inspection_volume,
                        "--inspection-missing-depth-policy", args.inspection_missing_depth_policy,
                        *(["--adaptive-inspection-height"] if args.adaptive_inspection_height else []),
                        "--inspection-recovery-clearance-m", str(args.inspection_recovery_clearance_m),
                        "--source-staging-y-m", str(args.source_staging_y_m),
                        *(["--source-staging-recovery-y-m", *map(str, args.source_staging_recovery_y_m)]
                          if args.source_staging_recovery_y_m else []),
                        *(["--inspection-background-memory"] if args.inspection_background_memory else []),
                        *(["--payload-observation-height-m", str(args.payload_observation_height_m)]
                          if args.payload_observation_height_m is not None else []),
                        *(["--pose-model-manifest", str(args.pose_model_manifest.resolve())]
                          if args.pose_model_manifest else []),
                    ],
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
                listener._listener._socket.settimeout(120)
                conn = listener.accept()
                last = time.monotonic()
                station_report = {"station": station, "success": False}
                while worker.poll() is None:
                    if intervention:
                        intervention.poll()
                    if conn.poll(0.001):
                        try:
                            with runtime_measurements.measure("ipc_receive"):
                                request = conn.recv()
                        except EOFError:
                            break
                        if request["op"] == "done":
                            station_report.update(request.get("result", {}))
                            station_report["success"] = bool(request["success"])
                            conn.send({"ack": True})
                            break
                        try:
                            with runtime_measurements.measure("adapter_" + request["op"]):
                                def native_command():
                                    if request['op'] == 'tracking_control':
                                        return plant.configure_tracking_stream(request['object_id'])
                                    return injector.handle(request) if injector else plant.handle(request)
                                response = (intervention.dispatch(request, native_command) if intervention
                                            else {'ok': True, 'data': native_command()})
                                data = response.get('data', {})
                            if recorder and response.get('ok'):
                                with runtime_measurements.measure("recorder_" + request["op"]):
                                    recorder.response(request, data)
                            with runtime_measurements.measure("ipc_send_" + request["op"]):
                                conn.send(response)
                        except InterventionRequested as exc:
                            conn.send({'ok': False, 'intervention_requested': True, 'error': str(exc)})
                        except Exception as exc:
                            # Detailed simulation diagnostics remain in the
                            # parent traceback and evaluator record only.
                            conn.send(adapter_error_response(exc))
                            raise
                        last = time.monotonic()
                    elif time.monotonic() - last >= 1 / 60:
                        with runtime_measurements.measure("idle_physics_render_while_worker_busy"):
                            plant.step(4)
                        last = time.monotonic()
                worker.wait(timeout=30)
                station_report["returncode"] = worker.returncode
                if worker.returncode:
                    station_report["success"] = False
                report["station_results"].append(station_report)
                conn.close()
            if station_report["success"] and args.runtime_verification != 'none':
                # The worker has exited. Physical acceptance is evaluated in
                # the parent and is never supplied to a later policy decision.
                audit = plant.audit_settling(station)
                report["settling_audits"].append(audit)
                if not audit["passed"]:
                    raise RuntimeError(f"Post-policy settling audit failed for H{station}")
            plant.snapshot(f"after_h{station}")
            if not station_report["success"]:
                break
        report["success"] = len(report["station_results"]) == len(args.stations) and all(
            r["success"] for r in report["station_results"]
        )
    else:
        report["success"] = True
except Exception as exc:
    report["error"] = str(exc)
    traceback.print_exc()
finally:
    if intervention:
        intervention.close()
        report['human_intervention'] = {'events': intervention.events,
                                       'physical_success_inferred': False}
    if recorder:
        report["view_recording"] = recorder.summary()
    if injector:
        report["fault_injection"] = injector.summary()
    if plant:
        report["tracking_stream"] = getattr(plant, "tracking_stream_stats", None)
        report["physics_step_loop_host_timing"] = getattr(plant, "step_profile_summary", None)
        report.update(
            simulated_seconds=plant.tick / 240,
            video_frames=plant.frames,
            unexpected_contacts=(plant.contacts if args.runtime_verification != 'none' else None),
            unclassified_robot_contacts=(plant.contacts if args.runtime_verification == 'none' else []),
            contact_classification_performed=args.runtime_verification != 'none',
            allowed_cup_rim_contacts=plant.cup_contact_audit,
            max_joint_velocity_ratio=plant.max_velocity_ratio,
            final_evaluator_state=plant.evaluator_state(),
            final_robot_joint_positions=[
                robot.get_joint_positions().tolist() for robot in plant.robots
            ],
        )
        if not report["success"]:
            try:
                # Keep the actual failed pose for independent collision review.
                # This export never crosses the sensor/command IPC boundary.
                plant.snapshot("failed_final")
            except Exception as snapshot_error:
                report["failed_snapshot_error"] = str(snapshot_error)
        plant.close()
    if tracking_writer is not None:
        tracking_writer.close()
    if worker and worker.poll() is None:
        worker.terminate()
        worker.wait(timeout=15)
    report["wall_seconds"] = time.monotonic() - started
    report["parent_runtime_measurements"] = runtime_measurements.summary()
    (out / "result.json").write_text(json.dumps(report, indent=2))
    print(
        "RESULT",
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("layout", "station_results", "final_evaluator_state")
            }
        ),
        flush=True,
    )
    app.close(exit_code=0 if report["success"] else 1)
