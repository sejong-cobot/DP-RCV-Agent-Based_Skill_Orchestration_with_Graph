"""Sensor-only GaP execution for one H2017 pallet-to-pallet station.

IPC contains camera images/calibration, encoders, vacuum switch and commands.
The recipe is commissioned cell geometry and task count, never spawned objects.
"""

import argparse
import copy
import hashlib
import json
import sys
import time
import traceback
from functools import wraps
from multiprocessing.connection import Client
from numbers import Real
from pathlib import Path

import numpy as np
from destination_candidates import (
    SENSOR_REJECTION_LEGS,
    ObservedCandidatesExhausted,
    PreflightAlternativesExhausted,
    choose_preflight_candidate,
    refresh_observation_exclusions,
)
from pose_reference import PoseAcceptanceError
from gap_core.tools import ToolRegistry
from observation_archive import savez_observation
from observation_views import certify_cuboid_frustum
from online_placement import NoObservedPlacementError
from perception import HeldObservationError, Perception, PlacementClearanceError, in_zone
from scipy.spatial.transform import Rotation
from sensor_contract import validate_observation
from source_priority import rank_observed_top_layer
from spline_motion import SplinePlanningError, plan_single_ik_spline

import gap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "isaac_h2017_palletizing"))
from kinematics import DOWN, Kinematics  # noqa: E402 -- shared URDF helper path above


class IKPlanningError(RuntimeError):
    """The calibrated solver rejected a target before its trajectory was sent."""


class KnownTargetStackCollisionError(IKPlanningError):
    """Observed verified target cartons intersect a planned source robot path."""

    def __init__(self, evidence):
        self.evidence = evidence
        super().__init__('Known verified target stack intersects source robot path')


class DestinationPreflightError(RuntimeError):
    """A destination failed a measured clearance or IK gate before any motion."""

    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


class InspectionClearanceError(RuntimeError):
    """Recorded inspection volume failed its obstacle or observed-cell gate."""

    def __init__(self, evidence):
        self.evidence = copy.deepcopy(evidence)
        super().__init__(
            "Inspection swept volume is obstructed or unobserved: " + json.dumps(evidence)
        )


class SourceCandidateError(RuntimeError):
    """An observed carton failed pose/contact acceptance before approach."""

    def __init__(self, message, evidence):
        super().__init__(message)
        self.evidence = evidence


class HeldPoseUnobservableError(RuntimeError):
    """All delivered views failed the held-carton observation acceptance gates."""


def motion_timing_parameters(profile, requested_speed_m_s):
    """Bounded simulation rehearsal; these are not manufacturer acceleration limits."""
    if profile not in ("conservative", "transit_fast"):
        raise ValueError(f"Unknown motion profile: {profile}")
    fast_transit = profile == "transit_fast" and requested_speed_m_s >= 0.12
    return {
        "motion_profile": profile,
        "requested_speed_limit_m_s": requested_speed_m_s,
        "effective_speed_limit_m_s": 0.24 if fast_transit else requested_speed_m_s,
        "joint_velocity_fraction": 0.35 if fast_transit else 0.22,
        "joint_duration_factor": 1.8,
        "motion_timing_scope": "Nominal simulation timing parameters; no manufacturer acceleration certification",
    }


def default_recipe(base_height=0.85, *, expected_count=16):
    if isinstance(expected_count, bool) or not isinstance(expected_count, int) or expected_count < 1:
        raise ValueError("Expected carton count must be a positive integer")
    return {
        "pose_backend": "foundationpose",
        "grasp_backend": "graspgen",
        "graspgen_num_grasps": 4096,
        "graspgen_model_profile": "legacy_single_cup",
        "graspgen_seed": 0,
        "source_selection_policy": "legacy",
        "transport_pose_policy": "visual_alignment",
        "known_target_stack_guard": False,
        "graspgen_approach_observations": 4,
        "source_zone_xy": [[0.205, -1.245], [1.045, -0.005]],
        "destination_zone_xy": [[0.205, 0.005], [1.045, 1.245]],
        "pallet_dimensions_xy": [0.8, 1.2],
        "pallet_deck_z_band": [0.08 - base_height, 0.23 - base_height],
        "home_tcp": [0.50, 0.0, 1.744 - base_height],
        "safe_clearance_z": 1.744 - base_height,
        "source_staging_y_m": 0.0,
        "source_staging_recovery_y_m": [],
        "commissioning_inspection_tcp": [0.425, -0.325, 1.744 - base_height],
        "carton_height_range": [0.15, 0.40],
        "expected_count": expected_count,
        "placement_mode": "legacy_grid",
        "max_recovery_attempts_per_stage": 2,
        "max_recovery_attempts_per_transfer": 4,
        "max_source_candidates_per_transfer": 12,
        "destination_preflight_candidates": 8,
        "max_stack_height_m": 1.2,
        "placement_xy_tolerance_m": 0.005,
        "placement_yaw_tolerance_deg": 0.5,
        "footprint_edge_allowance_m": 0.004,
        "minimum_observed_clearance_m": 0.002,
    }


def source_staging_parameters(recipe):
    """Validate commissioned source-observation stances without coercing input."""
    primary = recipe.get("source_staging_y_m", 0.)
    alternatives = recipe.get("source_staging_recovery_y_m", [])
    if not isinstance(alternatives, (list, tuple)) or len(alternatives) > 3:
        raise ValueError("Source staging recovery requires at most three commissioned Y coordinates")
    values = [primary, *alternatives]
    if any(isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value)
           or not -.35 <= value <= .20 for value in values):
        raise ValueError("Source staging Y must be finite numeric metres inside [-.35, .20]")
    if len(set(alternatives)) != len(alternatives):
        raise ValueError("Source staging recovery coordinates must be distinct")
    return float(primary), [float(value) for value in alternatives]


def vertical_speed_segments(start, goal, slow_distance, slow_first):
    """Keep the contact-adjacent part slow along the same vertical line."""
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    if (
        start.shape != (3,)
        or goal.shape != (3,)
        or not np.isfinite(np.r_[start, goal, slow_distance]).all()
        or slow_distance <= 0
    ):
        raise ValueError("Invalid vertical motion speed zone")
    if np.linalg.norm(goal[:2] - start[:2]) > 0.010:
        raise ValueError("Contact speed zoning requires a vertical motion")
    distance = float(np.linalg.norm(goal - start))
    if distance <= slow_distance:
        return [(goal, 0.05)]
    fraction = slow_distance / distance if slow_first else 1 - slow_distance / distance
    boundary = start + fraction * (goal - start)
    return [(boundary, 0.05 if slow_first else 0.12), (goal, 0.12 if slow_first else 0.05)]


def placement_descent_segments(start, goal, measured_height):
    """Approach the observed support gently through the final ten millimetres."""
    start, goal = np.asarray(start, dtype=float), np.asarray(goal, dtype=float)
    if (
        start.shape != (3,)
        or goal.shape != (3,)
        or not np.isfinite(np.r_[start, goal, measured_height]).all()
        or measured_height <= 0
        or np.linalg.norm(goal[:2] - start[:2]) > 0.010
        or goal[2] > start[2]
    ):
        raise ValueError("Supported placement requires a finite vertical descent")
    if start[2] - goal[2] <= 0.010:
        return [(goal, 0.01)]
    above_support = goal.copy()
    above_support[2] += 0.010
    return vertical_speed_segments(start, above_support, measured_height + 0.05 - 0.010, False) + [
        (goal, 0.01)
    ]


def placement_grid(pallet, observed_size, standard_dimensions):
    """Infer grid count from measured carton size; use declared pallet standard."""
    span = np.asarray(standard_dimensions, dtype=float)
    size = np.asarray(observed_size[:2], dtype=float)
    choices = []
    for angle, footprint in ((0.0, size), (np.pi / 2, size[::-1])):
        counts = np.floor((span + 0.025) / footprint).astype(int)
        if np.any(counts < 1) or np.any(counts > 8):
            continue
        capacity = int(np.prod(counts))
        # Erosion makes the observed rectangle slightly smaller than the carton.
        # A commissioned standard pallet fixes the slot pitch, not box poses.
        if np.any(span / counts < footprint - 0.008):
            continue
        utilization = float(np.prod(footprint) * capacity / np.prod(span))
        choices.append((capacity, utilization, angle, counts))
    if not choices:
        raise RuntimeError("Observed carton does not fit configured standard pallet")
    _, _, angle, counts = max(choices, key=lambda item: (item[0], item[1]))
    center = np.asarray(pallet["bounds"]).mean(axis=0)
    slots = np.array(
        [
            [
                center[0] + (ix + 0.5 - counts[0] / 2) * span[0] / counts[0],
                center[1] + (iy + 0.5 - counts[1] / 2) * span[1] / counts[1],
                pallet["deck_z"],
            ]
            for iy in range(counts[1])
            for ix in range(counts[0])
        ]
    )
    # Build each layer away from the robot first. A tall near-edge column can
    # intersect the upper arm while it reaches down to the source's bottom layer.
    # The positions come from the measured pallet, not spawned carton state.
    order = np.argsort(np.linalg.norm(slots[:, :2], axis=1))[::-1]
    slots = slots[order]
    rotation = Rotation.from_euler("z", angle).as_matrix() @ DOWN
    return slots, rotation, counts


def nearest_rectangular_rotation(desired, current):
    """A closed rectangular carton and six-cup tool have 180-degree yaw symmetry."""
    alternate = desired @ Rotation.from_euler("z", np.pi).as_matrix()
    return min(
        (desired, alternate),
        key=lambda rotation: Rotation.from_matrix(current.T @ rotation).magnitude(),
    )


def compensated_tcp_pose(tcp_pose, measured_payload_pose, desired_payload_pose):
    """Solve T_base_tcp * T_tcp_payload = T_base_desired_payload from sensors."""
    poses = [
        np.asarray(pose, dtype=float)
        for pose in (tcp_pose, measured_payload_pose, desired_payload_pose)
    ]
    for pose in poses:
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError("Payload compensation requires finite 4x4 transforms")
        if (
            not np.allclose(pose[3], [0, 0, 0, 1])
            or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
            or np.linalg.det(pose[:3, :3]) < 0.99
        ):
            raise ValueError("Payload compensation requires rigid transforms")
    tcp, measured, desired = poses
    tcp_to_payload = np.linalg.inv(tcp) @ measured
    if np.linalg.norm(tcp_to_payload[:3, 3]) > 0.050:
        raise RuntimeError("Observed suction-to-carton offset exceeds 50mm")
    return desired @ np.linalg.inv(tcp_to_payload), tcp_to_payload


def payload_alignment_error(measured, desired):
    """Translation and 180-degree-symmetric carton orientation errors."""
    rotation = nearest_rectangular_rotation(desired[:3, :3], measured[:3, :3])
    return {
        "xy_error_m": float(np.linalg.norm(measured[:2, 3] - desired[:2, 3])),
        "z_error_m": float(abs(measured[2, 3] - desired[2, 3])),
        "orientation_error_deg": float(
            np.rad2deg(Rotation.from_matrix(measured[:3, :3].T @ rotation).magnitude())
        ),
    }


class WarehousePolicy:
    def __init__(self, conn, output, recipe=None, limit=None, station=0):
        self.conn = conn
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.recipe = recipe or default_recipe()
        if type(self.recipe.get("known_target_stack_guard", False)) is not bool:
            raise ValueError("known_target_stack_guard must be an explicit boolean")
        if not 0. <= self.recipe.get("inspection_recovery_clearance_m", 0.) <= .05:
            raise ValueError("Inspection recovery clearance must be finite and between 0 and 50mm")
        for option, choices in (("spline_bound_mode", ("legacy_global", "interval_correlated")),
                                ("trajectory_payload_format", ("dense", "compact_spline", "curobo_v2"))):
            if self.recipe.get(option, choices[0]) not in choices:
                raise ValueError(f"Unknown {option}")
        source_staging_parameters(self.recipe)
        for key, choices in (("source_selection_policy", ("legacy", "fixed_top_row_major", "fixed_top_nearest")),
                             ("transport_pose_policy", ("visual_alignment", "source_pose_prediction"))):
            if self.recipe.get(key, choices[0]) not in choices:
                raise ValueError(f"Unknown {key}: {self.recipe[key]}")
        self.recipe.setdefault("motion_profile", "conservative")
        motion_timing_parameters(self.recipe["motion_profile"], 0.12)
        self.station = station
        expected = int(self.recipe["expected_count"])
        self.limit = expected if limit is None else int(limit)
        if not 1 <= self.limit <= expected:
            raise ValueError("Transfer limit must be between1 and expected pallet count")
        self.kin = Kinematics()
        self.perception = Perception(self.output / "perception", self.recipe)
        self.grasp_estimator = None
        self.curobo_planner = None
        self.tracking_feed = None
        self.tracking_object_id = None
        self.tracking_lifetimes = []
        self.model_startup = None
        self.grasp_backend = self.recipe.get("grasp_backend", "graspgen")
        if self.grasp_backend not in {"graspgen", "top_center"}:
            raise ValueError("Unknown suction grasp backend")
        if self.grasp_backend == "graspgen" and self.perception.pose_backend not in {"foundationpose", "wapr"}:
            raise ValueError("GraspGen integration requires an accepted learned metric pose")
        self.cached, self.events, self.completed = {}, [], []
        self.capture_rejections = []
        self.payload_alignment_events = []
        self.placement_corrections = []
        self.commissioning_events = []
        self.preplacement_captures = []
        self.verification_captures = []
        self.motion_settling_events = []
        self.trajectory_dispatch_count = 0
        self.recovery_events, self.recovery_counts = [], {}
        self.excluded_source_candidates, self.selection_events = [], []
        self.stage_timings = []
        self.last_failure = None
        self.sealed_payload_relation = None
        self.placement_history, self.placement_plans = [], []
        self.excluded_placement_keys = []
        self.transport_phase = "before_motion"
        self.grid_counts = None
        self.online_planner = None
        self.observation_requests = 0
        self.rotation = DOWN.copy()
        self.clearance = float(self.recipe["safe_clearance_z"])
        self.inspection_z = float(self.recipe.get("payload_observation_z", self.clearance))
        self.nominal_inspection_z = self.inspection_z
        if not np.isfinite(self.inspection_z) or self.inspection_z > self.clearance:
            raise ValueError("Payload inspection height must be finite and no higher than transit")
        self.slots = None
        self.supports = None
        self.tool_registry = ToolRegistry()
        for name in (
            "select",
            "approach",
            "grasp",
            "lift",
            "transport",
            "place",
            "verify",
            "finish",
            "diagnose",
            "reobserve",
            "replan",
            "safe_abort",
        ):
            self.tool_registry.register_callable(
                "warehouse." + name,
                self.stage_callable(name),
                summary=getattr(self, name).__doc__ or name,
            )
        if self.recipe.get("prewarm_models", False):
            preload_started = time.perf_counter()
            perception_ready = self.perception.prewarm_models()
            grasp_ready = (self.ensure_grasp_estimator().prewarm()
                           if self.grasp_backend == "graspgen" else None)
            planner_ready = None
            if self.recipe.get('trajectory_mode') == 'curobo_v2':
                planner_ready = self.ensure_curobo_planner().ready
            self.model_startup = {"wall_seconds": time.perf_counter() - preload_started,
                                  "perception": perception_ready, "graspgen": grasp_ready,
                                  'curobo_v2': planner_ready,
                                  "scope": "Startup loading is included in total process time"}
            (self.output / "model_startup.json").write_text(json.dumps(self.model_startup, indent=2) + "\n")
        if self.recipe.get('graph_profile', 'legacy') == 'atomic':
            from atomic_skills import install_atomic_skills
            install_atomic_skills(self)
        self.observe()
        if self.recipe.get("tracking_stream_descriptor"):
            from tracking_feed import PolicyTrackingFeed

            descriptor = json.loads(Path(self.recipe["tracking_stream_descriptor"]).read_text())
            self.tracking_feed = PolicyTrackingFeed(descriptor, self.perception, self.kin,
                                                   self.output / "perception/tracking")

    def begin_object_tracking(self, observation):
        if getattr(self, "tracking_feed", None) is None:
            return
        self.end_object_tracking("new_selection")
        object_id = f"h{self.station + 1}_transfer{len(self.completed):03d}_selection{len(self.selection_events):03d}"
        name = self.current["camera"]
        self.perception.begin_tracking(object_id=object_id, frame=observation["cameras"][name],
                                       obj=self.current, camera_id=name, timestamp_s=observation["timestamp_s"])
        self.tracking_object_id = object_id
        self.tracking_feed.begin(object_id, self.current["pose"], self.current["model_dimensions_m"], name)
        self.request("tracking_control", object_id=object_id)

    def tracking_context(self, camera_id, observation):
        object_id = getattr(self, "tracking_object_id", None)
        return ({"object_id": object_id, "camera_id": camera_id, "timestamp_s": observation["timestamp_s"]}
                if object_id is not None else {})

    def end_object_tracking(self, reason):
        object_id = getattr(self, "tracking_object_id", None)
        if object_id is None:
            return
        snapshot = self.perception.tracking_snapshot(object_id=object_id,
            now_s=float(getattr(self, "last_sensor_state", {}).get("timestamp_s", self.cached["timestamp_s"])))
        self.tracking_lifetimes.append({"object_id": object_id, "reason": reason,
                                       **{key: value for key, value in snapshot.items() if key != "result"}})
        self.tracking_feed.end()
        self.perception.end_tracking(reason)
        self.tracking_object_id = None
        self.request("tracking_control", object_id=None)

    def request(self, op, **kwargs):
        releasing_tracked_object = (op == "vacuum" and kwargs.get("closed") is False
            and getattr(self, "tracking_object_id", None) is not None
            and getattr(self, "tracking_feed", None) is not None
            and getattr(self, "grasp_tcp_to_top", None) is not None)
        if releasing_tracked_object:
            # Release itself advances physics. Frames produced before its reply
            # must already use the release location, rather than the source seed.
            self.tracking_feed.set_stationary(self.kin.fk(self.q) @ self.grasp_tcp_to_top)
        self.conn.send({"op": op, **kwargs})
        response = self.conn.recv()
        if not response.get("ok"):
            raise RuntimeError(response.get("error", "Sensor adapter failed"))
        value = response["data"]
        self.last_sensor_state = {key: value[key] for key in
                                  ("timestamp_s", "vacuum_ok", "joint_positions", "joint_velocities")
                                  if key in value}
        if "joint_positions" in value:
            self.q = np.asarray(value["joint_positions"], dtype=float)
        if "joint_velocities" in value:
            self.qd = np.asarray(value["joint_velocities"], dtype=float)
        if releasing_tracked_object:
            self.tracking_feed.set_stationary(self.kin.fk(self.q) @ self.grasp_tcp_to_top)
        return value

    def stage_callable(self, name):
        method = getattr(self, name)

        @wraps(method)
        def execute():
            return self.run_stage(name, method)
        return execute

    def recovery_record(self, event, **fields):
        """Append immutable, inspectable sensor evidence for each recovery edge."""
        state = getattr(self, "last_sensor_state", getattr(self, "cached", {}))
        record = {"event": event, "sequence": len(self.recovery_events),
                  "transfer": len(self.completed),
                  "timestamp_s": state.get("timestamp_s"),
                  "vacuum_ok": state.get("vacuum_ok"), **fields}
        record = json.loads(json.dumps(record, default=lambda value: value.tolist()
                                       if isinstance(value, np.ndarray) else str(value)))
        self.recovery_events.append(record)
        with (self.output / "recovery_events.jsonl").open("a") as stream:
            stream.write(json.dumps(record) + "\n")
        return record

    def run_stage(self, name, method):
        """Keep failures real graph errors; save evidence before on_error routing."""
        started = time.perf_counter()
        transfer_at_start = len(self.completed)
        succeeded = False
        try:
            result = {"route": "next", **method()}
            succeeded = True
            return result
        except Exception as exc:
            # Verification can contain a one-shot corrective regrasp. Preserve
            # its physical alignment phase so the existing transport recovery
            # edge changes the held view instead of restarting verification.
            nested_alignment = name == "verify" and self.recoverable_correction_observation(exc)
            if name == "transport" and isinstance(
                    exc, (DestinationPreflightError, ObservedCandidatesExhausted,
                          PreflightAlternativesExhausted, NoObservedPlacementError)):
                details = getattr(exc, "evidence", {})
                first = details.get("first_rejection", details)
                if getattr(self, "initial_destination_failure", None) is None:
                    self.initial_destination_failure = {
                        "error_type": type(exc).__name__,
                        "cause_type": first.get("cause_type", type(exc).__name__),
                        "failed_leg": first.get("failed_leg"),
                        "candidate_key": first.get("candidate_key"),
                        "timestamp_s": self.before_placement.get("timestamp_s"),
                        "observed_support_failure": (details if isinstance(exc, NoObservedPlacementError)
                                                     else None),
                    }
            self.last_failure = self.recovery_record(
                "failure", stage="transport" if nested_alignment else name,
                graph_stage=name, error=str(exc), error_type=type(exc).__name__,
                error_details=getattr(exc, "evidence", None) if isinstance(
                    exc, (DestinationPreflightError, SourceCandidateError, PreflightAlternativesExhausted,
                          ObservedCandidatesExhausted, NoObservedPlacementError, IKPlanningError)
                ) else None,
                initial_destination_failure=(getattr(self, "initial_destination_failure", None)
                                             if name == "transport" else None),
                joint_positions=getattr(self, "q", None),
                joint_velocities=getattr(self, "qd", None),
                transport_phase=getattr(self, "transport_phase", "before_motion"),
                inspection_evidence=getattr(self, "last_inspection_evidence", None),
                preplacement_raw_captures=getattr(self, "before_placement_capture_paths", {}),
            )
            raise
        finally:
            if not hasattr(self, "stage_timings"):
                self.stage_timings = []
            entry = {"stage": name, "transfer": transfer_at_start, "success": succeeded,
                     "wall_seconds": time.perf_counter() - started}
            self.stage_timings.append(entry)
            with (self.output / "stage_timings.jsonl").open("a") as stream:
                stream.write(json.dumps(entry) + "\n")

    def diagnose(self):
        """Classify the recorded failure and spend a finite sensor-recovery budget."""
        failure = self.last_failure or {}
        stage, message = failure.get("stage", "unknown"), failure.get("error", "")
        vacuum = failure.get("vacuum_ok")
        key = f"{len(self.completed)}:{stage}"
        if stage == "transport" and failure.get("error_type") == "HeldPoseUnobservableError":
            key = f"{len(self.completed)}:held_observation"
        attempts = self.recovery_counts.get(key, 0)
        total = sum(value for name, value in self.recovery_counts.items()
                    if name.startswith(f"{len(self.completed)}:") and not name.endswith(":source_candidate"))
        retryable = False
        if stage == "select":
            retryable = any(token in message.lower() for token in
                            ("no visible source", "unobservable", "healthy rgb-d"))
            if failure.get("error_type") == "SourceCandidateError":
                proof = failure.get("error_details") or {}
                retryable = (proof.get("dispatch_count_delta") == 0
                             and proof.get("candidate") is not None
                             and vacuum is not True)
        elif stage == "grasp":
            retryable = "did not confirm a seal" in message and vacuum is False
        elif stage == "lift" and vacuum is True:
            retryable = "height could not be measured" in message or "healthy RGB-D" in message
        elif stage == "transport" and vacuum is True:
            retryable = any(token in message for token in
                            ("swept volume", "Held carton pose unobservable", "measurements disagree",
                             "No observed destination clearance", "No observed supported placement"))
            retryable = retryable or "healthy RGB-D" in message
            proof = failure.get("error_details") or {}
            if failure.get("error_type") == "DestinationPreflightError":
                retryable = (
                    failure.get("transport_phase") == "before_motion"
                    and proof.get("phase_at_start") == "before_motion"
                    and proof.get("dispatch_count_delta") == 0
                    and proof.get("dispatch_count_at_start") == proof.get("dispatch_count_at_failure")
                    and proof.get("dispatch_count_at_failure") == getattr(self, "trajectory_dispatch_count", 0)
                    and proof.get("candidate_key") == getattr(self, "placement_plan", {}).get("key")
                    and getattr(self, "online_planner", None) is not None
                )
            elif failure.get("error_type") == "ObservedCandidatesExhausted":
                boundary = proof.get("boundary", {})
                rejections = proof.get("rejections", [])
                count = getattr(self, "trajectory_dispatch_count", 0)
                retryable = (
                    failure.get("transport_phase") == "before_motion"
                    and getattr(self, "transport_phase", "before_motion") == "before_motion"
                    and boundary.get("phase") == "before_motion"
                    and type(boundary.get("dispatch_count")) is int
                    and boundary["dispatch_count"] == count
                    and bool(rejections)
                    and all(item.get("phase_at_start") == "before_motion"
                            and item.get("dispatch_count_at_start") == count
                            and item.get("dispatch_count_at_failure") == count
                            and item.get("dispatch_count_delta") == 0 for item in rejections)
                    and any(item.get("failed_leg") in SENSOR_REJECTION_LEGS for item in rejections)
                    and getattr(self, "online_planner", None) is not None
                )
        elif stage == "verify" and vacuum is False:
            retryable = "center unobservable" in message or "healthy RGB-D" in message
        alternate_source = stage == "select" and failure.get("error_type") == "SourceCandidateError"
        if alternate_source:
            key = f"{len(self.completed)}:source_candidate"
            attempts = self.recovery_counts.get(key, 0)
            visible_count = int((failure.get("error_details") or {}).get("selection", {}).get("top_layer_candidates", 1))
            limit = min(visible_count, int(self.recipe.get("max_source_candidates_per_transfer", 12)))
            exhausted = attempts >= max(0, limit - 1)
        else:
            exhausted = (attempts >= int(self.recipe.get("max_recovery_attempts_per_stage", 2))
                         or total >= int(self.recipe.get("max_recovery_attempts_per_transfer", 4)))
        route = "retry" if retryable and not exhausted else "abort"
        reason = ("recovery_budget_exhausted" if exhausted else
                  "alternate_source_candidate" if retryable and alternate_source else
                  "fresh_sensor_evidence_required" if retryable else "unsafe_or_unclassified_failure")
        if route == "retry":
            self.recovery_counts[key] = attempts + 1
        return self.recovery_record("diagnose", stage=stage, route=route, reason=reason,
                                    error=message, retry_number=attempts + (route == "retry"),
                                    initial_destination_failure=failure.get("initial_destination_failure"),
                                    transfer_retry_count=total + (route == "retry" and not alternate_source),
                                    source_candidate_retry_count=(attempts + (route == "retry") if alternate_source else
                                                                  self.recovery_counts.get(f"{len(self.completed)}:source_candidate", 0)))

    def reobserve(self):
        """Change a safely checked held view when needed, then capture fresh RGB-D."""
        previous = self.last_failure
        pose_change = None
        self._recovery_source_view_change = None
        if (previous.get("stage") == "transport"
                and previous.get("transport_phase") == "alignment"
                and "Held carton pose unobservable" in previous.get("error", "")):
            pose_change = self.change_payload_observation_pose()
        elif (previous.get("stage") == "transport"
              and previous.get("transport_phase") == "before_motion"
              and source_staging_parameters(self.recipe)[1]
              and self.has_unknown_inspection_rejection(previous)):
            pose_change = self.change_source_observation_stance()
        observation = self.observe()
        paths = {}
        (self.output / "perception").mkdir(parents=True, exist_ok=True)
        for name, frame in self.frames(observation):
            path = self.output / "perception" / f"recovery_{len(self.recovery_events):03d}_{name}.npz"
            savez_observation(path, **frame, timestamp_s=observation["timestamp_s"],
                                joint_positions=observation["joint_positions"],
                                tcp_pose=self.kin.fk(observation["joint_positions"]))
            paths[name] = str(path.relative_to(self.output))
        self.recovery_observation, self.recovery_capture_paths = observation, paths
        if previous.get("timestamp_s") is not None and observation["timestamp_s"] <= previous["timestamp_s"]:
            raise RuntimeError("Recovery observation is not newer than the failed sensor state")
        if previous["stage"] in {"lift", "transport"} and not observation["vacuum_ok"]:
            raise RuntimeError("Vacuum lost during recovery observation")
        if self._recovery_source_view_change is not None:
            # Revalidate the exposed support from this actual new view before
            # a new destination path is considered. The sealed relation stays
            # fixed and no new learned contact is synthesized.
            self._recovery_source_view_change["source_height_recheck"] = self.measure_lifted_carton(observation)
        return self.recovery_record("reobserve", stage=previous["stage"], route="next", raw_captures=paths,
                                    joint_positions=observation["joint_positions"], observation_pose_change=pose_change)

    @staticmethod
    def has_unknown_inspection_rejection(failure):
        proof = failure.get("error_details") or {}
        if failure.get("error_type") == "DestinationPreflightError":
            rejected = [proof]
        elif failure.get("error_type") == "ObservedCandidatesExhausted":
            rejected = proof.get("rejections", [])
        else:
            return False
        for item in rejected:
            measured = item.get("measured_clearance", {})
            if (item.get("failed_leg") == "inspection_clearance"
                    and measured.get("obstacle_points") == 0
                    and measured.get("passed") is False
                    and isinstance(measured.get("required_cells"), int)
                    and isinstance(measured.get("observed_free_cells"), int)
                    and measured["observed_free_cells"] < measured["required_cells"]):
                return True
        return False

    def change_source_observation_stance(self):
        """Move once at source clearance, before any destination dispatch."""
        _, alternatives = source_staging_parameters(self.recipe)
        failure = self.last_failure
        proof = failure.get("error_details") or {}
        failed_count = (proof.get("dispatch_count_at_failure")
                        if failure.get("error_type") == "DestinationPreflightError"
                        else proof.get("boundary", {}).get("dispatch_count"))
        count = getattr(self, "trajectory_dispatch_count", 0)
        if (getattr(self, "transport_phase", None) != "before_motion"
                or failure.get("transport_phase") != "before_motion"
                or type(failed_count) is not int or failed_count != count
                or not self.has_unknown_inspection_rejection(failure)):
            raise RuntimeError("Source view change requires a zero-dispatch unknown-space failure")
        if (self.recipe.get("trajectory_mode") not in ("single_ik_spline", "curobo_v2")
                or self.recipe.get("inspection_volume") != "upright_yaw"):
            raise RuntimeError("Source view change requires the checked spline and loaded tilt guard")
        state = self.request("wait", steps=1)
        if state.get("vacuum_ok") is not True:
            raise RuntimeError("Vacuum not confirmed before source view change")
        relation = getattr(self, "sealed_payload_relation", None)
        if not relation or not relation.get("accepted"):
            raise RuntimeError("Source view change requires the accepted sealed-payload relation")
        actual = self.kin.fk(self.q)
        if (abs(actual[2, 3] - self.clearance) > .002
                or abs(actual[0, 3] - self.pick[0]) > .002
                or np.max(np.abs(self.qd)) >= .01):
            raise RuntimeError("Source view change must start stopped at the source clearance stance")
        visited = getattr(self, "_source_observation_stances", [])
        rejected = []
        for y in alternatives:
            if abs(y - actual[1, 3]) <= .002 or any(abs(y - old) < .002 for old in visited):
                continue
            goal = np.array([actual[0, 3], y, self.clearance])
            start_q = self.q.copy()
            self.transport_phase = "observation_view"
            try:
                # move plans one endpoint IK and checks all sampled FK/tilt
                # before its single dispatch; no preliminary repeated solve.
                self.move(goal, rotation=actual[:3, :3], linear=True, speed_m_s=.05,
                          require_vacuum=True)
            except IKPlanningError as exc:
                if getattr(self, "trajectory_dispatch_count", 0) != count:
                    raise
                self.transport_phase = "before_motion"
                rejected.append({"goal": goal.tolist(), "error": str(exc),
                                 "evidence": getattr(exc, "evidence", None)})
                continue
            end_count = getattr(self, "trajectory_dispatch_count", 0)
            if end_count != count + 1:
                raise RuntimeError("Source view change exceeded its single-dispatch boundary")
            self.transport_phase = "before_motion"
            self._source_observation_stances = [*visited, y]
            result = {"method": "source_clearance_observation_stance_v1",
                      "transfer": len(self.completed), "goal": goal.tolist(),
                      "start_q": start_q.tolist(), "end_q": self.q.tolist(),
                      "dispatch_count_at_start": count, "dispatch_count_at_end": end_count,
                      "command_sequence": count, "failed_observation_timestamp_s":
                      self.before_placement["timestamp_s"], "prior_ik_rejections": rejected,
                      "reason": "change_robot_occlusion_before_fresh_rgbd",
                      "scope": "commissioned source-clearance leg; not destination transit replay"}
            self._recovery_source_view_change = result
            return result
        raise RuntimeError("No remaining reachable commissioned source observation stance")

    def change_payload_observation_pose(self):
        """Try unseen anchor-relative yaws that fit a camera before checked motion."""
        state = self.request("wait", steps=1)
        if state.get("vacuum_ok") is not True:
            raise RuntimeError("Vacuum not confirmed before observation-pose change")
        relation = getattr(self, "sealed_payload_relation", None)
        if not relation or not relation.get("accepted"):
            raise RuntimeError("Observation-pose change requires the accepted sealed-payload relation")
        actual_tcp = self.kin.fk(self.q)
        tcp_to_top = np.asarray(relation["tcp_to_top"], dtype=float)
        actual_top = actual_tcp @ tcp_to_top
        if (np.linalg.norm(actual_top[:2, 3] - self.destination[:2]) > .05
                or abs(actual_top[2, 3] - self.inspection_z) > .01):
            raise RuntimeError("Held payload outside checked inspection volume; observation motion refused")
        # The existing sphere contains every payload yaw and the calibrated
        # tool assembly. Check it using the saved unobstructed destination view.
        clearance = self.check_inspection_clearance(self.inspection_z - .01)
        frames = self.frames()
        if not frames:
            raise ValueError("Observation-pose change requires calibrated camera frames")
        dimensions = self.current.get("model_dimensions_m", self.current["size"])
        # Validate every camera, even if another already contains the model.
        # Malformed calibration is fatal, not an unavailable view to skip.
        for _, frame in frames:
            certify_cuboid_frustum(frame, actual_top, dimensions)
        view_state = getattr(self, "_payload_observation_view_state", None)
        if (view_state is None or view_state["seal_relation"] is not relation
                or view_state["transfer"] != len(self.completed)):
            capture_q = np.asarray(self.cached["joint_positions"], dtype=float)
            if capture_q.shape != (6,) or not np.isfinite(capture_q).all():
                raise ValueError("First failed held view requires finite capture encoders")
            anchor = self.kin.fk(capture_q) @ tcp_to_top
            view_state = {
                "seal_relation": relation, "transfer": len(self.completed),
                "anchor_top_pose": anchor.copy(),
                "anchor_capture_timestamp_s": self.cached["timestamp_s"],
                "visited_rotations": [anchor[:3, :3].copy()],
            }
            self._payload_observation_view_state = view_state

        def visited(rotation):
            # Full SO(3), with the existing 0.5-degree tracking tolerance.
            # A half turn is a different camera view despite placement symmetry.
            return any(np.rad2deg(Rotation.from_matrix(old.T @ rotation).magnitude()) <= .5
                       for old in view_state["visited_rotations"])

        if not visited(actual_top[:3, :3]):
            view_state["visited_rotations"].append(actual_top[:3, :3].copy())
        anchor = view_state["anchor_top_pose"]
        anchor_yaw = np.arctan2(anchor[1, 0], anchor[0, 0])
        actual_yaw = np.arctan2(actual_top[1, 0], actual_top[0, 0])
        context = {
            "anchor_top_pose": anchor.tolist(),
            "anchor_capture_timestamp_s": view_state["anchor_capture_timestamp_s"],
            "seal_timestamp_s": relation.get("timestamp_s"),
            "frustum_capture_timestamp_s": self.cached["timestamp_s"],
            "fixed_payload_center_m": actual_top[:3, 3].tolist(),
        }
        rejected = []
        for angle in (180., 20., -20., 90., -90., 40., -40.):
            delta = anchor_yaw + np.deg2rad(angle) - actual_yaw
            delta = np.arctan2(np.sin(delta), np.cos(delta))
            changed_top = actual_top.copy()
            # Preserve current measured/predicted center and tilt: yaw only.
            changed_top[:3, :3] = Rotation.from_euler("z", delta).as_matrix() @ actual_top[:3, :3]
            attempt = {"anchor_yaw_offset_deg": angle, "yaw_change_deg": float(np.rad2deg(delta))}
            if visited(changed_top[:3, :3]):
                rejected.append({**attempt, "reason": "visited_orientation"})
                continue
            frustum = {name: certify_cuboid_frustum(frame, changed_top, dimensions)
                       for name, frame in frames}
            if not any(evidence["visible"] for evidence in frustum.values()):
                rejected.append({**attempt, "reason": "camera_frustum", "frustum": frustum})
                continue
            command = changed_top @ np.linalg.inv(tcp_to_top)
            try:
                self.plan_trajectory(command[:3, 3], rotation=command[:3, :3], linear=True,
                                     speed_m_s=.05)
            except IKPlanningError as exc:
                rejected.append({**attempt, "reason": "ik_unreachable", "error": str(exc),
                                 "frustum": frustum})
                continue
            # No trajectory dispatch until clearance, calibrated FOV and IK pass.
            self.move(command[:3, 3], rotation=command[:3, :3], linear=True,
                      speed_m_s=.05, require_vacuum=True)
            view_state["visited_rotations"].append(changed_top[:3, :3].copy())
            return {**context, **attempt, "tcp_pose": command.tolist(), "frustum": frustum,
                    "reason": "change_tool_and_arm_occlusion_before_fresh_rgbd",
                    "clearance": clearance, "candidate_rejections": rejected,
                    "ik_rejections": [item for item in rejected if item["reason"] == "ik_unreachable"],
                    "raw_clearance_captures": self.before_placement_capture_paths,
                    "pose_source": "accepted_seal_relation_and_joint_encoders"}
        self.recovery_record("observation_view_exhausted", **context, candidate_rejections=rejected)
        reasons = [{"anchor_yaw_offset_deg": item["anchor_yaw_offset_deg"], "reason": item["reason"]}
                   for item in rejected]
        raise RuntimeError("No reachable calibrated observation pose: " + json.dumps(reasons))

    def replan(self):
        """Retry perception at the current pose, or replan before loaded motion."""
        stage = self.last_failure["stage"]
        observation = self.recovery_observation
        exclusion_refresh = None
        if stage == "grasp":
            if observation["vacuum_ok"]:
                raise RuntimeError("Uncertain delayed seal; recovery may not retreat or release")
            self.request("vacuum", closed=False)
            self.sealed_payload_relation = None
            actual = self.kin.fk(self.q)[:3, 3]
            self.move_vertical_zoned([*actual[:2], self.clearance], .05, slow_first=True)
            route = "select"
        elif stage == "lift":
            self._resume_lift_observation_only = True
            route = "lift"
        elif stage == "transport":
            # A failed in-hand observation is retried in place. Destination
            # support remains the saved view from before the arm occluded it.
            if getattr(self, "transport_phase", "before_motion") == "before_motion":
                previous_timestamp = getattr(self, "before_placement", {}).get("timestamp_s")
                proof = self.last_failure.get("error_details") or {}
                count = getattr(self, "trajectory_dispatch_count", 0)
                view_change = getattr(self, "_recovery_source_view_change", None)
                proof_count = count
                if view_change is not None:
                    if (view_change.get("method") != "source_clearance_observation_stance_v1"
                            or view_change.get("transfer") != len(self.completed)
                            or view_change.get("dispatch_count_at_end") != count
                            or view_change.get("dispatch_count_at_start") != count - 1
                            or view_change.get("failed_observation_timestamp_s") != previous_timestamp
                            or not view_change.get("source_height_recheck")):
                        raise RuntimeError("Source observation recovery motion receipt is invalid")
                    proof_count = view_change["dispatch_count_at_start"]
                # Explicit preflight proof supplies exclusions. Merely having
                # a placement_plan does not mean that candidate was rejected.
                if self.last_failure.get("error_type") == "DestinationPreflightError":
                    if (proof.get("phase_at_start") != "before_motion"
                            or proof.get("dispatch_count_at_start") != proof_count
                            or proof.get("dispatch_count_at_failure") != proof_count
                            or proof.get("dispatch_count_delta") != 0):
                        raise RuntimeError("Destination recovery refused after a motion boundary change")
                    failed_keys = [proof["candidate_key"]]
                elif self.last_failure.get("error_type") == "ObservedCandidatesExhausted":
                    if (proof.get("boundary", {}).get("phase") != "before_motion"
                            or proof.get("boundary", {}).get("dispatch_count") != proof_count):
                        raise RuntimeError("Destination recovery refused after a motion boundary change")
                    failed_keys = proof["excluded_keys"]
                else:
                    failed_keys = []
                exclusions = getattr(self, "excluded_placement_keys", []) + failed_keys
                exclusion_refresh = refresh_observation_exclusions(
                    exclusions, getattr(self, "destination_rejection_scopes", []),
                    previous_timestamp=previous_timestamp,
                    fresh_timestamp=observation.get("timestamp_s"),
                )
                self.excluded_placement_keys = exclusion_refresh["retained_keys"]
                self.before_placement = observation
                self.before_placement_capture_paths = self.recovery_capture_paths
            route = "transport"
        elif stage == "select":
            proof = self.last_failure.get("error_details") or {}
            if self.last_failure.get("error_type") == "SourceCandidateError":
                candidate = proof["candidate"]
                if not hasattr(self, "excluded_source_candidates"):
                    self.excluded_source_candidates = []
                self.excluded_source_candidates.append({**candidate, "transfer": len(self.completed),
                                                        "reason": proof["reason"]})
            route = "select"
        elif stage == "verify":
            route = stage
        else:
            route = "abort"
        return self.recovery_record("replan", stage=stage, route=route,
                                    raw_captures=self.recovery_capture_paths,
                                    placement_exclusion_refresh=exclusion_refresh,
                                    excluded_source_candidates=getattr(self, "excluded_source_candidates", []),
                                    excluded_placement_keys=getattr(self, "excluded_placement_keys", []))

    def safe_abort(self):
        """Stop issuing motion at the command boundary and preserve the vacuum state."""
        # Never drop an uncertain payload or command a blind home/retract path.
        # The plant's trajectory RPC has already returned at this boundary.
        try:
            state = self.request("wait", steps=24)
            speed = float(np.max(np.abs(self.qd)))
            stopped = bool(np.isfinite(speed) and speed < .01)
            evidence = {"vacuum_ok": state.get("vacuum_ok"), "max_joint_speed_rad_s": speed,
                        "encoder_stop_confirmed": stopped}
        except Exception as exc:
            evidence = {"encoder_stop_confirmed": False, "feedback_error": str(exc)}
        return self.recovery_record("abort", route="next", success=False,
                                    reason="bounded_recovery_stopped", last_failure=self.last_failure,
                                    action="no_further_motion_vacuum_unchanged", **evidence)

    def observe(self, *, update_state=True, request_fn=None):
        # The optional prefetch transport owns only observation IPC while
        # select runs models. Shared model clocks/encoder state stay unchanged
        # until the main thread joins that transport. Health/retry rules match.
        if not update_state and request_fn is None:
            raise ValueError("Read-only observation requires an isolated request transport")
        request_fn = self.request if request_fn is None else request_fn
        for attempt in range(1, 4):
            observation = validate_observation(request_fn("observe"))
            self.observation_requests += 1
            health = {}
            for name, frame in observation["cameras"].items():
                depth = np.asarray(frame["depth"])
                health[name] = {
                    "valid_depth_pixels": int(np.count_nonzero(np.isfinite(depth) & (depth > 0))),
                    "rgb_std": float(np.std(frame["rgb"])),
                }
            if {"source", "target"}.issubset(health) and all(
                item["valid_depth_pixels"] >= 100 and item["rgb_std"] >= 1
                for item in health.values()
            ):
                if update_state:
                    self.cached = observation
                    self.perception.capture_timestamp = observation["timestamp_s"]
                return observation
            record = {
                "observation_request": self.observation_requests,
                "attempt": attempt,
                "timestamp_s": float(observation["timestamp_s"]),
                "camera_health": health,
                "raw_frames": [],
            }
            for name, frame in observation["cameras"].items():
                path = (
                    self.output / f"capture_rejected_{len(self.capture_rejections):03d}_{name}.npz"
                )
                savez_observation(path, **frame, timestamp_s=observation["timestamp_s"])
                record["raw_frames"].append(path.name)
            self.capture_rejections.append(record)
            (self.output / "capture_rejections.json").write_text(
                json.dumps(self.capture_rejections, indent=2)
            )
            print("CAPTURE_REJECTED", json.dumps(record), flush=True)
        raise RuntimeError("No healthy RGB-D observation after 3 fresh capture attempts")

    def get_observation(self):
        return copy.deepcopy(self.cached)

    def frames(self, observation=None):
        return list((observation or self.cached)["cameras"].items())

    def ensure_curobo_planner(self):
        if getattr(self, 'curobo_planner', None) is None:
            from curobo_v2.client import CuroboV2Client
            python = self.recipe.get('curobo_python',
                                     '@@CUROBO_PYTHON@@')
            self.curobo_planner = CuroboV2Client(python, self.output / 'curobo_v2')
        return self.curobo_planner

    def plan_with_payload(self, *args, loaded, support_contact_role=None, **kwargs):
        previous = getattr(self, '_planning_loaded', False)
        previous_role = getattr(self, '_planning_support_role', None)
        self._planning_loaded = loaded
        self._planning_support_role = support_contact_role
        try:
            return self.plan_trajectory(*args, **kwargs)
        finally:
            self._planning_loaded = previous
            self._planning_support_role = previous_role

    def plan_trajectory(self, position, rotation=None, linear=False, speed_m_s=0.12, start_q=None,
                        speed_zones=None):
        """Build the exact commanded path without issuing commands or changing state."""
        timing = motion_timing_parameters(
            getattr(self, "recipe", {}).get("motion_profile", "conservative"), speed_m_s
        )
        rotation = self.rotation if rotation is None else rotation
        goal = np.asarray(position, dtype=float)
        measured_start = start_q is None
        start_q = self.q if start_q is None else np.asarray(start_q, dtype=float)
        mode = getattr(self, "recipe", {}).get("trajectory_mode", "segmented_ik")
        if mode not in ("segmented_ik", "single_ik_spline", 'curobo_v2'):
            raise ValueError(f"Unknown trajectory mode: {mode}")
        if mode == 'curobo_v2':
            from planning_scene import attached_payload, observed_world
            from policy_support_contact import issue_support_contact
            from curobo_v2.client import CuroboPlanningError
            start_qd = np.asarray(self.qd) if measured_start else np.zeros(6)
            world, payload = observed_world(self), attached_payload(self)
            contact, authority = issue_support_contact(
                self, getattr(self, '_planning_support_role', None), world, payload)
            try:
                plan = self.ensure_curobo_planner().plan(
                    start_q, goal, np.asarray(rotation),
                    speed_limit_m_s=timing['effective_speed_limit_m_s'],
                    joint_velocity_fraction=timing['joint_velocity_fraction'],
                    linear=linear, speed_zones=speed_zones,
                    start_qd=start_qd,
                    world=world, payload=payload, support_contact=contact,
                    policy_observation_receipt_sha256=authority)
            except CuroboPlanningError as exc:
                error = IKPlanningError(str(exc))
                error.evidence = getattr(exc, 'evidence', {})
                raise error from exc
            return plan
        if mode == "single_ik_spline":
            size = np.asarray(getattr(self, "current", {}).get("size", [0., 0., 0.]), dtype=float)
            payload_radius = float(np.linalg.norm([size[0]/2, size[1]/2, size[2]]) + .05) if np.any(size) else 0.
            try:
                zone_timings = [] if speed_zones is None else [motion_timing_parameters(
                    getattr(self, "recipe", {}).get("motion_profile", "conservative"), item["speed_m_s"]
                ) for item in speed_zones]
                zones = None if speed_zones is None else [
                    {"end_fraction": item["end_fraction"],
                     "speed_m_s": zone_timing["effective_speed_limit_m_s"]}
                    for item, zone_timing in zip(speed_zones, zone_timings, strict=True)
                ]
                joint_fraction = min([timing["joint_velocity_fraction"],
                                      *[item["joint_velocity_fraction"] for item in zone_timings]])
                plan = plan_single_ik_spline(
                    self.kin, start_q, goal, np.asarray(rotation),
                    speed_limit_m_s=timing["effective_speed_limit_m_s"],
                    joint_velocity_fraction=joint_fraction,
                    linear=linear, payload_radius_m=payload_radius, speed_zones=zones,
                    **({"bound_mode": self.recipe["spline_bound_mode"]}
                       if self.recipe.get("spline_bound_mode", "legacy_global") != "legacy_global" else {}),
                )
            except SplinePlanningError as exc:
                error = IKPlanningError(str(exc))
                error.evidence = exc.evidence
                raise error from exc
            plan["motion_timing"] = {**timing, **plan["spline_evidence"],
                                     "joint_duration_factor": 1.0,
                                     "explicit_bound_retiming": True}
            return plan
        if speed_zones is not None:
            raise ValueError("Spatial speed zones require single_ik_spline mode")
        start_pose = self.kin.fk(start_q)
        start = start_pose[:3, 3]
        rotation_delta = Rotation.from_matrix(start_pose[:3, :3].T @ rotation).as_rotvec()
        q0 = start_q.copy()
        trajectories = []
        count = (
            max(
                1,
                int(np.ceil(np.linalg.norm(goal - start) / 0.025)),
                int(np.ceil(np.linalg.norm(rotation_delta) / np.deg2rad(5))),
            )
            if linear
            else 1
        )
        for fraction in np.linspace(0, 1, count + 1)[1:]:
            intermediate_rotation = (
                start_pose[:3, :3] @ Rotation.from_rotvec(rotation_delta * fraction).as_matrix()
            )
            try:
                q1 = self.kin.solve(
                    start + (goal - start) * fraction, q0, rotation=intermediate_rotation
                )
            except RuntimeError as exc:
                if str(exc).startswith("Unreachable TCP target "):
                    raise IKPlanningError(str(exc)) from exc
                raise
            seconds = max(0.11, float(np.max(np.abs(q1 - q0) / (
                timing["joint_velocity_fraction"] * self.kin.velocity))) * timing["joint_duration_factor"])
            # Cubic interpolation has a peak speed 1.5 times its average.
            seconds = max(seconds, 1.5 * np.linalg.norm(goal - start) / count
                          / timing["effective_speed_limit_m_s"])
            f = np.linspace(0, 1, max(3, int(np.ceil(seconds * 240))))
            blend = f * f * (3 - 2 * f)
            trajectories.append(q0 + (q1 - q0) * blend[:, None])
            q0 = q1
        return {"positions": np.concatenate(trajectories), "goal": goal,
                "rotation": np.asarray(rotation), "start_position": start,
                "motion_timing": timing}

    def loaded_payload_tilt_guard(self, plan, start_q=None):
        """Bind the upright envelope to every planned loaded joint command."""
        from spline_motion import fk_batch

        relation = np.asarray(self.grasp_tcp_to_top, dtype=float)
        if relation.shape != (4, 4) or not np.isfinite(relation).all():
            raise ValueError("Loaded trajectory requires a finite measured attachment")
        configurations = np.vstack([self.q if start_q is None else start_q, plan["positions"]])
        payload_poses = fk_batch(self.kin, configurations) @ relation
        angles = np.rad2deg(np.arccos(np.clip(payload_poses[:, 2, 2], -1., 1.)))
        maximum = int(np.argmax(angles))
        evidence = {"method": "all_commanded_FK_payload_tilt_v1",
                    "configurations_checked": len(configurations),
                    "tcp_to_payload": relation.tolist(),
                    "max_commanded_tilt_deg": float(angles[maximum]),
                    "worst_payload_pose": payload_poses[maximum].tolist(),
                    "orientation_tracking_margin_deg": .5,
                    "envelope_limit_deg": 5.,
                    "passed": bool(angles[maximum] <= 4.5),
                    "scope": "Commanded FK plus endpoint tracking margin; not per-tick servo certification"}
        if not evidence["passed"]:
            error = IKPlanningError("Loaded trajectory exceeds upright inspection tilt bound")
            error.evidence = evidence
            raise error
        return evidence

    def _check_source_known_stack(self, plan, role, *, start_q=None, context="dispatch"):
        """Check observed stack occupancy independently of missing-depth policy.

        The helper certifies the calibrated robot collision geometry only;
        cup/tool/payload acceptance remains in its existing separate gates.
        """
        if not getattr(self, "recipe", {}).get("known_target_stack_guard", False):
            return None
        from known_target_stack import check_known_target_stack_path

        if role not in ("source_clearance", "source_contact", "source_lift", "source_staging"):
            raise ValueError("Unknown source motion role for known-stack guard")
        start = np.asarray(self.q if start_q is None else start_q, dtype=float)
        positions = np.asarray(plan["positions"])
        history = getattr(self, "placement_history", [])
        acceleration_bound = plan.get('curobo_evidence', plan.get('spline_evidence', {})).get(
            'max_joint_acceleration_bound_rad_s2')
        if (isinstance(acceleration_bound, bool) or not isinstance(acceleration_bound, Real)
                or not np.isfinite(acceleration_bound) or acceleration_bound < 0):
            raise ValueError("Known-stack source guard requires the continuous spline acceleration bound")
        proof = check_known_target_stack_path(
            start, positions, history, role=role,
            joint_acceleration_bound_rad_s2=float(acceleration_bound))
        if not isinstance(proof, dict) or type(proof.get("passed")) is not bool:
            raise TypeError("Known-stack checker must return a boolean passed decision")
        proof = {**proof, "role": role, "context": context,
                 "transfer": len(getattr(self, "completed", [])),
                 "start_joint_positions": start.tolist(),
                 "positions_shape": list(positions.shape), "positions_dtype": str(positions.dtype),
                 "positions_sha256": hashlib.sha256(np.ascontiguousarray(positions).tobytes()).hexdigest(),
                 "observed_placement_history_full": copy.deepcopy(history),
                 "observed_placement_history_full_sha256": hashlib.sha256(
                     json.dumps(history, sort_keys=True).encode()).hexdigest(),
                 "observed_placement_count": len(history),
                 "dispatch_count_before_check": getattr(self, "trajectory_dispatch_count", 0)}
        if not proof["passed"]:
            folder = self.output / "source_known_stack_rejections"
            folder.mkdir(exist_ok=True)
            path = folder / f"{time.time_ns()}_{role}.npz"
            savez_observation(path, start_q=start, positions=positions)
            proof.update(rejected_plan_file=str(path.relative_to(self.output)),
                         rejected_plan_file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        with (self.output / "source_known_stack_checks.jsonl").open("a") as stream:
            stream.write(json.dumps(proof) + "\n")
        if not proof["passed"]:
            raise KnownTargetStackCollisionError(proof)
        return proof

    def move(self, position, rotation=None, linear=False, speed_m_s=0.12, require_vacuum=False,
             speed_zones=None, source_motion_role=None, support_contact_role=None):
        started = time.perf_counter()
        zone_arguments = {"speed_zones": speed_zones} if speed_zones is not None else {}
        previous_loaded = getattr(self, '_planning_loaded', False)
        previous_role = getattr(self, '_planning_support_role', None)
        self._planning_loaded = require_vacuum
        self._planning_support_role = (support_contact_role or
                                       ('source_lift' if source_motion_role == 'source_lift' else None))
        try:
            plan = self.plan_trajectory(position, rotation, linear, speed_m_s, **zone_arguments)
        finally:
            self._planning_loaded = previous_loaded
            self._planning_support_role = previous_role
        stack_guard = (self._check_source_known_stack(plan, source_motion_role)
                       if source_motion_role is not None else None)
        loaded_guard = None
        if require_vacuum and getattr(self, "recipe", {}).get("inspection_volume") == "upright_yaw":
            loaded_guard = self.loaded_payload_tilt_guard(plan)
        planned_at = time.perf_counter()
        goal, rotation, start = plan["goal"], plan["rotation"], plan["start_position"]
        trajectory_request = {"positions": plan["positions"]}
        payload_format = getattr(self, "recipe", {}).get("trajectory_payload_format", "dense")
        if payload_format == "compact_spline":
            from compact_spline import encode_compact_spline

            trajectory_request = {"compact_spline": encode_compact_spline(plan)}
        elif payload_format == 'curobo_v2':
            trajectory_request = {'curobo_v2': plan['packet']}
        if require_vacuum:
            trajectory_request["require_vacuum"] = True
        spline_receipt = None
        if 'curobo_evidence' in plan:
            folder = self.output / 'trajectory_commands'
            folder.mkdir(exist_ok=True)
            sequence = getattr(self, 'trajectory_dispatch_count', 0)
            path = folder / f'request_{sequence:04d}.npz'
            np.savez(path, **{k: plan[k] for k in ('positions', 'velocities', 'accelerations', 'jerks')},
                     start_q=np.asarray(self.q), start_qd=np.asarray(self.qd), goal=goal, rotation=rotation)
            spline_receipt = {'sequence': sequence, 'plan_file': str(path.relative_to(self.output)),
                'plan_file_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                'required_vacuum': bool(require_vacuum), 'cartesian_corridor_requested': bool(linear),
                'curobo_evidence': plan['curobo_evidence'], 'loaded_payload_guard': loaded_guard,
                'known_target_stack_guard': stack_guard, 'before_dispatch_wall_time_s': time.time(),
                'trajectory_payload_format': 'curobo_v2', 'dispatch_attempted': True,
                'native_packet_array_sha256': plan['packet']['array_sha256']}
            with (folder / 'commands.jsonl').open('a') as stream:
                stream.write(json.dumps(spline_receipt) + '\n')
        if "spline_evidence" in plan:
            folder = self.output / "trajectory_commands"
            folder.mkdir(exist_ok=True)
            sequence = getattr(self, "trajectory_dispatch_count", 0)
            path = folder / f"request_{sequence:04d}.npz"
            np.savez(path, positions=plan["positions"], start_q=np.asarray(self.q),
                     start_qd=np.asarray(self.qd), goal=goal, rotation=rotation,
                     q0=plan["positions"][0], q1=plan["positions"][-1],
                     **{key: plan[key] for key in (
                         "spatial_coefficients", "sampled_progress_u", "timewarp_u_knots",
                         "timewarp_w_knots", "timewarp_coefficients") if key in plan})
            spline_receipt = {
                "sequence": sequence, "plan_file": str(path.relative_to(self.output)),
                "plan_file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "required_vacuum": bool(require_vacuum), "cartesian_corridor_requested": bool(linear),
                "spline_evidence": plan["spline_evidence"],
                "before_dispatch_wall_time_s": time.time(),
                "dispatch_attempted": True,
                "loaded_payload_guard": loaded_guard,
                "trajectory_payload_format": payload_format,
            }
            if payload_format == "compact_spline":
                spline_receipt["compact_spline"] = trajectory_request["compact_spline"]
            if stack_guard is not None:
                spline_receipt["known_target_stack_guard"] = stack_guard
            with (folder / "commands.jsonl").open("a") as stream:
                stream.write(json.dumps(spline_receipt) + "\n")
        # Count attempted IPC dispatches conservatively, including an IPC error
        # with an unknown delivery outcome. Earlier lift commands are included.
        self.trajectory_dispatch_count = getattr(self, "trajectory_dispatch_count", 0) + 1
        result = self.request("trajectory", **trajectory_request)
        dispatched_at = time.perf_counter()
        history = []
        accepted = False
        vacuum_lost = False
        for attempt in range(21):
            actual = self.kin.fk(self.q)
            error = float(np.linalg.norm(actual[:3, 3] - goal))
            angle = float(np.rad2deg(Rotation.from_matrix(actual[:3, :3].T @ rotation).magnitude()))
            speed = float(np.max(np.abs(self.qd)))
            if not np.isfinite([error, angle, speed]).all():
                raise RuntimeError("Nonfinite encoder endpoint feedback")
            history.append(
                {
                    "additional_wait_seconds": attempt / 10,
                    "position_error_m": error,
                    "orientation_error_deg": angle,
                    "max_joint_speed_rad_s": speed,
                    "vacuum_ok": bool(result["vacuum_ok"]),
                }
            )
            if require_vacuum and not result["vacuum_ok"]:
                vacuum_lost = True
                break
            if error <= 0.002 and angle <= 0.5 and speed < 0.01:
                accepted = True
                break
            if attempt < 20:
                result = self.request("wait", steps=24)
        event = {
            "sequence": len(self.motion_settling_events),
            "goal_position": goal.tolist(),
            "goal_rotation": np.asarray(rotation).tolist(),
            **plan["motion_timing"],
            "cartesian_distance_m": float(np.linalg.norm(goal - start)),
            "cartesian_linear": linear,
            "required_vacuum": require_vacuum,
            "accepted": accepted,
            "history": history,
            "additional_wait_seconds": attempt / 10,
            "wall_seconds": {
                "planning": planned_at - started,
                "trajectory_rpc_physics_render_recording": dispatched_at - planned_at,
                "endpoint_feedback_and_settling": time.perf_counter() - dispatched_at,
                "total": time.perf_counter() - started,
            },
            "commanded_physics_seconds": len(plan["positions"]) / 240.,
        }
        if spline_receipt is not None:
            event['native_command' if payload_format == 'curobo_v2' else 'spline_command'] = spline_receipt
        self.motion_settling_events.append(event)
        with (self.output / "motion_settling.jsonl").open("a") as stream:
            stream.write(json.dumps(event) + "\n")
        if vacuum_lost:
            raise RuntimeError("Vacuum lost during placement descent or encoder settling")
        if not accepted:
            raise RuntimeError(
                f"Encoder/FK tracking error {error:.4f}m / {angle:.3f}deg / "
                f"joint speed {speed:.5f}rad/s after 2s additional settling"
            )
        self.rotation = np.asarray(rotation)
        return {
            "tracking_error_m": error,
            "tracking_orientation_error_deg": angle,
            "endpoint_max_joint_speed_rad_s": speed,
            "endpoint_additional_settle_seconds": attempt / 10,
            "vacuum_ok": result["vacuum_ok"],
        }

    def move_vertical_zoned(self, position, slow_distance, slow_first, rotation=None, require_vacuum=False,
                            source_motion_role=None):
        """Execute each speed zone through the unchanged encoder/contact gates."""
        start = self.kin.fk(self.q)[:3, 3]
        segments = vertical_speed_segments(start, position, slow_distance, slow_first)
        role_argument = {} if source_motion_role is None else {"source_motion_role": source_motion_role}
        if self.recipe.get("trajectory_mode") in ("single_ik_spline", "curobo_v2"):
            return self.move_continuous_speed_zones(segments, rotation=rotation,
                                                    require_vacuum=require_vacuum, **role_argument)
        for goal, speed in segments:
            result = self.move(goal, rotation=rotation, linear=True, speed_m_s=speed,
                               require_vacuum=require_vacuum, **role_argument)
        return result

    def move_continuous_speed_zones(self, segments, *, rotation=None, require_vacuum=False,
                                    source_motion_role=None, support_contact_role=None):
        """One spatial path and endpoint IK; speed boundaries are not stops."""
        start = self.kin.fk(self.q)[:3, 3]
        goal = np.asarray(segments[-1][0], dtype=float)
        distance = float(np.linalg.norm(goal - start))
        zones = ([{"end_fraction": min(1., float(np.linalg.norm(np.asarray(end) - start)) / distance),
                  "speed_m_s": speed} for end, speed in segments] if distance > 1e-9 else None)
        role_argument = {} if source_motion_role is None else {"source_motion_role": source_motion_role}
        if support_contact_role is not None:
            role_argument['support_contact_role'] = support_contact_role
        return self.move(goal, rotation=rotation, linear=True,
                         speed_m_s=max(speed for _, speed in segments),
                         require_vacuum=require_vacuum, speed_zones=zones, **role_argument)

    def home(self):
        if self.recipe.get("trajectory_mode") in ("single_ik_spline", "curobo_v2"):
            measured = self.kin.fk(self.q)
            error = float(np.linalg.norm(measured[:3, 3] - self.recipe["home_tcp"]))
            angle = float(np.rad2deg(Rotation.from_matrix(measured[:3, :3].T @ DOWN).magnitude()))
            speed = float(np.max(np.abs(self.qd)))
            if (np.isfinite([error, angle, speed]).all()
                    and error <= .0002 and angle <= .1 and speed < .005
                    and self.cached.get("vacuum_ok") is False):
                result = {"tracking_error_m": error, "tracking_orientation_error_deg": angle,
                          "endpoint_max_joint_speed_rad_s": speed,
                          "endpoint_additional_settle_seconds": 0., "vacuum_ok": False,
                          "already_at_home": True, "motion_dispatched": False}
                with (self.output / "home_noop_events.jsonl").open("a") as stream:
                    stream.write(json.dumps({**result, "joint_positions": self.q.tolist(),
                                             "joint_velocities": self.qd.tolist(),
                                             "timestamp_s": self.cached.get("timestamp_s")}) + "\n")
                self.rotation = DOWN.copy()
                return result
        return self.move(self.recipe["home_tcp"], rotation=DOWN)

    def commission(self):
        self.home()
        for attempt in range(2):
            if attempt:
                self.move(self.recipe["commissioning_inspection_tcp"], rotation=DOWN, linear=True)
            observation = self.observe()
            accepted = []
            event = {
                "attempt": attempt,
                "tcp_pose": self.kin.fk(self.q).tolist(),
                "views": [],
                "timestamp_s": float(observation["timestamp_s"]),
            }
            self.commissioning_events.append(event)
            for name, frame in self.frames(observation):
                path = self.output / "perception" / f"commission_{attempt}_{name}.npz"
                savez_observation(path, **frame, timestamp_s=observation["timestamp_s"])
                record = {"camera": name, "raw_capture": str(path.relative_to(self.output))}
                event["views"].append(record)
                try:
                    pallet = self.perception.destination_pallet(
                        frame,
                        self.recipe["destination_zone_xy"],
                        self.recipe["pallet_deck_z_band"],
                        self.recipe["pallet_dimensions_xy"],
                    )
                    accepted.append((pallet, name))
                    record.update(accepted=True, observed_span_m=pallet["observed_span_m"].tolist())
                except RuntimeError as exc:
                    record.update(accepted=False, reason=str(exc))
            if accepted:
                self.pallet, self.support_camera = min(
                    accepted,
                    key=lambda item: np.linalg.norm(
                        item[0]["observed_span_m"] - self.recipe["pallet_dimensions_xy"]
                    ),
                )
                event["selected_camera"] = self.support_camera
                selected = {
                    k: v.tolist() if isinstance(v, np.ndarray) else v
                    for k, v in self.pallet.items()
                }
                selected.update(camera=self.support_camera, commissioning_attempt=attempt)
                (self.output / "perception" / "measured_destination_pallet.json").write_text(
                    json.dumps(selected, indent=2)
                )
            (self.output / "commissioning_feedback.json").write_text(
                json.dumps(self.commissioning_events, indent=2)
            )
            if accepted:
                if self.recipe.get("placement_mode", "legacy_grid") == "observed_online":
                    from online_placement import ObservedPlacementPlanner

                    self.online_planner = ObservedPlacementPlanner(
                        self.pallet, self.recipe["pallet_dimensions_xy"],
                        max_height=self.recipe["max_stack_height_m"],
                        edge_allowance=self.recipe["footprint_edge_allowance_m"],
                        minimum_clearance=self.recipe["minimum_observed_clearance_m"],
                        candidate_strategy=self.recipe.get("placement_strategy", "anchors"),
                    )
                self.home()
                return
        raise RuntimeError("Destination commissioning failed: no full standard deck observation")

    def select(self):
        """Rank RGB-D tops first; run FoundationPose and GraspGen on the chosen top."""
        if len(self.completed) >= self.limit:
            return {"route": "done"}
        started = time.perf_counter()
        self.transport_phase = "before_motion"
        self.excluded_placement_keys = []
        self.destination_rejection_scopes = []
        self.initial_destination_failure = None
        self._source_observation_stances = []
        self._recovery_source_view_change = None
        self.sealed_payload_relation = None
        self.home()
        observation = self.observe()
        captured_at = time.perf_counter()
        prefetch = None
        count = int(self.recipe.get("graspgen_approach_observations", 1))
        if (self.recipe.get("perception_fast", False)
                and self.grasp_backend == "graspgen" and count > 1):
            from stationary_observations import StationaryObservationPrefetch

            prefetch = StationaryObservationPrefetch(self.conn, observation, count, self.observe)
            self._grasp_approach_prefetch = prefetch
            prefetch.start()
        try:
            return self._select_observed(observation, started, captured_at)
        finally:
            if prefetch is not None:
                # Even a DINO/FP exception must finish observation IPC before
                # GaP recovery can issue another observation or trajectory.
                try:
                    self._join_grasp_approach_prefetch()
                finally:
                    self._grasp_approach_prefetch = None
                    with (self.output / "stationary_prefetch.jsonl").open("a") as stream:
                        stream.write(json.dumps(prefetch.timing()) + "\n")

    def _join_grasp_approach_prefetch(self):
        prefetch = self._grasp_approach_prefetch
        try:
            prefetch.join()
        finally:
            # Adopt the last actually delivered encoder state even if a later
            # health or stationarity check rejected the burst. No values are
            # published from the background thread into policy/model state.
            value = prefetch.latest_received
            if value is not None:
                self.last_sensor_state = {key: value[key] for key in
                                          ("timestamp_s", "vacuum_ok", "joint_positions", "joint_velocities")
                                          if key in value}
                if "joint_positions" in value:
                    self.q = np.asarray(value["joint_positions"], dtype=float)
                if "joint_velocities" in value:
                    self.qd = np.asarray(value["joint_velocities"], dtype=float)
            if prefetch.latest_healthy is not None:
                self.cached = prefetch.latest_healthy
                self.perception.capture_timestamp = self.cached["timestamp_s"]
        return prefetch

    def _select_observed(self, observation, started, captured_at):
        """CPU/model-only source selection; observation prefetch may run here."""
        found = []
        for name, frame in self.frames(observation):
            objects = self.perception.cartons(
                frame,
                f"source_{len(self.completed):02d}_{name}",
                zone=self.recipe["source_zone_xy"],
                estimate_pose=False,
            )
            for obj in objects:
                obj["camera"] = name
            found.extend(objects)
        found = [obj for obj in found if obj["top"][2] > self.pallet["deck_z"] + 0.07]
        if not found:
            raise RuntimeError("No visible source carton before requested transfer count")
        # Fuse duplicate visible tops across cameras by measured position only.
        unique = []
        for obj in sorted(found, key=lambda obj: (-obj["score"], -obj.get("visible_points", 0))):
            if not any(np.linalg.norm(obj["top"] - other["top"]) < .08 for other in unique):
                unique.append(obj)
        top_layer, source_priority = rank_observed_top_layer(
            unique, selection_policy=self.recipe.get("source_selection_policy", "legacy"))
        self.observed_source_tops = unique
        self.excluded_source_candidates = [
            excluded for excluded in getattr(self, "excluded_source_candidates", [])
            if excluded["transfer"] == len(self.completed)
        ]

        def excluded(obj):
            return any(np.linalg.norm(obj["top"] - np.asarray(old["top"])) < .04
                       and np.max(np.abs(obj["size"][:2] - old["dimensions_xy"])) < .02
                       for old in self.excluded_source_candidates)

        eligible = [(rank, obj) for rank, obj in enumerate(top_layer) if not excluded(obj)]
        selection = {"visible_proposals": len(found), "unique_candidates": len(unique),
                     "top_layer_candidates": len(top_layer),
                     "excluded_candidates": len(top_layer) - len(eligible),
                     "order": source_priority["order"], "source_priority": source_priority,
                     "proposal_seconds": time.perf_counter() - captured_at,
                     "capture_and_home_seconds": captured_at - started,
                     "timestamp_s": observation["timestamp_s"]}
        if not eligible:
            raise RuntimeError("All visible highest-layer source candidates exhausted; lower covered layers refused")
        rank, self.current = eligible[0]
        self.selected_source_observation_index = next(
            index for index, item in enumerate(unique) if item is self.current)
        selection["selected_rank"] = rank
        candidate = {"top": self.current["top"].tolist(),
                     "dimensions_xy": self.current["size"][:2].tolist(),
                     "camera": self.current["camera"]}
        before_count = getattr(self, "trajectory_dispatch_count", 0)
        active_phase, phase_started = None, None

        def save_selection(status, reason=None):
            selection.update(status=status, reason=reason,
                             total_seconds=time.perf_counter() - started,
                             candidate=candidate, transfer=len(self.completed))
            if active_phase is not None:
                selection[active_phase] = time.perf_counter() - phase_started
            if not hasattr(self, "selection_events"):
                self.selection_events = []
            self.selection_events.append(dict(selection))
            with (self.output / "selection_events.jsonl").open("a") as stream:
                stream.write(json.dumps(selection) + "\n")

        def reject(reason, message, details=None):
            save_selection("rejected", reason)
            raise SourceCandidateError(message, {
                "candidate": candidate, "reason": reason, "details": details,
                "selection": selection,
                "dispatch_count_delta": getattr(self, "trajectory_dispatch_count", 0) - before_count,
            })

        if self.current["size"][0] < .215 or self.current["size"][1] < .170:
            reject("insufficient_observed_cup_support", "Measured carton top cannot support all six suction cups")
        label = f"source_{len(self.completed):02d}_candidate_{rank:02d}"
        frame = observation["cameras"][self.current["camera"]]
        pose_started = time.perf_counter()
        active_phase, phase_started = "selected_pose_seconds", pose_started
        try:
            with self.perception.evidence.capture(frame, label + "_pose", observation["timestamp_s"]):
                self.current = self.perception.estimate_carton_pose(
                    frame, self.current["mask"], self.current, label
                )
        except PoseAcceptanceError as exc:
            reject("pose_acceptance_failed", str(exc))
        except Exception as exc:
            save_selection("infrastructure_error", str(exc))
            raise
        selection["selected_pose_seconds"] = time.perf_counter() - pose_started
        if self.recipe.get('trajectory_mode') == 'curobo_v2':
            from policy_support_contact import record_source_support
            record_source_support(self, observation)
        grasp_started = time.perf_counter()
        active_phase, phase_started = "selected_grasp_seconds", grasp_started
        try:
            grasp = self.choose_grasp(self.current, observation, label)
        except Exception as exc:
            from suction_grasp import NoFeasibleGraspError

            if not isinstance(exc, NoFeasibleGraspError):
                save_selection("infrastructure_error", str(exc))
                raise
            reject("no_feasible_grasp", str(exc), exc.details)
        selection["selected_grasp_seconds"] = time.perf_counter() - grasp_started
        active_phase, phase_started = None, None
        if self.pick[2] > self.clearance - 0.03:
            raise RuntimeError("Measured stack exceeds configured robot clearance")
        if self.slots is None and getattr(self, "online_planner", None) is None:
            self.slots, self.place_rotation, counts = placement_grid(
                self.pallet, self.current["size"], self.recipe["pallet_dimensions_xy"]
            )
            self.supports = self.slots[:, 2].copy()
            self.grid_counts = counts.tolist()
        result = {
            "route": "next",
            "pose6d": self.current["pose"].tolist(),
            "dimensions_m": self.current["size"].tolist(),
            "confidence": self.current["score"],
            "plane_rms_m": self.current["plane_rms_m"],
            "camera": self.current["camera"],
            "grasp_backend": self.grasp_backend,
            "grasp_tcp_pose": self.grasp_tcp_pose.tolist(),
            "grasp": grasp,
            "selection": selection,
        }
        save_selection("accepted")
        self.begin_object_tracking(observation)
        print("PERCEIVED", json.dumps(result), flush=True)
        return result

    def plan_destination(self):
        """Choose a supported footprint for this observed carton only."""
        if getattr(self, "online_planner", None) is None:
            self.column = len(self.completed) % len(self.slots)
            self.destination = self.slots[self.column].copy()
            self.destination[2] = self.supports[self.column]
            return
        if not getattr(self, "_correcting_placement", False):
            clouds = []
            for _, frame in self.frames(self.before_placement):
                cloud = self.perception.organized_points(frame)
                payload, _ = self.payload_surface_mask(cloud, self.before_placement)
                valid = np.isfinite(cloud).all(axis=-1) & (frame["depth"] > 0) & ~payload
                clouds.append(cloud[valid])
            dimensions = np.asarray(self.current.get("model_dimensions_m", self.current["size"])).copy()
            dimensions[2] = self.current["size"][2]
            self.placement_plan = self.online_planner.plan(
                dimensions, np.concatenate(clouds), self.placement_history,
                excluded=self.excluded_placement_keys,
            )
            record = {**self.placement_plan, "transfer": len(self.completed),
                      "timestamp_s": self.before_placement["timestamp_s"],
                      "raw_captures": self.before_placement_capture_paths,
                      "observed_dimensions_m": self.current["size"].tolist()}
            self.placement_plans.append(record)
            with (self.output / "placement_plans.jsonl").open("a") as stream:
                stream.write(json.dumps(record) + "\n")
        plan = self.placement_plan
        if self.recipe.get('trajectory_mode') == 'curobo_v2':
            from policy_support_contact import record_destination_support
            record_destination_support(self)
        self.destination = np.array([*plan["xy"], plan["support_z"]])
        self.place_rotation = Rotation.from_euler("z", plan["yaw_rad"]).as_matrix() @ DOWN

    def collect_grasp_approach_frames(self, observation, camera):
        """Retain actual newer depth returns while the arm stays stationary.

        Only approach visibility combines these observations. Neural inference
        keeps the original registered RGB-D and accepted object mask. This
        assumes the uncommanded source scene is static during the short burst;
        it is not a guarantee against an unseen external moving obstacle.
        """
        count = int(getattr(self, "recipe", {}).get("graspgen_approach_observations", 1))
        if not 1 <= count <= 4:
            raise ValueError("Approach observation burst must contain one to four captures")
        if count == 1:
            if getattr(self, "recipe", {}).get("inspection_missing_depth_policy") == "diagnostic_only":
                q0 = np.asarray(observation["joint_positions"], dtype=float)
                qd0 = np.asarray(observation["joint_velocities"], dtype=float)
                if (q0.shape != (6,) or qd0.shape != (6,)
                        or not np.isfinite(np.r_[q0, qd0, observation["timestamp_s"]]).all()
                        or np.max(np.abs(qd0)) >= .01 or observation.get("vacuum_ok") is not False):
                    raise RuntimeError("Stationary grasp observation requires an empty, stopped tool")
            return [], []
        prefetch = getattr(self, "_grasp_approach_prefetch", None)
        if prefetch is not None:
            if prefetch.reference is not observation or prefetch.count != count:
                raise RuntimeError("Stationary prefetch does not match this grasp observation")
            return self._join_grasp_approach_prefetch().frames(camera)
        q0 = np.asarray(observation["joint_positions"], dtype=float)
        qd0 = np.asarray(observation["joint_velocities"], dtype=float)
        if (q0.shape != (6,) or not np.isfinite(q0).all()
                or qd0.shape != (6,) or not np.isfinite(qd0).all() or np.max(np.abs(qd0)) >= .01
                or observation.get("vacuum_ok") is not False):
            raise RuntimeError("Stationary grasp observation requires an empty, stopped tool")
        previous = float(observation["timestamp_s"])
        if not np.isfinite(previous):
            raise RuntimeError("Stationary grasp reference timestamp is invalid")
        frames, metadata = [], []
        for _ in range(count - 1):
            fresh = self.observe()
            timestamp = float(fresh["timestamp_s"])
            if not np.isfinite(timestamp) or timestamp <= previous:
                raise RuntimeError("Grasp approach observation is not newer than the previous capture")
            q, qd = np.asarray(fresh["joint_positions"]), np.asarray(fresh["joint_velocities"])
            if (q.shape != (6,) or qd.shape != (6,) or not np.isfinite(np.r_[q, qd]).all()
                    or fresh.get("vacuum_ok") is not False
                    or np.max(np.abs(q - q0)) > .0005 or np.max(np.abs(qd)) >= .01):
                raise RuntimeError("Stationary grasp observation violated encoder/vacuum bounds")
            frames.append(fresh["cameras"][camera])
            metadata.append({"timestamp_s": timestamp, "joint_positions": q.tolist(),
                             "joint_velocities": qd.tolist(),
                             "reference_joint_positions": q0.tolist(),
                             "reference_joint_velocities": qd0.tolist(),
                             "reference_timestamp_s": float(observation["timestamp_s"]),
                             "camera": camera, "vacuum_ok": False,
                             "max_joint_delta_rad": float(np.max(np.abs(q-q0))),
                             "max_joint_speed_rad_s": float(np.max(np.abs(qd))),
                             "assumption": "source scene remains static during stationary observation burst"})
            previous = timestamp
        return frames, metadata

    def ensure_grasp_estimator(self):
        """Keep the selected GraspGen process and model pair for this session."""
        if self.grasp_estimator is None:
            from suction_grasp import SuctionGraspEstimator

            self.grasp_estimator = SuctionGraspEstimator(
                self.output / "perception/graspgen", kin=self.kin,
                num_grasps=int(self.recipe.get("graspgen_num_grasps", 4096)),
                seed=int(self.recipe.get("graspgen_seed", 0)),
                model_profile=self.recipe.get("graspgen_model_profile", "legacy_single_cup"),
                training_run=self.recipe.get("graspgen_training_run"),
            )
        return self.grasp_estimator

    def choose_grasp(self, item, observation, label):
        """Select a learned contact pose, independently of the carton pose."""
        if self.grasp_backend == "top_center":
            # Explicit historical baseline only, never a fallback from GraspGen.
            contact = item["pose"].copy()
            contact[:3, :3] = item["pose"][:3, :3] @ DOWN
            details = {"backend": "explicit geometric top-center baseline"}
        else:
            from suction_grasp import dumpable

            self.ensure_grasp_estimator()
            frame = observation["cameras"][item["camera"]]
            capture_started = time.perf_counter()
            extra_frames, extra_metadata = self.collect_grasp_approach_frames(observation, item["camera"])
            capture_seconds = time.perf_counter() - capture_started
            extra_arguments = ({"approach_frames": extra_frames, "approach_metadata": extra_metadata}
                               if extra_frames else {})
            missing_policy = getattr(self, "recipe", {}).get("inspection_missing_depth_policy", "strict")
            if missing_policy != "strict":
                extra_arguments["missing_depth_policy"] = missing_policy
                extra_arguments["primary_observation_metadata"] = {
                    "timestamp_s": float(observation["timestamp_s"]),
                    "joint_positions": np.asarray(observation["joint_positions"]).tolist(),
                    "joint_velocities": np.asarray(observation["joint_velocities"]).tolist(),
                    "camera": item["camera"], "vacuum_ok": observation["vacuum_ok"],
                }
            if getattr(self, "recipe", {}).get("placement_strategy") == "shelf_current_size":
                limit_seconds = (float(self.recipe.get('curobo_candidate_budget_seconds', 20.))
                                 if self.recipe.get('trajectory_mode') == 'curobo_v2' else 8.)
                budget = {"started": None, "checks": 0, "limit_seconds": limit_seconds,
                          "maximum_candidates": 16, "label": label}
                extra_arguments["feasibility_callback"] = lambda pose: self.grasp_transport_feasibility(
                    pose, item, observation, budget=budget)
            with self.perception.evidence.capture(frame, label + "_grasp", observation["timestamp_s"]):
                result = self.perception.call(
                    "graspgen.suction_pose", self.grasp_estimator.estimate,
                    frame=frame, obj=item, label=label, timestamp_s=observation["timestamp_s"],
                    joint_seed=self.q.copy(),
                    **extra_arguments,
                )
            contact = result["contact_tcp_pose"]
            details = dumpable(result)
            details["approach_capture_seconds"] = capture_seconds
            details["approach_extra_capture_count"] = len(extra_frames)
        self.grasp_tcp_pose = contact.copy()
        self.pick, self.pick_rotation = contact[:3, 3].copy(), contact[:3, :3].copy()
        self.grasp_tcp_to_top = np.linalg.inv(contact) @ item["pose"]
        return details

    def grasp_transport_feasibility(self, contact, item, observation, *, budget=None):
        """Reject a learned grasp with no loaded exit before moving or sealing.

        All seed transitions follow the actual single-IK source sequence. Target
        probes use this current carton, commissioned pallet and stack-height
        contract only. Predicted tracking is not future sensor evidence: native
        execution must recheck every path, support, seal and observed clearance.
        """
        from inspection_clearance import upright_yaw_envelope
        from inspection_height import adaptive_inspection_height
        from zivid_sensor import RECOMMENDED_RANGE_M

        started = time.perf_counter()
        native_planner = self.recipe.get('trajectory_mode') == 'curobo_v2'
        budget_scope = ('native_selection_soft_deadline_checked_between_bounded_planner_calls'
                        if native_planner else 'selection_deadline_after_first_transport_check')
        if budget is None:
            limit_seconds = float(self.recipe.get('curobo_candidate_budget_seconds', 20.)) if native_planner else 8.
            budget = {"started": started, "checks": 0, "limit_seconds": limit_seconds, "maximum_candidates": 16}
        elif budget["started"] is None:
            # Exclude initial inference and preceding geometry gates. Once a
            # transport check starts, the selection deadline includes any
            # subsequent geometry gates and a possible second model inference.
            budget["started"] = started
        elapsed = started - budget["started"]
        if budget["checks"] >= budget["maximum_candidates"] or elapsed >= budget["limit_seconds"]:
            return {"passed": False, "reason": "transport_preflight_budget_exhausted",
                    "stop_candidate_search": True, "checked_candidates": budget["checks"],
                    "budget_wall_seconds": elapsed, "budget_limit_seconds": budget["limit_seconds"],
                    "budget_scope": budget_scope}
        budget["checks"] += 1
        index = getattr(self, "grasp_transport_check_count", 0)
        self.grasp_transport_check_count = index + 1
        folder = self.output / "perception/graspgen/transport_feasibility" / f"check_{index:04d}"
        folder.mkdir(parents=True, exist_ok=False)
        probe = copy.copy(self)
        probe.q = np.asarray(self.q, dtype=float).copy()
        probe.current = dict(item)
        probe.current["size"] = np.asarray(item["size"], dtype=float).copy()
        dimensions = np.asarray(item.get("model_dimensions_m", item["size"]), dtype=float).copy()
        # Before lift exposes support, the accepted independent carton model
        # supplies height; the live lift still measures and verifies that height.
        probe.current["size"][2] = dimensions[2]
        contact = np.asarray(contact, dtype=float).copy()
        planner = copy.copy(self.online_planner)
        planner._freeze_shelf_layout(dimensions)
        history_bounds = []
        if self.recipe.get("inspection_background_memory", False):
            from inspection_background import observed_placement_bounds

            history_bounds = observed_placement_bounds(getattr(self, "placement_history", []))
        existing_top_bound = max((item["padded_world_bounds_m"][1][2] for item in history_bounds),
                                 default=None)
        evidence = {"method": "learned_grasp_full_cycle_warm_path_preflight_v2", "passed": False,
                    "check_index": index, "label": budget.get("label"),
                    "budget_scope": budget_scope,
                    "native_rpc_timeout_seconds": (self.ensure_curobo_planner().plan_timeout_s
                                                   if native_planner else None),
                    "budget_limit_seconds": budget["limit_seconds"],
                    "timestamp_s": float(observation["timestamp_s"]),
                    "initial_joint_positions": probe.q.tolist(), "contact_tcp_pose": contact.tolist(),
                    "accepted_source_top_pose": np.asarray(item["pose"]).tolist(),
                    "dimensions_m": dimensions.tolist(), "shelf_layout": planner.shelf_layout,
                    "home_tcp": self.recipe["home_tcp"], "clearance_z": self.clearance,
                    "source_staging_y_m": source_staging_parameters(self.recipe)[0],
                    "inspection_background_memory": bool(self.recipe.get("inspection_background_memory", False)),
                    "known_target_stack_guard": bool(self.recipe.get("known_target_stack_guard", False)),
                    "observed_placement_history_bounds": history_bounds,
                    "source_paths": [], "destination_checks": [],
                    "scope": "Predicted same-branch kinematics, command corridor and camera FOV only; "
                             "not observed future occupancy, servo tracking or full-arm collision proof"}
        witness_count = 0

        class BudgetExceeded(Exception):
            pass

        def plan(goal, rotation, seed, name, *, loaded=False, speed=.12, speed_zones=None, linear=True):
            nonlocal witness_count
            if time.perf_counter() - budget["started"] >= budget["limit_seconds"]:
                raise BudgetExceeded()
            trajectory = probe.plan_with_payload(
                goal, rotation, linear=linear, speed_m_s=speed,
                start_q=seed, speed_zones=speed_zones, loaded=loaded,
                support_contact_role=('source_lift' if name == 'source_lift' and loaded else None))
            tilt = probe.loaded_payload_tilt_guard(trajectory, start_q=seed) if loaded else None
            path = folder / f"plan_{witness_count:03d}.npz"
            witness_count += 1
            arrays = {key: value for key, value in trajectory.items() if isinstance(value, np.ndarray)}
            arrays.update(start_q=np.asarray(seed), goal=np.asarray(goal), rotation=np.asarray(rotation),
                          tcp_to_payload=np.asarray(probe.grasp_tcp_to_top) if loaded else np.empty((0, 0)))
            savez_observation(path, **arrays)
            record = {"name": name, "plan_file": str(path.relative_to(self.output)),
                      "plan_file_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                      "planner_evidence": trajectory.get('curobo_evidence', trajectory.get('spline_evidence')),
                      **({'spline_evidence': trajectory['spline_evidence']} if 'spline_evidence' in trajectory else {}),
                      "tilt_guard": tilt,
                      "loaded": loaded, "requested_speed_m_s": speed,
                      "requested_speed_zones": speed_zones, "linear": linear,
                      "start_q": np.asarray(seed).tolist(), "end_q": trajectory["positions"][-1].tolist()}
            joints = np.vstack([seed, trajectory["positions"]])
            record["minimum_joint_limit_margin_rad"] = float(min(
                np.min(joints - probe.kin.lower), np.min(probe.kin.upper - joints)))
            if name in ("source_clearance", "source_contact", "source_lift", "source_staging"):
                try:
                    guard = probe._check_source_known_stack(
                        trajectory, name, start_q=seed, context="candidate_preflight")
                except KnownTargetStackCollisionError as exc:
                    exc.evidence = {**exc.evidence, "plan_file": record["plan_file"],
                                    "plan_file_sha256": record["plan_file_sha256"]}
                    raise
                if guard is not None:
                    record["known_target_stack_guard"] = guard
            return trajectory["positions"][-1].copy(), record

        try:
            q = probe.q.copy()
            rotation = contact[:3, :3]
            clearance_goal = np.array([*contact[:2, 3], self.clearance])
            q, record = plan(clearance_goal, rotation, q, "source_clearance",
                             linear=self.recipe.get('trajectory_mode') != 'curobo_v2')
            evidence["source_paths"].append(record)
            contact_goal = contact[:3, 3] + np.asarray(item["normal"]) * .0015
            q, record = plan(contact_goal, rotation, q, "source_contact", speed=.05)
            evidence["source_paths"].append(record)
            probe.grasp_tcp_to_top = np.linalg.inv(probe.kin.fk(q)) @ np.asarray(item["pose"])
            evidence["predicted_tcp_to_payload"] = probe.grasp_tcp_to_top.tolist()
            q, record = plan(clearance_goal, rotation, q, "source_lift", loaded=True, speed=.05)
            evidence["source_paths"].append(record)
            q, record = plan([contact[0, 3], source_staging_parameters(self.recipe)[0], self.clearance],
                             rotation, q, "source_staging", loaded=True)
            evidence["source_paths"].append(record)
            evidence["predicted_staging_q"] = q.tolist()
            if self.recipe.get('trajectory_mode') == 'curobo_v2':
                evidence.update(passed=True,
                    reason='native_source_exit_validated_destination_checked_before_loaded_transit',
                    scope='Four native source paths and observed collision world; actual destination '
                          'support/release/return are checked after fresh observation before transport. '
                          'No hypothetical future shelf-height reachability claim.')
                return evidence
            envelope = upright_yaw_envelope(dimensions, probe.grasp_tcp_to_top)
            nominal = getattr(self, "nominal_inspection_z", getattr(self, "inspection_z", .6))
            for slot in planner.shelf_layout["slots"]:
                yaw = slot["quarter_turn"] * np.pi / 2
                payload_rotation = Rotation.from_euler("z", yaw).as_matrix()
                payload_rotation = nearest_rectangular_rotation(
                    payload_rotation, rotation @ probe.grasp_tcp_to_top[:3, :3])
                for height_name, place_top in (("lowest", planner.deck_z + dimensions[2]),
                                               ("highest", planner.deck_z + planner.max_height)):
                    obstacle_bound = existing_top_bound
                    if self.recipe.get("inspection_background_memory", False) and height_name == "highest":
                        # A prospective capacity-height probe, not an invented
                        # observed neighbor or a future source inventory.
                        obstacle_bound = max(place_top + .025,
                                             -np.inf if obstacle_bound is None else obstacle_bound)
                    inspection_z, height = adaptive_inspection_height(
                        nominal, place_top, dimensions[2], self.clearance,
                        minimum_relative_z_m=envelope["min_relative_z_m"],
                        recovery_clearance_margin_m=self.recipe.get("inspection_recovery_clearance_m", 0.),
                        observed_obstacle_top_bound_m=obstacle_bound)
                    check = {"slot_index": slot["slot_index"], "xy": slot["xy"],
                             "quarter_turn": slot["quarter_turn"], "height_probe": height_name,
                             "obstacle_bound_source": (
                                 "declared_highest_target_top_plus_25mm_and_observed_history"
                                 if self.recipe.get("inspection_background_memory", False) and height_name == "highest"
                                 else "observed_placement_history" if obstacle_bound is not None else None),
                             "inspection_height": height, "attempts": [], "passed": False}
                    evidence["destination_checks"].append(check)
                    for alternative in (0, 180):
                        attempt = {"equivalent_yaw_deg": alternative, "paths": []}
                        check["attempts"].append(attempt)
                        top = np.eye(4)
                        top[:3, :3] = payload_rotation @ (np.diag([-1., -1., 1.]) if alternative else np.eye(3))
                        top[:3, 3] = [*slot["xy"], self.clearance]
                        transit = top @ np.linalg.inv(probe.grasp_tcp_to_top)
                        try:
                            end, record = plan(transit[:3, 3], transit[:3, :3], q,
                                               "destination_transit", loaded=True)
                            attempt["paths"].append(record)
                            top[2, 3] = inspection_z
                            inspect = top @ np.linalg.inv(probe.grasp_tcp_to_top)
                            end, record = plan(inspect[:3, 3], inspect[:3, :3], end,
                                               "destination_inspection", loaded=True, speed=.05)
                            attempt["paths"].append(record)
                            release_top = top.copy()
                            release_top[2, 3] = place_top
                            release = release_top @ np.linalg.inv(probe.grasp_tcp_to_top)
                            for name in ("destination_release", "empty_retract", "empty_home"):
                                request, loaded = probe.completion_path_request(name, release, end)
                                end, record = plan(request["position"], request["rotation"], end,
                                                   name, loaded=loaded, speed=request["speed_m_s"],
                                                   speed_zones=request["speed_zones"], linear=request["linear"])
                                attempt["paths"].append(record)
                        except IKPlanningError as exc:
                            attempt.update(passed=False, error=str(exc), evidence=getattr(exc, "evidence", {}))
                            continue
                        cameras = {name: certify_cuboid_frustum(frame, top, dimensions,
                                                                depth_range_m=RECOMMENDED_RANGE_M)
                                   for name, frame in self.frames(observation)}
                        attempt.update(passed=any(value["visible"] for value in cameras.values()), cameras=cameras)
                        if attempt["passed"]:
                            check["passed"] = True
                            break
                    if not check["passed"]:
                        evidence["reason"] = "learned_candidate_has_no_full_shelf_transport_branch"
                        return evidence
            evidence.update(passed=True, reason="all_shelf_slots_full_release_and_return_cycle_reachable")
            return evidence
        except KnownTargetStackCollisionError as exc:
            evidence.update(reason="learned_candidate_source_known_stack_collision", error=str(exc),
                            error_evidence=exc.evidence)
            return evidence
        except IKPlanningError as exc:
            evidence.update(reason="learned_candidate_source_path_unreachable", error=str(exc),
                            error_evidence=getattr(exc, "evidence", {}))
            return evidence
        except BudgetExceeded:
            evidence.update(reason="transport_preflight_budget_exhausted", stop_candidate_search=True)
            return evidence
        finally:
            evidence.update(wall_seconds=time.perf_counter() - started, witness_plan_count=witness_count,
                            evidence_file=str((folder / "context.json").relative_to(self.output)))
            (folder / "context.json").write_text(json.dumps(evidence, indent=2) + "\n")

    def completion_path_request(self, name, release_pose, start_q):
        """Match the actual release/contact-speed, unloaded retract and HOME legs."""
        start = self.kin.fk(start_q)[:3, 3]
        if name == "destination_release":
            segments = placement_descent_segments(start, release_pose[:3, 3], float(self.current["size"][2]))
            loaded = True
        elif name == "empty_retract":
            segments = vertical_speed_segments(start, [*release_pose[:2, 3], self.clearance], .05, True)
            loaded = False
        elif name == "empty_home":
            return {"position": np.asarray(self.recipe["home_tcp"]), "rotation": DOWN,
                    "start_q": start_q, "linear": False, "speed_m_s": .12, "speed_zones": None}, False
        else:
            raise ValueError("Unknown completion path leg")
        goal = np.asarray(segments[-1][0])
        distance = float(np.linalg.norm(goal-start))
        zones = ([{"end_fraction": min(1., float(np.linalg.norm(np.asarray(end)-start))/distance),
                   "speed_m_s": speed} for end, speed in segments] if distance > 1e-9 else None)
        request = {"position": goal, "rotation": release_pose[:3, :3], "start_q": start_q,
                   "linear": True, "speed_m_s": max(speed for _, speed in segments), "speed_zones": zones}
        if self.recipe.get('trajectory_mode') == 'curobo_v2' and name == 'destination_release':
            request['support_contact_role'] = 'destination_release'
        return request, loaded

    def approach(self):
        """Approach the observed top plane with URDF IK and joint encoder feedback."""
        self.move([*self.pick[:2], self.clearance], rotation=self.pick_rotation,
                  linear=self.recipe.get('trajectory_mode') != 'curobo_v2',
                  source_motion_role="source_clearance")
        return self.move_vertical_zoned(
            self.pick + self.current["normal"] * 0.0015, 0.05, slow_first=False,
            source_motion_role="source_contact"
        )

    def grasp(self):
        """Enable vacuum and require an actual seal switch observation."""
        response = self.request("vacuum", closed=True)
        if not response["vacuum_ok"]:
            raise RuntimeError("Vacuum switch did not confirm a seal")
        # Encoder TCP includes contact approach clearance; object top remains the
        # accepted FoundationPose observation. Refresh this relation after lift.
        self.grasp_tcp_to_top = np.linalg.inv(self.kin.fk(self.q)) @ self.current["pose"]
        if np.linalg.norm(self.grasp_tcp_to_top[:3, 3]) >= 0.05:
            raise RuntimeError("Measured grasp offset exceeds the 50mm payload contract")
        self.sealed_payload_relation = {
            "accepted": True, "tcp_to_top": self.grasp_tcp_to_top.tolist(),
            "timestamp_s": response.get("timestamp_s", getattr(self, "cached", {}).get("timestamp_s")),
            "pose_backend": self.current.get("pose_backend", "accepted_measured_geometry"),
            "accepted_top_pose": self.current["pose"].tolist(),
            "seal_joint_positions": self.q.tolist(),
        }
        if getattr(self, "tracking_feed", None) is not None:
            self.tracking_feed.attach(self.grasp_tcp_to_top)
        self._payload_observation_view_state = None
        return {"vacuum_ok": True}

    def lift(self):
        """Lift clear and measure carton height from the newly exposed source support."""
        # Before support is exposed, retain the recipe's tallest carton plus
        # 50 mm at contact speed. This covers adjacent source carton rims.
        if not getattr(self, "_resume_lift_observation_only", False):
            self.move_vertical_zoned([*self.pick[:2], self.clearance], 0.45, slow_first=True,
                                     require_vacuum=True, source_motion_role="source_lift")
            staging_y = source_staging_parameters(self.recipe)[0]
            self.move([self.pick[0], staging_y, self.clearance], linear=True, require_vacuum=True,
                      source_motion_role="source_staging")
            self._source_observation_stances = [staging_y]
        self._resume_lift_observation_only = False
        observation = self.observe()
        if not observation["vacuum_ok"]:
            raise RuntimeError("Vacuum lost during lift")
        # Capture the actual lower/empty target surface before transport. This
        # is sensor evidence for later verification when carton rims touch.
        self.before_placement = observation
        paths = {}
        sequence = len(self.preplacement_captures)
        for name, frame in self.frames(observation):
            path = (
                self.output
                / "perception"
                / (f"preplacement_{len(self.completed):02d}_{sequence:03d}_{name}.npz")
            )
            savez_observation(
                path,
                **frame,
                timestamp_s=observation["timestamp_s"],
                tcp_pose=self.kin.fk(self.q),
            )
            paths[name] = str(path.relative_to(self.output))
        self.before_placement_capture_paths = paths
        self.preplacement_captures.append(
            {
                "transfer": len(self.completed),
                "sequence": sequence,
                "timestamp_s": float(observation["timestamp_s"]),
                "raw_captures": paths,
            }
        )
        self.save_feedback()
        return self.measure_lifted_carton(observation)

    def measure_lifted_carton(self, observation):
        """Measure the newly exposed source support using this actual RGB-D."""
        errors = []
        for name, frame in self.frames(observation):
            try:
                support_z, count = self.perception.exposed_support(frame, self.current["top"])
                height = float(self.current["top"][2] - support_z)
                if (
                    not self.recipe["carton_height_range"][0]
                    < height
                    < self.recipe["carton_height_range"][1]
                ):
                    raise RuntimeError(
                        f"Observed carton height {height:.4f}m is outside task range"
                    )
                self.current["size"][2] = height
                center_pose = self.current["pose"].copy()
                center_pose[:3, 3] -= self.current["normal"] * height / 2
                return {
                    "vacuum_ok": True,
                    "measured_height_m": height,
                    "exposed_support_z": support_z,
                    "support_points": count,
                    "camera": name,
                    "source_object_center_pose6d": center_pose.tolist(),
                }
            except RuntimeError as exc:
                errors.append(f"{name}: {exc}")
        raise RuntimeError("Carton height could not be measured: " + "; ".join(errors))

    def transport(self):
        """Carry with the commissioned held-pose observation or source prediction policy."""
        pose_policy = self.recipe.get("transport_pose_policy", "visual_alignment")
        if pose_policy not in ("visual_alignment", "source_pose_prediction"):
            raise ValueError("Unknown transport pose policy")
        # This experiment skips only the initial transfer's held observation.
        # A corrective regrasp must retain its original visual alignment loop.
        if getattr(self, "_correcting_placement", False):
            pose_policy = "visual_alignment"
        if pose_policy == "source_pose_prediction":
            from transport_pose_prediction import source_seal_joint_positions, validate_source_seal

            sealed = getattr(self, "sealed_payload_relation", None)
            seal_q = source_seal_joint_positions(sealed)
            validate_source_seal(sealed, self.kin.fk(seal_q), self.current["pose"],
                                 getattr(self, "grasp_tcp_to_top", None))
        if getattr(self, "transport_phase", "before_motion") == "alignment":
            if pose_policy != "visual_alignment":
                raise RuntimeError("Prediction transport cannot replay an alignment phase")
            return {"support_xyz": self.destination.tolist(), "vacuum_ok": True,
                    "payload_alignment": self.align_payload(), "reobserved_in_place": True}
        if getattr(self, "transport_phase", "before_motion") != "before_motion":
            raise RuntimeError("Transport replay refused after a transit or inspection dispatch")
        alternative_limit = int(self.recipe.get("destination_preflight_candidates", 1))
        preflight_rejections = []
        if (getattr(self, "online_planner", None) is not None and alternative_limit > 1
                and not getattr(self, "_correcting_placement", False)):
            def candidate(excluded):
                self.excluded_placement_keys = [list(key) for key in excluded]
                self.plan_destination()
                return copy.deepcopy(self.placement_plan)

            def boundary():
                return {"phase": self.transport_phase,
                        "dispatch_count": getattr(self, "trajectory_dispatch_count", 0),
                        "observation_id": json.dumps({
                            "timestamp_s": self.before_placement["timestamp_s"],
                            "captures": self.before_placement_capture_paths,
                        }, sort_keys=True),
                        "joint_positions": np.asarray(self.q).tolist()}

            selected = choose_preflight_candidate(
                candidate, lambda _: self.prepare_destination(),
                excluded=self.excluded_placement_keys, max_candidates=alternative_limit,
                preflight_error_type=DestinationPreflightError, read_boundary=boundary,
                candidate_exhaustion_type=NoObservedPlacementError,
            )
            self.excluded_placement_keys = selected["excluded_keys"]
            preflight_rejections = selected["rejections"]
            prepared = selected["prepared"]
        else:
            self.plan_destination()
            prepared = self.prepare_destination()
        transit, inspection = prepared["transit"], prepared["inspection"]
        # Mark each leg before its runtime recheck/dispatch. Only the explicit
        # zero-dispatch preflight can authorize another destination candidate.
        self.transport_phase = "transit"
        # The native planner chooses one collision-checked free-space carry.
        # Contact/inspection descents retain their straight Cartesian corridors.
        carry_linear = self.recipe.get('trajectory_mode') != 'curobo_v2'
        result = self.move(transit[:3, 3], rotation=transit[:3, :3],
                           linear=carry_linear, require_vacuum=True)
        if not result["vacuum_ok"]:
            raise RuntimeError("Vacuum lost during transport")
        if inspection is not None:
            self.transport_phase = "inspection"
            result = self.move(inspection[:3, 3], rotation=inspection[:3, :3], linear=True,
                               speed_m_s=0.05, require_vacuum=True)
            if not result["vacuum_ok"]:
                raise RuntimeError("Vacuum lost during inspection descent")
        if pose_policy == "source_pose_prediction":
            self.transport_phase = "source_pose_prediction"
            pose_result = {"payload_pose_prediction": self.predict_transport_payload(
                inspection if inspection is not None else transit)}
        else:
            self.transport_phase = "alignment"
            pose_result = {"payload_alignment": self.align_payload()}
        return {"support_xyz": self.destination.tolist(), **result, **pose_result,
                "inspection_clearance": prepared["inspection_clearance"],
                "pretransport_release_clearance": prepared["release_clearance"],
                "destination_completion_preflight": prepared.get("completion_preflight"),
                "destination_preflight_rejections": preflight_rejections}

    def predict_transport_payload(self, planned_final_tcp_pose):
        """Construct release from source FP/seal encoders without claiming held observation."""
        from transport_pose_prediction import predict_release

        release, desired, event = predict_release(
            self.sealed_payload_relation, self.grasp_tcp_to_top, self.kin.fk(self.q),
            planned_final_tcp_pose, self.place_top)
        state = getattr(self, "last_sensor_state", getattr(self, "cached", {}))
        event.update(transfer=len(self.completed), timestamp_s=state.get("timestamp_s"),
                     encoder_joint_positions=np.asarray(self.q).tolist(),
                     preplacement_raw_captures=getattr(self, "before_placement_capture_paths", {}),
                     destination_clearance_passed=False)
        try:
            event["destination_clearance"] = self.check_placement_clearance(desired, self.current["size"])
            event["destination_clearance_passed"] = True
        except Exception as exc:
            event["destination_clearance_error"] = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            with (self.output / "transport_pose_predictions.jsonl").open("a") as stream:
                stream.write(json.dumps(event, allow_nan=False) + "\n")
        self.release_tcp_pose = release
        self.desired_payload_pose = desired
        return event

    def prepare_destination(self):
        """Check the current candidate's observed clearance and both nominal legs."""
        self.place_top = float(self.destination[2] + self.current["size"][2])
        if self.place_top > self.clearance - 0.025:
            raise RuntimeError("Destination top exceeds commissioned robot clearance")
        inspection_z = getattr(self, "inspection_z", self.clearance)
        if self.recipe.get("adaptive_inspection_height", False):
            from inspection_background import max_observed_obstacle_top_bound
            from inspection_height import adaptive_inspection_height

            minimum_relative_z = None
            if getattr(self, "recipe", {}).get("inspection_volume") == "upright_yaw":
                from inspection_clearance import upright_yaw_envelope

                envelope_size = np.asarray(self.current.get("model_dimensions_m", self.current["size"])).copy()
                envelope_size[2] = self.current["size"][2]
                envelope = upright_yaw_envelope(envelope_size, self.grasp_tcp_to_top)
                minimum_relative_z = envelope["min_relative_z_m"]
            inspection_z, height_evidence = adaptive_inspection_height(
                getattr(self, "nominal_inspection_z", self.inspection_z),
                self.place_top, float(self.current["size"][2]), self.clearance,
                minimum_relative_z_m=minimum_relative_z,
                recovery_clearance_margin_m=self.recipe.get("inspection_recovery_clearance_m", 0.),
                observed_obstacle_top_bound_m=(
                    max_observed_obstacle_top_bound(self.placement_history)
                    if self.recipe.get("inspection_background_memory", False) else None),
            )
            self.inspection_z = inspection_z
            height_evidence.update(transfer=len(self.completed),
                                   candidate_key=self.placement_plan["key"],
                                   timestamp_s=self.before_placement["timestamp_s"])
            with (self.output / "inspection_height_events.jsonl").open("a") as stream:
                stream.write(json.dumps(height_evidence) + "\n")
        if inspection_z < self.place_top + 0.05:
            raise RuntimeError("Payload inspection height lacks 50mm measured stack clearance")
        # Keep the carton (rather than an off-centre learned TCP) over the target.
        # FoundationPose remeasures this preliminary relation in align_payload.
        if hasattr(self, "grasp_tcp_to_top"):
            desired_top = np.eye(4)
            desired_top[:3, :3] = nearest_rectangular_rotation(
                self.place_rotation @ DOWN,
                self.rotation @ self.grasp_tcp_to_top[:3, :3],
            )
            desired_top[:3, 3] = [*self.destination[:2], self.clearance]
            transit = desired_top @ np.linalg.inv(self.grasp_tcp_to_top)
        else:
            transit = np.eye(4)
            transit[:3, 3] = [*self.destination[:2], self.clearance]
            transit[:3, :3] = nearest_rectangular_rotation(self.place_rotation, self.rotation)
        inspection = None
        if inspection_z < self.clearance:
            if hasattr(self, "grasp_tcp_to_top"):
                desired_top[2, 3] = inspection_z
                inspection = desired_top @ np.linalg.inv(self.grasp_tcp_to_top)
            else:
                inspection = transit.copy()
                inspection[2, 3] = inspection_z
        if getattr(self, "online_planner", None) is not None:
            try:
                self.preflight_destination(transit, inspection)
            except DestinationPreflightError as primary_error:
                if (self.recipe.get("trajectory_mode") not in ("single_ik_spline", "curobo_v2")
                        or not hasattr(self, "grasp_tcp_to_top")):
                    raise
                # A rectangular payload has the same destination footprint at
                # 180 degrees. Try this distinct orientation before dispatch;
                # never jump a loaded wrist to another 2*pi joint branch.
                alternate_top = desired_top.copy()
                alternate_top[:3, :3] = desired_top[:3, :3] @ np.diag([-1., -1., 1.])
                alternate_top[2, 3] = self.clearance
                alternate_transit = alternate_top @ np.linalg.inv(self.grasp_tcp_to_top)
                alternate_inspection = None
                if inspection is not None:
                    alternate_top[2, 3] = inspection_z
                    alternate_inspection = alternate_top @ np.linalg.inv(self.grasp_tcp_to_top)
                event = {"transfer": len(self.completed),
                         "candidate_key": self.placement_plan["key"],
                         "timestamp_s": self.before_placement["timestamp_s"],
                         "original_error": str(primary_error),
                         "equivalence": "rectangular_payload_180_degree_same_footprint",
                         "original_transit": transit.tolist(),
                         "alternate_transit": alternate_transit.tolist(),
                         "dispatch_count_before": getattr(self, "trajectory_dispatch_count", 0),
                         "accepted": False}
                try:
                    self.preflight_destination(alternate_transit, alternate_inspection)
                    transit, inspection = alternate_transit, alternate_inspection
                    event["accepted"] = True
                except DestinationPreflightError as alternate_error:
                    event["alternate_error"] = str(alternate_error)
                    raise
                finally:
                    event["dispatch_count_after"] = getattr(self, "trajectory_dispatch_count", 0)
                    with (self.output / "destination_orientation_alternatives.jsonl").open("a") as stream:
                        stream.write(json.dumps(event) + "\n")
        # Reject unreachable candidates before the more expensive point-cloud
        # checks. Every check still precedes the first trajectory dispatch.
        if getattr(self, "recipe", {}).get("inspection_volume") == "upright_yaw":
            from zivid_sensor import RECOMMENDED_RANGE_M

            predicted_top = (inspection if inspection is not None else transit) @ self.grasp_tcp_to_top
            dimensions = np.asarray(self.current.get("model_dimensions_m", self.current["size"])).copy()
            dimensions[2] = self.current["size"][2]
            camera_geometry = {
                name: certify_cuboid_frustum(frame, predicted_top, dimensions,
                                             depth_range_m=RECOMMENDED_RANGE_M)
                for name, frame in self.frames(self.before_placement)
            }
            geometry_event = {"transfer": len(self.completed),
                              "timestamp_s": self.before_placement["timestamp_s"],
                              "candidate_key": self.placement_plan["key"],
                              "inspection_top_pose": predicted_top.tolist(),
                              "cameras": camera_geometry,
                              "passed": any(item["visible"] for item in camera_geometry.values()),
                              "scope": ("Predicted FOV/range only; source prediction retains this geometric gate "
                                        "without held-pose observation"
                                        if self.recipe.get("transport_pose_policy") == "source_pose_prediction"
                                        else "Predicted FOV/range only; fresh RGB-D pose acceptance still required")}
            with (self.output / "inspection_camera_geometry.jsonl").open("a") as stream:
                stream.write(json.dumps(geometry_event) + "\n")
            if not geometry_event["passed"]:
                self.reject_destination_before_motion(
                    InspectionClearanceError({"camera_geometry": geometry_event}),
                    "inspection_clearance", getattr(self, "transport_phase", "before_motion"),
                    getattr(self, "trajectory_dispatch_count", 0),
                    measured_clearance={"camera_geometry": geometry_event},
                )
        inspection_check = None
        if inspection_z < self.clearance:
            start_count = getattr(self, "trajectory_dispatch_count", 0)
            phase = getattr(self, "transport_phase", "before_motion")
            try:
                inspection_check = self.check_inspection_clearance(inspection_z)
            except InspectionClearanceError as exc:
                if getattr(self, "online_planner", None) is None:
                    raise
                self.reject_destination_before_motion(
                    exc, "inspection_clearance", phase, start_count,
                    measured_clearance=exc.evidence,
                )
        release_clearance = None
        if getattr(self, "online_planner", None) is not None:
            release_pose = np.eye(4)
            release_pose[:3, :3] = self.place_rotation @ DOWN
            release_pose[:3, 3] = [*self.destination[:2], self.place_top]
            start_count = getattr(self, "trajectory_dispatch_count", 0)
            phase = getattr(self, "transport_phase", "before_motion")
            try:
                release_clearance = self.check_placement_clearance(
                    release_pose, self.current.get("model_dimensions_m", self.current["size"])
                )
            except PlacementClearanceError as exc:
                self.reject_destination_before_motion(
                    exc, "placement_clearance", phase, start_count,
                    measured_clearance=exc.evidence,
                )
        return {"transit": transit, "inspection": inspection,
                "inspection_clearance": inspection_check, "release_clearance": release_clearance,
                "completion_preflight": getattr(self, "_destination_completion_preflight", None)}

    def preflight_destination(self, transit, inspection):
        """Check nominal loaded motion and opt-in release/return before dispatch."""
        start_count = getattr(self, "trajectory_dispatch_count", 0)
        phase = getattr(self, "transport_phase", "before_motion")
        leg = "transit"
        try:
            carry_linear = getattr(self, 'recipe', {}).get('trajectory_mode') != 'curobo_v2'
            plan = self.plan_with_payload(transit[:3, 3], transit[:3, :3],
                                          linear=carry_linear, loaded=True)
            guards = {}
            if getattr(self, "recipe", {}).get("inspection_volume") == "upright_yaw":
                guards["transit_max_commanded_tilt"] = self.loaded_payload_tilt_guard(plan)["worst_payload_pose"]
            if inspection is not None:
                leg = "inspection"
                inspection_plan = self.plan_with_payload(
                    inspection[:3, 3], inspection[:3, :3], linear=True,
                    speed_m_s=0.05, start_q=plan["positions"][-1], loaded=True)
                if getattr(self, "recipe", {}).get("inspection_volume") == "upright_yaw":
                    guards["inspection_max_commanded_tilt"] = self.loaded_payload_tilt_guard(
                        inspection_plan, start_q=plan["positions"][-1])["worst_payload_pose"]
            if getattr(self, "recipe", {}).get("placement_strategy") == "shelf_current_size":
                seed = (inspection_plan if inspection is not None else plan)["positions"][-1]
                release_top = (inspection if inspection is not None else transit) @ self.grasp_tcp_to_top
                release_top[2, 3] = self.place_top
                release = release_top @ np.linalg.inv(self.grasp_tcp_to_top)
                completion = []
                for leg in ("destination_release", "empty_retract", "empty_home"):
                    request, loaded = self.completion_path_request(leg, release, seed)
                    tail = self.plan_with_payload(**request, loaded=loaded)
                    tilt = self.loaded_payload_tilt_guard(tail, start_q=seed) if loaded else None
                    completion.append({"name": leg, "loaded": loaded,
                                       "start_q": seed.tolist(), "end_q": tail["positions"][-1].tolist(),
                                       "goal": tail["goal"].tolist(), "rotation": tail["rotation"].tolist(),
                                       "planner_evidence": tail.get('curobo_evidence', tail.get('spline_evidence')),
                                       **({'spline_evidence': tail['spline_evidence']} if 'spline_evidence' in tail else {}),
                                       "tilt_guard": tilt})
                    seed = tail["positions"][-1]
                self._destination_completion_preflight = completion
            self._inspection_preflight_pose_guards = guards
        except IKPlanningError as exc:
            self.reject_destination_before_motion(exc, leg, phase, start_count)

    def reject_destination_before_motion(self, cause, leg, phase, start_count, **details):
        end_count = getattr(self, "trajectory_dispatch_count", 0)
        if phase != "before_motion" or end_count != start_count:
            raise cause
        proof = {"candidate_key": self.placement_plan["key"], "failed_leg": leg,
                 "phase_at_start": phase, "dispatch_count_at_start": start_count,
                 "dispatch_count_at_failure": end_count,
                 "dispatch_count_delta": end_count - start_count,
                 "cause_type": type(cause).__name__, **details}
        event = {"transfer": len(self.completed), "error": str(cause), **proof,
                 "timestamp_s": self.before_placement["timestamp_s"],
                 "raw_captures": self.before_placement_capture_paths}
        if not hasattr(self, "destination_rejection_scopes"):
            self.destination_rejection_scopes = []
        # Scope follows the final rejected branch for a candidate; an earlier
        # primary IK failure may have been resolved by its equivalent yaw.
        self.destination_rejection_scopes.append({
            key: event[key] for key in ("candidate_key", "failed_leg", "timestamp_s",
                                       "phase_at_start", "dispatch_count_at_start",
                                       "dispatch_count_at_failure", "dispatch_count_delta")})
        with (self.output / "destination_preflight_rejections.jsonl").open("a") as stream:
            stream.write(json.dumps(event) + "\n")
        raise DestinationPreflightError(str(cause), proof) from cause

    def check_inspection_clearance(self, inspection_z):
        """Inspect a conservative payload sphere before descent.

        Bound all payload rotations about the measured top centre, plus the
        existing 50mm maximum suction offset. Missing footprint cells are
        diagnostic-only when configured, otherwise they fail closed.
        This uses the RGB-D captured before the robot covers the target;
        it is not a guarantee concerning obstacles moving after that capture.
        """
        if getattr(self, "recipe", {}).get("inspection_volume") == "upright_yaw":
            return self.check_upright_inspection_clearance(inspection_z)
        size = np.asarray(self.current["size"], dtype=float)
        radius = float(max(np.linalg.norm([size[0]/2, size[1]/2, size[2]]),
                           np.linalg.norm([.235/2, .160/2, .180])) + 0.05)
        bottom, ceiling = inspection_z - radius, self.clearance + radius
        bins = 12
        axis = (np.arange(bins) + .5) / bins * 2 - 1
        gx, gy = np.meshgrid(axis, axis)
        required = gx*gx + gy*gy < 1
        seen = np.zeros((bins, bins), dtype=bool)
        obstacles, excluded = 0, 0
        exclusion_evidence = None
        for _, frame in self.frames(self.before_placement):
            cloud = self.perception.organized_points(frame)
            valid = (frame["depth"] > 0) & np.isfinite(cloud).all(axis=-1)
            xy = cloud[..., :2] - self.destination[:2]
            inside = valid & (np.linalg.norm(xy, axis=-1) < radius)
            payload_surface, exclusion_evidence = self.payload_surface_mask(cloud, self.before_placement)
            occupied = inside & (cloud[..., 2] >= bottom) & (cloud[..., 2] <= ceiling)
            excluded += int(np.count_nonzero(occupied & payload_surface))
            obstacles += int(np.count_nonzero(occupied & ~payload_surface))
            free = inside & (cloud[..., 2] < bottom)
            cells = np.clip(((xy[free] / radius + 1) * bins / 2).astype(int), 0, bins-1)
            if len(cells):
                seen[cells[:, 1], cells[:, 0]] = True
        evidence = {"timestamp_s": self.before_placement["timestamp_s"],
                    "inspection_z_base_m": inspection_z, "bounding_sphere_radius_m": radius,
                    "swept_z_base_m": [bottom, ceiling], "obstacle_points": obstacles,
                    "excluded_payload_surface_points": excluded,
                    "payload_exclusion": exclusion_evidence,
                    "required_cells": int(required.sum()), "observed_free_cells": int((seen & required).sum()),
                    "raw_captures": self.before_placement_capture_paths}
        missing_policy = getattr(self, "recipe", {}).get("inspection_missing_depth_policy", "strict")
        if missing_policy not in ("strict", "diagnostic_only"):
            raise ValueError("Unknown inspection missing-depth policy")
        evidence.update(missing_depth_policy=missing_policy,
                        coverage_complete=bool(np.all(seen[required])),
                        coverage_is_motion_gate=missing_policy == "strict",
                        observed_obstacle_clear=bool(obstacles < 20),
                        diagnostics=[] if np.all(seen[required]) else ["unobserved_footprint_cells"],
                        decision_scope=("observed_obstacles_only_coverage_is_diagnostic"
                                        if missing_policy == "diagnostic_only" else
                                        "observed_obstacles_and_observed_coverage"),
                        passed=bool(obstacles < 20 and
                                    (missing_policy == "diagnostic_only" or np.all(seen[required]))))
        self.last_inspection_evidence = evidence
        with (self.output / "inspection_clearance.jsonl").open("a") as stream:
            stream.write(json.dumps(evidence) + "\n")
        if not evidence["passed"]:
            raise InspectionClearanceError(evidence)
        return evidence

    def check_upright_inspection_clearance(self, inspection_z):
        """Observed all-yaw volume from actual tool geometry and measured attachment."""
        from inspection_clearance import (
            evaluate_upright_inspection,
            prepare_inspection_observations,
            upright_yaw_envelope,
        )
        from stationary_depth import fuse_stationary_rgbd, temporal_obstacle_guard

        observation = self.before_placement
        relation = getattr(self, "sealed_payload_relation", None)
        if not relation or not relation.get("accepted"):
            raise ValueError("Inspection requires an accepted sealed payload relation")
        attachment = np.asarray(relation["tcp_to_top"], dtype=float)
        size = np.asarray(self.current.get("model_dimensions_m", self.current["size"])).copy()
        size[2] = self.current["size"][2]
        envelope = upright_yaw_envelope(size, attachment)
        cache_key = (id(observation), float(observation["timestamp_s"]),
                     id(relation), tuple(attachment.ravel()), tuple(size))
        def prepare_capture(capture, paths):
            frames, clouds, masks, exclusion = dict(self.frames(capture)), {}, {}, None
            for name, frame in frames.items():
                clouds[name] = self.perception.organized_points(frame)
                masks[name], exclusion = self.payload_surface_mask(clouds[name], capture)
            return prepare_inspection_observations(
                frames, capture_timestamp_s=capture["timestamp_s"],
                capture_encoders={key: capture[key] for key in ("joint_positions", "joint_velocities")},
                capture_vacuum_ok=capture["vacuum_ok"], raw_capture_paths=paths,
                point_clouds=clouds, payload_surface_masks=masks, payload_exclusion=exclusion,
            )

        if getattr(self, "_inspection_observation_cache_key", None) != cache_key:
            self._inspection_observation_cache = prepare_capture(
                observation, self.before_placement_capture_paths)
            self._inspection_raw_prepared = [self._inspection_observation_cache]
            self._inspection_observation_cache_key = cache_key
        capture_q = self._inspection_observation_cache["evidence"]["capture_encoders"]["joint_positions"]
        captured_top = self.kin.fk(np.asarray(capture_q)) @ attachment
        inspection_top = np.eye(4)
        inspection_top[:3, :3] = self.place_rotation @ DOWN
        inspection_top[:3, 3] = [*self.destination[:2], inspection_z]
        transit_top = inspection_top.copy()
        transit_top[2, 3] = self.clearance
        guards = {"captured_payload": captured_top, "current_payload": self.kin.fk(self.q) @ attachment,
                  "planned_inspection": inspection_top, "planned_transit": transit_top,
                  **getattr(self, "_inspection_preflight_pose_guards", {})}
        evidence = evaluate_upright_inspection(
            self._inspection_observation_cache, envelope, self.destination[:2],
            inspection_z, self.clearance, pose_guards=guards,
            component_columns=self.recipe.get("inspection_ray_component_columns", False),
            missing_depth_policy=self.recipe.get("inspection_missing_depth_policy", "strict"),
        )
        def use_commissioned_background(result):
            if (self.recipe.get("inspection_missing_depth_policy", "strict") == "diagnostic_only"
                    or not self.recipe.get("inspection_background_memory", False) or result["passed"]
                    or "background_memory" in result
                    or result["obstacle_points"] >= 20
                    or not result.get("temporal_obstacle_guard", {"passed": True})["passed"]):
                return result
            from inspection_background import (
                apply_background_memory,
                prepare_commissioned_background,
            )
            from robot_occupancy import check_cell_occupancy, prepare_current_occupancy

            history = self.placement_history
            # An unverified release/correction is not a documented scene update.
            if (len(history) != len(self.completed) or getattr(self, "_correcting_placement", False)
                    or any(item.get("status") != "verified" for item in self.placement_corrections)):
                result["background_memory_unavailable_reason"] = "unverified_controlled_scene_update"
                return result
            if not hasattr(self, "_commissioned_background"):
                receipt = next((item for item in self.commissioning_events
                                if item.get("selected_camera") == "target"), None)
                if receipt is None:
                    result["background_memory_unavailable_reason"] = "no_accepted_commissioning_target"
                    return result
                path = next(item["raw_capture"] for item in receipt["views"]
                            if item.get("camera") == "target" and item.get("accepted") is True)
                with np.load(self.output / path) as archive:
                    frame = {key: archive[key] for key in archive.files}
                self._commissioned_background = prepare_commissioned_background(
                    frame, camera_name="target", raw_capture_path=path, commissioning_event=receipt)
            verified = []
            for index, (item, event) in enumerate(zip(history, self.completed, strict=True)):
                capture = next((item for item in reversed(self.verification_captures)
                                if item["transfer"] == index), None)
                if capture is None:
                    result["background_memory_unavailable_reason"] = "missing_placement_verification_capture"
                    return result
                verified.append({"transfer": index, "history": item,
                                 "verification_event": event, "verification_capture": capture})
            occupancy_key = (tuple(self.q), tuple(size), tuple(attachment.ravel()))
            if getattr(self, "_current_occupancy_cache_key", None) != occupancy_key:
                self._current_occupancy_cache = prepare_current_occupancy(self.q, size, attachment)
                self._current_occupancy_cache_key = occupancy_key
            return apply_background_memory(
                result, self._commissioned_background,
                fresh_views=self._inspection_observation_cache["views"], verified_placements=verified,
                current_occupancy=self._current_occupancy_cache, occupancy_checker=check_cell_occupancy,
                static_scene_contract=self.recipe.get("static_scene_contract"),
            )

        def preserve_temporal_obstacles(result):
            if len(self._inspection_raw_prepared) > 1 and "temporal_obstacle_guard" not in result:
                guard = temporal_obstacle_guard(self._inspection_raw_prepared, envelope,
                                                self.destination[:2], inspection_z, self.clearance)
                result["temporal_obstacle_guard"] = guard
                if not guard["passed"]:
                    result["passed"] = False
                    result["rejection_reasons"].append("observed_obstacle_in_raw_temporal_capture")
            return result

        # History can establish the original endpoint gate without extra capture
        # latency; the mandatory fresh-depth/current-actor vetoes still apply.
        evidence = use_commissioned_background(preserve_temporal_obstacles(evidence))
        capture_count = int(self.recipe.get("inspector_temporal_capture_count", 1))
        if (self.recipe.get("inspection_missing_depth_policy", "strict") != "diagnostic_only"
                and capture_count > 1 and not evidence["passed"] and evidence["obstacle_points"] < 20
                and len(self._inspection_raw_prepared) == 1):
            # Capture real stationary observations only when unknown rays block
            # an otherwise empty corridor. No model calls or motion occur here.
            captures, paths = [observation], [self.before_placement_capture_paths]
            prefix = f"inspection_burst_{len(self.completed):02d}_{round(observation['timestamp_s']*1000)}"
            for index in range(1, capture_count):
                capture = self.observe()
                capture_paths = {}
                for name, frame in self.frames(capture):
                    path = self.output / "perception" / f"{prefix}_{index}_{name}.npz"
                    arrays = {**frame, "timestamp_s": capture["timestamp_s"],
                              "tcp_pose": self.kin.fk(np.asarray(capture["joint_positions"]))}
                    savez_observation(path, **arrays)
                    capture_paths[name] = str(path.relative_to(self.output))
                captures.append(capture)
                paths.append(capture_paths)
            fused, fusion = fuse_stationary_rgbd(captures, paths)
            self._inspection_raw_prepared = [prepare_capture(capture, source_paths)
                                            for capture, source_paths in zip(captures, paths, strict=True)]
            derived_paths, clouds, masks, exclusions = {}, {}, {}, {}
            for name, frame in self.frames(fused):
                cloud = self.perception.organized_points(frame)
                clouds[name] = cloud
                # A fused return is removable only when every recorded
                # capture pose attributes it to the measured held surface.
                attributed = [self.payload_surface_mask(cloud, capture) for capture in captures]
                masks[name] = np.logical_and.reduce([item[0] for item in attributed])
                exclusions[name] = [item[1] for item in attributed]
                path = self.output / "perception" / f"{prefix}_derived_{name}.npz"
                savez_observation(path, **{**frame, "timestamp_s": fused["timestamp_s"],
                                           "tcp_pose": self.kin.fk(np.asarray(fused["joint_positions"]))})
                derived_paths[name] = str(path.relative_to(self.output))
            fusion["derived_captures"] = derived_paths
            fusion["payload_mask_rule"] = "intersection_of_all_capture_pose_surface_predicates_on_fused_points"
            fusion["payload_exclusions"] = exclusions
            fusion["source_prepared_evidence"] = [item["evidence"] for item in self._inspection_raw_prepared]
            prepared = prepare_inspection_observations(
                fused["cameras"], capture_timestamp_s=fused["timestamp_s"],
                capture_encoders={key: fused[key] for key in ("joint_positions", "joint_velocities")},
                capture_vacuum_ok=fused["vacuum_ok"], raw_capture_paths=derived_paths,
                point_clouds=clouds, payload_surface_masks=masks,
                payload_exclusion=next(iter(exclusions.values()))[-1],
            )
            prepared["evidence"]["temporal_fusion"] = fusion
            self._inspection_observation_cache = prepared
            guards["captured_payload"] = self.kin.fk(np.asarray(fused["joint_positions"])) @ attachment
            guards["current_payload"] = self.kin.fk(self.q) @ attachment
            evidence = evaluate_upright_inspection(
                prepared, envelope, self.destination[:2], inspection_z, self.clearance,
                pose_guards=guards,
                component_columns=self.recipe.get("inspection_ray_component_columns", False),
                missing_depth_policy=self.recipe.get("inspection_missing_depth_policy", "strict"),
            )
        evidence = use_commissioned_background(preserve_temporal_obstacles(evidence))
        evidence.update(transfer=len(self.completed), candidate_key=self.placement_plan["key"],
                        sealed_payload_relation=copy.deepcopy(relation),
                        source_observed_payload_pose=self.current["pose"].tolist())
        self.last_inspection_evidence = evidence
        with (self.output / "inspection_clearance.jsonl").open("a") as stream:
            stream.write(json.dumps(evidence) + "\n")
        if not evidence["passed"]:
            raise InspectionClearanceError(evidence)
        return evidence

    def payload_surface_mask(self, cloud, observation):
        """Attribute only a thin measured payload surface; never declare free cells.

        The relation is frozen at an accepted pose plus a confirmed vacuum seal.
        Capture-time encoders (not a later TCP) propagate it to the RGB-D frame.
        Interior/nearby points are not erased. Occluded cells remain unknown.
        """
        empty = np.zeros(np.asarray(cloud).shape[:-1], dtype=bool)
        relation = getattr(self, "sealed_payload_relation", None)
        disabled = {"enabled": False, "reason": "no_confirmed_seal_pose_and_capture_encoders"}
        if (not relation or not relation.get("accepted") or observation.get("vacuum_ok") is not True
                or "joint_positions" not in observation):
            return empty, disabled
        q = np.asarray(observation["joint_positions"], dtype=float)
        transform = np.asarray(relation["tcp_to_top"], dtype=float)
        size = np.asarray(self.current.get("model_dimensions_m", self.current["size"]), dtype=float).copy()
        size[2] = float(self.current["size"][2])
        if (q.shape != (6,) or transform.shape != (4, 4) or size.shape != (3,)
                or not np.isfinite(np.r_[q, transform.ravel(), size]).all() or np.any(size <= 0)
                or np.linalg.norm(transform[:3, 3]) >= .05
                or not np.allclose(transform[:3, :3].T @ transform[:3, :3], np.eye(3), atol=1e-5)):
            return empty, disabled
        predicted = self.kin.fk(q) @ transform
        local = (cloud - predicted[:3, 3]) @ predicted[:3, :3]
        center_local = local + np.array([0., 0., size[2] / 2])
        excess = np.abs(center_local) - size / 2
        outside = np.linalg.norm(np.maximum(excess, 0), axis=-1)
        signed = outside + np.minimum(np.max(excess, axis=-1), 0)
        tolerance = .010
        mask = np.isfinite(local).all(axis=-1) & (np.abs(signed) <= tolerance)
        return mask, {"enabled": True, "pose_source": "accepted_pose_seal_relation_capture_encoders",
                      "pose_backend": relation.get("pose_backend"),
                      "seal_timestamp_s": relation.get("timestamp_s"),
                      "capture_timestamp_s": observation["timestamp_s"],
                      "predicted_top_pose": predicted.tolist(), "dimensions_m": size.tolist(),
                      "surface_tolerance_m": tolerance,
                      "rigid_grasp_assumption": True, "missing_depth_is_free": False}

    def align_payload(self):
        """Observe the elevated carton; align its measured pose before descent."""
        desired = np.eye(4)
        desired[:3, :3] = self.place_rotation @ DOWN
        desired[:3, 3] = [*self.destination[:2], getattr(self, "inspection_z", self.clearance)]
        for attempt in range(3):
            observation = self.observe()
            if not observation["vacuum_ok"]:
                raise RuntimeError("Vacuum lost before in-hand visual measurement")
            tcp_pose = self.kin.fk(self.q)
            candidates, rejected, captures = [], [], []
            index = len(self.payload_alignment_events)
            for name, frame in self.frames(observation):
                path = self.output / "perception" / f"in_hand_{index:03d}_{name}.npz"
                savez_observation(
                    path, **frame, tcp_pose=tcp_pose, timestamp_s=observation["timestamp_s"]
                )
                captures.append(str(path.relative_to(self.output)))
                try:
                    item = self.perception.held_carton(
                        frame, tcp_pose, self.current["size"], f"held_{index:03d}_{name}",
                        model_dimensions=self.current.get("model_dimensions_m"),
                        **self.tracking_context(name, observation),
                    )
                    item["camera"] = name
                    candidates.append(item)
                except HeldObservationError as exc:
                    rejected.append({"camera": name, "reason": str(exc)})
            event = {
                "transfer": len(self.completed),
                "attempt": attempt,
                "timestamp_s": float(observation["timestamp_s"]),
                "raw_captures": captures,
                "rejected_views": rejected,
                "tcp_pose": tcp_pose.tolist(),
                "preplacement_raw_captures": self.before_placement_capture_paths,
            }
            self.payload_alignment_events.append(event)
            if not candidates:
                self.save_feedback()
                raise HeldPoseUnobservableError("Held carton pose unobservable: " + json.dumps(rejected))
            item = max(
                candidates, key=lambda obj: (min(obj["perimeter_coverage"]), obj["visible_points"])
            )
            for other in candidates:
                agreement = payload_alignment_error(other["pose"], item["pose"])
                if agreement["xy_error_m"] > 0.005 or agreement["orientation_error_deg"] > 1.0:
                    self.save_feedback()
                    raise RuntimeError("Held-carton measurements disagree between cameras")
            desired[:3, :3] = nearest_rectangular_rotation(desired[:3, :3], item["pose"][:3, :3])
            command, tcp_to_payload = compensated_tcp_pose(tcp_pose, item["pose"], desired)
            error = payload_alignment_error(item["pose"], desired)
            event.update(
                camera=item["camera"],
                measured_payload_pose=item["pose"].tolist(),
                desired_payload_pose=desired.tolist(),
                tcp_to_payload=tcp_to_payload.tolist(),
                observed_dimensions_m=item["size"].tolist(),
                perimeter_coverage=item["perimeter_coverage"],
                merged_fragment_count=item["merged_fragment_count"],
                fragment_pixel_boxes=item["fragment_pixel_boxes"],
                held_visibility=item.get("held_visibility"),
                **error,
            )
            self.save_feedback()
            print("PAYLOAD_ALIGNMENT", json.dumps(event), flush=True)
            if (
                error["xy_error_m"] <= 0.002
                and error["z_error_m"] <= 0.002
                and error["orientation_error_deg"] <= 0.35
            ):
                release = desired.copy()
                release[2, 3] = self.place_top
                self.release_tcp_pose = release @ np.linalg.inv(tcp_to_payload)
                self.desired_payload_pose = release.copy()
                self.desired_payload_pose[2, 3] = self.place_top
                clearance = self.check_placement_clearance(self.desired_payload_pose, item["size"])
                event["destination_clearance"] = clearance
                event["aligned"] = True
                self.save_feedback()
                return event
            if attempt < 2:
                if self.recipe.get("alignment_fine_damping", False):
                    from alignment_control import alignment_correction_command

                    command, _, control = alignment_correction_command(
                        tcp_pose, item["pose"], desired, enabled=True
                    )
                    event["correction_control"] = control
                    event["corrected_tcp_command"] = command.tolist()
                    self.save_feedback()
                self.move(command[:3, 3], rotation=command[:3, :3], linear=True,
                           speed_m_s=0.05, require_vacuum=True)
        raise RuntimeError("In-hand carton did not align after two visual corrections")

    def save_feedback(self):
        (self.output / "placement_feedback.json").write_text(
            json.dumps(
                {
                    "payload_alignment_events": self.payload_alignment_events,
                    "placement_corrections": self.placement_corrections,
                    "preplacement_captures": getattr(self, "preplacement_captures", []),
                    "verification_captures": getattr(self, "verification_captures", []),
                },
                indent=2,
            )
        )

    def check_placement_clearance(self, desired_pose, observed_size):
        accepted, errors = [], []
        for name, frame in self.frames(self.before_placement):
            try:
                result = self.perception.placement_clearance(
                    frame,
                    desired_pose,
                    observed_size,
                    self.destination[2],
                    self.recipe["footprint_edge_allowance_m"],
                    self.recipe["minimum_observed_clearance_m"],
                )
                accepted.append(
                    {
                        "camera": name,
                        "raw_capture": self.before_placement_capture_paths[name],
                        **result,
                    }
                )
            except RuntimeError as exc:
                if isinstance(exc, PlacementClearanceError):
                    raise
                errors.append(f"{name}: {exc}")
        if not accepted:
            raise RuntimeError("No observed destination clearance: " + "; ".join(errors))
        return accepted

    def place(self):
        """Lower to measured support, release vacuum and move clear for inspection."""
        descent_segments = placement_descent_segments(
            self.kin.fk(self.q)[:3, 3],
            self.release_tcp_pose[:3, 3],
            float(self.current["size"][2]),
        )
        if self.recipe.get("trajectory_mode") in ("single_ik_spline", "curobo_v2"):
            contact = ({'support_contact_role': 'destination_release'}
                       if self.recipe.get('trajectory_mode') == 'curobo_v2' else {})
            self.move_continuous_speed_zones(descent_segments,
                                            rotation=self.release_tcp_pose[:3, :3], require_vacuum=True,
                                            **contact)
        else:
            for goal, speed in descent_segments:
                self.move(goal, rotation=self.release_tcp_pose[:3, :3], linear=True,
                          speed_m_s=speed, require_vacuum=True)
        settled = self.wait_for_settled_encoders()
        actual = self.kin.fk(self.q)
        position_error = float(np.linalg.norm(actual[:3, 3] - self.release_tcp_pose[:3, 3]))
        angle_error = float(
            np.rad2deg(
                Rotation.from_matrix(actual[:3, :3].T @ self.release_tcp_pose[:3, :3]).magnitude()
            )
        )
        if position_error > 0.002 or angle_error > 0.5:
            raise RuntimeError("Robot moved outside release pose tolerance while settling")
        result = self.request("vacuum", closed=False)
        if result["vacuum_ok"]:
            raise RuntimeError("Vacuum switch stayed active after release")
        self.sealed_payload_relation = None
        self.move_vertical_zoned(
            [*self.release_tcp_pose[:2, 3], self.clearance], 0.05, slow_first=True
        )
        self.home()
        self.request("wait", steps=120)
        return {
            "released": True,
            "release_position_error_m": position_error,
            "release_orientation_error_deg": angle_error,
            "encoder_settling": settled,
        }

    def wait_for_settled_encoders(self):
        consecutive = 0
        for attempt in range(20):
            state = self.request("wait", steps=24)
            if not state["vacuum_ok"]:
                raise RuntimeError("Vacuum lost while waiting for supported release")
            speed = float(np.max(np.abs(self.qd)))
            if not np.isfinite(speed):
                raise RuntimeError("Nonfinite joint velocity before vacuum release")
            consecutive = consecutive + 1 if speed < 0.01 else 0
            if consecutive >= 2:
                return {
                    "wait_seconds": (attempt + 1) / 10,
                    "max_joint_speed_rad_s": speed,
                    "threshold_rad_s": 0.01,
                }
        raise RuntimeError("Robot joint velocities did not settle before vacuum release")

    def verify(self):
        """Verify a complete placed pose; correct one small placement drift visually."""
        try:
            return self._verify_placement()
        except Exception as exc:
            for correction in reversed(self.placement_corrections):
                if correction["transfer"] == len(self.completed):
                    correction.update(
                        status=("awaiting_held_observation" if self.recoverable_correction_observation(exc)
                                else "failed"), error=str(exc),
                    )
                    break
            if self.verification_captures and self.verification_captures[-1]["transfer"] == len(
                self.completed
            ):
                self.verification_captures[-1]["verification_error"] = str(exc)
            self.save_feedback()
            raise

    def recoverable_correction_observation(self, error):
        """Only a typed, sealed alignment failure may resume a corrective grasp."""
        return (
            isinstance(error, HeldPoseUnobservableError)
            and getattr(self, "_correcting_placement", False)
            and getattr(self, "transport_phase", None) == "alignment"
            and getattr(self, "last_sensor_state", {}).get("vacuum_ok") is True
            and any(record["transfer"] == len(self.completed)
                    for record in self.placement_corrections)
        )

    def _verify_placement(self):
        target = np.r_[self.destination[:2], self.place_top]
        for attempt in range(2):
            observation = self.observe()
            # A graph recovery re-enters attempt zero for the same transfer.
            # Keep every observation and inference label tied to its own pixels.
            sequence = len(self.verification_captures)
            label = f"verify_{len(self.completed):02d}_try{attempt}_{sequence:03d}"
            capture = {
                "transfer": len(self.completed),
                "attempt": attempt,
                "sequence": sequence,
                "timestamp_s": float(observation["timestamp_s"]),
                "raw_captures": {},
            }
            (self.output / "perception").mkdir(parents=True, exist_ok=True)
            for name, frame in self.frames(observation):
                path = (
                    self.output
                    / "perception"
                    / f"{label}_{name}.npz"
                )
                savez_observation(path, **frame, timestamp_s=observation["timestamp_s"])
                capture["raw_captures"][name] = str(path.relative_to(self.output))
            self.verification_captures.append(capture)
            self.save_feedback()
            if observation["vacuum_ok"]:
                raise RuntimeError("Gripper did not release")
            proposals = []
            for name, frame in self.frames(observation):
                found = self.perception.cartons(
                    frame,
                    f"{label}_{name}",
                    zone=self.recipe["destination_zone_xy"],
                    estimate_pose=False,
                )
                for obj in found:
                    obj["camera"] = name
                # FoundationPose may move an observed top by at most 25 mm.
                # A proposal beyond 40 + 25 mm cannot pass the existing final
                # distance gate. Keep every plausible alternative across views;
                # geometric proximity alone must not choose the verified pose.
                proposals.extend(
                    obj
                    for obj in found
                    if np.all(np.abs(obj["size"][:2] - self.current["size"][:2]) <= 0.020)
                    and np.linalg.norm(obj["top"] - target) <= 0.040 + 0.025 + 1e-9
                )
            candidates = []
            capture["pose_candidate_count"] = len(proposals)
            capture["pose_rejections"] = []
            for index, obj in enumerate(proposals):
                name = obj["camera"]
                frame = observation["cameras"][name]
                pose_label = f"{label}_{name}_candidate_{index:02d}_pose"
                try:
                    with self.perception.evidence.capture(frame, pose_label, observation["timestamp_s"]):
                        item = self.perception.estimate_carton_pose(
                            frame, obj["mask"], obj, pose_label, held_observation=False,
                            **self.tracking_context(name, observation),
                        )
                except PoseAcceptanceError as exc:
                    capture["pose_rejections"].append({"camera": name, "label": pose_label,
                                                        "reason": str(exc)})
                    continue
                candidates.append(item)
            item = (
                min(candidates, key=lambda obj: np.linalg.norm(obj["top"] - target))
                if candidates
                else None
            )
            if item is None or np.linalg.norm(item["top"] - target) > 0.040:
                raise RuntimeError(
                    "Placed carton center unobservable; dense placement cannot continue"
                )
            error = payload_alignment_error(item["pose"], self.desired_payload_pose)
            if error["z_error_m"] > 0.025:
                raise RuntimeError("Placed carton support height is incorrect")
            if (
                error["xy_error_m"] <= self.recipe["placement_xy_tolerance_m"]
                and error["orientation_error_deg"] <= self.recipe["placement_yaw_tolerance_deg"]
            ):
                break
            if attempt:
                self.placement_corrections[-1]["after"] = error
                raise RuntimeError(
                    "Placed carton remained outside dense placement tolerance after correction"
                )
            if any(record["transfer"] == len(self.completed) for record in self.placement_corrections):
                raise RuntimeError("Placement correction budget already exhausted for this transfer")
            correction = {
                "transfer": len(self.completed),
                "before": error,
                "observed_pose": item["pose"].tolist(),
                "status": "started",
            }
            self.placement_corrections.append(correction)
            self.save_feedback()
            self.correct_placement(item)
            correction["status"] = "released_for_reinspection"
            self.save_feedback()
        else:
            raise RuntimeError("Placement verification did not converge")
        corrected = [record for record in self.placement_corrections
                     if record["transfer"] == len(self.completed)]
        if corrected:
            corrected[-1].update(status="verified", after=error)
            self._correcting_placement = False
            self.save_feedback()
        if getattr(self, "online_planner", None) is None:
            self.supports[self.column] = float(item["top"][2])
        else:
            self.placement_history.append({**self.placement_plan, "top_z": float(item["top"][2]),
                                           "observed_payload_pose": item["pose"].tolist()})
        event = {
            "station": self.station,
            "transfer": len(self.completed),
            "success": True,
            "estimated_xy_error_m": error["xy_error_m"],
            "estimated_top_height_error_m": error["z_error_m"],
            "estimated_orientation_error_deg": error["orientation_error_deg"],
            "observed_top": item["top"].tolist(),
            "target_top": target.tolist(),
            "measured_carton_height_m": float(self.current["size"][2]),
            "observed_dimensions_m": self.current["size"].tolist(),
            "dimensions_m": np.asarray(self.current.get("model_dimensions_m", self.current["size"])).tolist(),
            "commanded_payload_pose": self.desired_payload_pose.tolist(),
            "observed_payload_pose": item["pose"].tolist(),
            "placement_plan": getattr(self, "placement_plan", None),
            "verification_method": "instance_pose",
            "center_observable": True,
            "placement_correction_count": int(bool(corrected)),
        }
        self.events.append(event)
        self.completed.append(event)
        self.end_object_tracking("placement_verified")
        print("VISUAL_VERIFY", json.dumps(event), flush=True)
        return {**event, "route": "next"}

    def correct_placement(self, item):
        """Regrasp the visible newly placed carton once, using the same sensor loop."""
        self.current = item
        self._correcting_placement = True
        self.transport_phase = "before_motion"
        awaiting_observation = False
        try:
            self.choose_grasp(item, self.cached, f"regrasp_{len(self.completed):02d}")
            self.approach()
            self.grasp()
            self.lift()
            self.transport()
            self.place()
        except HeldPoseUnobservableError as exc:
            awaiting_observation = self.recoverable_correction_observation(exc)
            raise
        finally:
            if not awaiting_observation:
                self._correcting_placement = False

    def finish(self):
        """Report a bounded smoke run separately from a completed full-pallet transfer."""
        if len(self.completed) != self.limit:
            raise RuntimeError("Incomplete transfer count or vacuum still active")
        observation = self.observe()
        if observation["vacuum_ok"]:
            raise RuntimeError("Incomplete transfer count or vacuum still active")
        missing_policy = self.recipe.get("inspection_missing_depth_policy", "strict")
        if missing_policy not in ("strict", "diagnostic_only"):
            raise ValueError("Unknown source-deck missing-depth policy")
        full = self.limit == self.recipe["expected_count"]
        empty_evidence = None
        if full:
            # Observed raised geometry remains a failure. The user's advisory
            # mode records incomplete empty-deck coverage without failing work
            # whose requested transfers were individually verified.
            # Use the commissioned source ROI, including its actual footprint and
            # offset, rather than the differently sized destination pallet.
            bounds = np.asarray(self.recipe["source_zone_xy"], dtype=float).copy()
            bounds[0] += .08
            bounds[1] -= .08
            if (bounds.shape != (2, 2) or not np.isfinite(bounds).all()
                    or np.any(bounds[1] <= bounds[0])
                    or not np.isfinite(self.pallet["deck_z"])):
                raise RuntimeError("Source support region is unobserved: invalid commissioned bounds")
            support_clouds = []
            views = []
            paths = {}
            for name, frame in self.frames(observation):
                path = self.output / "perception" / f"finish_{name}.npz"
                path.parent.mkdir(parents=True, exist_ok=True)
                savez_observation(path, **{**frame, "timestamp_s": observation["timestamp_s"],
                    "tcp_pose": self.kin.fk(np.asarray(observation["joint_positions"]))})
                paths[name] = str(path.relative_to(self.output))
            for name, frame in self.frames(observation):
                cloud = self.perception.full_cloud(frame)
                source = cloud[np.isfinite(cloud).all(axis=1) & in_zone(cloud, bounds)]
                raised = source[source[:, 2] > self.pallet["deck_z"] + 0.08]
                # 25mm admits deck measurement error and the commissioned 6mm
                # source/destination deck difference, but neither the floor nor
                # a carton top qualifies as observed empty support.
                support = source[np.abs(source[:, 2] - self.pallet["deck_z"]) <= .025]
                support_clouds.append(support)
                views.append({"camera": name, "source_points": len(source),
                              "support_points": len(support), "raised_points": len(raised)})
            # At most 50mm cells reveal carton-sized missing patches while
            # admitting the nominal deck's 41mm board gaps. Three distinct 5mm
            # returns per cell reject isolated noise and duplicated camera rays.
            shape = np.ceil((bounds[1] - bounds[0]) / .05).astype(int)
            required = int(np.prod(shape))
            counts = np.zeros(required, dtype=int)
            if support_clouds:
                support = np.concatenate(support_clouds)
                _, unique = np.unique(np.floor((support[:, :2] - bounds[0]) / .005),
                                      axis=0, return_index=True)
                cells = np.minimum(((support[unique, :2] - bounds[0]) /
                                    (bounds[1] - bounds[0]) * shape).astype(int), shape - 1)
                counts = np.bincount(cells[:, 0] + shape[0] * cells[:, 1], minlength=required)
            observed = int(np.count_nonzero(counts >= 3))
            empty_evidence = {"bounds_xy": bounds.tolist(), "grid_shape": shape.tolist(),
                              "observed_support_cells": observed, "required_support_cells": required,
                              "minimum_distinct_support_returns_per_cell": 3,
                              "support_height_tolerance_m": .025,
                              "support_samples_per_cell": counts.tolist(), "views": views,
                              "missing_depth_is_free": False,
                              "timestamp_s": float(observation["timestamp_s"]), "raw_captures": paths,
                              "capture_encoders": {key: np.asarray(observation[key]).tolist()
                                                   for key in ("joint_positions", "joint_velocities")},
                              "capture_vacuum_ok": observation["vacuum_ok"],
                              "verified_transfers": len(self.completed), "requested_transfers": self.limit,
                              "deck_z_base_m": float(self.pallet["deck_z"]),
                              "raised_height_threshold_m": .08, "maximum_raised_points_per_camera": 250,
                              "observed_raised_geometry": any(view["raised_points"] > 250 for view in views),
                              "missing_depth_policy": missing_policy, "coverage_complete": observed == required,
                              "coverage_is_task_success_gate": missing_policy == "strict",
                              "source_empty_observation_status": (
                                  "observed_raised_geometry" if any(view["raised_points"] > 250 for view in views)
                                  else "observed_empty_with_complete_deck_coverage" if observed == required
                                  else "coverage_incomplete_absence_unconfirmed")}
            self.source_empty_evidence = empty_evidence
            (self.output / "source_empty_evidence.json").write_text(json.dumps(empty_evidence, indent=2))
            if empty_evidence["observed_raised_geometry"]:
                raise RuntimeError("Source still contains raised depth after full count: " + json.dumps(views))
            if observed != required and missing_policy == "strict":
                raise RuntimeError("Source support region is unobserved after full count: " +
                                   json.dumps(empty_evidence))
        return {
            "success": True,
            "verified_transfers": len(self.completed),
            "full_pallet_complete": full,
            "requested_transfers": self.limit,
            "source_empty_evidence": empty_evidence,
        }


def main():
    parser = argparse.ArgumentParser()
    from migration_options import add_options, recipe_options
    add_options(parser)
    parser.add_argument("--address", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--station", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--expected-count", type=int,
                        help="Declared task inventory count only; no source layout is supplied")
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--base-height", type=float, default=0.85)
    parser.add_argument("--pose-backend", choices=("foundationpose", "wapr", "geometry"))
    parser.add_argument("--wapr-initialization", choices=("native", "upright_surface_center"),
                        help="WAPR translation initialization; known-upright is explicit opt-in")
    parser.add_argument("--wapr-renderer", choices=("ogl",), default=None,
                        help="WAPR renderer (license-oriented backend supports upstream OGL only)")
    parser.add_argument("--grasp-backend", choices=("graspgen", "top_center"))
    parser.add_argument("--graspgen-num-grasps", type=int, default=4096)
    parser.add_argument("--graspgen-model-profile", choices=("legacy_single_cup", "finetuned_six_cup_v1"),
                        default="legacy_single_cup")
    parser.add_argument("--graspgen-training-run", type=Path)
    parser.add_argument("--motion-profile", choices=("conservative", "transit_fast"), default="conservative",
                        help="Opt-in transit timing rehearsal; slower contact/inspection timing is preserved")
    parser.add_argument("--trajectory-mode", choices=("segmented_ik", "single_ik_spline", "curobo_v2"),
                        default="curobo_v2")
    parser.add_argument("--perception-fast", action="store_true")
    parser.add_argument("--source-selection-policy", choices=("legacy", "fixed_top_row_major", "fixed_top_nearest"),
                        default="legacy")
    parser.add_argument("--transport-pose-policy", choices=("visual_alignment", "source_pose_prediction"),
                        default="visual_alignment")
    parser.add_argument("--known-target-stack-guard", action="store_true")
    parser.add_argument("--spline-bound-mode", choices=("legacy_global", "interval_correlated"), default="legacy_global")
    parser.add_argument("--trajectory-payload-format", choices=("dense", "compact_spline", "curobo_v2"), default="curobo_v2")
    parser.add_argument("--prewarm-models", action="store_true")
    parser.add_argument("--tracking-stream-descriptor", type=Path)
    parser.add_argument("--placement-strategy", choices=("anchors", "shelf_current_size"),
                        default="anchors")
    parser.add_argument("--inspection-volume", choices=("sphere", "upright_yaw"), default="sphere")
    parser.add_argument("--inspection-missing-depth-policy", choices=("strict", "diagnostic_only"),
                        default="strict")
    parser.add_argument("--adaptive-inspection-height", action="store_true")
    parser.add_argument("--inspection-recovery-clearance-m", type=float, default=0.)
    parser.add_argument("--source-staging-y-m", type=float, default=0.)
    parser.add_argument("--source-staging-recovery-y-m", type=float, nargs="*", default=[])
    parser.add_argument("--inspection-background-memory", action="store_true")
    parser.add_argument("--alignment-fine-damping", action="store_true",
                        help="Damp small observed angular corrections; retain final pose gates")
    parser.add_argument("--pose-model-manifest", type=Path)
    parser.add_argument("--payload-observation-height-m", type=float)
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    recipe = default_recipe(args.base_height)
    if args.recipe:
        recipe.update(json.loads(args.recipe.read_text()))
    recipe.update(recipe_options(args))
    if args.expected_count is not None:
        recipe["expected_count"] = args.expected_count
    if args.pose_backend:
        recipe["pose_backend"] = args.pose_backend
    if args.wapr_initialization:
        recipe["wapr_initialization"] = args.wapr_initialization
    if args.wapr_renderer:
        recipe["wapr_renderer"] = args.wapr_renderer
    if args.grasp_backend:
        recipe["grasp_backend"] = args.grasp_backend
    recipe["graspgen_num_grasps"] = args.graspgen_num_grasps
    recipe["graspgen_model_profile"] = args.graspgen_model_profile
    if args.graspgen_training_run:
        if args.graspgen_model_profile != "finetuned_six_cup_v1":
            parser.error("A training run requires the finetuned_six_cup_v1 model profile")
        recipe["graspgen_training_run"] = str(args.graspgen_training_run.resolve())
    recipe["motion_profile"] = args.motion_profile
    recipe["trajectory_mode"] = args.trajectory_mode
    recipe["perception_fast"] = args.perception_fast
    recipe["source_selection_policy"] = args.source_selection_policy
    recipe["transport_pose_policy"] = args.transport_pose_policy
    recipe["known_target_stack_guard"] = args.known_target_stack_guard
    recipe["spline_bound_mode"] = args.spline_bound_mode
    recipe["trajectory_payload_format"] = args.trajectory_payload_format
    recipe["prewarm_models"] = args.prewarm_models
    if args.tracking_stream_descriptor:
        recipe["tracking_stream_descriptor"] = str(args.tracking_stream_descriptor.resolve())
        recipe["tracking_max_registrations"] = 6
    recipe["placement_strategy"] = args.placement_strategy
    recipe["inspection_volume"] = args.inspection_volume
    recipe["inspection_missing_depth_policy"] = args.inspection_missing_depth_policy
    if args.inspection_missing_depth_policy == "diagnostic_only":
        recipe["graspgen_approach_observations"] = 1
    recipe["source_staging_y_m"] = args.source_staging_y_m
    recipe["source_staging_recovery_y_m"] = args.source_staging_recovery_y_m
    recipe["inspection_background_memory"] = args.inspection_background_memory
    recipe["static_scene_contract"] = ("only_controlled_robot_and_verified_carton_changes_v1"
                                       if args.inspection_background_memory else None)
    recipe["inspection_ray_component_columns"] = args.inspection_volume == "upright_yaw"
    recipe["inspector_temporal_capture_count"] = (
        4 if args.inspection_volume == "upright_yaw"
        and args.inspection_missing_depth_policy == "strict" else 1)
    recipe["adaptive_inspection_height"] = args.adaptive_inspection_height
    recipe["inspection_recovery_clearance_m"] = args.inspection_recovery_clearance_m
    recipe["alignment_fine_damping"] = args.alignment_fine_damping
    if args.payload_observation_height_m is not None:
        recipe["payload_observation_z"] = args.payload_observation_height_m - args.base_height
    if args.pose_model_manifest:
        recipe["pose_model_manifest"] = str(args.pose_model_manifest.resolve())
    if recipe.get('runtime_verification') == 'none':
        from unchecked_worker import run_unchecked
        raise SystemExit(run_unchecked(args, recipe))
    conn = Client(args.address, family="AF_UNIX")
    report = {
        "success": False,
        "station": args.station,
        "phases": [],
        "recipe": recipe,
        "numpy_runtime": {"version": np.__version__, "file": np.__file__},
    }
    policy = None
    try:
        policy = WarehousePolicy(conn, output, recipe, args.limit, args.station)
        policy.commission()
        result = gap.execute(
            HERE / ('graph_optimized' if recipe['graph_profile'] == 'atomic' else 'graph'),
            policy, trace_dir=output / "transfer", max_node_workers=1
        )
        report["phases"].append(
            {
                "mode": "pallet_to_pallet",
                "success": result.success,
                "error": str(result.error) if result.error else None,
                "seconds": result.duration_s,
            }
        )
        if not result.success:
            raise RuntimeError(str(result.error))
        report.update(
            success=True,
            full_pallet_complete=policy.limit == recipe["expected_count"],
            requested_transfers=policy.limit,
            grid_counts=policy.grid_counts,
        )
    except Exception as exc:
        report["error"] = str(exc)
        traceback.print_exc()
    finally:
        if policy:
            try:
                if policy.tracking_feed is not None:
                    policy.tracking_feed.close()
                if policy.tracking_object_id is not None:
                    snapshot = policy.perception.tracking_snapshot(
                        object_id=policy.tracking_object_id,
                        now_s=float(policy.last_sensor_state.get('timestamp_s', policy.cached['timestamp_s'])))
                    policy.tracking_lifetimes.append({
                        'object_id': policy.tracking_object_id, 'reason': 'worker_shutdown_snapshot',
                        **{key: value for key, value in snapshot.items() if key != 'result'}})
                policy.perception.close_tracking()
            except Exception as exc:
                report.update(success=False, tracking_shutdown_error=str(exc))
                traceback.print_exc()
            # Release the model subprocess even if later report serialization fails.
            if policy.grasp_estimator is not None:
                try:
                    policy.grasp_estimator.close()
                except Exception as exc:
                    report.update(success=False, model_shutdown_error=str(exc))
                    traceback.print_exc()
            if policy.curobo_planner is not None:
                try:
                    policy.curobo_planner.close()
                except Exception as exc:
                    report.update(success=False, planner_shutdown_error=str(exc))
            try:
                policy.perception.evidence.close()
            except Exception as exc:
                report.update(success=False, evidence_error=str(exc))
                traceback.print_exc()
            report.update(
                events=policy.events,
                observation_requests=policy.observation_requests,
                capture_rejections=policy.capture_rejections,
                payload_alignment_events=policy.payload_alignment_events,
                placement_corrections=policy.placement_corrections,
                commissioning_events=policy.commissioning_events,
                preplacement_captures=policy.preplacement_captures,
                verification_captures=policy.verification_captures,
                motion_settling_events=policy.motion_settling_events,
                recovery_events=policy.recovery_events,
                stage_timings=policy.stage_timings,
                selection_events=policy.selection_events,
                excluded_source_candidates=policy.excluded_source_candidates,
                placement_plans=policy.placement_plans,
                placement_history=policy.placement_history,
                tool_calls=policy.perception.calls,
                tool_timings=policy.perception.timings,
                pose_backend=policy.perception.pose_backend,
                model_startup=policy.model_startup,
                tracking_lifetimes=policy.tracking_lifetimes,
                tracking_feed_metrics=(policy.tracking_feed.metrics if policy.tracking_feed else None),
                grasp_backend=policy.grasp_backend,
                graspgen_events=(policy.grasp_estimator.events if policy.grasp_estimator else []),
                pose_provenance=(policy.perception.pose_estimator.provenance
                                 if policy.perception.pose_estimator else None),
                pose_inferences=(len(policy.perception.pose_estimator.events)
                                 if policy.perception.pose_estimator else 0),
                foundationpose_inferences=(len(policy.perception.pose_estimator.events)
                    if policy.perception.pose_backend == "foundationpose"
                    and policy.perception.pose_estimator else 0),
                observation_fields=sorted(policy.cached),
                camera_fields=sorted(next(iter(policy.cached.get("cameras", {}).values()), {})),
                runtime_module_origins={
                    name: str(Path(module.__file__).resolve())
                    for name, module in sys.modules.items()
                    if getattr(module, "__file__", None)
                    and (name in ("__main__", "source_priority", "perception", "foundation_pose",
                                  "wapr_pose", "pose_reference", "suction_grasp")
                         or name == "gap" or name.startswith(("gap.", "gap_core", "gap_skills", "robot_skills")))
                },
                simulator_modules_loaded=[
                    name
                    for name in sys.modules
                    if name.startswith(("isaacsim", "omni.", "pxr.", "plant", "environment"))
                ],
            )
        (output / "policy_result.json").write_text(json.dumps(report, indent=2))
        conn.send({"op": "done", "success": report["success"], "result": report})
        conn.recv()
        conn.close()
    raise SystemExit(0 if report["success"] else 1)


if __name__ == "__main__":
    main()
