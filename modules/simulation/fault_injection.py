"""Adapter-local disturbances and evidence; never add fields to policy IPC.

The wrapped plant remains the only simulator owner. Digital faults replace a
single delivered channel; optical faults change USD geometry; placement faults
are explicitly kinematic translations, not force-driven pushes. This module
imports no Isaac/USD package until an optical cover is actually requested.
"""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

FAULT_CASES = (
    "control", "depth_once", "depth_burst3", "depth_persistent", "rgb_once",
    "lens_cover_once", "lens_cover_persistent", "vacuum_no_seal", "held_view_once",
    "placement_shift_12mm", "placement_shift_60mm", "placement_shift_repeat_12mm",
)
CAMERA_FIELDS = ("rgb", "depth", "intrinsics", "camera_to_base")


def _array_metadata(array):
    array = np.ascontiguousarray(array)
    return {"shape": list(array.shape), "dtype": str(array.dtype),
            "sha256": hashlib.sha256(array.tobytes()).hexdigest()}


def _target_depth_half_plane(frame, tcp_pose):
    """Zero observed depth on u >= projected encoder TCP; never synthesize a return."""
    depth, rgb = np.asarray(frame['depth']), np.asarray(frame['rgb'])
    k = np.asarray(frame['intrinsics'], dtype=float)
    camera = np.asarray(frame['camera_to_base'], dtype=float)
    if (depth.ndim != 2 or rgb.shape != (*depth.shape, 3) or min(depth.shape) < 2
            or k.shape != (3, 3) or not np.isfinite(k).all()
            or k[0, 0] <= 0 or k[1, 1] <= 0 or not np.allclose(k[2], [0, 0, 1])):
        raise ValueError('Invalid target camera calibration/shape')
    for pose in (camera, tcp_pose):
        if (pose.shape != (4, 4) or not np.isfinite(pose).all()
                or not np.allclose(pose[3], [0, 0, 0, 1])
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=1e-5)
                or not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=1e-5)):
            raise ValueError('Invalid rigid camera/TCP calibration')
    optical = np.linalg.solve(camera, np.r_[tcp_pose[:3, 3], 1.])[:3]
    if optical[2] <= 0:
        raise ValueError('Encoder TCP is behind target camera')
    pixel = k @ optical
    uv = pixel[:2] / pixel[2]
    h, w = depth.shape
    if not (0 <= uv[0] < w-1 and 0 <= uv[1] < h-1):
        raise ValueError('Encoder TCP is outside target camera image')
    first_column = int(np.ceil(uv[0]))
    changed = depth.copy()
    changed[:, first_column:] = 0
    valid_before = np.isfinite(depth) & (depth > 0)
    valid_after = np.isfinite(changed) & (changed > 0)
    removed = int(np.count_nonzero(valid_before & ~valid_after))
    if removed == 0 or np.count_nonzero(valid_after) < 100 or float(np.std(rgb)) < 1:
        raise ValueError('Half-plane dropout would not retain a healthy camera')
    return {**frame, 'depth': changed}, {
        'projected_tcp_uv': uv.tolist(), 'optical_tcp_z_m': float(optical[2]),
        'half_plane': 'u >= encoder_tcp_u', 'first_zero_column': first_column,
        'zeroed_columns': [first_column, w], 'erased_valid_depth_pixels': removed,
        'remaining_valid_depth_pixels': int(np.count_nonzero(valid_after)),
        'rgb_std': float(np.std(rgb)), 'geometry_source': 'delivered_encoders_calibrated_fk_K_T_only',
    }


def _create_lens_cover(plant, path):
    """Opaque, non-colliding plate in optical XY, 25 cm along optical +Z."""
    from pxr import Gf, Sdf, UsdGeom, UsdShade

    camera_to_world = plant.rigs[plant.active].cameras["source"].camera_to_world
    pose = np.array(camera_to_world, dtype=float, copy=True)
    pose[:3, 3] += pose[:3, :3] @ np.array([0.0, 0.0, 0.25])
    size = np.array([0.3, 0.3, 0.004])
    # Check the full plate against every H2017's calibrated 1.7 m reach sphere.
    corners = np.array([[x, y, z] for x in (-0.15, 0.15)
                        for y in (-0.15, 0.15) for z in (-0.002, 0.002)])
    corners = corners @ pose[:3, :3].T + pose[:3, 3]
    clearance = min(float(np.linalg.norm(corners - base, axis=1).min())
                    for base in plant.bases)
    if clearance <= 1.7:
        raise RuntimeError("Optical cover would enter the robot workspace")
    cube = UsdGeom.Cube.Define(plant.stage, path)
    cube.CreateSizeAttr(1.0)
    scaled = pose.copy()
    scaled[:3, :3] = pose[:3, :3] @ np.diag(size)
    cube.AddTransformOp().Set(Gf.Matrix4d(*scaled.T.flatten().tolist()))
    cube.CreateDisplayColorAttr([Gf.Vec3f(0.01, 0.01, 0.01)])
    cube.CreateDisplayOpacityAttr([1.0])
    material = UsdShade.Material.Define(plant.stage, path + "/OpaqueMaterial")
    shader = UsdShade.Shader.Define(plant.stage, path + "/OpaqueMaterial/Surface")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.01))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(1.0)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(cube.GetPrim()).Bind(material)
    # No CollisionAPI or RigidBodyAPI: this is solely an optical obstruction.
    return {"prim_path": path, "size_m": size.tolist(),
            "optical_offset_m": [0.0, 0.0, 0.25], "cover_to_world": pose.tolist(),
            "minimum_robot_base_distance_m": clearance, "collision_enabled": False}


class FaultInjector:
    """Wrap ``WarehousePlant.handle`` without changing its response contract."""

    def __init__(self, plant, case, output, *, sensor_trigger="observation_2"):
        if case not in FAULT_CASES:
            raise ValueError(f"Unknown fault case: {case}")
        if sensor_trigger not in {"observation_2", "graph_select", "graph_transport"}:
            raise ValueError(f"Unknown sensor fault trigger: {sensor_trigger}")
        if sensor_trigger == "graph_select" and any(Path(output).glob(
                "h*/transfer/node_data/select_stage.select/iters/000/resolved_inputs.json")):
            raise ValueError("Graph-select fault timing requires a fresh output without previous select markers")
        if case == "held_view_once" and sensor_trigger != "graph_transport":
            raise ValueError("held_view_once requires graph_transport")
        if sensor_trigger == "graph_transport" and case != "held_view_once":
            raise ValueError("graph_transport is only valid for held_view_once")
        if sensor_trigger == "graph_transport" and any(Path(output).glob(
                "h*/transfer/node_data/transport_stage.transport/iters/000/resolved_inputs.json")):
            raise ValueError("Graph-transport fault timing requires a fresh output without previous transport markers")
        self._held_view_states, self._held_last_vacuum = {}, {}
        self.plant, self.case, self.output = plant, case, Path(output)
        self.sensor_trigger = sensor_trigger
        self._armed_stations = set()
        self.output.mkdir(parents=True, exist_ok=True)
        self.events = []
        self.request_count = 0
        self.observe_counts = Counter()
        self.applied_count = 0
        self._covers = {}
        self._vacuum_closed = {}
        self._pending_placement = None
        self.events_path = self.output / "adapter_faults.jsonl"
        self.trace_path = self.output / "adapter_ipc_trace.jsonl"
        self.events_path.touch()
        self.trace_path.touch()

    def _event(self, event_type, details, evidence=None):
        event = {
            "id": f"fault_{len(self.events) + 1:04d}", "case": self.case,
            "event_type": event_type, "station": int(self.plant.active),
            "request_index": self.request_count,
            "observe_count": self.observe_counts[self.plant.active],
            "timestamp_s": self.plant.tick / 240, "details": details,
        }
        if evidence is not None:
            event["evidence"] = evidence
        self.events.append(event)
        if event_type == "applied":
            self.applied_count += 1
        with self.events_path.open("a") as stream:
            stream.write(json.dumps(event) + "\n")
        return event

    def _sensor_evidence(self, before, after, *, camera="source"):
        folder = self.output / "fault_evidence" / f"fault_{len(self.events) + 1:04d}"
        folder.mkdir(parents=True, exist_ok=True)
        result = {}
        for phase, frame in (("before", before), ("after", after)):
            # Explicit allowlist prevents simulator/object metadata in archives.
            npz = folder / f"{phase}_{camera}.npz"
            rgb = folder / f"{phase}_{camera}_rgb.png"
            depth = folder / f"{phase}_{camera}_depth_mm.png"
            np.savez_compressed(npz, **{key: frame[key] for key in CAMERA_FIELDS})
            Image.fromarray(frame["rgb"]).save(rgb)
            mm = np.nan_to_num(np.asarray(frame["depth"], dtype=float),
                               nan=0.0, posinf=0.0, neginf=0.0) * 1000
            Image.fromarray(np.clip(mm, 0, 65535).astype(np.uint16)).save(depth)
            result.update({phase + "_npz": str(npz.relative_to(self.output)),
                           phase + "_rgb_png": str(rgb.relative_to(self.output)),
                           phase + "_depth_png": str(depth.relative_to(self.output))})
        return result

    def _eligible_sensor_fault(self):
        station = int(self.plant.active)
        if self.sensor_trigger == "graph_select":
            # Harness timing only: GaP writes resolved inputs before invoking
            # this tool. Unlike dag_trace.json, this exists during its first
            # observe RPC. Neither the marker nor graph state enters policy IPC.
            marker = self.output / f"h{station + 1}/transfer/node_data/select_stage.select/iters/000/resolved_inputs.json"
            if station not in self._armed_stations:
                if not marker.is_file():
                    return False
                self._armed_stations.add(station)
                self._event("armed", {"sensor_trigger": self.sensor_trigger,
                                      "trigger_artifact": str(marker.relative_to(self.output))})
            ready = True
        else:
            ready = self.observe_counts[station] >= 2
        return ready and (
            self.case.endswith("_persistent")
            or self.applied_count < (3 if self.case == "depth_burst3" else 1)
        )

    def _covered_observation(self, request):
        station = self.plant.active
        cover = self._covers.get(station)
        if cover is None:
            baseline = self.plant.handle(request)
            path = f"/World/AdapterFaults/SourceLensCoverH{station + 1}"
            try:
                geometry = _create_lens_cover(self.plant, path)
            except Exception:
                # Also clean a partially authored prim if USD material setup fails.
                self.plant.stage.RemovePrim(path)
                raise
            cover = {"path": path, "geometry": geometry,
                     "before": baseline["cameras"]["source"],
                     "before_timestamp_s": float(baseline["timestamp_s"])}
            self._covers[station] = cover
        failed = True
        try:
            response = self.plant.handle(request)
            failed = False
        finally:
            if failed or self.case == "lens_cover_once":
                self.plant.stage.RemovePrim(cover["path"])
                self._covers.pop(station, None)
            if failed:
                self._event("applied", {"mechanism": "usd_optical_cover",
                    **cover["geometry"], "capture_failed": True})
                self._event("removed", {"prim_path": cover["path"],
                                        "reason": "capture_failed"})
        evidence = self._sensor_evidence(cover["before"], response["cameras"]["source"])
        self._event("applied", {"mechanism": "usd_optical_cover", **cover["geometry"],
            "before_reference": "last_uncovered_native_capture",
            "before_timestamp_s": cover["before_timestamp_s"],
            "after_timestamp_s": float(response["timestamp_s"])}, evidence)
        if self.case == "lens_cover_once":
            self._event("removed", {"prim_path": cover["path"], "reason": "one_capture_complete"})
        return response

    def _tcp_world(self):
        station = self.plant.active
        local = self.plant.kin.fk(self.plant.robots[station].get_joint_positions())
        return np.asarray(local[:3, 3]) + np.asarray(self.plant.bases[station])

    def _released_carton(self):
        tcp = self._tcp_world()
        nearest = None
        for index, (body, meta) in enumerate(zip(self.plant.boxes, self.plant.box_meta, strict=True)):
            if meta["station"] != self.plant.active:
                continue
            position, _ = body.get_world_pose()
            distance = float(np.linalg.norm(np.asarray(position) - tcp))
            if np.isfinite(distance) and distance < 0.4 and (
                    nearest is None or distance < nearest[0]):
                nearest = (distance, index)
        if nearest is None:
            raise RuntimeError("Cannot identify released carton within 0.4 m of active TCP")
        return {"station": self.plant.active, "box_index": nearest[1],
                "release_tcp_world_m": tcp.tolist(), "distance_to_tcp_m": nearest[0],
                "retreat_trajectory_seen": False}

    def _placement_dispatch(self, request):
        station, op = self.plant.active, request["op"]
        limit = 2 if self.case == "placement_shift_repeat_12mm" else 1
        candidate = None
        if (op == "vacuum" and not request["closed"]
                and self._vacuum_closed.get(station, False)
                and self.applied_count < limit and self._pending_placement is None):
            candidate = self._released_carton()
        pending = self._pending_placement
        if (op == "observe" and pending is not None and pending["station"] == station
                and pending["retreat_trajectory_seen"]):
            body = self.plant.boxes[pending["box_index"]]
            position, orientation = body.get_world_pose()
            tcp = self._tcp_world()
            # Never teleport under an unretracted tool. The normal policy retreats
            # and homes before verification; these checks only delay the injection.
            if (np.linalg.norm(tcp - pending["release_tcp_world_m"]) >= 0.05
                    and np.linalg.norm(tcp - position) > 0.4):
                displacement = np.array([0.060 if self.case == "placement_shift_60mm"
                                         else 0.012, 0.0, 0.0])
                after = np.asarray(position) + displacement
                body.set_world_pose(position=after, orientation=orientation)
                self._event("applied", {"mechanism": "kinematic_pose_translation",
                    "box_index": pending["box_index"],
                    "displacement_world_m": displacement.tolist(),
                    "before_world_m": np.asarray(position).tolist(),
                    "after_world_m": after.tolist(),
                    "orientation_wxyz": np.asarray(orientation).tolist(),
                    "release_tcp_world_m": pending["release_tcp_world_m"],
                    "application_tcp_world_m": tcp.tolist()})
                self._pending_placement = None
        response = self.plant.handle(request)
        if candidate is not None and not response["vacuum_ok"]:
            self._pending_placement = candidate
            self._event("armed", {key: value for key, value in candidate.items()
                                  if key != "retreat_trajectory_seen"})
        if op == "trajectory" and self._pending_placement is not None:
            if self._pending_placement["station"] == station:
                self._pending_placement["retreat_trajectory_seen"] = True
        self._vacuum_closed[station] = bool(response["vacuum_ok"])
        return response

    def _skip_held_view_fault(self, state, reason):
        if state['status'] not in {'skipped', 'applied', 'restored'}:
            state['status'] = 'skipped'
            self._event('skipped', {'sensor_trigger': self.sensor_trigger,
                                   'reason': reason,
                                   'loaded_trajectory_request_indices': state['trajectories']})

    def _held_view_dispatch(self, request):
        """One adapter-only dropout at the first proven post-inspection capture."""
        station, op = int(self.plant.active), request['op']
        state = self._held_view_states.get(station)
        marker = self.output / f'h{station + 1}/transfer/node_data/transport_stage.transport/iters/000/resolved_inputs.json'
        if state is None and self.applied_count == 0 and marker.is_file():
            state = {'status': 'armed', 'trajectories': [], 'trajectory_proofs': []}
            self._held_view_states[station] = state
            self._event('armed', {'sensor_trigger': self.sensor_trigger,
                                 'trigger_artifact': str(marker.relative_to(self.output)),
                                 'trigger_artifact_sha256': hashlib.sha256(marker.read_bytes()).hexdigest(),
                                 'expected_sequence': 'two loaded trajectory RPCs then first observe'})
        previous_vacuum = self._held_last_vacuum.get(station)
        try:
            response = self.plant.handle(request)
        except Exception:
            if state is not None:
                self._skip_held_view_fault(state, 'native_request_failed')
            raise
        self._held_last_vacuum[station] = response.get('vacuum_ok')
        if state is None or state['status'] in {'skipped', 'restored'}:
            return response
        if state['status'] == 'applied':
            if op == 'observe':
                state['status'] = 'restored'
                folder = self.output / 'fault_evidence' / f'fault_{len(self.events) + 1:04d}'
                folder.mkdir(parents=True, exist_ok=True)
                restored_path = folder / 'restored_target.npz'
                np.savez_compressed(restored_path, **{
                    k: response['cameras']['target'][k] for k in CAMERA_FIELDS})
                self._event('restored', {'mechanism': 'native_target_depth_restored',
                                        'camera': 'target', 'channel': 'depth',
                                        'native_fields': {k: _array_metadata(response['cameras']['target'][k])
                                                          for k in CAMERA_FIELDS}},
                            {'restored_npz': str(restored_path.relative_to(self.output))})
            return response
        if response.get('vacuum_ok') is not True or op == 'vacuum':
            self._skip_held_view_fault(state, 'vacuum_state_not_continuously_held')
        elif op == 'trajectory':
            if request.get('require_vacuum') is not True or previous_vacuum is not True:
                self._skip_held_view_fault(state, 'trajectory_missing_loaded_vacuum_proof')
            elif len(state['trajectories']) >= 2:
                self._skip_held_view_fault(state, 'more_than_two_trajectories_before_capture')
            else:
                state['trajectories'].append(self.request_count)
                state['trajectory_proofs'].append({
                    'request_index': self.request_count, 'require_vacuum': True,
                    'before_vacuum_ok': True, 'after_vacuum_ok': True,
                    'positions': _array_metadata(request['positions']),
                    'returned_joint_positions': np.asarray(response['joint_positions']).tolist(),
                })
        elif op == 'observe':
            if len(state['trajectories']) == 0:
                # A preflight rejection may reobserve before any loaded motion.
                return response
            if len(state['trajectories']) != 2:
                self._skip_held_view_fault(state, 'capture_before_both_loaded_trajectories')
                return response
            try:
                before = response['cameras']['target']
                joints = np.asarray(response['joint_positions'], dtype=float)
                if joints.shape != (6,) or not np.isfinite(joints).all():
                    raise ValueError('Invalid delivered joint encoders')
                tcp = np.asarray(self.plant.kin.fk(joints), dtype=float)
                after, details = _target_depth_half_plane(before, tcp)
            except (KeyError, ValueError, np.linalg.LinAlgError) as exc:
                self._skip_held_view_fault(state, 'invalid_projection_or_unhealthy_fault: ' + str(exc))
                return response
            evidence = self._sensor_evidence(before, after, camera='target')
            delivered = {**response, 'cameras': {**response['cameras'], 'target': after}}
            source_path = (self.output / evidence['before_npz']).parent / 'unchanged_source.npz'
            np.savez_compressed(source_path, **{
                k: response['cameras']['source'][k] for k in CAMERA_FIELDS})
            evidence['unchanged_source_npz'] = str(source_path.relative_to(self.output))
            details.update(mechanism='digital_target_depth_half_plane', camera='target', channel='depth',
                           joint_positions=joints.tolist(), encoder_tcp_pose=tcp.tolist(),
                           capture_timestamp_s=float(response['timestamp_s']),
                           loaded_trajectory_request_indices=state['trajectories'].copy(),
                           loaded_trajectory_proofs=state['trajectory_proofs'].copy(),
                           missing_depth_is_fabricated_free_space=False,
                           before_fields={k: _array_metadata(before[k]) for k in CAMERA_FIELDS},
                           after_fields={k: _array_metadata(after[k]) for k in CAMERA_FIELDS},
                           before_source_fields={k: _array_metadata(response['cameras']['source'][k])
                                                 for k in CAMERA_FIELDS},
                           after_source_fields={k: _array_metadata(delivered['cameras']['source'][k])
                                                for k in CAMERA_FIELDS})
            state['status'] = 'applied'
            self._event('applied', details, evidence)
            return delivered
        elif op != 'wait':
            self._skip_held_view_fault(state, 'unexpected_request_before_capture')
        return response

    def _dispatch(self, request):
        if self.case == "held_view_once":
            return self._held_view_dispatch(request)
        if self.case.startswith("placement_shift_"):
            return self._placement_dispatch(request)
        if (self.case.startswith("lens_cover_") and request["op"] == "observe"
                and self._eligible_sensor_fault()):
            return self._covered_observation(request)
        if (self.case == "vacuum_no_seal" and request["op"] == "vacuum"
                and request["closed"] and self.applied_count == 0):
            response = self.plant.handle({**request, "closed": False})
            self._event("applied", {"mechanism": "vacuum_command_override",
                "commanded_closed": True, "applied_closed": False,
                "actual_vacuum_ok": bool(response["vacuum_ok"])})
            return response
        response = self.plant.handle(request)
        if (request["op"] == "observe" and self.case in
                ("depth_once", "depth_burst3", "depth_persistent", "rgb_once")
                and self._eligible_sensor_fault()):
            key = "rgb" if self.case == "rgb_once" else "depth"
            before = response["cameras"]["source"]
            after = {**before, key: np.zeros_like(before[key])}
            evidence = self._sensor_evidence(before, after)
            self._event("applied", {"mechanism": "sensor_channel_zero",
                                    "camera": "source", "channel": key}, evidence)
            return {**response, "cameras": {**response["cameras"], "source": after}}
        return response

    def handle(self, request):
        """Trace one policy request; auxiliary evidence captures stay local."""
        self.request_count += 1
        station, op = int(self.plant.active), request["op"]
        if op == "observe":
            self.observe_counts[station] += 1
        first_event = len(self.events)
        command = {}
        if op == "vacuum":
            command["closed"] = bool(request["closed"])
        elif op == "wait":
            command["steps"] = int(request["steps"])
        elif op == "trajectory":
            meta = _array_metadata(np.asarray(request["positions"]))
            command = {"trajectory_shape": meta["shape"],
                       "trajectory_sha256": meta["sha256"],
                       "require_vacuum": bool(request.get("require_vacuum", False))}
        trace = {"request_index": self.request_count, "op": op, "station": station,
                 "observe_count": self.observe_counts[station], "request": command}
        try:
            response = self._dispatch(request)
            measured = {key: np.asarray(response[key]).tolist()
                        for key in ("joint_positions", "joint_velocities", "vacuum_ok")
                        if key in response}
            if "timestamp_s" in response:
                measured["timestamp_s"] = float(response["timestamp_s"])
            if "cameras" in response:
                measured["cameras"] = {
                    name: {key: _array_metadata(frame[key]) for key in CAMERA_FIELDS}
                    for name, frame in response["cameras"].items()
                }
            trace.update(ok=True, response=measured)
            return response
        except Exception as error:
            trace.update(ok=False, error_type=type(error).__name__)
            raise
        finally:
            trace.update(timestamp_s=self.plant.tick / 240,
                         event_ids=[e["id"] for e in self.events[first_event:]])
            with self.trace_path.open("a") as stream:
                stream.write(json.dumps(trace) + "\n")

    def summary(self):
        return {"case": self.case, "sensor_trigger": self.sensor_trigger,
                "request_count": self.request_count,
                "observe_counts": {str(k): v for k, v in self.observe_counts.items()},
                "applied_count": self.applied_count, "triggered": self.applied_count > 0,
                "events": list(self.events), "fault_events_file": str(self.events_path),
                "ipc_trace_file": str(self.trace_path)}
