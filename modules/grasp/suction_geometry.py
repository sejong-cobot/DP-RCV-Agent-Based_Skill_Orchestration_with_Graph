"""Observed RGB-D feasibility of learned contact poses for the H2017 six-cup tool.

This gate is not a multi-cup learned model or a full robot collision planner.
Input poses use the robot TCP at the cup contact plane, with +Z pointing into
the object. Upstream model conventions must be converted by the caller.
"""

import hashlib

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

# Independent of Isaac/USD imports: these are the authored tool calibration in
# isaac_h2017_palletizing/assets.py:17,117–143 and kinematics.py:12.
CUP_CENTERS = np.array([(x, y, 0.) for x in (-.075, 0., .075) for y in (-.05, .05)])
CUP_RADIUS_M = .024
PLATE_DIMENSIONS_M = [.235, .160, .025]
TOOL_FLANGE_TO_TCP_M = .180
APPROACH_M = .100
GEOMETRY_VERSION = "h2017_six_cup_ray_sweep_v1"


def tool_geometry():
    """Static commissioning calibration, including the PBR ribs and bolt heads.

    Centres below are TCP coordinates: flange Z=0 is TCP Z=-180 mm.
    The seal radius stays 24 mm; the decorative rubber ribs extend to 25 mm.
    This description is independent of any scene instance or simulator state.
    """
    primitives = [
        {"name": "tool_mount", "kind": "box", "center_tcp_m": [0., 0., -.1475],
         "dimensions_m": [.070, .070, .065]},
        {"name": "vacuum_plate", "kind": "box", "center_tcp_m": [0., 0., -.1025],
         "dimensions_m": PLATE_DIMENSIONS_M.copy()},
    ]
    for index, (x, y, _) in enumerate(CUP_CENTERS):
        for name, radius, height, z in (("stem", .012, .066, -.057),
                                        ("cup", .024, .026, -.014)):
            primitives.append({"name": f"{name}_{index}", "kind": "cylinder",
                               "center_tcp_m": [float(x), float(y), z],
                               "radius_m": radius, "height_m": height,
                               "contact_interface": name == "cup"})
        for rib, z in enumerate((-.023, -.016, -.009)):
            primitives.append({"name": f"cup_rib_{index}_{rib}", "kind": "cylinder",
                               "center_tcp_m": [float(x), float(y), z],
                               "radius_m": .025, "height_m": .0025})
    for index, (x, y) in enumerate(((-.101, -.064), (-.101, .064),
                                   (.101, -.064), (.101, .064))):
        primitives.append({"name": f"plate_bolt_{index}", "kind": "cylinder",
                           "center_tcp_m": [x, y, -.088], "radius_m": .0045,
                           "height_m": .004})
    return {"version": GEOMETRY_VERSION, "cup_centers_tcp_m": CUP_CENTERS.tolist(),
            "cup_radius_m": CUP_RADIUS_M, "plate_dimensions_m": PLATE_DIMENSIONS_M.copy(),
            "flange_to_tcp_m": TOOL_FLANGE_TO_TCP_M,
            "approach_m": APPROACH_M, "approach_direction_tcp": [0., 0., -1.],
            "primitives": primitives}


def _rigid(value):
    value = np.asarray(value, dtype=float)
    if (value.shape != (4, 4) or not np.isfinite(value).all()
            or not np.allclose(value[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(value[:3, :3].T @ value[:3, :3], np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(value[:3, :3]), 1., atol=1e-5)):
        raise ValueError("Nonfinite or non-rigid contact pose")
    return value


def _project(points, camera_to_base, intrinsics, shape):
    camera = (points - camera_to_base[:3, 3]) @ camera_to_base[:3, :3]
    pixel = camera @ intrinsics.T
    positive = camera[:, 2] > 0
    uv = np.rint(pixel[:, :2] / np.maximum(pixel[:, 2:3], 1e-9)).astype(int)
    inside = (positive & (uv[:, 0] >= 0) & (uv[:, 0] < shape[1])
              & (uv[:, 1] >= 0) & (uv[:, 1] < shape[0]))
    return uv, inside


def _slab(origin, directions, lower, upper):
    near, far = np.full(len(directions), -np.inf), np.full(len(directions), np.inf)
    for axis in range(directions.shape[1]):
        parallel = np.abs(directions[:, axis]) < 1e-12
        divisor = np.where(parallel, 1., directions[:, axis])
        a, b = (lower[axis]-origin[axis])/divisor, (upper[axis]-origin[axis])/divisor
        inside = lower[axis] <= origin[axis] <= upper[axis]
        near = np.maximum(near, np.where(parallel, -np.inf if inside else np.inf, np.minimum(a, b)))
        far = np.minimum(far, np.where(parallel, np.inf if inside else -np.inf, np.maximum(a, b)))
    return near, far


def _swept_bounds(primitive, margin=0.):
    center = np.asarray(primitive["center_tcp_m"])
    half = (np.asarray(primitive["dimensions_m"])/2 if primitive["kind"] == "box"
            else np.array([primitive["radius_m"], primitive["radius_m"], primitive["height_m"]/2]))
    return center-half-margin-[0., 0., APPROACH_M], center+half+margin


def _ray_interval(primitive, origin, directions, margin):
    lower, upper = _swept_bounds(primitive, margin)
    if primitive["kind"] == "box":
        return _slab(origin, directions, lower, upper)
    offset = origin[:2]-np.asarray(primitive["center_tcp_m"][:2])
    a = np.sum(directions[:, :2]**2, axis=1)
    b = 2*(directions[:, :2] @ offset)
    c = float(offset @ offset)-(primitive["radius_m"]+margin)**2
    discriminant = b*b-4*a*c
    parallel = a < 1e-24
    root = np.sqrt(np.maximum(discriminant, 0.))
    divisor = np.where(parallel, 1., 2*a)
    near = np.where(parallel, -np.inf if c <= 0 else np.inf, (-b-root)/divisor)
    far = np.where(parallel, np.inf if c <= 0 else -np.inf, (-b+root)/divisor)
    near = np.where(discriminant >= 0, near, np.inf)
    far = np.where(discriminant >= 0, far, -np.inf)
    znear, zfar = _slab(origin[2:], directions[:, 2:], lower[2:], upper[2:])
    return np.maximum(near, znear), np.minimum(far, zfar)


def _approach_observation(frame, approach_frames):
    frames = (frame, *approach_frames)
    fields = {"rgb", "depth", "intrinsics", "camera_to_base"}
    combined, hashes = None, []
    for observation in frames:
        if set(observation) != fields:
            raise ValueError("Tool approach accepts only registered RGB-D and calibration")
        depth = np.asarray(observation["depth"], float)
        if (depth.ndim != 2 or np.asarray(observation["rgb"]).shape != (*depth.shape, 3)
                or depth.shape != np.asarray(frame["depth"]).shape):
            raise ValueError("Approach RGB-D capture shapes differ")
        camera = _rigid(observation["camera_to_base"])
        intrinsics = np.asarray(observation["intrinsics"], float)
        if (intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all()
                or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0
                or not np.array_equal(intrinsics[2], [0., 0., 1.])):
            raise ValueError("Invalid registered camera intrinsics")
        if (not np.array_equal(intrinsics, frame["intrinsics"])
                or not np.array_equal(camera, frame["camera_to_base"])):
            raise ValueError("Approach observations require identical registration and calibration")
        observed = np.where(np.isfinite(depth) & (depth > 0), depth, np.inf)
        combined = observed if combined is None else np.minimum(combined, observed)
        hashes.append({key: hashlib.sha256(np.ascontiguousarray(observation[key]).tobytes()).hexdigest()
                       for key in sorted(fields)})
    return {"depth": np.where(np.isfinite(combined), combined, 0.),
            "primary_depth": np.asarray(frame["depth"], float),
            "camera": _rigid(frame["camera_to_base"]),
            "intrinsics": np.asarray(frame["intrinsics"], float), "hashes": hashes}


def certify_tool_approach(frame, contact_pose, selected_mask, *, approach_frames=()):
    """Certify the occupied 100 mm straight tool sweep against registered depth.

    Depth is optical-Z in metres. An observed return certifies only the ray
    segment in front of that return. Returns inside material are obstacles;
    nearer returns occlude it; missing rays are unknown. Every intersected
    pixel must pass. Optional repeated, identically registered observations
    certify only pixels actually measured in at least one capture. Minimum
    valid depth retains obstacles/occlusion from ANY capture. No interpolation
    or invented surface depth is used. The caller must establish a stationary
    scene over the capture interval; this function cannot infer that from RGB-D.
    Each primitive is inflated by the maximum half-pixel
    diagonal at the sweep depth to conservatively cover its pixel frustum.

    Only selected-object returns within the existing 8 mm seal contact band
    may touch a cup. They cannot certify hidden material outside that band.
    This is a registered depth observation certificate, not a full-arm
    path check or a claim about unmodelled hardware or depth calibration error.
    """
    return _certify_tool_approach(_approach_observation(frame, approach_frames), contact_pose, selected_mask)


def _certify_tool_approach(observation, contact_pose, selected_mask):
    depth = observation["depth"]
    mask = np.asarray(selected_mask) > 0
    if mask.shape != depth.shape:
        raise ValueError("Registered RGB-D and selected mask shapes differ")
    camera, pose = observation["camera"], _rigid(contact_pose)
    intrinsics = observation["intrinsics"]
    primitives = tool_geometry()["primitives"]
    bounds = [_swept_bounds(p) for p in primitives]
    lower = np.min([b[0] for b in bounds], axis=0)
    upper = np.max([b[1] for b in bounds], axis=0)
    corners = np.array([[x, y, z] for x in (lower[0], upper[0])
                        for y in (lower[1], upper[1]) for z in (lower[2], upper[2])])
    tcp_to_camera = np.linalg.inv(camera) @ pose
    camera_corners = corners @ tcp_to_camera[:3, :3].T + tcp_to_camera[:3, 3]
    report = {"passed": False, "geometry_version": GEOMETRY_VERSION, "approach_m": APPROACH_M,
              "observation_count": len(observation["hashes"]),
              "observation_input_hashes": observation["hashes"],
              "depth_combination": "minimum_positive_finite_observed_depth_per_registered_pixel",
              "assumption": "Caller establishes a stationary scene across identically calibrated captures; no interpolation",
              "intersected_rays": 0, "missing_depth_rays": 0, "occluded_rays": 0,
              "obstacle_rays": 0, "contact_interface_rays": 0, "outside_camera": False,
              "contact_interface_direct_mask_rays": 0, "contact_interface_neighbor_support_rays": 0,
              "maximum_contact_neighbor_spacing_m": 0.,
              "pixel_frustum_margin_m": 0., "primitive_failures": [], "blocked_pixel_samples_uv": []}
    if np.min(camera_corners[:, 2]) <= 0:
        report.update(outside_camera=True, reason="Tool approach projects behind camera")
        return report
    inv_k = np.linalg.inv(intrinsics)
    offsets = np.array([[x, y, 0.] for x in (-.5, .5) for y in (-.5, .5)]) @ inv_k.T
    margin = float(np.max(camera_corners[:, 2])*np.max(np.linalg.norm(offsets, axis=1)))
    report["pixel_frustum_margin_m"] = margin
    # Bound projected centre rays after the conservative half-pixel expansion.
    expanded = np.array([[x, y, z] for x in (lower[0]-margin, upper[0]+margin)
                         for y in (lower[1]-margin, upper[1]+margin)
                         for z in (lower[2]-margin, upper[2]+margin)])
    camera_corners = expanded @ tcp_to_camera[:3, :3].T + tcp_to_camera[:3, 3]
    projected = camera_corners @ intrinsics.T
    uv = projected[:, :2]/projected[:, 2:3]
    if (np.min(camera_corners[:, 2]) <= 0 or np.any(uv.min(axis=0) < 0)
            or np.any(uv.max(axis=0) > np.array(depth.shape[::-1])-1)):
        report.update(outside_camera=True, reason="Tool approach projects outside camera")
        return report
    lo, hi = np.floor(uv.min(axis=0)).astype(int), np.ceil(uv.max(axis=0)).astype(int)
    u, v = np.meshgrid(np.arange(lo[0], hi[0]+1), np.arange(lo[1], hi[1]+1))
    u, v = u.ravel(), v.ravel()
    rays = np.c_[u, v, np.ones(len(u))] @ inv_k.T
    camera_to_tcp = np.linalg.inv(pose) @ camera
    origin = camera_to_tcp[:3, 3]
    directions = rays @ camera_to_tcp[:3, :3].T
    measured = depth[v, u]
    valid = np.isfinite(measured) & (measured > 0)
    points = origin+np.where(valid, measured, 0.)[:, None]*directions
    # Match the existing cup-support association: measured selected-object
    # support within 3 mm in the contact plane, still within the 8 mm seal band.
    # A semantic-mask hole is not a missing depth ray and does not create free space.
    primary_depth = observation["primary_depth"][v, u]
    support_valid = mask[v, u] & np.isfinite(primary_depth) & (primary_depth > 0)
    support_points = origin+primary_depth[support_valid, None]*directions[support_valid]
    contact_spacing = np.full(len(u), np.inf)
    neighbor_support = np.zeros(len(u), bool)
    if len(support_points):
        contact_spacing, nearest = cKDTree(support_points[:, :2]).query(points[:, :2], k=1)
        neighbor_support = (contact_spacing <= .003) & (np.abs(support_points[nearest, 2]) <= .008)
    seen = np.zeros(len(u), bool)
    missing, occluded, obstacle, contact = (np.zeros(len(u), bool) for _ in range(4))
    direct_contact, neighbor_contact = np.zeros(len(u), bool), np.zeros(len(u), bool)
    for primitive in primitives:
        near, far = _ray_interval(primitive, origin, directions, margin)
        intersects = (far >= np.maximum(near, 0.)) & np.isfinite(far)
        seen |= intersects
        lost = intersects & ~valid
        front = intersects & valid & (measured < near-1e-7)
        hit = intersects & valid & (measured >= near-1e-7) & (measured <= far+1e-7)
        if primitive.get("contact_interface"):
            far_z = origin[2]+np.where(intersects, far, 0.)*directions[:, 2]
            # Both ends of the hidden segment must be in the seal contact band.
            allow = ((front | hit) & (mask[v, u] | neighbor_support) & (np.abs(points[:, 2]) <= .008)
                     & (np.abs(far_z) <= .008)
                     & (np.linalg.norm(points[:, :2]-primitive["center_tcp_m"][:2], axis=1)
                        <= CUP_RADIUS_M+.004))
            contact |= allow
            direct_contact |= allow & mask[v, u]
            neighbor_contact |= allow & ~mask[v, u]
            front &= ~allow
            hit &= ~allow
        missing |= lost
        occluded |= front
        obstacle |= hit
        if np.any(lost | front | hit):
            report["primitive_failures"].append({"name": primitive["name"],
                "missing_depth_rays": int(lost.sum()), "occluded_rays": int(front.sum()),
                "obstacle_rays": int(hit.sum())})
    blocked = missing | occluded | obstacle
    report.update(intersected_rays=int(seen.sum()), missing_depth_rays=int(missing.sum()),
                  occluded_rays=int(occluded.sum()), obstacle_rays=int(obstacle.sum()),
                  contact_interface_rays=int(contact.sum()), passed=bool(seen.any() and not blocked.any()),
                  contact_interface_direct_mask_rays=int(direct_contact.sum()),
                  contact_interface_neighbor_support_rays=int(neighbor_contact.sum()),
                  maximum_contact_neighbor_spacing_m=float(contact_spacing[neighbor_contact].max())
                  if neighbor_contact.any() else 0.,
                  blocked_pixel_samples_uv=np.c_[u[blocked], v[blocked]][:32].tolist())
    if report["passed"]:
        report["reason"] = "Every occupied tool-sweep pixel is observed free or in the selected seal interface"
    elif obstacle.any():
        report["reason"] = "Observed obstacle in calibrated tool approach"
    elif missing.any():
        report["reason"] = "Tool approach has unobserved RGB-D depth rays"
    elif occluded.any():
        report["reason"] = "Tool approach is occluded by nearer observed surfaces"
    else:
        report["reason"] = "Tool approach has no observed intersecting rays"
    return report


def filter_candidates(frame, obj, contact_tcp_poses, scores, *, kin=None, seed=None, approach_frames=(),
                      first_feasible=False):
    """Return scored candidates that have observed support beneath every cup.

    ``obj['pose']`` is FoundationPose's refined BASE<-TOP transform; ``mask``
    is the selected object's observed segmentation. Learned XY and yaw are
    retained. Up to 10 mm normal translation and 8 degrees normal alignment
    are explicit geometric refinements; larger discrepancies fail closed.
    The 40 mm grasp offset keeps existing 50 mm payload-observation/swept-volume
    limits valid. Optional IK checks contact and 100 mm pregrasp endpoints only.
    Additional approach_frames certify tool free space only; learned model and
    cup-support inputs remain the original frame. The caller must establish a
    stationary scene across these identically calibrated captures.

    first_feasible visits candidates in the same score/ID order used by the
    exhaustive result and stops only after every gate passes. Lower-ranked
    candidates are explicitly unevaluated, never labelled rejected or safe.
    """
    if type(first_feasible) is not bool:
        raise ValueError("first_feasible must be an explicit boolean")
    required = {"rgb", "depth", "intrinsics", "camera_to_base"}
    if set(frame) != required:
        raise ValueError("Suction gate accepts only registered RGB-D and calibration")
    approach_observation = _approach_observation(frame, approach_frames)
    poses, scores = np.asarray(contact_tcp_poses, float), np.asarray(scores, float)
    if poses.size == 0:
        poses = np.empty((0, 4, 4))
    if poses.ndim != 3 or poses.shape[1:] != (4, 4) or scores.shape != (len(poses),):
        raise ValueError("Contact poses and scores must have matching (N,4,4)/(N,) shapes")
    depth = np.asarray(frame["depth"], float)
    rgb, mask = np.asarray(frame["rgb"]), np.asarray(obj["mask"]) > 0
    if depth.ndim != 2 or mask.shape != depth.shape or rgb.shape != (*depth.shape, 3):
        raise ValueError("Registered RGB-D and selected mask shapes differ")
    camera, top = _rigid(frame["camera_to_base"]), _rigid(obj["pose"])
    intrinsics = np.asarray(frame["intrinsics"], float)
    if (intrinsics.shape != (3, 3) or not np.isfinite(intrinsics).all()
            or intrinsics[0, 0] <= 0 or intrinsics[1, 1] <= 0):
        raise ValueError("Invalid registered camera intrinsics")
    valid = np.isfinite(depth) & (depth > 0)
    v, u = np.indices(depth.shape)
    camera_points = np.stack(((u-intrinsics[0, 2])*depth/intrinsics[0, 0],
                              (v-intrinsics[1, 2])*depth/intrinsics[1, 1], depth), axis=-1)
    cloud = camera_points @ camera[:3, :3].T + camera[:3, 3]
    normal, center = top[:3, 2].copy(), top[:3, 3]
    normal /= np.linalg.norm(normal)
    local_cloud = (cloud-center) @ top[:3, :3]
    support_points = cloud[valid & mask]
    support_local = local_cloud[valid & mask]
    # This registered observation is immutable across learned candidates.
    # Reuse its support count instead of rescanning the full image N times.
    support_count = len(support_points)
    support_tree = cKDTree(support_local[:, :2]) if len(support_local) else None
    angle = np.arange(32)*2*np.pi/32
    disk_samples = np.vstack([np.zeros((1, 3))] + [np.c_[np.cos(angle)*r, np.sin(angle)*r,
                                                       np.zeros(len(angle))]
                                                 for r in (.010, .018, CUP_RADIUS_M,
                                                           CUP_RADIUS_M+.004)])
    report = {"accepted": [], "rejected": [], "ordered_candidate_ids": [],
              "tool_geometry": tool_geometry(),
              "scope": "Observed six-cup support and calibrated tool swept-volume depth-ray certificate; optional endpoint IK only; no full-arm collision guarantee",
              "limits": {"normal_projection_m": .010, "normal_alignment_deg": 8.,
                         "top_center_offset_m": .040, "cup_surface_gap_m": .008,
                         "cup_surface_rms_m": .003, "rim_clearance_m": .004,
                         "maximum_observed_spacing_m": .003}}
    candidate_order = (sorted(range(len(poses)), key=lambda index:
                             (-scores[index] if np.isfinite(scores[index]) else np.inf, index))
                       if first_feasible else range(len(poses)))
    evaluated = []
    for index in candidate_order:
        raw, score = poses[index], scores[index]
        evaluated.append(index)
        metrics = {}
        try:
            raw = _rigid(raw)
            if not np.isfinite(score):
                raise ValueError("Nonfinite learned score")
            if support_count < 100:
                raise ValueError("Insufficient observed selected-object depth")
            raw_normal = raw[:3, 2]/np.linalg.norm(raw[:3, 2])
            tilt = float(np.rad2deg(np.arccos(np.clip(-raw_normal @ normal, -1., 1.))))
            if tilt > 8.:
                raise ValueError("Learned normal exceeds bounded alignment limit")
            signed_height = float((raw[:3, 3]-center) @ normal)
            if abs(signed_height) > .010:
                raise ValueError("Learned contact requires excessive normal projection")
            refined = raw.copy()
            refined[:3, 3] -= signed_height*normal
            offset = float(np.linalg.norm(refined[:3, 3]-center))
            if offset > .040:
                raise ValueError("Learned grasp top-center offset exceeds 40mm")
            x = raw[:3, 0] - (raw[:3, 0] @ normal)*normal
            x /= np.linalg.norm(x)
            refined[:3, :3] = np.column_stack((x, np.cross(-normal, x), -normal))
            metrics.update(normal_projection_m=signed_height, normal_alignment_deg=tilt,
                           rotation_refinement_deg=float(np.rad2deg(Rotation.from_matrix(
                               raw[:3, :3].T @ refined[:3, :3]).magnitude())),
                           top_center_offset_m=offset, cups=[])
            for cup_index, cup in enumerate(CUP_CENTERS):
                samples = (disk_samples+cup) @ refined[:3, :3].T + refined[:3, 3]
                uv, inside = _project(samples, camera, intrinsics, depth.shape)
                if not np.all(inside):
                    raise ValueError(f"Cup {cup_index} support projects outside camera")
                sample_local = (samples-center) @ top[:3, :3]
                spacing, nearest = support_tree.query(sample_local[:, :2], k=1)
                if np.any(spacing > .003):
                    metrics["unobserved_cup"] = {"cup": cup_index,
                                                 "max_observed_spacing_m": float(spacing.max())}
                    raise ValueError(f"Cup {cup_index} support or rim clearance is unobserved")
                residual = (support_points[nearest]-samples) @ normal
                gap, rms = float(np.max(np.abs(residual))), float(np.sqrt(np.mean(residual**2)))
                metrics["cups"].append({"cup": cup_index, "observed_samples": len(samples),
                                        "max_surface_gap_m": gap, "surface_rms_m": rms,
                                        "max_observed_spacing_m": float(spacing.max()),
                                        "center_base_m": (cup @ refined[:3, :3].T+refined[:3, 3]).tolist()})
                if gap > .008 or rms > .003:
                    raise ValueError(f"Cup {cup_index} support surface is discontinuous or rough")
            approach = _certify_tool_approach(approach_observation, refined, mask)
            metrics["approach"] = approach
            metrics["approach_obstacle_points"] = approach["obstacle_rays"]
            metrics["approach_observed_rays"] = approach["intersected_rays"]-approach["missing_depth_rays"]
            if not approach["passed"]:
                raise ValueError(approach["reason"])
            if kin is not None:
                if seed is None:
                    raise ValueError("Endpoint IK requires joint encoder seed")
                pregrasp = refined[:3, 3]+normal*APPROACH_M
                q_above = kin.solve(pregrasp, np.asarray(seed), rotation=refined[:3, :3])
                q_contact = kin.solve(refined[:3, 3], q_above, rotation=refined[:3, :3])
                metrics["endpoint_ik"] = {"pregrasp_joints": np.asarray(q_above).tolist(),
                                           "contact_joints": np.asarray(q_contact).tolist(),
                                           "scope": "Two endpoints; intermediate path not checked here"}
            report["accepted"].append({"candidate_id": index, "score": float(score),
                                       "raw_contact_tcp_pose": raw.tolist(),
                                       "contact_tcp_pose": refined.tolist(), "metrics": metrics})
            if first_feasible:
                break
        except (ValueError, RuntimeError) as exc:
            report["rejected"].append({"candidate_id": index, "reason": str(exc), "metrics": metrics})
    report["accepted"].sort(key=lambda item: (-item["score"], item["candidate_id"]))
    report["ordered_candidate_ids"] = [item["candidate_id"] for item in report["accepted"]]
    if first_feasible:
        checked = set(evaluated)
        report.update(selection_mode="score_order_first_feasible", evaluated_candidate_ids=evaluated,
                      unevaluated_candidate_ids=[index for index in range(len(poses)) if index not in checked])
    return report
