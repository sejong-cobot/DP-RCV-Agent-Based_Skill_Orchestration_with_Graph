"""Online mixed-carton placement from metric observations and verified history.

No source inventory, object identity, simulator coordinates, or future carton
dimensions enter this planner. History generates candidate support levels; fresh
depth must independently support every candidate before it can be selected.
"""

import numpy as np


class NoObservedPlacementError(RuntimeError):
    """No remaining candidate passed the unchanged observed-support gates."""

    def __init__(self, evidence):
        super().__init__("No observed supported placement for current carton: "
                         + str(evidence["rejected"]))
        self.evidence = evidence


def verified_history_bounds(item):
    """Bound the accepted observed cuboid, including its measured yaw and tilt.

    Older callers may provide already verified XY bounds without a pose. When
    an observed pose is present, the old commanded rectangle is never used.
    """
    if "observed_payload_pose" not in item:
        bounds = np.asarray(item["bounds_xy"], dtype=float)
    else:
        pose = np.asarray(item["observed_payload_pose"], dtype=float)
        size = np.asarray(item["dimensions_m"], dtype=float)
        if (pose.shape != (4, 4) or size.shape != (3,)
                or not np.isfinite(pose).all() or not np.isfinite(size).all()
                or np.any(size <= 0) or not np.allclose(pose[3], [0, 0, 0, 1], atol=1e-6)
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3), atol=2e-5)
                or not np.isclose(np.linalg.det(pose[:3, :3]), 1., atol=2e-5)):
            raise ValueError("Placement history requires a finite observed rigid pose and dimensions")
        # The observed pose origin is the carton top centre, not its centre.
        corners = np.array([[x, y, z] for x in (-size[0]/2, size[0]/2)
                            for y in (-size[1]/2, size[1]/2) for z in (-size[2], 0.)])
        xy = (corners @ pose[:3, :3].T + pose[:3, 3])[:, :2]
        bounds = np.array([xy.min(axis=0), xy.max(axis=0)])
    if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[1] <= bounds[0]):
        raise ValueError("Placement history requires finite positive observed bounds")
    return bounds


class ObservedPlacementPlanner:
    def __init__(self, pallet, standard_dimensions, max_height=1.2, *,
                 edge_allowance=0.004, minimum_clearance=0.002,
                 candidate_strategy="anchors"):
        span = np.asarray(standard_dimensions, dtype=float)
        center = np.asarray(pallet["bounds"], dtype=float).mean(axis=0)
        self.bounds = np.array([center - span / 2, center + span / 2])
        self.deck_z = float(pallet["deck_z"])
        self.max_height = float(max_height)
        self.edge_allowance = float(edge_allowance)
        self.minimum_clearance = float(minimum_clearance)
        # Each model-derived footprint has its own measured-edge uncertainty.
        # Actual depth obstacle returns need only the new footprint's allowance.
        self.neighbor_separation = 2 * self.edge_allowance + self.minimum_clearance
        self.observed_obstacle_margin = self.edge_allowance + self.minimum_clearance
        if candidate_strategy not in ("anchors", "shelf_current_size"):
            raise ValueError("Unknown observed placement candidate strategy")
        self.candidate_strategy = candidate_strategy
        self.shelf_layout = None
        if (not np.isfinite([self.edge_allowance, self.minimum_clearance]).all()
                or self.edge_allowance < 0 or self.minimum_clearance < 0):
            raise ValueError("Placement uncertainty and minimum clearance must be finite and nonnegative")
        if span.shape != (2,) or np.any(span <= 0) or not np.isfinite(self.bounds).all():
            raise ValueError("Placement requires a finite measured pallet and standard span")

    def _freeze_shelf_layout(self, size):
        """Pack columns using only this accepted carton and measured pallet.

        This is a candidate template, not an inventory or an occupancy map.
        Every use of a slot still needs the same fresh depth and history gates.
        Freezing the template prevents later millimetre-scale pose changes from
        creating a succession of almost identical failed placement requests.
        """
        if self.shelf_layout is not None:
            if np.any(size[:2] > np.array(self.shelf_layout["seed_dimensions_m"][:2]) + 1e-6):
                raise RuntimeError("Current carton does not fit the frozen current-size shelf template")
            return
        span = self.bounds[1] - self.bounds[0]
        gap = max(.020, self.neighbor_separation)
        footprints = (size[:2], size[1::-1])
        rows = [int(np.floor((span[1] + gap + 1e-9) / (foot[1] + gap))) for foot in footprints]
        maximum_columns = [int(np.floor((span[0] + gap + 1e-9) / (foot[0] + gap)))
                           if rows[i] else 0 for i, foot in enumerate(footprints)]
        # Enumerate column counts, not all 2**N column permutations. At equal
        # capacity prefer a narrower arrangement, then the unrotated near side.
        alternatives = []
        for n0 in range(maximum_columns[0] + 1):
            for n1 in range(maximum_columns[1] + 1):
                n = n0 + n1
                width = n0 * size[0] + n1 * size[1] + max(0, n - 1) * gap
                if n and width <= span[0] + 1e-9:
                    alternatives.append((n0 * rows[0] + n1 * rows[1], -width, n0, n1))
        if not alternatives:
            raise RuntimeError("Current carton does not fit an observed-pallet shelf")
        capacity, _, n0, n1 = max(alternatives)
        slots, x = [], float(self.bounds[0, 0])
        for quarter_turn in [0] * n0 + [1] * n1:
            footprint = footprints[quarter_turn]
            for row in range(rows[quarter_turn]):
                xy = [x + footprint[0] / 2,
                      self.bounds[1, 1] - footprint[1] / 2 - row * (footprint[1] + gap)]
                slots.append({"slot_index": len(slots), "xy": xy, "quarter_turn": quarter_turn})
            x += footprint[0] + gap
        # Use spare pallet area to keep the tall-stack inspection inside the
        # commissioned overhead camera's view: pack at the far X edge and
        # centre the complete template along Y. This shifts only candidates,
        # never the measured pallet, camera or existing cartons.
        envelope = np.array([np.array(slot["xy"]) + sign * footprints[slot["quarter_turn"]] / 2
                             for slot in slots for sign in (-1, 1)])
        lower, upper = envelope.min(0), envelope.max(0)
        offset = np.array([self.bounds[1, 0] - upper[0],
                           self.bounds[:, 1].mean() - (lower[1] + upper[1]) / 2])
        for slot in slots:
            slot["xy"] = (np.array(slot["xy"]) + offset).tolist()
        self.shelf_layout = {"seed_dimensions_m": size.tolist(), "planned_gap_m": gap,
                             "slots_per_layer": capacity, "slots": slots,
                             "template_translation_xy_m": offset.tolist(),
                             "template_alignment": "far_x_edge_centered_y",
                             "source": "first_current_carton_and_observed_pallet_only"}

    def _shelf_candidates(self, size, completed, history, excluded):
        self._freeze_shelf_layout(size)
        # Verified top estimates on the same physical layer differ slightly.
        # Cluster them with a bounded total span, rather than transitive merging
        # that could swallow a genuinely distinct support level.
        groups = []
        for value in sorted(float(item["top_z"]) for item in completed):
            if abs(value - self.deck_z) <= .012:
                continue
            if not groups or value - groups[-1][0] > .012:
                groups.append([value])
            else:
                groups[-1].append(value)
        levels = [self.deck_z] + [float(np.median(group)) for group in groups]
        candidates = []
        for z in levels:
            if z + size[2] > self.deck_z + self.max_height + .003:
                continue
            for slot in self.shelf_layout["slots"]:
                quarter_turn = slot["quarter_turn"]
                footprint = size[:2] if quarter_turn == 0 else size[1::-1]
                xy = np.array(slot["xy"], dtype=float)
                # Stack over the verified support, rather than accumulating
                # command-vs-observation offsets up five layers. Clamp only to
                # the actual pallet envelope; fresh depth must prove support.
                supports = [(np.linalg.norm(bounds.mean(0) - xy), bounds.mean(0))
                            for bounds, top in history
                            if abs(top - z) <= .012 and np.linalg.norm(bounds.mean(0) - xy) <= .030]
                if supports:
                    xy = min(supports, key=lambda item: item[0])[1]
                    xy = np.clip(xy, self.bounds[0] + footprint / 2, self.bounds[1] - footprint / 2)
                key = tuple(round(float(v), 4) for v in (*xy, z, quarter_turn))
                # A failed physical slot stays excluded after a fresh height or
                # pose estimate shifts by a few millimetres.
                failed = any(len(old) == 4 and int(old[3]) == quarter_turn
                             and abs(old[2] - z) <= .012
                             and np.linalg.norm(np.array(old[:2]) - xy) <= .025 for old in excluded)
                if not failed:
                    candidates.append((z, -self.shelf_layout["slots_per_layer"],
                                       -float(np.hypot(*xy)), quarter_turn, xy, footprint, key))
        return candidates

    def _support_reference(self, level, bounds, completed):
        """Name one observed face; this metadata does not authorize contact.

        Anchor candidates round levels to four decimals; shelf candidates keep
        their original level. Never substitute the later fresh depth median.
        Legacy bounds still support placement planning but cannot identify a
        measured finite face for the native contact proof.
        """
        if abs(level - self.deck_z) <= .0000500001:
            return {"kind": "commissioned_target_pallet"}
        xy = np.array([[x, y] for x in bounds[:, 0] for y in bounds[:, 1]]
                      + [bounds.mean(axis=0).tolist()])
        matches = []
        for index, item in enumerate(completed):
            if ("observed_payload_pose" not in item
                    or abs(float(item["top_z"]) - level) > .012):
                continue
            # Rigid pose and dimensions were validated by the history bounds
            # pass. Inverting the projected top face avoids treating its AABB
            # corners as observed support when the carton has measured yaw.
            pose = np.asarray(item["observed_payload_pose"], dtype=float)
            size = np.asarray(item["dimensions_m"], dtype=float)
            if abs(pose[2, 3] - level) > .012 or pose[2, 2] <= 1e-8:
                continue
            face_xy = pose[:2, :2]
            if abs(np.linalg.det(face_xy)) <= 1e-8:
                continue
            local = np.linalg.solve(face_xy, (xy - pose[:2, 3]).T).T
            if np.all(np.abs(local) <= size[:2] / 2 + 1e-9):
                matches.append(index)
        if len(matches) == 1:
            return {"kind": "verified_target", "history_index": matches[0]}
        return {"kind": "multiple_or_unresolved"}

    def plan(self, dimensions, points, completed, excluded=()):
        size = np.asarray(dimensions, dtype=float)
        if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
            raise ValueError("Online placement requires three positive measured dimensions")
        cloud = np.asarray(points, dtype=float).reshape(-1, 3)
        cloud = cloud[np.isfinite(cloud).all(axis=1)]
        cloud = cloud[((cloud[:, :2] >= self.bounds[0]) &
                       (cloud[:, :2] <= self.bounds[1])).all(axis=1)]
        # Deterministic spatial reduction bounds CPU cost without creating free
        # cells: retain the highest observed return in each 5mm horizontal cell.
        if len(cloud):
            cells = np.floor((cloud[:, :2] - self.bounds[0]) / .005).astype(int)
            order = np.argsort(cloud[:, 2])[::-1]
            _, first = np.unique(cells[order], axis=0, return_index=True)
            cloud = cloud[order[first]]
        levels = sorted({round(self.deck_z, 4)} |
                        {round(float(item["top_z"]), 4) for item in completed})
        history = [(verified_history_bounds(item), float(item["top_z"])) for item in completed]
        excluded = {tuple(key) for key in excluded}
        candidates = (self._shelf_candidates(size, completed, history, excluded)
                      if self.candidate_strategy == "shelf_current_size" else [])
        orientations = () if self.candidate_strategy == "shelf_current_size" else (size[:2], size[1::-1])
        for quarter_turn, footprint in enumerate(orientations):
            half = footprint / 2
            capacity = int(np.prod(np.floor((self.bounds[1] - self.bounds[0] + 1e-6) / footprint)))
            for z in levels:
                if z + size[2] > self.deck_z + self.max_height + .003:
                    continue
                anchors = []
                for axis in range(2):
                    values = {self.bounds[0, axis] + half[axis],
                              self.bounds[1, axis] - half[axis]}
                    for bounds, top_z in history:
                        if top_z > z + .012:
                            values.update((bounds[0, axis] - half[axis] - self.neighbor_separation,
                                           bounds[1, axis] + half[axis] + self.neighbor_separation))
                        elif abs(top_z - z) <= .012:
                            # Align to an actual observed support face without
                            # cumulatively shifting every new layer sideways.
                            values.update((bounds[0, axis] + half[axis],
                                           bounds[1, axis] - half[axis], bounds[:, axis].mean()))
                    anchors.append(sorted(v for v in values
                                          if self.bounds[0, axis] + half[axis] - 1e-5 <= v
                                          <= self.bounds[1, axis] - half[axis] + 1e-5))
                for x in anchors[0]:
                    for y in anchors[1]:
                        key = tuple(round(float(v), 4) for v in (x, y, z, quarter_turn))
                        if key not in excluded:
                            candidates.append((z, -capacity, -float(np.hypot(x, y)), quarter_turn,
                                               np.array([x, y]), footprint, key))
        # Lowest support first avoids early tall near-robot columns. Within a
        # level fill the far edge first, using only commissioned robot geometry.
        candidates.sort(key=lambda item: item[:4])
        rejected = {"occupied": 0, "unknown_support": 0, "observed_obstacle": 0}
        for z, _, _, quarter_turn, xy, footprint, key in candidates:
            bounds = np.array([xy - footprint / 2, xy + footprint / 2])
            occupied = False
            for old, top_z in history:
                overlap = np.minimum(old[1], bounds[1]) - np.maximum(old[0], bounds[0])
                if np.all(overlap > -self.neighbor_separation + 1e-9) and top_z > z + .012:
                    occupied = True
                    break
            if occupied:
                rejected["occupied"] += 1
                continue
            inside = ((cloud[:, :2] > bounds[0] + .004) &
                      (cloud[:, :2] < bounds[1] - .004)).all(axis=1)
            local = cloud[inside]
            near_footprint = ((cloud[:, :2] > bounds[0] - self.observed_obstacle_margin) &
                              (cloud[:, :2] < bounds[1] + self.observed_obstacle_margin)).all(axis=1)
            if np.count_nonzero(near_footprint & (cloud[:, 2] > z + .025)) >= 20:
                rejected["observed_obstacle"] += 1
                continue
            support = local[np.abs(local[:, 2] - z) < .012]
            if len(support) < 100:
                rejected["unknown_support"] += 1
                continue
            cells = np.clip(((support[:, :2] - bounds[0]) / footprint * 4).astype(int), 0, 3)
            counts = np.bincount(cells[:, 0] + 4 * cells[:, 1], minlength=16)
            # Every quadrant of every quadrant needs actual support returns;
            # an accepted placement history never fills missing depth.
            minimum_cell_samples = max(3, int(np.ceil(np.prod(footprint) / 16 / .005**2 * .35)))
            if np.any(counts < minimum_cell_samples):
                rejected["unknown_support"] += 1
                continue
            support_z = float(np.median(support[:, 2]))
            return {"xy": xy.tolist(), "support_z": support_z,
                    "candidate_support_level_m": float(z),
                    "support_reference": self._support_reference(z, bounds, completed),
                    "yaw_rad": float(quarter_turn * np.pi / 2),
                    "bounds_xy": bounds.tolist(), "dimensions_m": size.tolist(),
                    "key": list(key), "observed_support_points": len(support),
                    "observed_support_cells": 16, "required_support_cells": 16,
                    "minimum_support_samples_per_cell": minimum_cell_samples,
                    "support_samples_per_cell": counts.tolist(),
                    "candidate_count": len(candidates), "rejected": rejected,
                    "minimum_clearance_m": self.minimum_clearance,
                    "footprint_edge_allowance_m": self.edge_allowance,
                    "neighbor_separation_m": self.neighbor_separation,
                    "candidate_strategy": self.candidate_strategy,
                    "shelf_layout": self.shelf_layout,
                    "method": "online_current_carton_observed_support_verified_history"}
        raise NoObservedPlacementError({
            "kind": "no_remaining_observed_supported_candidate",
            "candidate_count": len(candidates), "rejected": rejected,
            "excluded_keys": [list(key) for key in sorted(excluded)],
            "candidate_strategy": self.candidate_strategy,
        })
