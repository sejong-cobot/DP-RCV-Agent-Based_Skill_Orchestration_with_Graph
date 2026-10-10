"""Low-level gravity compensation from robot and tool calibration only.

No scene state or payload properties enter this model. A gravity torque is
represented as an offset of the position spring's target; the original drive
force limit therefore bounds the total commanded torque, including this term.
This is a simulation servo model, not Doosan's proprietary controller.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

URDF = (
    Path(__file__).resolve().parent.parent
    / "isaac_h2017_palletizing/vendor/doosan-robot2/dsr_description2/urdf/h2017.urdf"
)
STIFFNESS_NM_PER_RAD = 80000.0
DAMPING_NMS_PER_RAD = 5000.0
TOOL_MASS_KG = 1.2
TOOL_COM_FLANGE_M = (0.0, 0.0, 0.095)


def angular_gain_to_usd(per_radian):
    """USD stores angular spring/damping gains per degree, unlike PhysX."""
    return np.asarray(per_radian) * np.pi / 180


class CalibratedGravity:
    """Six-axis H2017 gravity model from the pinned URDF plus configured tool."""

    def __init__(self, urdf=URDF):
        root = ET.parse(urdf).getroot()
        self.origins, self.axes, self.masses, self.coms = [], [], [], []
        self.lower, self.upper, self.effort = [], [], []
        for index in range(1, 7):
            joint = root.find(f"joint[@name='joint_{index}']")
            origin = joint.find("origin")
            transform = np.eye(4)
            transform[:3, 3] = np.fromstring(origin.get("xyz", "0 0 0"), sep=" ")
            transform[:3, :3] = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy", "0 0 0"), sep=" ")
            ).as_matrix()
            axis = np.fromstring(joint.find("axis").get("xyz"), sep=" ")
            self.origins.append(transform)
            self.axes.append(axis / np.linalg.norm(axis))
            inertial = root.find(f"link[@name='link_{index}']/inertial")
            self.masses.append(float(inertial.find("mass").get("value")))
            self.coms.append(np.fromstring(inertial.find("origin").get("xyz"), sep=" "))
            limit = joint.find("limit")
            self.lower.append(float(limit.get("lower")))
            self.upper.append(float(limit.get("upper")))
            self.effort.append(float(limit.get("effort")))
        self.lower, self.upper, self.effort = map(np.asarray, (self.lower, self.upper, self.effort))
        self.gravity = np.array([0.0, 0.0, -9.81])

    def _geometry(self, q):
        q = np.asarray(q, dtype=float)
        if q.shape != (6,) or not np.isfinite(q).all():
            raise ValueError("Gravity compensation requires six finite joint angles")
        transform = np.eye(4)
        positions, axes, centers = [], [], []
        for origin, axis, angle, com in zip(self.origins, self.axes, q, self.coms, strict=True):
            transform = transform @ origin
            positions.append(transform[:3, 3].copy())
            axes.append(transform[:3, :3] @ axis)
            rotation = np.eye(4)
            rotation[:3, :3] = Rotation.from_rotvec(axis * angle).as_matrix()
            transform = transform @ rotation
            centers.append(transform[:3, 3] + transform[:3, :3] @ com)
        centers.append(transform[:3, 3] + transform[:3, :3] @ np.asarray(TOOL_COM_FLANGE_M))
        return np.asarray(positions), np.asarray(axes), np.asarray(centers)

    def holding_torque(self, q):
        positions, axes, centers = self._geometry(q)
        forces = np.asarray([*self.masses, TOOL_MASS_KG])[:, None] * self.gravity
        return np.array(
            [
                -np.dot(axis, np.cross(centers[index:] - position, forces[index:]).sum(axis=0))
                for index, (position, axis) in enumerate(zip(positions, axes, strict=True))
            ]
        )

    def potential_energy(self, q):
        """Independent energy derivative check for the gravity torque sign."""
        centers = self._geometry(q)[2]
        return float(-np.sum(np.asarray([*self.masses, TOOL_MASS_KG]) * (centers @ self.gravity)))

    def drive_target(self, nominal_q, *, verify=True):
        """Bias the bounded drive's spring, without applying extra joint effort."""
        nominal_q = np.asarray(nominal_q, dtype=float)
        torque = self.holding_torque(nominal_q)
        if verify and np.any(np.abs(torque) >= self.effort):
            raise RuntimeError("Robot/tool gravity alone exceeds the calibrated effort limit")
        target = nominal_q + torque / STIFFNESS_NM_PER_RAD
        if verify and (np.any(target < self.lower) or np.any(target > self.upper)):
            raise RuntimeError("Gravity-compensated drive target exceeds joint limits")
        return target

    def drive_targets(self, nominal_q, *, verify=True):
        """Batch the same calibrated calculation before a bounded trajectory.

        This changes only where arithmetic runs, not the controller, sampled
        commands, physics steps or feedback guards. Scalar drive_target remains
        the independent reference and handles standalone hold commands.
        """
        q = np.asarray(nominal_q, dtype=float)
        if (q.ndim != 2 or q.shape[1:] != (6,) or len(q) < 1
                or (verify and len(q) > 50000) or not np.isfinite(q).all()):
            raise ValueError("Batched gravity compensation requires 1..50000 finite six-axis poses")
        count = len(q)
        transform = np.broadcast_to(np.eye(4), (count, 4, 4)).copy()
        positions, axes, centers = [], [], []
        for index, (origin, axis, com) in enumerate(zip(self.origins, self.axes, self.coms, strict=True)):
            transform = transform @ origin
            positions.append(transform[:, :3, 3].copy())
            axes.append(transform[:, :3, :3] @ axis)
            rotation = np.broadcast_to(np.eye(4), (count, 4, 4)).copy()
            rotation[:, :3, :3] = Rotation.from_rotvec(q[:, index, None] * axis).as_matrix()
            transform = transform @ rotation
            centers.append(transform[:, :3, 3] + transform[:, :3, :3] @ com)
        centers.append(transform[:, :3, 3] + transform[:, :3, :3] @ np.asarray(TOOL_COM_FLANGE_M))
        centers = np.stack(centers, axis=1)
        forces = np.asarray([*self.masses, TOOL_MASS_KG])[:, None] * self.gravity
        torque = np.stack([
            -np.sum(axis * np.cross(centers[:, index:] - position[:, None, :],
                                    forces[index:]).sum(axis=1), axis=1)
            for index, (position, axis) in enumerate(zip(positions, axes, strict=True))
        ], axis=1)
        if verify and np.any(np.abs(torque) >= self.effort):
            raise RuntimeError("Robot/tool gravity alone exceeds the calibrated effort limit")
        target = q + torque / STIFFNESS_NM_PER_RAD
        if verify and (np.any(target < self.lower) or np.any(target > self.upper)):
            raise RuntimeError("Gravity-compensated drive target exceeds joint limits")
        return target
