"""URDF-derived H2017 FK and bounded numerical IK (metres, radians)."""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

HERE = Path(__file__).resolve().parent
URDF = HERE / "vendor/doosan-robot2/dsr_description2/urdf/h2017.urdf"
TCP_OFFSET = np.array([0.0, 0.0, 0.18])
DOWN = Rotation.from_euler("x", np.pi).as_matrix()


class Kinematics:
    def __init__(self, path=URDF):
        root = ET.parse(path).getroot()
        self.joints = [root.find(f"joint[@name='joint_{i}']") for i in range(1, 7)]
        self.origins = []
        for j in self.joints:
            origin = j.find("origin")
            t = np.eye(4)
            t[:3, 3] = np.fromstring(origin.get("xyz"), sep=" ")
            t[:3, :3] = Rotation.from_euler(
                "xyz", np.fromstring(origin.get("rpy"), sep=" ")
            ).as_matrix()
            self.origins.append(t)
        self.lower = np.array([float(j.find("limit").get("lower")) for j in self.joints])
        self.upper = np.array([float(j.find("limit").get("upper")) for j in self.joints])
        self.velocity = np.array([float(j.find("limit").get("velocity")) for j in self.joints])
        self.effort = np.array([float(j.find("limit").get("effort")) for j in self.joints])

    def fk(self, q, tcp=True):
        t = np.eye(4)
        for origin, angle in zip(self.origins, q, strict=True):
            r = np.eye(4)
            r[:3, :3] = Rotation.from_rotvec([0, 0, angle]).as_matrix()
            t = t @ origin @ r
        if tcp:
            t[:3, 3] += t[:3, :3] @ TCP_OFFSET
        return t

    def solve(self, position, seed, rotation=DOWN):
        position = np.asarray(position)

        def residual(q):
            t = self.fk(q)
            return np.r_[
                t[:3, 3] - position, 0.4 * Rotation.from_matrix(rotation.T @ t[:3, :3]).as_rotvec()
            ]

        seeds = [seed, [0, 0.5, 1.5, 0, 1.1, 0], [0, -0.6, 1.8, 0, 1.8, 0]]
        solutions = []
        for guess in seeds:
            s = least_squares(
                residual,
                np.clip(guess, self.lower + 1e-6, self.upper - 1e-6),
                bounds=(self.lower, self.upper),
                max_nfev=120,
                ftol=1e-10,
                xtol=1e-10,
                gtol=1e-10,
            )
            if np.linalg.norm(residual(s.x)) < 1e-5:
                solutions.append(s.x)
                if np.linalg.norm(s.x - seed) < 0.5:
                    break
        if not solutions:
            raise RuntimeError(f"Unreachable TCP target {position.tolist()}")
        return min(solutions, key=lambda q: np.linalg.norm(q - seed))
