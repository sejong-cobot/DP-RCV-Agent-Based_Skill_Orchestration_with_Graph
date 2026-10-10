"""Overlap fresh stationary sensor captures with CPU/model perception only.

The background thread exclusively owns observation IPC until join. It never
updates policy encoders, cached observations, model capture clocks, or actions.
All three additional frames are retained and checked; no observation is faked.
"""

import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def stationary_reference(observation):
    q0 = np.asarray(observation["joint_positions"], dtype=float)
    qd0 = np.asarray(observation["joint_velocities"], dtype=float)
    if (q0.shape != (6,) or not np.isfinite(q0).all()
            or qd0.shape != (6,) or not np.isfinite(qd0).all() or np.max(np.abs(qd0)) >= .01
            or observation.get("vacuum_ok") is not False):
        raise RuntimeError("Stationary grasp observation requires an empty, stopped tool")
    timestamp = float(observation["timestamp_s"])
    if not np.isfinite(timestamp):
        raise RuntimeError("Stationary grasp reference timestamp is invalid")
    return q0, qd0, timestamp


def stationary_metadata(reference, fresh, previous_timestamp, camera=None):
    """The original serial burst's exact encoder/vacuum/freshness contract."""
    q0, qd0, reference_time = stationary_reference(reference)
    timestamp = float(fresh["timestamp_s"])
    if not np.isfinite(timestamp) or timestamp <= previous_timestamp:
        raise RuntimeError("Grasp approach observation is not newer than the previous capture")
    q, qd = np.asarray(fresh["joint_positions"]), np.asarray(fresh["joint_velocities"])
    if (q.shape != (6,) or qd.shape != (6,) or not np.isfinite(np.r_[q, qd]).all()
            or fresh.get("vacuum_ok") is not False
            or np.max(np.abs(q - q0)) > .0005 or np.max(np.abs(qd)) >= .01):
        raise RuntimeError("Stationary grasp observation violated encoder/vacuum bounds")
    return {"timestamp_s": timestamp, "joint_positions": q.tolist(),
            "joint_velocities": qd.tolist(), "reference_joint_positions": q0.tolist(),
            "reference_joint_velocities": qd0.tolist(), "reference_timestamp_s": reference_time,
            "camera": camera, "vacuum_ok": False,
            "max_joint_delta_rad": float(np.max(np.abs(q - q0))),
            "max_joint_speed_rad_s": float(np.max(np.abs(qd))),
            "assumption": "source scene remains static during stationary observation burst"}


class StationaryObservationPrefetch:
    """One bounded task, joined before grasp filtering, actions, or recovery."""

    def __init__(self, conn, reference, count, observe):
        if not 2 <= count <= 4:
            raise ValueError("Stationary prefetch requires two to four total captures")
        stationary_reference(reference)
        self.conn, self.reference, self.count = conn, reference, count
        self.observe = observe
        self.latest_received = None
        self.latest_healthy = None
        self.observations, self.metadata = [], []
        self.started_wall_s = self.finished_wall_s = None
        self.wait_seconds = 0.0
        self._executor = self._future = None
        self._joined = False

    def request(self, op, **kwargs):
        """Observation-only transport; no WarehousePolicy.request side effects."""
        if op != "observe" or kwargs:
            raise RuntimeError("Stationary prefetch may only request observations")
        self.conn.send({"op": "observe"})
        response = self.conn.recv()
        if not response.get("ok"):
            raise RuntimeError(response.get("error", "Sensor adapter failed"))
        self.latest_received = response["data"]
        return self.latest_received

    def _collect(self):
        self.started_wall_s = time.time()
        previous = float(self.reference["timestamp_s"])
        try:
            for _ in range(self.count - 1):
                fresh = self.observe(update_state=False, request_fn=self.request)
                self.latest_healthy = fresh
                record = stationary_metadata(self.reference, fresh, previous)
                self.observations.append(fresh)
                self.metadata.append(record)
                previous = record["timestamp_s"]
            return self.observations
        finally:
            self.finished_wall_s = time.time()

    def start(self):
        if self._future is not None:
            raise RuntimeError("Stationary prefetch has already started")
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="stationary-rgbd")
        self._future = self._executor.submit(self._collect)
        return self

    def join(self):
        if self._future is None:
            raise RuntimeError("Stationary prefetch has not started")
        started = time.perf_counter()
        try:
            return self._future.result()
        finally:
            self.wait_seconds += time.perf_counter() - started
            if not self._joined:
                self._executor.shutdown(wait=True)
                self._joined = True

    def frames(self, camera):
        self.join()
        return ([observation["cameras"][camera] for observation in self.observations],
                [{**record, "camera": camera} for record in self.metadata])

    def timing(self):
        return {"mode": "stationary_capture_overlapped_with_source_perception",
                "reference_timestamp_s": float(self.reference["timestamp_s"]),
                "requested_extra_captures": self.count - 1,
                "accepted_extra_captures": len(self.observations),
                "started_wall_time_s": self.started_wall_s,
                "finished_wall_time_s": self.finished_wall_s,
                "join_wait_seconds": self.wait_seconds,
                "same_camera_pair_each_observation": True,
                "policy_state_updated_only_after_join": True}
