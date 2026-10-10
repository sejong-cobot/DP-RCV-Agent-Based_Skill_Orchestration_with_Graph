"""Exclusive parent-side timing; diagnostics never enter the policy payload."""
import time
from contextlib import contextmanager


class RuntimeMeasurements:
    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.values = {}

    @contextmanager
    def measure(self, name):
        started = self.clock()
        failed = False
        try:
            yield
        except BaseException:
            failed = True
            raise
        finally:
            row = self.values.setdefault(name, {"calls": 0, "failed_calls": 0, "wall_seconds": 0.})
            row["calls"] += 1
            row["failed_calls"] += int(failed)
            row["wall_seconds"] += self.clock() - started

    def summary(self):
        return {"components": self.values,
                "scope": "Non-nested parent sections; handle includes physics/render/sensors; recorder includes evidence I/O; send/recv include serialization. Worker/model times overlap parent idle stepping and must not be added to them."}
