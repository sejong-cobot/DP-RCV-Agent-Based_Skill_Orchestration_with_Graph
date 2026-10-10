"""Fixed-size host timing counters; no tracing, GPU synchronization or I/O."""
from time import perf_counter


class StepProfile:
    def __init__(self, clock=perf_counter):
        self.clock = clock
        self.components = {
            name: {"calls": 0, "wall_seconds": 0., "max_wall_seconds": 0.}
            for name in ("world_step", "world_render", "stream_before_render", "stream_after_render",
                         "video_frame", "video_append", "encoder_audit", "step_total")
        }
        self.summary = {
            "components": self.components,
            "clock": "time.perf_counter",
            "scope": "Host blocking durations only; no GPU synchronization. step_total includes all "
                     "components, instrumentation and other step code, so do not add it to component "
                     "times. Calls that raise are included. Encoder audit counts audit cycles across "
                     "all robots. Timing excludes rendering and capture calls outside plant.step.",
        }

    def record(self, name, started):
        elapsed = self.clock() - started
        row = self.components[name]
        row["calls"] += 1
        row["wall_seconds"] += elapsed
        if elapsed > row["max_wall_seconds"]:
            row["max_wall_seconds"] = elapsed
