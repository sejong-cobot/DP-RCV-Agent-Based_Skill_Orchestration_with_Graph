"""Fixed-size host timing counters; no tracing, GPU synchronization or I/O."""
from time import perf_counter


class StepProfile:
    def __init__(self, clock=perf_counter):
        self.clock = clock
        self.components = {
            name: {"calls": 0, "wall_seconds": 0., "max_wall_seconds": 0.}
            for name in ("world_step", "world_render", "gui_render_step", "gui_render_external",
                         "render_external", "scene_output_publish", "stream_before_render", "stream_after_render",
                         "video_frame", "video_append", "encoder_audit", "step_total")
        }
        self.summary = {
            "components": self.components,
            "clock": "time.perf_counter",
            "scope": "Host blocking durations only; no GPU synchronization. step_total includes all "
                     "components, instrumentation and other step code, so do not add it to component "
                     "times. Calls that raise are included. Encoder audit counts audit cycles across "
                     "all robots. gui_render_external and render_external are outside step_total. "
                     "scene_output_publish can run inside a GUI render or after a motion's last step; "
                     "it is included in overall motion wall time. "
                     "Native orchestrator sensor capture is measured separately by the parent adapter.",
        }

    def record(self, name, started):
        elapsed = self.clock() - started
        row = self.components[name]
        row["calls"] += 1
        row["wall_seconds"] += elapsed
        if elapsed > row["max_wall_seconds"]:
            row["max_wall_seconds"] = elapsed
