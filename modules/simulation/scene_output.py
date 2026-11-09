"""Defer USD writeback during a commanded motion; publish before scene consumers.

Only presentation output changes. PhysX continues every original physics step,
and encoder/rigid-body tensor reads continue to use the native simulation state.
"""
from contextlib import contextmanager, nullcontext


class DeferredSceneOutput:
    PATHS = ('/physics/updateToUsd', '/physics/updateVelocitiesToUsd')

    def __init__(self, settings, publish):
        self.settings, self._publish = settings, publish
        self.depth = 0
        self.pending = False

    def mark_dirty(self):
        if self.depth:
            self.pending = True

    def flush(self):
        if not self.pending:
            return False
        self._publish()
        self.pending = False
        return True

    @contextmanager
    def motion(self):
        outer = self.depth == 0
        if outer:
            original = {path: self.settings.get(path) for path in self.PATHS}
            if any(type(value) is not bool for value in original.values()):
                raise RuntimeError('Native USD output settings are unavailable')
        self.depth += 1
        try:
            if outer:
                for path in self.PATHS:
                    self.settings.set_bool(path, False)
            yield
        finally:
            self.depth -= 1
            if outer:
                try:
                    self.flush()
                finally:
                    for path, value in original.items():
                        self.settings.set_bool(path, value)


def motion_scene_output(plant):
    output = getattr(plant, '_scene_output', None)
    return output.motion() if output is not None else nullcontext()


def publish_scene_output(plant):
    output = getattr(plant, '_scene_output', None)
    return output.flush() if output is not None else False


def complete_native_render():
    """Wait for native annotator output while keeping app-driven physics off."""
    import carb.settings
    from omni.replicator.core import orchestrator

    settings = carb.settings.get_settings()
    path = '/app/player/playSimulations'
    original = settings.get(path)
    if type(original) is not bool:
        raise RuntimeError('Native app physics setting is unavailable')
    try:
        settings.set_bool(path, False)
        orchestrator.step(rt_subframes=1, delta_time=0., pause_timeline=False,
                          wait_for_render=True)
    finally:
        settings.set_bool(path, original)
