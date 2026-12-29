"""Optional static-view controls. Never enable for animation or an editable view."""


class StaticCapture:
    _controls = {
        "r.Test.FreezeTemporalHistories": 1,
        "r.Test.FreezeTemporalSequences": 1,
        "r.StochasticLighting.FixedStateFrameIndex": 0,
        "r.LumenScene.Radiosity.Temporal.FixedJitterIndex": 0,
        "r.Lumen.ScreenProbeGather.FixedJitterIndex": 0,
    }
    _cache = {
        "r.LumenScene.SurfaceCache.Freeze": 1,
        "r.Lumen.WorldCache.Freeze": 1,
    }

    def __init__(self):
        self.saved = {}
        self.profile = "off"

    def configure(self, system, world, profile):
        if profile not in ("off", "fixed", "static"):
            raise ValueError("Expected off, fixed or static")
        if profile == self.profile:
            return
        settings = {} if profile == "off" else self._controls.copy()
        if profile == "static":
            settings.update(self._cache)
        for name in list(self.saved):
            if name not in settings:
                system.execute_console_command(world, f"{name} {self.saved[name]}")
                del self.saved[name]
        for name, value in settings.items():
            if name not in self.saved:
                self.saved[name] = system.get_console_variable_int_value(name)
            system.execute_console_command(world, f"{name} {value}")
        self.profile = profile
