import pytest
from agentrender.nvidia_profiles import EditProfile
from agentrender.ue_static import StaticCapture


@pytest.mark.parametrize(
    "req",
    [
        {"nvidia_tier": "balanced", "nvidia_patch_samples": 32},
        {"nvidia_tier": "strict", "nvidia_roi_policy": "crop"},
        {"nvidia_tier": "strict", "nvidia_preview_scale": 0.8},
        {"nvidia_tier": "relaxed", "nvidia_patch_samples": True},
        {"nvidia_tier": "relaxed", "nvidia_patch_samples": 65},
        {"nvidia_tier": "other"},
    ],
)
def test_invalid_downgrades(req):
    with pytest.raises(ValueError):
        EditProfile.parse(req, 64)


def test_tier_plans():
    assert EditProfile.parse({"nvidia_tier": "strict"}, 64).samples == 64
    assert EditProfile.parse({"nvidia_tier": "balanced"}, 64).samples == 64
    p = EditProfile.parse({"nvidia_tier": "relaxed"}, 64)
    assert p.samples == 64 and p.policy == "auto"
    assert p.plan([True, False], True) == ["full_canvas", "full_canvas"]
    p = EditProfile.parse({"nvidia_tier": "relaxed", "nvidia_roi_policy": "visible", "nvidia_patch_samples": 32}, 64)
    assert p.plan([True, False], True) == ["skip", "crop"]
    assert p.plan([True], True) == ["full_canvas"]
    assert EditProfile("balanced", "mixed", 64).plan([False, True], True) == ["crop", "full_canvas"]
    assert EditProfile("balanced", "safe", 64).plan([False, True], True) == ["full_canvas"] * 2


def test_static_capture_restores_prior_cvars():
    class System:
        values = {}

        def get_console_variable_int_value(self, name):
            return self.values.get(name, -1)

        def execute_console_command(self, world, cmd):
            k, v = cmd.split()
            self.values[k] = int(v)

    u = System()
    p = StaticCapture()
    p.configure(u, None, "fixed")
    p.configure(u, None, "static")
    assert u.values["r.LumenScene.SurfaceCache.Freeze"] == 1
    p.configure(u, None, "fixed")
    assert u.values["r.LumenScene.SurfaceCache.Freeze"] == -1
    p.configure(u, None, "off")
    assert set(u.values.values()) == {-1}
    with pytest.raises(ValueError):
        p.configure(u, None, "bad")


def test_client_preserves_strict_and_blocks_implicit_preview(monkeypatch):
    from agentrender.client import AgentRenderClient

    c = AgentRenderClient()
    monkeypatch.setattr(c, "_call", lambda data: data)
    strict = c.render_nvidia("strict", local_edit=True)
    assert strict["mode"] == "cycles_opt" and strict["quality_mode"] == "strict_1px"
    balanced = c.render_nvidia("balanced", local_edit=True)
    assert balanced["mode"] == "cycles_roi" and balanced["quality_mode"] == "near_lossless"
    assert c.render_nvidia("relaxed", local_edit=True, engine="ue")["mode"] == "cycles_opt"
    with pytest.raises(ValueError):
        c.render_nvidia("strict", patch_samples=28)
    with pytest.raises(ValueError):
        c.render_nvidia("typo")
    assert c.configure_static_capture("off")["warmup"] == 0


@pytest.mark.parametrize("count", [1, 4])
def test_read_shm_reuses_output_and_preserves_daemon_ownership(count):
    from multiprocessing.shared_memory import SharedMemory
    import numpy as np
    from agentrender.client import AgentRenderClient

    shape = (count, 3, 7, 4) if count == 4 else (3, 7, 4)
    data = np.arange(np.prod(shape), dtype=np.uint8).reshape(shape)
    block = SharedMemory(create=True, size=data.nbytes)
    try:
        block.buf[:] = data.tobytes()
        r = dict(
            res="7x3",
            mode="static_batch" if count == 4 else "cycles_opt",
            frames=count,
            shm_name=block.name,
        )
        dst = np.empty_like(data)
        assert AgentRenderClient.read_shm_frame(r, dst) is dst
        np.testing.assert_array_equal(dst, data)
        np.testing.assert_array_equal(AgentRenderClient.read_shm_frame(r), data)
        with pytest.raises(ValueError):
            AgentRenderClient.read_shm_frame(r, dst[..., ::-1])
    finally:
        block.close()
        block.unlink()


def test_batch_readback(monkeypatch):
    from agentrender.client import AgentRenderClient

    c = AgentRenderClient()
    monkeypatch.setattr(c, "_call", lambda req: req)
    assert c.render_static_batch("balanced")["readback"] == "dual"
    assert c.render_static_batch("strict", readback="sync")["readback"] == "sync"
    with pytest.raises(ValueError):
        c.render_static_batch("strict", readback="bad")
    with pytest.raises(ValueError):
        c.render_static_batch("unknown")
