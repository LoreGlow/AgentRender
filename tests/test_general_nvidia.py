import sys
from types import SimpleNamespace as Obj
from multiprocessing.shared_memory import SharedMemory

import numpy as np
import pytest

from agentrender.client import AgentRenderClient
from agentrender.nvidia_profiles import EditProfile, auto_full_reason
from agentrender.ue_views import read_views, validate_views


@pytest.mark.parametrize("tier", ["balanced", "relaxed"])
def test_generic_defaults_keep_samples_and_never_skip_hidden(tier):
    for samples in [1, 16, 47, 256]:
        p = EditProfile.parse(dict(nvidia_tier=tier), samples)
        assert p.samples == samples and p.policy == "auto"
        assert "skip" not in p.plan([True, False], False)


def test_nonlocal_effects_promote():
    scene = Obj(use_nodes=False, render=Obj(use_compositing=True), cycles=Obj(use_denoising=False),
                camera=Obj(data=Obj(type="PERSP", dof=Obj(use_dof=False))))
    obj = Obj(type="MESH", children=[], constraints=[], modifiers=[], is_instancer=False,
              animation_data=None, data=Obj(users=1), users_collection=[1], material_slots=[],
              visible_shadow=False, visible_diffuse=False, visible_glossy=False,
              visible_transmission=False, visible_volume_scatter=False)
    def reason(blur=False):
        return auto_full_reason(scene, {"any": obj}, ["any"], {"any": [(0, 0, 1, 1)]}, blur)
    assert reason() is None
    assert reason(True) == "motion_blur"
    for attr in ("visible_shadow", "visible_diffuse", "visible_transmission", "visible_glossy",
                 "visible_volume_scatter"):
        setattr(obj, attr, True)
        assert reason() == "secondary_rays"
        setattr(obj, attr, False)
    obj.material_slots = [Obj(material=Obj(use_nodes=True))]
    assert reason() == "unverified_shader"
    obj.children = [1]
    assert reason() == "dependent_geometry"
    scene.camera.data.dof.use_dof = True
    assert reason() == "camera_effects"
    scene.cycles.use_denoising = True
    assert reason() == "denoiser"
    scene.use_nodes = True
    assert reason() == "compositor"


@pytest.mark.parametrize("count", range(1, 9))
def test_view_order_and_partial_pair(count):
    pending, resolved = {}, []

    class Plugin:
        def enqueue_capture_and_copy(self, view, slot):
            assert slot not in pending
            pending[slot] = view
            return True

        def resolve_readback_to_ptr(self, slot, w, h, ptr, size, alpha):
            assert ptr == 100 + len(resolved) * size
            assert size == w * h * 4 and alpha
            resolved.append(pending.pop(slot))
            return True

    poses = [dict(location=[1, i, 3], rotation=[0, 30, 0], fov=60) for i in range(count)]
    normalized = validate_views(poses, 15, 19)
    read_views(Plugin(), lambda pose: pose, normalized, 15, 19, 100)
    assert normalized == resolved and not pending


def test_view_validation():
    view = dict(location=[1, 2, 3], rotation=[0, 30, 0], fov=60)
    for poses in ([], [view] * 9, [dict(view, fov=180)], [dict(view, rotation=[0, 0, float("nan")])],
                  [dict(view, location=[0])], [dict(view, location=[True, 0, 0])]):
        with pytest.raises(ValueError):
            validate_views(poses, 512, 512)
    with pytest.raises(ValueError):
        validate_views([view] * 8, 4096, 2160)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux POSIX SHM mapping")
@pytest.mark.parametrize("count", (1, 3, 4, 8))
def test_borrow_and_copy_view_batch(count):
    block = SharedMemory(create=True, size=count * 32)
    try:
        resp = dict(mode="view_batch", frames=count, res="4x2", shm_name=block.name)
        block.buf[0] = 19
        borrowed = AgentRenderClient.map_shm_frame(resp)
        snapshot = AgentRenderClient.read_shm_frame(resp)
        assert borrowed.shape == (count, 2, 4, 4)
        assert not borrowed.flags.writeable
        block.buf[0] = 27
        assert borrowed.flat[0] == 27 and snapshot.flat[0] == 19
        with pytest.raises(RuntimeError):
            AgentRenderClient.map_shm_frame(dict(resp, res="8x2"))
        with pytest.raises(ValueError):
            AgentRenderClient.map_shm_frame(dict(resp, shm_name="../invalid"))
    finally:
        block.close()
        block.unlink()
