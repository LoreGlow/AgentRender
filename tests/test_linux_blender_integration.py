"""Opt-in real Blender/CUDA checks, including full-frame SHM promotions.

Set AR_BLENDER_BIN and run with GPU/socket access; ordinary CPU test runs skip these.
"""
import os
from multiprocessing import resource_tracker, shared_memory
import subprocess

import numpy as np
import pytest
from PIL import Image

from agentrender import AgentRenderClient, RenderIntent
from agentrender.ai_native_ops import read_multimodal_shm_pack
from agentrender.nvidia_bridge import NvidiaNativeAccelerator


@pytest.mark.parametrize("host_copy", ["legacy", "direct"])
@pytest.mark.parametrize("denoiser", ["scene", "optix"])
def test_transparent_full_and_roi_shm_and_resolution_promotion(tmp_path, monkeypatch, denoiser, host_copy):
    blender = os.environ.get("AR_BLENDER_BIN")
    if not blender or not NvidiaNativeAccelerator().available:
        pytest.skip("Requires AR_BLENDER_BIN and the compiled CUDA backend with GPU access")
    scene = tmp_path / "transparent.blend"
    subprocess.run([blender, "-b", "-t", "16", "--python-expr",
                    f"import bpy; bpy.context.scene.render.film_transparent=True; bpy.ops.wm.save_as_mainfile(filepath={str(scene)!r})"],
                   check=True, capture_output=True, timeout=60)
    monkeypatch.setenv("AR_NVIDIA_HOST_COPY", host_copy)
    monkeypatch.setenv("AR_NATIVE_BACKEND", "nvidia")
    monkeypatch.setenv("AR_CUDA_PNG_COMPRESSION", "0")
    monkeypatch.setenv("AR_NVIDIA_DENOISER", denoiser)
    cli, proc = AgentRenderClient.connect_or_spawn(str(scene), port=9989, out_dir=str(tmp_path), auto_compact=False, startup_timeout=120)
    blocks = []

    def read(response, w, h):
        assert response["ok"], response
        assert response.get("output_format") == "shm"
        assert response["bytes"] == w*h*4
        block = shared_memory.SharedMemory(name=response["shm_name"])
        blocks.append(block._name)
        try:
            return np.ndarray((h, w, 4), dtype=np.uint8, buffer=block.buf).copy()
        finally:
            block.close()
            resource_tracker.unregister(block._name, "shared_memory")

    try:
        cold_atlas = cli.batch_variants([
            {"obj": "Cube", "color": [1., 0., 0., 1.]},
            {"obj": "Cube", "color": [0., 0., 1., 1.]},
        ], w=128, h=72, samples=8, cols=2, out="cold_variants.png")
        assert cold_atlas["ok"], cold_atlas
        assert not cold_atlas["base_frame_required"]
        assert Image.open(cold_atlas["path"]).size == (268, 80)
        strict = cli.render_explicit("cycles_roi", quality_mode="strict_1px", w=128, h=72,
                                     samples=8, output_format="shm", out="strict_1px.png")
        assert strict["ok"] and strict["mode"] == "cycles_opt", strict
        assert strict["quality_mode"] == "strict_1px"
        read(strict, 128, 72)
        fast = cli.render_explicit("cycles_opt", quality_mode="fast_ai", w=960, h=540,
                                   samples=8, output_format="shm", out="fast_ai.png")
        assert fast["ok"] and fast["quality_mode"] == "fast_ai", fast
        read(fast, 960, 540)
        png = cli.render_explicit("cycles_opt", w=256, h=144, samples=8, out="full.png")
        assert png["ok"], png
        assert png["telemetry"]["image_backend"] == "nvidia_cuda"
        assert png["host_copy_mode"] == host_copy
        assert set(png["phase_ms"]) == {"configure", "render_and_scratch_write", "decode", "output", "verify_cleanup", "cache"}
        assert all(v >= 0 for v in png["phase_ms"].values())
        if denoiser == "optix":
            assert png["telemetry"]["denoiser"] == "OPTIX"
        cli.state.dirty_objects.add("Cube")
        full = cli.render_auto(RenderIntent.LOCAL_EDIT, quality_mode="strict", full_frame_only=True,
                               w=256, h=144, samples=8, output_format="shm", out="no_full_png.png")
        assert full["mode"] == "cycles_opt", full
        assert "cached pixels are not reused" in full["routing_reason"]
        pixels = read(full, 256, 144)
        expected = np.asarray(Image.open(png["path"]).convert("RGBA"))
        if denoiser == "scene":
            np.testing.assert_array_equal(pixels, expected)
        else:
            # Separate OptiX renders differ by a rounding unit; this is not an encoder tolerance.
            np.testing.assert_array_equal(pixels[:, :, 3], expected[:, :, 3])
            assert np.abs(pixels[:, :, :3].astype(np.int16) - expected[:, :, :3]).max() <= 1
        preview = cli.render_explicit("cycles_opt", w=256, h=144, samples=8,
                                      output_format="shm", nvidia_preview_scale=.72, out="preview.png")
        assert read(preview, 256, 144).shape == (144, 256, 4)
        assert preview["approximate"] and preview["upsampler"] == "cuda_lanczos3"
        assert not cli.state.has_cached_frame
        after_preview = cli.render_explicit("cycles_roi", w=256, h=144, samples=8,
                                            output_format="shm", out="after_preview.png")
        assert after_preview["roi_promoted_to_full"], after_preview
        assert not after_preview.get("approximate", False)
        read(after_preview, 256, 144)
        bypass = cli.render_explicit("cycles_opt", w=256, h=144, samples=8,
                                    nvidia_preview_scale=.72, native_res_only=True, out="bypass.png")
        assert bypass["ok"] and not bypass.get("approximate", False)
        bad = cli.render_explicit("cycles_opt", w=256, h=144, nvidia_preview_scale=.1)
        assert not bad["ok"]
        assert (pixels[:, :, 3] == 0).any()
        assert (pixels[:, :, 3] > 0).any()
        assert not (tmp_path / "no_full_png.png").exists()
        assert cli.move("Cube", dx=.1)["ok"]
        roi = cli.render_explicit("cycles_roi", w=256, h=144, samples=8, output_format="shm", out="no_roi_png.png", max_roi_area=1.0)
        assert roi["mode"] == "cycles_roi", roi
        assert roi["roi_diagnostics"]["cache_valid"]
        assert roi["roi_diagnostics"]["rois"] == roi["rois"]
        roi_pixels = read(roi, 256, 144)
        assert (roi_pixels[:, :, 3] == 0).any()
        assert not (tmp_path / "no_roi_png.png").exists()
        assert cli.move("Cube", dx=.1)["ok"]
        promoted = cli.render_explicit("cycles_roi", w=320, h=180, samples=8, output_format="shm", out="no_promoted_png.png")
        assert promoted["roi_promoted_to_full"], promoted
        assert read(promoted, 320, 180).shape == (180, 320, 4)
        assert not (tmp_path / "no_promoted_png.png").exists()
        # The automatic NVIDIA path must promote ordinary shadow-casting meshes.
        base = cli.render_nvidia("balanced", w=256, h=144, samples=8)
        assert base["ok"]
        assert cli.move("Cube", dx=0.1)["ok"]
        guarded = cli.render_auto(RenderIntent.LOCAL_EDIT, w=256, h=144, samples=8, output_format="shm")
        assert guarded["ok"] and guarded["roi_promoted_to_full"], guarded
        assert guarded["promotion_reason"] in ("secondary_rays", "denoiser", "unverified_shader", "compositor")
        strict = cli.render_nvidia("strict", w=256, h=144, samples=8)
        assert strict["ok"] and not strict["cached_frame"] and not cli.state.has_cached_frame
        mm = cli.render_multimodal(w=128, h=72, samples=8, out="multimodal.png")
        assert mm["ok"], mm
        pack = read_multimodal_shm_pack(mm["shm"])
        np.testing.assert_array_equal(pack["rgb"], np.asarray(Image.open(mm["path"]).convert("RGBA")))
        adaptive = cli.render_adaptive_full(w=256, h=144, samples=16, pilot_samples=4,
                                            err_threshold=0.000001, max_tiles=1, out="adaptive.png")
        assert adaptive["ok"], adaptive
        assert adaptive["num_refined_tiles"] > 0, adaptive
        assert adaptive["pass2_ms"] > 0
        assert Image.open(adaptive["path"]).size == (256, 144)
        sequence = cli.render_moving_camera_reproj(frame_start=1, frame_end=3, w=128, h=72, samples=8, out_dir="sequence")
        assert sequence["ok"], sequence
        assert sequence["effective_mode"] == "nvidia_native_full_sequence"
        assert not sequence["reprojection_enabled"]
        assert len(sequence["frame_paths"]) == 3
        for frame_path in sequence["frame_paths"]:
            assert Image.open(frame_path).size == (128, 72)
        original = cli.render_explicit("cycles_opt", w=128, h=72, samples=8, out="before_variants.png")
        assert original["ok"], original
        atlas = cli.batch_variants([
            {"obj": "Cube", "color": [1., 0., 0., 1.]},
            {"obj": "Cube", "color": [0., 0., 1., 1.]},
        ], w=128, h=72, samples=8, cols=2, out="variants.png")
        assert atlas["ok"] and atlas["num_variants"] == 2, atlas
        image = np.asarray(Image.open(atlas["path"]).convert("RGBA"))
        red = image[18:76, 4:132, :3].astype(np.float32)
        blue = image[18:76, 136:264, :3].astype(np.float32)
        assert red[:, :, 0].mean() > blue[:, :, 0].mean()
        assert blue[:, :, 2].mean() > red[:, :, 2].mean()
        restored = cli.render_explicit("cycles_opt", w=128, h=72, samples=8, out="after_variants.png")
        assert restored["ok"], restored
        original_pixels = np.asarray(Image.open(original["path"]).convert("RGBA"))
        restored_pixels = np.asarray(Image.open(restored["path"]).convert("RGBA"))
        if denoiser == "scene":
            np.testing.assert_array_equal(restored_pixels, original_pixels)
        else:
            np.testing.assert_array_equal(restored_pixels[:, :, 3], original_pixels[:, :, 3])
            assert np.abs(restored_pixels[:, :, :3].astype(np.int16)-original_pixels[:, :, :3]).max() <= 1


    finally:
        try:
            cli.shutdown()
        finally:
            if proc:
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=10)
    # Session-owned memory must disappear on shutdown.
    for name in set(blocks):
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=name)


def test_optix_tier_switches_and_exposures(tmp_path, monkeypatch):
    blender = os.environ.get("AR_BLENDER_BIN")
    if not blender or not NvidiaNativeAccelerator().available:
        pytest.skip("Requires Blender and CUDA")
    monkeypatch.setenv("AR_OPTIX_STABLE_BVH", "1")
    monkeypatch.setenv("AR_NATIVE_BACKEND", "nvidia")
    cli, proc = AgentRenderClient.connect_or_spawn(None, port=19939, out_dir=str(tmp_path),
                                                   auto_compact=False, startup_timeout=120)
    assert proc is not None, "test requires a disposable daemon"
    try:
        checks = [{"obj": "Cube"}, {"obj": "Cube", "support": "Cube"}]
        results = cli.verify_spatial_many(checks)
        assert results["ok"]
        for query, row in zip(checks, results["results"]):
            expected = cli.verify_spatial(**query)
            assert {k: v for k, v in row.items() if k != "ms"} == {
                k: v for k, v in expected.items() if k != "ms"
            }
        missing = cli.verify_spatial_many([{"obj": "missing"}, {"obj": "Cube"}])
        assert not missing["ok"] and missing["results"][1]["ok"]
        opts = dict(w=128, h=72, samples=4)
        for tier in ("balanced", "strict", "relaxed"):
            assert cli.set_camera(focal_length_mm=45 + 2*len(tier))["ok"]
            result = cli.render_nvidia(tier, **opts)
            assert result["ok"], result
            if result["telemetry"]["compute_device_type"] == "OPTIX":
                assert result["telemetry"]["use_persistent_data"]
                assert result["telemetry"]["bvh_type"] == "STATIC_BVH"
            ref = cli.read_shm_frame(result)
            resp = cli.render_exposures([-1, 0, 1], tier=tier, **opts)
            assert resp["ok"], resp
            images = cli.read_shm_frame(resp)
            assert images.shape == (3, 72, 128, 4)
            assert images[0, :, :, :3].mean() < images[2, :, :, :3].mean()
            assert np.max(np.abs(images[1].astype(np.int16) - ref)) <= 1
            fresh = cli.read_shm_frame(cli.render_nvidia(tier, **opts))
            assert np.max(np.abs(fresh.astype(np.int16) - ref)) <= 1
    finally:
        cli.shutdown()
        proc.wait(timeout=30)


def test_auto_camera_only_edit_and_policy_change(tmp_path, monkeypatch):
    blender = os.environ.get("AR_BLENDER_BIN")
    if not blender or not NvidiaNativeAccelerator().available:
        pytest.skip("Requires Blender and CUDA")
    scene = tmp_path / "camera_only.blend"
    setup = """
import bpy
s = bpy.context.scene
s.cycles.use_denoising = False
s.use_nodes = False
o = bpy.data.objects["Cube"]
o.data.materials.clear()
o.scale *= .18
for ray in ("shadow", "diffuse", "glossy", "transmission", "volume_scatter"):
    setattr(o, "visible_" + ray, False)
s.view_layers[0].use_pass_diffuse_direct = True
"""
    subprocess.run([blender, "-b", "--factory-startup", "-t", "8", "--python-expr",
                    setup + f"bpy.ops.wm.save_as_mainfile(filepath={str(scene)!r})"],
                   check=True, capture_output=True, timeout=60)
    monkeypatch.setenv("AR_NATIVE_BACKEND", "nvidia")
    monkeypatch.delenv("AR_KEEP_PASSES", raising=False)
    cli, proc = AgentRenderClient.connect_or_spawn(str(scene), port=19940, out_dir=str(tmp_path),
                                                   auto_compact=False, startup_timeout=120)
    assert proc is not None
    opts = dict(w=960, h=540, samples=4)
    try:
        for tier in ("balanced", "relaxed"):
            base = cli.render_nvidia(tier, **opts)
            assert base["omitted_passes"] >= 1
            before = cli.read_shm_frame(base)
            assert cli.move("Cube", dx=.12)["ok"]
            local = cli.render_nvidia(tier, local_edit=True, **opts)
            assert local["mode"] == "cycles_roi", local
            patch = cli.read_shm_frame(local)
            assert np.any(patch != before)
            full = cli.read_shm_frame(cli.render_nvidia(tier, **opts))
            assert np.abs(full.astype(np.int16)-patch).max() <= 1
        assert cli.set_material("Cube", base_color=[.2, .3, .4])["ok"]
        assert cli.move("Cube", dx=.1)["ok"]
        forced = cli.render_nvidia("relaxed", local_edit=True, roi_policy="crop", **opts)
        assert forced["roi_promoted_to_full"] and forced["promotion_reason"] == "unverified_shader"
        assert cli.move("Cube", dx=.1)["ok"]
        explicit = cli.render_nvidia("relaxed", local_edit=True, roi_policy="crop", **opts)
        assert explicit["mode"] == "cycles_roi", explicit
    finally:
        cli.shutdown()
        proc.wait(timeout=30)
