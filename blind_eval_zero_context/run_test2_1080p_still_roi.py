"""
Test 2: Blind Zero-Cache 1080p HD Cold Full Still + 1080p Local ROI Edit @ 64 spp
=================================================================================
Measures real wall-clock `time.perf_counter()` and exact `PSNR / SSIM` (`compute_image_metrics`
+ independent 8x8 local patch SSIM + cropped-ROI-box PSNR) across:
  - M0_CLI (Default cold headless `blender -b` subprocess @ 1920x1080, 64 spp)
  - M0_CLI_Metal (Cold headless `blender -b` subprocess w/ explicit Metal GPU @ 1920x1080, 64 spp)
  - M0_GPU (Persistent Metal-GPU daemon `cycles_baseline` @ 1920x1080, 64 spp)
  - AgentRender M1 (Full 1080p @ 64 spp via `render_hd_still`, plus diagnostic native-1080p M1)
  - AgentRender M2 (Local ROI Edit 1080p @ 64 spp via `transform_object` + `render_hd_still`)
"""
import json
import math
import os
import shutil
import subprocess
import sys
import time
from PIL import Image
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from agentrender.client import AgentRenderClient
from agentrender.harnesses import dispatch_tool_call
from agentrender.metrics import compute_image_metrics
from run_test1_11step_agent import blind_discover_scene_targets, compute_local_ssim_8x8

BLENDER_BIN = "/Applications/Blender.app/Contents/MacOS/Blender"
EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_BLEND = os.path.join(EVAL_DIR, "unseen_cyber_temple.blend")
OUT_ROOT = os.path.join(EVAL_DIR, "outputs_test2_1080p")
W, H, SPP = 1920, 1080, 64


def compute_box_psnr(path_a: str, path_b: str, roi_uv):
    """Compute exact PSNR strictly inside the updated 2D ROI rectangle [u0, v0, u1, v1]."""
    a = np.asarray(Image.open(path_a).convert("RGB"), dtype=np.float64)
    b = np.asarray(Image.open(path_b).convert("RGB"), dtype=np.float64)
    h, w, _ = a.shape
    u0, v0, u1, v1 = roi_uv
    x0 = max(0, int(math.floor(u0 * w)))
    x1 = min(w, int(math.ceil(u1 * w)))
    y0 = max(0, h - int(math.ceil(v1 * h)))
    y1 = min(h, h - int(math.floor(v0 * h)))
    sub_a = a[y0:y1, x0:x1]
    sub_b = b[y0:y1, x0:x1]
    mse = float(np.mean((sub_a - sub_b) ** 2))
    psnr = 99.99 if mse == 0.0 else round(20.0 * math.log10(255.0 / math.sqrt(mse)), 2)
    return {"roi_px_box": [x0, y0, x1, y1], "roi_only_psnr_db": psnr}


def run_cli_single_1080p(work_blend: str, out_png: str, bind_metal_gpu: bool, edit_cfg=None) -> float:
    helper = os.path.join(OUT_ROOT, "_cli_1080p_runner.py")
    with open(helper, "w") as f:
        f.write(
            """import json, math, sys, bpy
argv = sys.argv[sys.argv.index("--") + 1:]
cfg = json.loads(argv[0])
scene = bpy.context.scene
scene.frame_set(1)
ed = cfg.get("edit")
if ed:
    o = bpy.data.objects.get(ed["obj"])
    o.location.x += ed.get("dx", 0.0)
    o.location.y += ed.get("dy", 0.0)
    o.location.z += ed.get("dz", 0.0)
    if "rotation_deg" in ed:
        o.rotation_euler = tuple(math.radians(v) for v in ed["rotation_deg"])
    bpy.ops.wm.save_mainfile()

scene.render.engine = 'CYCLES'
if cfg["bind_metal_gpu"]:
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'METAL'
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == 'METAL')
    if hasattr(prefs, 'metalrt'):
        prefs.metalrt = 'AUTO'
    scene.cycles.device = 'GPU'
else:
    scene.cycles.device = 'CPU'

scene.render.resolution_x = cfg["w"]
scene.render.resolution_y = cfg["h"]
scene.cycles.samples = cfg["samples"]
scene.cycles.adaptive_threshold = 0.01
scene.cycles.max_bounces = 12
scene.cycles.diffuse_bounces = 4
scene.cycles.glossy_bounces = 4
scene.cycles.transmission_bounces = 12
scene.cycles.transparent_max_bounces = 8
scene.render.use_motion_blur = False
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = cfg["out_png"]
bpy.ops.render.render(write_still=True)
"""
        )
    cfg = {
        "w": W,
        "h": H,
        "samples": SPP,
        "bind_metal_gpu": bind_metal_gpu,
        "out_png": out_png,
        "edit": edit_cfg,
    }
    t0 = time.perf_counter()
    subprocess.run(
        [BLENDER_BIN, "-b", work_blend, "-P", helper, "--", json.dumps(cfg)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )
    return round(time.perf_counter() - t0, 4)


def main():
    if os.path.exists(OUT_ROOT):
        shutil.rmtree(OUT_ROOT)
    os.makedirs(OUT_ROOT, exist_ok=True)

    # 1. AgentRender Zero-Cache Session: M1 Cold Full 1080p + M2 Local ROI Edit 1080p
    ar_dir = os.path.join(OUT_ROOT, "agentrender")
    os.makedirs(ar_dir, exist_ok=True)
    ar_blend = os.path.join(ar_dir, "work_ar_1080p.blend")
    shutil.copy2(SRC_BLEND, ar_blend)

    print("[Test 2] Spawning zero-cache AgentRender daemon for 1080p @ 64 spp...", flush=True)
    t_sp0 = time.perf_counter()
    cli, proc = AgentRenderClient.connect_or_spawn(scene_path=ar_blend, port=9954, out_dir=ar_dir)
    ar_spawn_sec = round(time.perf_counter() - t_sp0, 4)

    try:
        t_m1_total0 = time.perf_counter()
        insp = dispatch_tool_call(cli, "inspect_scene", {"max_objects": 600})
        hero, support, prop_a, prop_b, _ = blind_discover_scene_targets(insp)
        sp_info = dispatch_tool_call(cli, "verify_spatial", {"obj": hero, "support": support})
        gap_z = float(sp_info["gap_z_to_support"])
        comp = dispatch_tool_call(cli, "compact_scene", {"protected": [hero, support, prop_a, prop_b]})

        t_m1_render0 = time.perf_counter()
        r_m1 = dispatch_tool_call(
            cli,
            "render_hd_still",
            {"w": W, "h": H, "samples": SPP, "use_roi_if_valid": False, "out": "m1_full_1080p.png"},
        )
        m1_render_only_sec = round(time.perf_counter() - t_m1_render0, 4)
        m1_full_pipeline_sec = round(time.perf_counter() - t_m1_total0, 4)

        # Now M2 Local ROI Edit @ 1080p 64 spp: ground hero onto pedestal + 28 deg yaw
        edit_spec = {"obj": hero, "dx": 0.06, "dy": -0.03, "dz": round(-gap_z, 4), "rotation_deg": [0.0, 0.0, 28.0]}
        t_m2_0 = time.perf_counter()
        dispatch_tool_call(cli, "transform_object", edit_spec)
        r_m2 = dispatch_tool_call(
            cli,
            "render_hd_still",
            {"w": W, "h": H, "samples": SPP, "use_roi_if_valid": True, "out": "m2_roi_1080p.png"},
        )
        m2_roi_sec = round(time.perf_counter() - t_m2_0, 4)

        # Diagnostic 1: Full-frame M1 post-edit (to measure pure ROI seam error vs M1 full)
        t_m1_post0 = time.perf_counter()
        r_m1_post = dispatch_tool_call(
            cli,
            "render_hd_still",
            {"w": W, "h": H, "samples": SPP, "use_roi_if_valid": False, "out": "m1_post_edit_full_1080p.png"},
        )
        m1_warm_full_sec = round(time.perf_counter() - t_m1_post0, 4)

        # Diagnostic 2: Native 100% 1920x1080 M1 (disabling 0.70x Nyquist Lanczos upsample)
        t_m1_nat0 = time.perf_counter()
        cli.render_explicit(
            "cycles_opt",
            frame=1,
            w=W,
            h=H,
            samples=SPP,
            high_quality=True,
            native_res_only=True,
            cache_frame=False,
            out="m1_post_edit_native1080p.png",
        )
        m1_native_1080p_sec = round(time.perf_counter() - t_m1_nat0, 4)
    finally:
        try:
            cli.shutdown()
        except Exception:
            pass
        if proc:
            proc.wait(timeout=15)

    print(
        f"  -> AgentRender M1 Full={m1_full_pipeline_sec}s (render={m1_render_only_sec}s) | "
        f"M2 ROI={m2_roi_sec}s (mode={r_m2.get('mode')}, area={r_m2.get('area_fraction')})",
        flush=True,
    )

    # 2. M0_GPU Zero-Cache Persistent Metal-GPU Session (`cycles_baseline` @ 1920x1080, 64 spp)
    m0_dir = os.path.join(OUT_ROOT, "m0_gpu")
    os.makedirs(m0_dir, exist_ok=True)
    m0_blend = os.path.join(m0_dir, "work_m0_1080p.blend")
    shutil.copy2(SRC_BLEND, m0_blend)

    print("[Test 2] Spawning zero-cache M0_GPU daemon for 1080p @ 64 spp...", flush=True)
    t_sp0 = time.perf_counter()
    cli0, proc0 = AgentRenderClient.connect_or_spawn(scene_path=m0_blend, port=9955, out_dir=m0_dir)
    m0_spawn_sec = round(time.perf_counter() - t_sp0, 4)
    try:
        t0 = time.perf_counter()
        cli0.render_explicit(
            "cycles_baseline", frame=1, w=W, h=H, samples=SPP, motion_blur=False, out="m0_gpu_full_1080p.png"
        )
        m0_gpu_full_sec = round(time.perf_counter() - t0, 4)

        t0 = time.perf_counter()
        dispatch_tool_call(cli0, "transform_object", edit_spec)
        cli0.render_explicit(
            "cycles_baseline", frame=1, w=W, h=H, samples=SPP, motion_blur=False, out="m0_gpu_edit_1080p.png"
        )
        m0_gpu_edit_sec = round(time.perf_counter() - t0, 4)
    finally:
        try:
            cli0.shutdown()
        except Exception:
            pass
        if proc0:
            proc0.wait(timeout=15)

    print(f"  -> M0_GPU Full={m0_gpu_full_sec}s | M0_GPU Edit={m0_gpu_edit_sec}s", flush=True)

    # 3. M0_CLI_Metal (Cold `blender -b` subprocess w/ Metal GPU)
    cli_m_dir = os.path.join(OUT_ROOT, "m0_cli_metal")
    os.makedirs(cli_m_dir, exist_ok=True)
    cli_m_blend = os.path.join(cli_m_dir, "work_cli_m.blend")
    shutil.copy2(SRC_BLEND, cli_m_blend)
    print("[Test 2] Running M0_CLI_Metal 1080p @ 64 spp...", flush=True)
    m0_cli_metal_full_sec = run_cli_single_1080p(
        cli_m_blend, os.path.join(cli_m_dir, "cli_metal_full.png"), bind_metal_gpu=True
    )
    m0_cli_metal_edit_sec = run_cli_single_1080p(
        cli_m_blend, os.path.join(cli_m_dir, "cli_metal_edit.png"), bind_metal_gpu=True, edit_cfg=edit_spec
    )
    print(f"  -> M0_CLI_Metal Full={m0_cli_metal_full_sec}s | Edit={m0_cli_metal_edit_sec}s", flush=True)

    # 4. M0_CLI (Default cold `blender -b` subprocess without GPU binding)
    cli_d_dir = os.path.join(OUT_ROOT, "m0_cli_default")
    os.makedirs(cli_d_dir, exist_ok=True)
    cli_d_blend = os.path.join(cli_d_dir, "work_cli_d.blend")
    shutil.copy2(SRC_BLEND, cli_d_blend)
    print("[Test 2] Running M0_CLI (Default) 1080p @ 64 spp...", flush=True)
    m0_cli_def_full_sec = run_cli_single_1080p(
        cli_d_blend, os.path.join(cli_d_dir, "cli_def_full.png"), bind_metal_gpu=False
    )
    m0_cli_def_edit_sec = run_cli_single_1080p(
        cli_d_blend, os.path.join(cli_d_dir, "cli_def_edit.png"), bind_metal_gpu=False, edit_cfg=edit_spec
    )
    print(f"  -> M0_CLI (Default) Full={m0_cli_def_full_sec}s | Edit={m0_cli_def_edit_sec}s", flush=True)

    # Quality Metrics
    p_m0_full = os.path.join(m0_dir, "m0_gpu_full_1080p.png")
    p_m0_edit = os.path.join(m0_dir, "m0_gpu_edit_1080p.png")
    p_m1_full = os.path.join(ar_dir, "m1_full_1080p.png")
    p_m2_roi = os.path.join(ar_dir, "m2_roi_1080p.png")
    p_m1_post = os.path.join(ar_dir, "m1_post_edit_full_1080p.png")
    p_m1_nat = os.path.join(ar_dir, "m1_post_edit_native1080p.png")

    q_m1_vs_m0 = compute_image_metrics(p_m0_full, p_m1_full)
    q_m1_vs_m0["local_ssim_8x8"] = compute_local_ssim_8x8(p_m0_full, p_m1_full)

    q_m2_vs_m0 = compute_image_metrics(p_m0_edit, p_m2_roi)
    q_m2_vs_m0["local_ssim_8x8"] = compute_local_ssim_8x8(p_m0_edit, p_m2_roi)
    q_m2_vs_m0.update(compute_box_psnr(p_m0_edit, p_m2_roi, r_m2["roi"]))

    q_m2_vs_m1_post = compute_image_metrics(p_m1_post, p_m2_roi)
    q_m2_vs_m1_post["local_ssim_8x8"] = compute_local_ssim_8x8(p_m1_post, p_m2_roi)

    q_m1_nat_vs_m0 = compute_image_metrics(p_m0_edit, p_m1_nat)
    q_m1_nat_vs_m0["local_ssim_8x8"] = compute_local_ssim_8x8(p_m0_edit, p_m1_nat)

    results = {
        "resolution": f"{W}x{H}",
        "samples": SPP,
        "timings_sec": {
            "m0_cli_default_full": m0_cli_def_full_sec,
            "m0_cli_default_edit": m0_cli_def_edit_sec,
            "m0_cli_metal_full": m0_cli_metal_full_sec,
            "m0_cli_metal_edit": m0_cli_metal_edit_sec,
            "m0_gpu_spawn": m0_spawn_sec,
            "m0_gpu_full": m0_gpu_full_sec,
            "m0_gpu_edit": m0_gpu_edit_sec,
            "agentrender_spawn": ar_spawn_sec,
            "agentrender_m1_full_incl_compaction": m1_full_pipeline_sec,
            "agentrender_m1_render_only": m1_render_only_sec,
            "agentrender_m1_warm_full": m1_warm_full_sec,
            "agentrender_m1_native_1080p_diag": m1_native_1080p_sec,
            "agentrender_m2_roi_edit": m2_roi_sec,
        },
        "m2_roi_metadata": {
            "mode": r_m2.get("mode"),
            "roi": r_m2.get("roi"),
            "area_fraction": r_m2.get("area_fraction"),
            "compaction": comp,
        },
        "speedups": {
            "m1_full_vs_m0_gpu": round(m0_gpu_full_sec / m1_full_pipeline_sec, 2),
            "m1_full_vs_m0_cli_metal": round(m0_cli_metal_full_sec / m1_full_pipeline_sec, 2),
            "m1_full_vs_m0_cli_default": round(m0_cli_def_full_sec / m1_full_pipeline_sec, 2),
            "m2_roi_vs_m0_gpu": round(m0_gpu_edit_sec / m2_roi_sec, 2),
            "m2_roi_vs_m0_cli_metal": round(m0_cli_metal_edit_sec / m2_roi_sec, 2),
            "m2_roi_vs_m0_cli_default": round(m0_cli_def_edit_sec / m2_roi_sec, 2),
            "m2_roi_vs_m1_warm_full": round(m1_warm_full_sec / m2_roi_sec, 2),
        },
        "quality": {
            "m1_full_vs_m0_gpu": q_m1_vs_m0,
            "m2_roi_vs_m0_gpu": q_m2_vs_m0,
            "m2_roi_vs_m1_full_seam_consistency": q_m2_vs_m1_post,
            "m1_native_1080p_vs_m0_gpu_diag": q_m1_nat_vs_m0,
        },
    }

    out_json = os.path.join(EVAL_DIR, "results_test2_1080p.json")
    with open(out_json, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[Test 2] Saved full results -> {out_json}", flush=True)
    print(json.dumps({"speedups": results["speedups"], "quality": results["quality"]}, indent=2))


if __name__ == "__main__":
    main()
