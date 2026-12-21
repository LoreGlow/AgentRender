"""
Test 3 & Test 4: Blind Zero-Cache 720p 12-Frame Video (`video_auto`) + Raw `.glb`/`.obj` Ingestion
==================================================================================================
Test 3A: 1280x720, 12 frames @ 24 spp on `unseen_cyber_temple.blend` (static cam + animated objects)
         M0_GPU (`video_baseline`) vs AgentRender (`render_video(mode="video_auto")`).
Test 3B: 1280x720, 12 frames @ 24 spp Moving-Camera orbit variant on `unseen_cyber_temple`
         to independently audit Metal Kernel 2 (`hybrid_3d_temporal_fusion`) via `mode="video_auto"`.
Test 4:  Zero-Config Non-Blend Ingestion on camera-less, light-less `unseen_shrine_raw.glb`
         (via `connect_or_spawn`) AND `unseen_shrine_raw.obj` (via `load_scene`).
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
from run_test1_11step_agent import compute_local_ssim_8x8

BLENDER_BIN = "/Applications/Blender.app/Contents/MacOS/Blender"
EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_BLEND = os.path.join(EVAL_DIR, "unseen_cyber_temple.blend")
RAW_GLB = os.path.join(EVAL_DIR, "unseen_shrine_raw.glb")
RAW_OBJ = os.path.join(EVAL_DIR, "unseen_shrine_raw.obj")
OUT_ROOT_T3 = os.path.join(EVAL_DIR, "outputs_test3_video")
OUT_ROOT_T4 = os.path.join(EVAL_DIR, "outputs_test4_raw")


def make_moving_cam_variant(dst_blend: str):
    """Create a 12-frame moving-camera orbit variant (no moving meshes) to test `video_hybrid_metal`."""
    script = os.path.join(OUT_ROOT_T3, "_make_moving_cam.py")
    with open(script, "w") as f:
        f.write(
            """import math, sys, bpy
from mathutils import Vector
dst = sys.argv[sys.argv.index("--") + 1]
scene = bpy.context.scene
for o in scene.objects:
    if o.type == 'MESH' and o.animation_data is not None:
        o.animation_data_clear()
cam = scene.camera
for f in range(1, 13):
    t = (f - 1) / 11.0
    ang = math.radians(-14.0 + 28.0 * t)
    rad = 7.2
    cam.location = (rad * math.sin(ang), -rad * math.cos(ang), 3.05 + 0.20 * math.sin(math.pi * t))
    d = (Vector((0.0, 0.2, 1.42)) - cam.location).normalized()
    cam.rotation_euler = d.to_track_quat('-Z', 'Y').to_euler()
    cam.keyframe_insert(data_path="location", frame=f)
    cam.keyframe_insert(data_path="rotation_euler", frame=f)
scene.frame_set(1)
bpy.ops.wm.save_as_mainfile(filepath=dst)
"""
        )
    subprocess.run(
        [BLENDER_BIN, "-b", SRC_BLEND, "-P", script, "--", dst_blend],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=True,
    )


def benchmark_video_pair(blend_path: str, tag: str, port_base: int):
    sub_root = os.path.join(OUT_ROOT_T3, tag)
    ar_dir = os.path.join(sub_root, "agentrender")
    m0_dir = os.path.join(sub_root, "m0_gpu")
    os.makedirs(ar_dir, exist_ok=True)
    os.makedirs(m0_dir, exist_ok=True)

    ar_blend = os.path.join(ar_dir, f"work_{tag}_ar.blend")
    m0_blend = os.path.join(m0_dir, f"work_{tag}_m0.blend")
    shutil.copy2(blend_path, ar_blend)
    shutil.copy2(blend_path, m0_blend)

    # 1. AgentRender Zero-Cache Video (`mode="video_auto"`, 1280x720, 12 frames, 24 spp)
    cli, proc = AgentRenderClient.connect_or_spawn(scene_path=ar_blend, port=port_base, out_dir=ar_dir)
    try:
        t0 = time.perf_counter()
        comp = dispatch_tool_call(cli, "compact_scene", {})
        ar_vid = dispatch_tool_call(
            cli,
            "render_video",
            {
                "mode": "video_auto",
                "frame_start": 1,
                "frame_end": 12,
                "w": 1280,
                "h": 720,
                "samples": 24,
                "fps": 24,
                "prefix": f"ar_{tag}",
            },
        )
        ar_sec = round(time.perf_counter() - t0, 4)
    finally:
        try:
            cli.shutdown()
        except Exception:
            pass
        if proc:
            proc.wait(timeout=15)

    # 2. M0_GPU Zero-Cache Baseline Video (`mode="video_baseline"`, 1280x720, 12 frames, 24 spp)
    cli0, proc0 = AgentRenderClient.connect_or_spawn(scene_path=m0_blend, port=port_base + 1, out_dir=m0_dir)
    try:
        t0 = time.perf_counter()
        m0_vid = cli0.render_video(
            "video_baseline",
            frame_start=1,
            frame_end=12,
            w=1280,
            h=720,
            samples=24,
            fps=24,
            prefix=f"m0_{tag}",
            motion_blur=False,
            mux_mp4=True,
        )
        m0_sec = round(time.perf_counter() - t0, 4)
    finally:
        try:
            cli0.shutdown()
        except Exception:
            pass
        if proc0:
            proc0.wait(timeout=15)

    mp4_path = ar_vid.get("mp4_path")
    mp4_exists = bool(mp4_path and os.path.exists(mp4_path))
    mp4_bytes = os.path.getsize(mp4_path) if mp4_exists else 0

    per_frame_metrics = []
    for f_idx, (p_m0, p_ar) in enumerate(zip(m0_vid["frame_paths"], ar_vid["frame_paths"]), start=1):
        m = compute_image_metrics(p_m0, p_ar)
        m["local_ssim_8x8"] = compute_local_ssim_8x8(p_m0, p_ar)
        m["frame"] = f_idx
        per_frame_metrics.append(m)

    psnrs = [m["psnr_db"] for m in per_frame_metrics]
    ssims = [m["ssim"] for m in per_frame_metrics]
    lssims = [m["local_ssim_8x8"] for m in per_frame_metrics]

    return {
        "tag": tag,
        "auto_selected_mode": ar_vid.get("mode"),
        "compaction": comp,
        "m0_gpu_sec": m0_sec,
        "agentrender_video_auto_sec": ar_sec,
        "speedup_vs_m0_gpu": round(m0_sec / ar_sec, 2),
        "mp4_path": mp4_path,
        "mp4_exists": mp4_exists,
        "mp4_bytes": mp4_bytes,
        "mean_roi_area_frac": ar_vid.get("mean_roi_area_frac"),
        "mean_psnr_db": round(sum(psnrs) / len(psnrs), 2),
        "min_psnr_db": round(min(psnrs), 2),
        "max_psnr_db": round(max(psnrs), 2),
        "mean_ssim": round(sum(ssims) / len(ssims), 4),
        "mean_local_ssim_8x8": round(sum(lssims) / len(lssims), 4),
        "per_frame_metrics": per_frame_metrics,
    }


def run_test4_raw_ingestion():
    if os.path.exists(OUT_ROOT_T4):
        shutil.rmtree(OUT_ROOT_T4)
    os.makedirs(OUT_ROOT_T4, exist_ok=True)

    # 1. Cold-spawn directly onto raw camera-less, light-less `.glb`
    t_sp0 = time.perf_counter()
    cli, proc = AgentRenderClient.connect_or_spawn(
        scene_path=RAW_GLB, port=9962, out_dir=OUT_ROOT_T4
    )
    glb_spawn_load_sec = round(time.perf_counter() - t_sp0, 4)

    try:
        glb_insp = dispatch_tool_call(cli, "inspect_scene", {"max_objects": 100})
        t_r0 = time.perf_counter()
        glb_r540 = dispatch_tool_call(
            cli,
            "render_auto",
            {"intent": "final_render", "w": 960, "h": 540, "samples": 16, "out": "raw_glb_540p.png"},
        )
        glb_540p_sec = round(time.perf_counter() - t_r0, 4)

        t_hd0 = time.perf_counter()
        glb_r1080 = dispatch_tool_call(
            cli,
            "render_hd_still",
            {"w": 1920, "h": 1080, "samples": 32, "use_roi_if_valid": False, "out": "raw_glb_1080p.png"},
        )
        glb_1080p_sec = round(time.perf_counter() - t_hd0, 4)

        # 2. Hot-load raw camera-less, light-less `.obj` into active daemon via `load_scene`
        t_obj_load0 = time.perf_counter()
        obj_load_resp = dispatch_tool_call(
            cli, "load_scene", {"path": RAW_OBJ, "auto_compact": True, "auto_frame_camera": True}
        )
        obj_load_sec = round(time.perf_counter() - t_obj_load0, 4)
        obj_insp = dispatch_tool_call(cli, "inspect_scene", {"max_objects": 100})

        t_obj_r0 = time.perf_counter()
        obj_r540 = dispatch_tool_call(
            cli,
            "render_auto",
            {"intent": "final_render", "w": 960, "h": 540, "samples": 16, "out": "raw_obj_540p.png"},
        )
        obj_540p_sec = round(time.perf_counter() - t_obj_r0, 4)
    finally:
        try:
            cli.shutdown()
        except Exception:
            pass
        if proc:
            proc.wait(timeout=15)

    def image_sanity(path):
        arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
        return {
            "path": path,
            "res": f"{arr.shape[1]}x{arr.shape[0]}",
            "bytes": os.path.getsize(path),
            "mean_rgb": round(float(arr.mean()), 2),
            "std_rgb": round(float(arr.std()), 2),
            "non_black_frac": round(float((arr.max(axis=2) > 8.0).mean()), 4),
        }

    return {
        "raw_glb_connect_or_spawn": {
            "spawn_and_auto_ingest_sec": glb_spawn_load_sec,
            "auto_camera": glb_insp.get("camera"),
            "auto_lights": glb_insp.get("lights"),
            "compacted_total_objects": glb_insp.get("total_objects"),
            "metal_native": glb_insp.get("metal_native"),
            "render_540p_16spp_sec": glb_540p_sec,
            "render_1080p_32spp_sec": glb_1080p_sec,
            "image_540p_stats": image_sanity(glb_r540["path"]),
            "image_1080p_stats": image_sanity(glb_r1080["path"]),
        },
        "raw_obj_hot_load": {
            "hot_load_and_compact_sec": obj_load_sec,
            "load_response": obj_load_resp,
            "auto_camera": obj_insp.get("camera"),
            "auto_lights": obj_insp.get("lights"),
            "render_540p_16spp_sec": obj_540p_sec,
            "image_540p_stats": image_sanity(obj_r540["path"]),
        },
    }


def main():
    if os.path.exists(OUT_ROOT_T3):
        shutil.rmtree(OUT_ROOT_T3)
    os.makedirs(OUT_ROOT_T3, exist_ok=True)

    print("[Test 3A] Running 720p 12-frame Video `video_auto` @ 24 spp (Static-Cam + Animated Objects)...", flush=True)
    res_3a = benchmark_video_pair(SRC_BLEND, "static_cam_anim_objs", port_base=9956)
    print(
        f"  -> 3A mode={res_3a['auto_selected_mode']} | M0_GPU={res_3a['m0_gpu_sec']}s vs "
        f"AR={res_3a['agentrender_video_auto_sec']}s ({res_3a['speedup_vs_m0_gpu']}x) | "
        f"PSNR={res_3a['mean_psnr_db']} dB, SSIM={res_3a['mean_ssim']}",
        flush=True,
    )

    print("[Test 3B] Building & running 720p 12-frame Moving-Camera Orbit variant (`video_auto`)...", flush=True)
    mov_blend = os.path.join(OUT_ROOT_T3, "unseen_cyber_temple_moving_cam.blend")
    make_moving_cam_variant(mov_blend)
    res_3b = benchmark_video_pair(mov_blend, "moving_cam_orbit", port_base=9958)
    print(
        f"  -> 3B mode={res_3b['auto_selected_mode']} | M0_GPU={res_3b['m0_gpu_sec']}s vs "
        f"AR={res_3b['agentrender_video_auto_sec']}s ({res_3b['speedup_vs_m0_gpu']}x) | "
        f"PSNR={res_3b['mean_psnr_db']} dB, SSIM={res_3b['mean_ssim']}",
        flush=True,
    )

    print("[Test 4] Running zero-config raw `.glb` and `.obj` ingestion & rendering...", flush=True)
    res_4 = run_test4_raw_ingestion()
    print(
        f"  -> Raw GLB spawn+ingest={res_4['raw_glb_connect_or_spawn']['spawn_and_auto_ingest_sec']}s, "
        f"540p={res_4['raw_glb_connect_or_spawn']['render_540p_16spp_sec']}s, "
        f"1080p={res_4['raw_glb_connect_or_spawn']['render_1080p_32spp_sec']}s | "
        f"Raw OBJ hot-load={res_4['raw_obj_hot_load']['hot_load_and_compact_sec']}s, "
        f"540p={res_4['raw_obj_hot_load']['render_540p_16spp_sec']}s",
        flush=True,
    )

    out_json = os.path.join(EVAL_DIR, "results_test3_and_test4.json")
    with open(out_json, "w") as f:
        json.dump({"test3_video": {"test3a_primary": res_3a, "test3b_moving_cam": res_3b}, "test4_raw_ingestion": res_4}, f, indent=2)
    print(f"[Test 3 & 4] Saved full results -> {out_json}", flush=True)


if __name__ == "__main__":
    main()
