"""
AgentRender v5.2 — UE 5.9 Direction A + B + 48-Frame Realistic Video Benchmark
==============================================================================
Benchmarks three extreme AI-Native UE 5.9 workloads on `/Game/AgentRenderBench/UE_S5_PhotorealStudio`:
  A. High-Fidelity 8x Spatial-AA Cinematic HQ (`UE_M0_PersistGPU 8x` vs `AgentRender-UE5 8x Strict ROI`)
  B. AI-Native 16-Camera Batch Multi-View Rollout (`16x M0_PersistGPU` vs `batch_multiview` 4x4 1080p VLM Atlas)
  C. 48-Frame (2.0s @ 24fps) 1080p Realistic Studio Video (`M0_PersistGPU` vs `AgentRender-UE5` Async RHI TemporalROI)
     + Encodes side-by-side 1080p H.264 `.mp4` comparison video via `ffmpeg`!
"""
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from agentrender import AgentRenderClient
from agentrender.metrics import compute_image_metrics
from benchmark_suite.run_ue5_audited_benchmark import make_triptych

UE_PROJECT = os.environ.get(
    "AR_UE_PROJECT",
    os.path.join(os.path.dirname(ROOT), "RelicShrineUE", "RelicShrineUE.uproject"),
)
UE_MAP = "/Game/AgentRenderBench/UE_S5_PhotorealStudio"
TARGET = "AR_Target_HeroOrb"
OUT_ROOT = os.path.join(ROOT, "benchmark_suite", "v5_ue5_audited_results")
GAL_DIR = os.path.join(ROOT, "comparison_gallery")
os.makedirs(OUT_ROOT, exist_ok=True)
os.makedirs(GAL_DIR, exist_ok=True)


def build_side_by_side_mp4(m0_frames, ar_frames, out_mp4: str, m0_fps: float, ar_fps: float, speedup: float, mean_psnr: float, mean_ssim: float):
    """Creates a crisp 1920x600 24fps H.264 side-by-side split video comparing M0_PersistGPU vs AgentRender-UE5."""
    sbs_dir = os.path.join(OUT_ROOT, "_sbs_video_frames")
    os.makedirs(sbs_dir, exist_ok=True)
    for idx, (f_m0, f_ar) in enumerate(zip(m0_frames, ar_frames)):
        im_l = Image.open(f_m0).convert("RGB").resize((960, 540), Image.Resampling.LANCZOS)
        im_r = Image.open(f_ar).convert("RGB").resize((960, 540), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (1920, 600), (14, 18, 24))
        canvas.paste(im_l, (0, 60))
        canvas.paste(im_r, (960, 60))
        draw = ImageDraw.Draw(canvas)
        draw.line([(960, 60), (960, 600)], fill=(45, 212, 191), width=3)
        draw.text((24, 20), f"UE 5.9 M0_PersistGPU 1080p ({m0_fps:.1f} FPS | Frame {idx+1:02d}/48)", fill=(220, 228, 238))
        draw.text(
            (984, 20),
            f"AgentRender-UE5 Async RHI ({ar_fps:.1f} FPS, {speedup:.2f}x vs Persist) | PSNR {mean_psnr:.1f} dB | SSIM {mean_ssim:.4f}",
            fill=(52, 211, 153),
        )
        canvas.save(os.path.join(sbs_dir, f"sbs_{idx+1:04d}.png"))

    # Encode 1920x600 24fps H.264 .mp4 via Blender's built-in FFmpeg VSE (zero external ffmpeg dependency!)
    vse_py = os.path.join(OUT_ROOT, "_encode_sbs_vse.py")
    with open(vse_py, "w") as f:
        f.write(f"""
import bpy, os
sc = bpy.context.scene
sc.sequence_editor_create()
files = sorted(os.listdir({sbs_dir!r}))
strip = sc.sequence_editor.sequences.new_image("SBS", os.path.join({sbs_dir!r}, files[0]), 1, 1)
for fn in files[1:]:
    strip.elements.append(fn)
sc.frame_start = 1
sc.frame_end = len(files)
sc.render.resolution_x = 1920
sc.render.resolution_y = 600
sc.render.resolution_percentage = 100
sc.render.fps = 24
sc.render.image_settings.file_format = 'FFMPEG'
sc.render.ffmpeg.format = 'MPEG4'
sc.render.ffmpeg.codec = 'H264'
sc.render.ffmpeg.constant_rate_factor = 'HIGH'
sc.render.filepath = {out_mp4!r}
bpy.ops.render.render(animation=True)
""")
    subprocess.run(
        ["/Applications/Blender.app/Contents/MacOS/Blender", "-b", "--factory-startup", "--python", vse_py],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return os.path.getsize(out_mp4)


def main():
    print("================ [UE 5.9 Extreme A+B + 48f Photoreal Video Benchmark] ================", flush=True)
    t_boot0 = time.perf_counter()
    cli, proc = AgentRenderClient.connect_or_spawn(UE_PROJECT, port=9927, out_dir=OUT_ROOT, ue_map=UE_MAP)
    boot_ms = round((time.perf_counter() - t_boot0) * 1000.0, 2)
    ping = cli.ping()
    print(f"  [UE_Daemon] Booted in {boot_ms/1000:.2f}s | world={ping.get('world')} | actors={ping.get('objects')} | cpp_zerocopy={ping.get('cpp_zerocopy')}", flush=True)

    W, H = 1920, 1080
    try:
        # Warmup
        cli.render_explicit("ue_baseline", w=W, h=H, out="s5_warm.png")

        # =====================================================================
        # DIRECTION A: High-Fidelity 8x Spatial-AA Cinematic HQ (MRQ Equivalent)
        # =====================================================================
        t0 = time.perf_counter()
        r_hq_m0 = cli._call({"op": "render_cinematic_hq", "mode": "baseline", "spatial_samples": 8, "w": W, "h": H, "out": "s5_hq8x_m0.png"})
        hq_m0_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        assert r_hq_m0["ok"]

        # Seed strict base cache, then do 3 forward edits with 8x Spatial-AA Sub-Frustum ROI!
        cli.render_explicit("cycles_opt", quality_mode="strict", w=W, h=H, out="s5_hq8x_base.png")
        hq_roi_times = []
        last_hq_roi = None
        for step in range(3):
            cli.move(TARGET, dy=14.0, dz=5.0)
            t0 = time.perf_counter()
            last_hq_roi = cli._call({"op": "render_cinematic_hq", "mode": "roi", "spatial_samples": 8, "w": W, "h": H, "out": f"s5_hq8x_roi_{step}.png"})
            hq_roi_times.append(round((time.perf_counter() - t0) * 1000.0, 2))
            assert last_hq_roi["ok"]
        hq_roi_med = round(statistics.median(hq_roi_times), 2)
        r_hq_gt = cli.render_explicit("ue_baseline", w=W, h=H, out="s5_hq8x_gt_edited.png")
        hq_q = compute_image_metrics(last_hq_roi["path"], r_hq_gt["path"], roi=last_hq_roi.get("roi"), seam_width_px=16)
        hq_speedup = round(hq_m0_ms / max(1e-6, hq_roi_med), 2)
        print(
            f"  [Dir A: Cinematic 8x Spatial-AA HQ 1080p] M0_Persist_8x={hq_m0_ms} ms | AR_8x_StrictROI={hq_roi_med} ms "
            f"({hq_speedup}x vs Persist!) | PSNR={hq_q['psnr_db']} dB | 16px-Seam={hq_q['regions']['seam_band_16px']['psnr_db']} dB | SSIM={hq_q['ssim']}",
            flush=True,
        )

        # Generate S5 Photoreal Studio 1080p Triptych
        s5_trip = os.path.join(GAL_DIR, "v5_compare_UE_S5_PhotorealStudio_Cinematic8x.png")
        make_triptych(
            r_hq_gt["path"],
            last_hq_roi["path"],
            s5_trip,
            f"UE 5.9 PhotorealStudio M0_PersistGPU 8x HQ ({hq_m0_ms:.0f} ms)",
            f"AgentRender-UE5 8x Spatial-AA Sub-Frustum ROI ({hq_roi_med:.1f} ms, {hq_speedup:.2f}x vs Persist)",
            roi=last_hq_roi.get("roi"),
        )

        # =====================================================================
        # DIRECTION B: AI-Native 16-Camera Batch Multi-View Rollout (4x4 VLM Atlas)
        # =====================================================================
        views_16 = []
        for i in range(16):
            ang = math.radians(-36.0 + i * (72.0 / 15.0))
            rad = 520.0 + (i % 2) * 60.0
            vx = 220.0 - math.cos(ang) * rad
            vy = math.sin(ang) * rad
            vz = 155.0 + (i % 4) * 28.0
            views_16.append({"location": [vx, vy, vz], "look_at": [220.0, 0.0, 130.0]})

        # Baseline: 16 sequential M0_PersistGPU 1080p camera renders
        t_mv0 = time.perf_counter()
        for i, v in enumerate(views_16):
            cli.set_camera(location=v["location"], look_at=v["look_at"])
            cli.render_explicit("ue_baseline", w=W, h=H, out=f"s5_mv_m0_{i:02d}.png")
        mv_m0_ms = round((time.perf_counter() - t_mv0) * 1000.0, 2)

        # Accelerated: 1 single batch_multiview RPC -> 4x4 1080p VLM Contact Sheet Atlas via Async RHI!
        atlas_out = "v5_UE5_BatchMultiView_16Cam_4x4Atlas.png"
        t_mv1 = time.perf_counter()
        r_mv = cli._call({
            "op": "batch_multiview",
            "views": views_16,
            "cols": 4,
            "rows": 4,
            "tile_w": 480,
            "tile_h": 270,
            "tier": 2,
            "out": atlas_out,
        })
        mv_ar_ms = round((time.perf_counter() - t_mv1) * 1000.0, 2)
        assert r_mv["ok"]
        mv_speedup = round(mv_m0_ms / max(1e-6, mv_ar_ms), 2)
        atlas_gal = os.path.join(GAL_DIR, atlas_out)
        Image.open(r_mv["path"]).save(atlas_gal)
        print(
            f"  [Dir B: AI 16-View Batch Multi-View] 16x M0_Persist={mv_m0_ms} ms ({mv_m0_ms/16:.1f} ms/view) | "
            f"AR_BatchMultiView={mv_ar_ms} ms ({r_mv['ms_per_view']} ms/view, {r_mv['views_per_sec']} views/s, {mv_speedup}x vs Persist!)",
            flush=True,
        )

        # Restore hero camera for 48-frame realistic video
        cli.set_camera(location=[-380.0, -45.0, 175.0], look_at=[220.0, 0.0, 130.0])

        # =====================================================================
        # DIRECTION C: 48-Frame (2.0s @ 24fps) 1080p Realistic Studio Video + MP4
        # =====================================================================
        v_m0 = cli._call({
            "op": "render_video", "mode": "video_baseline", "w": W, "h": H,
            "frame_start": 1, "frame_end": 48, "obj": TARGET,
            "delta_per_frame": [0.0, 2.2, 0.8], "out_dir": "s5_vid48_m0",
        })
        v_ar = cli._call({
            "op": "render_video", "mode": "video_temporal_roi", "w": W, "h": H,
            "frame_start": 1, "frame_end": 48, "obj": TARGET,
            "delta_per_frame": [0.0, 2.2, 0.8], "out_dir": "s5_vid48_ar",
        })
        assert v_m0["ok"] and v_ar["ok"]
        v_psnrs, v_ssims = [], []
        for fa, fg in zip(v_ar["frames"], v_m0["frames"]):
            mq = compute_image_metrics(fa, fg)
            v_psnrs.append(mq["psnr_db"])
            v_ssims.append(mq["ssim"])
        vid_sp = round(v_m0["ms"] / max(1e-6, v_ar["ms"]), 2)

        mp4_path = os.path.join(GAL_DIR, "v5_UE5_Photoreal_SideBySide_1080p.mp4")
        mp4_bytes = build_side_by_side_mp4(
            v_m0["frames"], v_ar["frames"], mp4_path,
            v_m0["fps"], v_ar["fps"], vid_sp,
            statistics.mean(v_psnrs), statistics.mean(v_ssims),
        )
        print(
            f"  [Dir C: 48-Frame 1080p24 Realistic Video] M0_Persist={v_m0['ms']} ms ({v_m0['fps']} FPS) | "
            f"AR_AsyncRHI={v_ar['ms']} ms ({v_ar['fps']} FPS, {vid_sp}x vs Persist!) | "
            f"mean PSNR={statistics.mean(v_psnrs):.2f} dB, min PSNR={min(v_psnrs):.2f} dB, mean SSIM={statistics.mean(v_ssims):.4f} | "
            f"MP4={mp4_bytes/1024:.1f} KB",
            flush=True,
        )

        manifest = {
            "backend": "Unreal Engine 5.9 Native C++ RHI Async + Apple Metal 3.1",
            "platform": platform.platform(),
            "map": UE_MAP,
            "direction_a_cinematic_8x_hq": {
                "m0_persist_8x_ms": hq_m0_ms,
                "ar_strict_8x_roi_median_ms": hq_roi_med,
                "speedup_vs_persist": hq_speedup,
                "quality": hq_q,
                "triptych": os.path.relpath(s5_trip, ROOT),
            },
            "direction_b_batch_multiview_16cam": {
                "views": 16,
                "m0_persist_16x_ms": mv_m0_ms,
                "ar_batch_multiview_ms": mv_ar_ms,
                "ms_per_view": r_mv["ms_per_view"],
                "views_per_sec": r_mv["views_per_sec"],
                "speedup_vs_persist": mv_speedup,
                "atlas_png": os.path.relpath(atlas_gal, ROOT),
            },
            "direction_c_48f_photoreal_video": {
                "frames": 48,
                "m0_persist_total_ms": v_m0["ms"],
                "m0_persist_fps": v_m0["fps"],
                "ar_async_rhi_total_ms": v_ar["ms"],
                "ar_async_rhi_fps": v_ar["fps"],
                "ar_ms_per_frame": v_ar["ms_per_frame"],
                "speedup_vs_persist": vid_sp,
                "mean_psnr_db": round(statistics.mean(v_psnrs), 2),
                "min_psnr_db": round(min(v_psnrs), 2),
                "mean_ssim": round(statistics.mean(v_ssims), 4),
                "side_by_side_mp4": os.path.relpath(mp4_path, ROOT),
                "mp4_bytes": mp4_bytes,
            },
        }
        jpath = os.path.join(OUT_ROOT, "ue5_extreme_ab_results.json")
        with open(jpath, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"[DONE] Saved Extreme A+B+Video Manifest -> {jpath}", flush=True)
    finally:
        try:
            cli.shutdown()
        except Exception:
            pass
        if proc:
            try:
                proc.wait(timeout=15)
            except Exception:
                proc.kill()


if __name__ == "__main__":
    main()
