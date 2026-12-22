"""
AgentRender v5.4 — UE 5.9 ARM64 NEON + Dedicated Persistent Pool Video & 16-View Benchmark
==========================================================================================
Measures on Apple M5 Metal Hardware Ray-Traced Lumen (`r.RayTracing=1, r.Lumen.HardwareRayTracing=1`):
  1. 24-Frame 1080p Moving-Object HWRT Lumen Video:
     - `video_baseline` (matched Tier 0 persistent GPU)
     - `video_temporal_roi` PNG (NEON + Dedicated Pool + Ping-Pong RHI + 4-Worker Async PNG)
     - `video_temporal_roi` SHM (AI-Native Zero-Copy Shared Memory)
     - Per-frame PSNR / 11x11 SSIM vs baseline + visible-motion stale-reuse proof!
  2. Matched-Tier 16-View Multi-View (`16 x 480x270`, same pixels & Tier 0 ShowFlags):
     - Baseline 16 individual `ue_baseline` captures
     - Dedicated Ping-Pong `batch_multiview` PNG & SHM
"""
import json
import math
import os
import platform
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from agentrender import AgentRenderClient
from agentrender.metrics import compute_image_metrics

UE_PROJECT = os.environ.get(
    "AR_UE_PROJECT",
    os.path.join(os.path.dirname(ROOT), "RelicShrineUE", "RelicShrineUE.uproject"),
)
UE_MAP = "/Game/AgentRenderBench/UE_S3_OutdoorSunset"
TARGET = "AR_Target_Obelisk"
OUT_ROOT = os.path.join(ROOT, "benchmark_suite", "v5_ue5_audited_results")
os.makedirs(OUT_ROOT, exist_ok=True)


def main():
    print("================ [UE 5.9 v5.4 ARM64 NEON + Pool Video & 16-View Benchmark] ================", flush=True)
    cli, proc = AgentRenderClient.connect_or_spawn(
        UE_PROJECT,
        port=9934,
        out_dir=OUT_ROOT,
        ue_map=UE_MAP,
        ue_hwrt=True,
        startup_timeout=180.0,
    )
    print(f"  [UE_HWRT_Daemon] ping={cli.ping()}", flush=True)
    try:
        # Warmup
        cli.render_explicit("ue_baseline", w=1920, h=1080, out="v54_warm.png")

        # ------------------------------------------------------------------
        # 1. 24-Frame 1080p HWRT Lumen Moving-Object Video
        # ------------------------------------------------------------------
        n_frames = 24
        delta = [0.0, 4.5, 1.0]

        t0 = time.perf_counter()
        vb = cli._call({
            "op": "render_video", "mode": "video_baseline", "w": 1920, "h": 1080,
            "frame_start": 1, "frame_end": n_frames, "out_dir": "v54_vid_base",
            "obj": TARGET, "delta_per_frame": delta,
        })
        vb_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        assert vb["ok"], vb

        t0 = time.perf_counter()
        va_png = cli._call({
            "op": "render_video", "mode": "video_temporal_roi", "output_format": "png",
            "w": 1920, "h": 1080, "frame_start": 1, "frame_end": n_frames,
            "out_dir": "v54_vid_ar_png", "obj": TARGET, "delta_per_frame": delta,
        })
        va_png_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        assert va_png["ok"], va_png

        t0 = time.perf_counter()
        va_shm = cli._call({
            "op": "render_video", "mode": "video_temporal_roi", "output_format": "shm",
            "w": 1920, "h": 1080, "frame_start": 1, "frame_end": n_frames,
            "out_dir": "v54_vid_ar_shm", "obj": TARGET, "delta_per_frame": delta,
        })
        va_shm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        assert va_shm["ok"], va_shm

        # Audit quality across sampled frames (frames 6, 12, 18, 24)
        sample_idxs = [5, 11, 17, 23]
        psnrs, ssims, stale_psnrs = [], [], []
        f0_base = vb["frames"][0]
        for si in sample_idxs:
            q = compute_image_metrics(va_png["frames"][si], vb["frames"][si])
            qs = compute_image_metrics(f0_base, vb["frames"][si])
            psnrs.append(q["psnr_db"])
            ssims.append(q["ssim"])
            stale_psnrs.append(qs["psnr_db"])

        sp_png = round(vb_ms / va_png_ms, 2)
        sp_shm = round(vb_ms / va_shm_ms, 2)
        print(
            f"  [HWRT 24f 1080p Video] M0={vb_ms}ms ({vb['fps']} FPS) | "
            f"AR-PNG={va_png_ms}ms ({va_png['fps']} FPS, {sp_png}x) | "
            f"AR-SHM={va_shm_ms}ms ({va_shm['fps']} FPS, {sp_shm}x) | "
            f"Stale={round(sum(stale_psnrs)/len(stale_psnrs), 2)}dB -> "
            f"AR Mean={round(sum(psnrs)/len(psnrs), 2)}dB (Min={min(psnrs)}dB, SSIM={round(sum(ssims)/len(ssims), 4)})",
            flush=True,
        )

        # ------------------------------------------------------------------
        # 2. Matched-Tier 16-View Multi-View (16 x 480x270, Tier 0 ShowFlags)
        # ------------------------------------------------------------------
        views = []
        for i in range(16):
            ang = (2.0 * math.pi * i) / 16.0
            views.append({
                "location": [round(-520.0 + 180.0 * math.cos(ang), 2), round(180.0 * math.sin(ang), 2), 240.0],
                "look_at": [0.0, 0.0, 80.0],
            })
        t0 = time.perf_counter()
        for i, v in enumerate(views):
            dx, dy, dz = -v["location"][0], -v["location"][1], 80.0 - v["location"][2]
            yaw = math.degrees(math.atan2(dy, dx))
            pitch = math.degrees(math.atan2(dz, max(1e-6, math.hypot(dx, dy))))
            cli._call({"op": "set_camera", "location": v["location"], "rotation": [pitch, yaw, 0.0]})
            r = cli.render_explicit("ue_baseline", w=480, h=270, out=f"v54_mv_base_{i:02d}.png")
            assert r["ok"]
        mv_base_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Warm dedicated pool once
        cli._call({"op": "batch_multiview", "views": views, "cols": 4, "rows": 4, "tile_w": 480, "tile_h": 270, "tier": 0, "output_format": "png", "out": "v54_mv_warm.png"})

        t0 = time.perf_counter()
        mv_png = cli._call({"op": "batch_multiview", "views": views, "cols": 4, "rows": 4, "tile_w": 480, "tile_h": 270, "tier": 0, "output_format": "png", "out": "v54_mv_tier0_png.png"})
        mv_png_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        assert mv_png["ok"]

        t0 = time.perf_counter()
        mv_shm = cli._call({"op": "batch_multiview", "views": views, "cols": 4, "rows": 4, "tile_w": 480, "tile_h": 270, "tier": 0, "output_format": "shm", "out": "v54_mv_tier0_shm.png"})
        mv_shm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        assert mv_shm["ok"]

        print(
            f"  [HWRT 16-View Tier-0] M0={mv_base_ms}ms ({mv_base_ms/16:.1f}ms/v) | "
            f"AR-PNG={mv_png_ms}ms ({mv_png_ms/16:.1f}ms/v, {mv_base_ms/mv_png_ms:.2f}x) | "
            f"AR-SHM={mv_shm_ms}ms ({mv_shm_ms/16:.1f}ms/v, {mv_base_ms/mv_shm_ms:.2f}x)",
            flush=True,
        )

        manifest = {
            "version": "5.4.0",
            "platform": platform.platform(),
            "map": UE_MAP,
            "hwrt_video_24f_1080p": {
                "m0_persist_ms": vb_ms,
                "m0_fps": vb["fps"],
                "ar_png_ms": va_png_ms,
                "ar_png_fps": va_png["fps"],
                "speedup_png_vs_persist": sp_png,
                "ar_shm_ms": va_shm_ms,
                "ar_shm_fps": va_shm["fps"],
                "speedup_shm_vs_persist": sp_shm,
                "stale_mean_psnr_db": round(sum(stale_psnrs) / len(stale_psnrs), 2),
                "ar_mean_psnr_db": round(sum(psnrs) / len(psnrs), 2),
                "ar_min_psnr_db": min(psnrs),
                "ar_mean_ssim": round(sum(ssims) / len(ssims), 4),
            },
            "hwrt_multiview_16cam_tier0": {
                "m0_persist_ms": mv_base_ms,
                "ar_png_ms": mv_png_ms,
                "speedup_png_vs_persist": round(mv_base_ms / mv_png_ms, 2),
                "ar_shm_ms": mv_shm_ms,
                "speedup_shm_vs_persist": round(mv_base_ms / mv_shm_ms, 2),
                "ms_per_view_shm": round(mv_shm_ms / 16.0, 2),
            },
        }
        jpath = os.path.join(OUT_ROOT, "ue5_v54_extreme_results.json")
        with open(jpath, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"[DONE] Saved v5.4 Manifest -> {jpath}", flush=True)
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
