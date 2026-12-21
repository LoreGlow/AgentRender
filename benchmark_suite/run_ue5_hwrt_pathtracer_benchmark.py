"""
AgentRender v5.3 — UE 5.9 Apple M5 Hardware Ray-Tracing Lumen (1080p + 4K UHD) Benchmark
========================================================================================
Tests near-lossless (`Strict`) acceleration under UE 5.9 Metal Hardware Ray Tracing
(`r.RayTracing=1, r.Lumen.HardwareRayTracing=1`) using:
  - Dedicated Persistent `USceneCaptureComponent2D` ROI Pool (zero FSceneViewState churn)
  - Disjoint Multi-ROI Asymmetric Sub-Frustum + C++ Zero-Copy Readback
  - Both `png` (human file) and `shm` (AI-Native zero-copy POSIX Shared Memory) modes
With full visible-edit proof (`changed_pixels_gt20`, `stale_reuse_psnr_db`) and triptychs.
"""
import json
import os
import platform
import statistics
import sys
import time
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from agentrender import AgentRenderClient, RenderIntent
from agentrender.metrics import compute_image_metrics
from benchmark_suite.run_ue5_audited_benchmark import make_triptych

UE_PROJECT = os.environ.get(
    "AR_UE_PROJECT",
    os.path.join(os.path.dirname(ROOT), "RelicShrineUE", "RelicShrineUE.uproject"),
)
UE_MAP = "/Game/AgentRenderBench/UE_S3_OutdoorSunset"
TARGET = "AR_Target_Obelisk"
OUT_ROOT = os.path.join(ROOT, "benchmark_suite", "v5_ue5_audited_results")
GAL_DIR = os.path.join(ROOT, "comparison_gallery")
os.makedirs(OUT_ROOT, exist_ok=True)
os.makedirs(GAL_DIR, exist_ok=True)


def _rgb_diff_stats(path_a: str, path_b: str):
    a = np.asarray(Image.open(path_a).convert("RGB"), dtype=np.int16)
    b = np.asarray(Image.open(path_b).convert("RGB"), dtype=np.int16)
    d = np.abs(a - b)
    return int(d.max()), int((d.max(axis=2) > 20).sum())


def main():
    print("================ [UE 5.9 Apple M5 HWRT Lumen Pool Benchmark (1080p + 4K)] ================", flush=True)
    t_boot0 = time.perf_counter()
    cli, proc = AgentRenderClient.connect_or_spawn(
        UE_PROJECT,
        port=9931,
        out_dir=OUT_ROOT,
        ue_map=UE_MAP,
        ue_hwrt=True,
        startup_timeout=180.0,
    )
    boot_ms = round((time.perf_counter() - t_boot0) * 1000.0, 2)
    print(f"  [UE_HWRT_Daemon] Booted in {boot_ms/1000:.2f}s | ping={cli.ping()}", flush=True)

    W, H = 1920, 1080
    W4, H4 = 3840, 2160
    try:
        # ------------------------------------------------------------------
        # 1. HWRT Lumen 1080p Visible-Edit Strict ROI (PNG + SHM)
        # ------------------------------------------------------------------
        r_before = cli.render_explicit("ue_baseline", w=W, h=H, out="hwrt_s3_before.png")
        m0_1080 = []
        for r in range(3):
            t0 = time.perf_counter()
            cli.render_explicit("ue_baseline", w=W, h=H, out=f"hwrt_s3_m0_{r}.png")
            m0_1080.append(round((time.perf_counter() - t0) * 1000.0, 2))
        m0_1080_med = round(statistics.median(m0_1080), 2)

        cli.render_explicit("cycles_opt", quality_mode="strict", w=W, h=H, out="hwrt_s3_base.png")
        ar_1080_png = []
        ar_1080_shm = []
        last_ar = None
        for step in range(4):
            cli.move(TARGET, dy=16.0, dz=4.0)
            t0 = time.perf_counter()
            r_shm = cli._call({
                "op": "render", "mode": "cycles_roi", "quality_mode": "strict",
                "output_format": "shm", "w": W, "h": H, "out": f"hwrt_s3_roi_shm_{step}.png",
            })
            ar_1080_shm.append(round((time.perf_counter() - t0) * 1000.0, 2))
            assert r_shm["ok"]

            cli.move(TARGET, dy=4.0, dz=1.0)
            t0 = time.perf_counter()
            last_ar = cli.render_auto(RenderIntent.LOCAL_EDIT, quality_mode="strict", w=W, h=H, out=f"hwrt_s3_roi_{step}.png")
            ar_1080_png.append(round((time.perf_counter() - t0) * 1000.0, 2))
            assert last_ar["ok"]

        ar_1080_png_med = round(statistics.median(ar_1080_png[1:]), 2)
        ar_1080_shm_med = round(statistics.median(ar_1080_shm[1:]), 2)
        r_after = cli.render_explicit("ue_baseline", w=W, h=H, out="hwrt_s3_after_gt.png")
        _, ch_px = _rgb_diff_stats(r_before["path"], r_after["path"])
        stale_q = compute_image_metrics(r_before["path"], r_after["path"])
        ar_q = compute_image_metrics(last_ar["path"], r_after["path"], roi=last_ar.get("roi"), seam_width_px=16)
        print(
            f"  [HWRT Lumen 1080p] M0={m0_1080_med}ms | PNG={ar_1080_png_med}ms ({m0_1080_med/ar_1080_png_med:.2f}x) | "
            f"SHM={ar_1080_shm_med}ms ({m0_1080_med/ar_1080_shm_med:.2f}x) | sub={last_ar.get('sub_rt_res')} | "
            f"Visible={ch_px}px (stale={stale_q['psnr_db']}dB vs AR={ar_q['psnr_db']}dB, SSIM={ar_q['ssim']})",
            flush=True,
        )

        # ------------------------------------------------------------------
        # 2. HWRT Lumen 4K UHD (3840x2160) Visible-Edit Strict ROI (PNG + SHM)
        # ------------------------------------------------------------------
        m0_4k = []
        for r in range(2):
            t0 = time.perf_counter()
            cli.render_explicit("ue_baseline", w=W4, h=H4, out=f"hwrt_s3_4k_m0_{r}.png")
            m0_4k.append(round((time.perf_counter() - t0) * 1000.0, 2))
        m0_4k_med = round(statistics.median(m0_4k), 2)

        cli.render_explicit("cycles_opt", quality_mode="strict", w=W4, h=H4, out="hwrt_s3_4k_base.png")
        ar_4k_png = []
        ar_4k_shm = []
        last_4k = None
        for step in range(4):
            cli.move(TARGET, dy=8.0, dz=2.0)
            t0 = time.perf_counter()
            r_shm4 = cli._call({
                "op": "render", "mode": "cycles_roi", "quality_mode": "strict",
                "output_format": "shm", "w": W4, "h": H4, "out": f"hwrt_s3_4k_shm_{step}.png",
            })
            ar_4k_shm.append(round((time.perf_counter() - t0) * 1000.0, 2))
            assert r_shm4["ok"]

            cli.move(TARGET, dy=4.0, dz=1.0)
            t0 = time.perf_counter()
            last_4k = cli.render_auto(RenderIntent.LOCAL_EDIT, quality_mode="strict", w=W4, h=H4, out=f"hwrt_s3_4k_roi_{step}.png")
            ar_4k_png.append(round((time.perf_counter() - t0) * 1000.0, 2))
            assert last_4k["ok"]

        ar_4k_png_med = round(statistics.median(ar_4k_png[1:]), 2)
        ar_4k_shm_med = round(statistics.median(ar_4k_shm[1:]), 2)
        r_after4 = cli.render_explicit("ue_baseline", w=W4, h=H4, out="hwrt_s3_4k_gt.png")
        q_4k = compute_image_metrics(last_4k["path"], r_after4["path"], roi=last_4k.get("roi"), seam_width_px=16)
        print(
            f"  [HWRT Lumen 4K UHD] M0={m0_4k_med}ms | PNG={ar_4k_png_med}ms ({m0_4k_med/ar_4k_png_med:.2f}x, runs={ar_4k_png}) | "
            f"SHM={ar_4k_shm_med}ms ({m0_4k_med/ar_4k_shm_med:.2f}x, runs={ar_4k_shm}) | sub={last_4k.get('sub_rt_res')} | "
            f"PSNR={q_4k['psnr_db']}dB, SSIM={q_4k['ssim']}",
            flush=True,
        )

        trip = os.path.join(GAL_DIR, "v5_compare_UE_S3_HWRT_Lumen_1080p.png")
        make_triptych(
            r_after["path"], last_ar["path"], trip,
            f"UE 5.9 HWRT Lumen M0_PersistGPU ({m0_1080_med:.1f} ms)",
            f"AgentRender-UE5 HWRT Pool-ROI ({ar_1080_png_med:.1f} ms PNG / {ar_1080_shm_med:.1f} ms SHM)",
            roi=last_ar.get("roi"),
        )
        trip4 = os.path.join(GAL_DIR, "v5_compare_UE_S3_HWRT_Lumen_4K.png")
        make_triptych(
            r_after4["path"], last_4k["path"], trip4,
            f"UE 5.9 4K HWRT Lumen M0_PersistGPU ({m0_4k_med:.1f} ms)",
            f"AgentRender-UE5 4K HWRT Pool-ROI ({ar_4k_png_med:.1f} ms PNG / {ar_4k_shm_med:.1f} ms SHM)",
            roi=last_4k.get("roi"),
        )

        manifest = {
            "platform": platform.platform(),
            "map": UE_MAP,
            "hwrt_lumen_1080p": {
                "m0_persist_ms": m0_1080_med,
                "ar_strict_roi_png_ms": ar_1080_png_med,
                "ar_strict_roi_shm_ms": ar_1080_shm_med,
                "speedup_png_vs_persist": round(m0_1080_med / ar_1080_png_med, 2),
                "speedup_shm_vs_persist": round(m0_1080_med / ar_1080_shm_med, 2),
                "png_runs_ms": ar_1080_png,
                "shm_runs_ms": ar_1080_shm,
                "visible_changed_px": ch_px,
                "stale_reuse_psnr_db": stale_q["psnr_db"],
                "ar_psnr_db": ar_q["psnr_db"],
                "ar_ssim": ar_q["ssim"],
                "sub_rt_res": last_ar.get("sub_rt_res"),
            },
            "hwrt_lumen_4k": {
                "m0_persist_ms": m0_4k_med,
                "ar_strict_roi_png_ms": ar_4k_png_med,
                "ar_strict_roi_shm_ms": ar_4k_shm_med,
                "speedup_png_vs_persist": round(m0_4k_med / ar_4k_png_med, 2),
                "speedup_shm_vs_persist": round(m0_4k_med / ar_4k_shm_med, 2),
                "png_runs_ms": ar_4k_png,
                "shm_runs_ms": ar_4k_shm,
                "ar_psnr_db": q_4k["psnr_db"],
                "ar_ssim": q_4k["ssim"],
                "sub_rt_res": last_4k.get("sub_rt_res"),
            },
        }
        jpath = os.path.join(OUT_ROOT, "ue5_hwrt_pathtracer_results.json")
        with open(jpath, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"[DONE] Saved HWRT Pool Manifest -> {jpath}", flush=True)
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
