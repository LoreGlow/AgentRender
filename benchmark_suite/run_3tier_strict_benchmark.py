#!/usr/bin/env python3
"""
AgentRender Unified 3-Mode Quality-Stratified Benchmark (Blender 4.5 + UE 5.9)
==============================================================================
Independently benchmarks ALL THREE quality modes across real scenes, enforcing
UN-DILUTED `Changed-Region` (`|GT_after - Before| > 5/255`) and `max_abs_err` gates:

  Mode 1 (`strict_1px`):    max_abs_err <= 1/255 across EVERY pixel of the entire image.
  Mode 2 (`near_lossless`): Changed-Only PSNR >= 35 dB, SSIM >= 0.985, MAE <= 2.5 & Full >= 42 dB.
  Mode 3 (`fast_ai`):       Changed-Only PSNR >= 25 dB (or Full >= 30 dB, SSIM >= 0.92).
"""
import json
import os
import statistics
import subprocess
import sys
import time

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from agentrender import AgentRenderClient, RenderIntent
from agentrender.metrics import compute_image_metrics
from agentrender.platform_utils import resolve_blender_bin


def _fmt(v, suffix=""):
    return "—" if v is None else f"{v}{suffix}"


def run_blender_3modes(out_dir: str, rows: list):
    blender_bin = resolve_blender_bin()
    scenes = [
        ("Classroom", os.path.join(ROOT, "benchmark_suite", "aaa_scenes", "classroom", "classroom.blend"), "blackboardLamp", 0.10, 0.05, 0.02),
        ("BMW27", os.path.join(ROOT, "benchmark_suite", "aaa_scenes", "bmw27", "bmw27", "bmw27_gpu.blend"), "plate", 0.05, 0.04, 0.02),
    ]
    for idx, (sname, spath, target, dx, dy, dz) in enumerate(scenes):
        cli, proc = AgentRenderClient.connect_or_spawn(spath, port=9970 + idx, out_dir=out_dir, auto_compact=False)
        try:
            # Warmup at full 1920x1080 deterministic_1px=True (flush + cache persistent STATIC_BVH matching Cold CLI!)
            cli.render_explicit("cycles_persist_baseline", w=256, h=144, samples=1, use_adaptive_sampling=False, deterministic_1px=True, out=f"bl_{sname}_w0.png")
            cli.render_explicit("cycles_persist_baseline", w=1920, h=1080, samples=1, use_adaptive_sampling=False, deterministic_1px=True, out=f"bl_{sname}_w.png")
            # Matched Persistent GPU M0 Baseline (1080p 64spp, deterministic fixed-spp for Mode 1 parity)
            t0 = time.perf_counter()
            r_m0_det = cli.render_explicit(
                "cycles_persist_baseline", w=1920, h=1080, samples=64,
                use_adaptive_sampling=False, deterministic_1px=True, out=f"bl_{sname}_m0_det.png",
            )
            m0_det_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            # --------------------------------------------------------------
            # MODE 1: strict_1px (Cold CLI -> Persistent GPU, IDENTICAL deterministic fixed-spp, <=1px!)
            # --------------------------------------------------------------
            t0 = time.perf_counter()
            r_m1 = cli.render_auto(RenderIntent.FINAL_RENDER, quality_mode="strict_1px", w=1920, h=1080, samples=64, out=f"bl_{sname}_m1.png")
            m1_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            t0 = time.perf_counter()
            cli.render_auto(RenderIntent.FINAL_RENDER, quality_mode="strict_1px", output_format="shm", w=1920, h=1080, samples=64, out=f"bl_{sname}_m1_shm.png")
            m1_shm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            # Time Cold CLI with 100% IDENTICAL deterministic fixed-spp Cycles settings
            cold_p = os.path.join(out_dir, f"bl_{sname}_cold.png")
            t0 = time.perf_counter()
            subprocess.run([
                blender_bin, "-b", spath, "--python-expr",
                f"import bpy\ns=bpy.context.scene; s.render.engine='CYCLES'; s.cycles.device='GPU'\n"
                f"prefs=bpy.context.preferences.addons['cycles'].preferences\n"
                f"for dt in ('METAL','OPTIX','CUDA','HIP','ONEAPI'):\n"
                f"    try:\n"
                f"        prefs.compute_device_type=dt; prefs.get_devices()\n"
                f"        if any(d.type==dt for d in prefs.devices):\n"
                f"            [setattr(d,'use',d.type==dt) for d in prefs.devices]\n"
                f"            if dt=='METAL' and hasattr(prefs,'metalrt'): prefs.metalrt='OFF'\n"
                f"            break\n"
                f"    except Exception: pass\n"
                f"s.cycles.samples=64; s.cycles.use_adaptive_sampling=False; s.cycles.use_animated_seed=False; s.cycles.seed=0\n"
                f"s.cycles.use_auto_tile=False; s.cycles.debug_bvh_type='STATIC_BVH'; s.render.dither_intensity=0.0\n"
                f"s.render.resolution_x=1920; s.render.resolution_y=1080; s.render.resolution_percentage=100\n"
                f"s.render.filepath={cold_p!r}; bpy.ops.render.render(write_still=True)\n"
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            cold_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            q_m1 = compute_image_metrics(r_m1["path"], r_m0_det["path"])
            q_m1_cold = compute_image_metrics(r_m1["path"], cold_p)
            q_stock_self = compute_image_metrics(r_m0_det["path"], cold_p)
            worst_m1_err = max(q_m1["max_abs_err"], q_m1_cold["max_abs_err"])
            worst_m1_tier = q_m1["quality_tier"] if q_m1["max_abs_err"] >= q_m1_cold["max_abs_err"] else q_m1_cold["quality_tier"]
            rows.append({
                "mode": "Mode1_Strict1px",
                "engine": "Blender_4.5",
                "scene": f"{sname} (Cold->Persist Full PNG/SHM)",
                "baseline_ms": cold_ms,
                "ar_ms": m1_ms,
                "ar_shm_ms": m1_shm_ms,
                "speedup": round(cold_ms / m1_ms, 2),
                "shm_speedup": round(cold_ms / m1_shm_ms, 2),
                "max_err": worst_m1_err,
                "max_err_persist": q_m1["max_abs_err"],
                "max_err_cold": q_m1_cold["max_abs_err"],
                "stock_self_err": q_stock_self["max_abs_err"],
                "full_psnr": min(q_m1["psnr_db"], q_m1_cold["psnr_db"]),
                "full_ssim": min(q_m1["ssim"], q_m1_cold["ssim"]),
                "chg_psnr": None,
                "chg_ssim": None,
                "chg_mae": None,
                "verified_tier": worst_m1_tier,
            })
            print(f"[M1 strict_1px    | Blender {sname:9s}] Cold={cold_ms:.0f}ms -> PNG={m1_ms:.0f}ms ({cold_ms/m1_ms:.2f}x) | SHM={m1_shm_ms:.0f}ms ({cold_ms/m1_shm_ms:.2f}x) | max_err(persist={q_m1['max_abs_err']}, cold={q_m1_cold['max_abs_err']}, stock_self={q_stock_self['max_abs_err']}) | Tier={worst_m1_tier}", flush=True)

            # Standard MetalRT=AUTO Persistent GPU M0 Baseline for Mode 2 & Mode 3 (flush STATIC_BVH, then warm persistent MetalRT!)
            cli.render_explicit("cycles_persist_baseline", w=256, h=144, samples=1, deterministic_1px=False, out=f"bl_{sname}_w2_flush.png")
            cli.render_explicit("cycles_persist_baseline", w=960, h=540, samples=8, deterministic_1px=False, out=f"bl_{sname}_w2.png")
            t0 = time.perf_counter()
            r_m0 = cli.render_explicit("cycles_persist_baseline", w=1920, h=1080, samples=64, use_adaptive_sampling=True, deterministic_1px=False, out=f"bl_{sname}_m0.png")
            m0_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            # --------------------------------------------------------------
            # MODE 2: near_lossless (Local Edit Strict ROI — Warmup + Median-of-3 parity for PNG & SHM!)
            # --------------------------------------------------------------
            r_b2 = cli.render_auto(RenderIntent.FINAL_RENDER, quality_mode="near_lossless", w=1920, h=1080, samples=64, out=f"bl_{sname}_m2_base.png")
            for sw in (1.0, -1.0):
                cli.move(target, dx=dx * sw, dy=dy * sw, dz=dz * sw)
                cli.render_auto(RenderIntent.LOCAL_EDIT, quality_mode="near_lossless", output_format="shm", w=1920, h=1080, samples=64, out=f"bl_{sname}_m2_w.png")
            r_b2 = cli.render_auto(RenderIntent.FINAL_RENDER, quality_mode="near_lossless", w=1920, h=1080, samples=64, out=f"bl_{sname}_m2_base.png")
            m2_png_ts, m2_shm_ts = [], []
            for si in range(3):
                sign = 1.0 if si % 2 == 0 else -1.0
                cli.move(target, dx=dx * sign, dy=dy * sign, dz=dz * sign)
                t0 = time.perf_counter()
                r_tmp = cli.render_auto(RenderIntent.LOCAL_EDIT, quality_mode="near_lossless", w=1920, h=1080, samples=64, out=f"bl_{sname}_m2_ar_{si}.png")
                m2_png_ts.append((time.perf_counter() - t0) * 1000.0)
                if si == 0:
                    r_m2 = r_tmp
            m2_ms = round(statistics.median(m2_png_ts), 2)
            for si in range(3):
                sign = -1.0 if si % 2 == 0 else 1.0
                cli.move(target, dx=dx * sign, dy=dy * sign, dz=dz * sign)
                t0 = time.perf_counter()
                cli.render_auto(RenderIntent.LOCAL_EDIT, quality_mode="near_lossless", output_format="shm", w=1920, h=1080, samples=64, out=f"bl_{sname}_m2_shm_{si}.png")
                m2_shm_ts.append((time.perf_counter() - t0) * 1000.0)
            m2_shm_ms = round(statistics.median(m2_shm_ts), 2)
            # Ensure target is at (+dx,+dy,+dz) matching r_m2 (si=0) for exact GT comparison!
            cli.move(target, dx=dx, dy=dy, dz=dz)
            r_gt2 = cli.render_explicit("cycles_persist_baseline", w=1920, h=1080, samples=64, out=f"bl_{sname}_m2_gt.png")
            q_m2 = compute_image_metrics(r_m2["path"], r_gt2["path"], roi=r_m2.get("roi"), seam_width_px=16, before_path=r_b2["path"])
            chg2 = q_m2.get("changed_region") or {}
            rows.append({
                "mode": "Mode2_NearLossless",
                "engine": "Blender_4.5",
                "scene": f"{sname} (Tight BVH ROI PNG/SHM)",
                "baseline_ms": m0_ms,
                "ar_ms": m2_ms,
                "ar_shm_ms": m2_shm_ms,
                "speedup": round(m0_ms / m2_ms, 2),
                "shm_speedup": round(m0_ms / m2_shm_ms, 2),
                "max_err": q_m2["max_abs_err"],
                "full_psnr": q_m2["psnr_db"],
                "full_ssim": q_m2["ssim"],
                "chg_psnr": chg2.get("psnr_db"),
                "chg_ssim": chg2.get("ssim"),
                "chg_mae": chg2.get("mae"),
                "verified_tier": q_m2["quality_tier"],
            })
            print(f"[M2 near_lossless | Blender {sname:9s}] M0={m0_ms:.0f}ms -> PNG={m2_ms:.0f}ms ({m0_ms/m2_ms:.2f}x) | SHM={m2_shm_ms:.0f}ms ({m0_ms/m2_shm_ms:.2f}x) | Full={q_m2['psnr_db']}dB | Chg={chg2.get('psnr_db')}dB SSIM={chg2.get('ssim')} MAE={chg2.get('mae')} | Tier={q_m2['quality_tier']}", flush=True)

            # --------------------------------------------------------------
            # MODE 3: fast_ai (Tight BVH Fast ROI — Warmup + Median-of-3 parity for PNG & SHM!)
            # --------------------------------------------------------------
            for sw in (-1.0, 1.0):
                cli.move(target, dx=dx * sw, dy=dy * sw, dz=dz * sw)
                cli.render_explicit("cycles_roi", quality_mode="fast_ai", output_format="shm", w=1920, h=1080, samples=64, out=f"bl_{sname}_m3_w.png")
            m3_png_ts, m3_shm_ts = [], []
            for si in range(3):
                sign = -1.0 if si % 2 == 0 else 1.0
                cli.move(target, dx=dx * sign, dy=dy * sign, dz=dz * sign)
                t0 = time.perf_counter()
                r_tmp = cli.render_explicit("cycles_roi", quality_mode="fast_ai", w=1920, h=1080, samples=64, out=f"bl_{sname}_m3_ar_{si}.png")
                m3_png_ts.append((time.perf_counter() - t0) * 1000.0)
                if si == 0:
                    r_m3 = r_tmp
            m3_ms = round(statistics.median(m3_png_ts), 2)
            for si in range(3):
                sign = 1.0 if si % 2 == 0 else -1.0
                cli.move(target, dx=dx * sign, dy=dy * sign, dz=dz * sign)
                t0 = time.perf_counter()
                cli.render_explicit("cycles_roi", quality_mode="fast_ai", output_format="shm", w=1920, h=1080, samples=64, out=f"bl_{sname}_m3_shm_{si}.png")
                m3_shm_ts.append((time.perf_counter() - t0) * 1000.0)
            m3_shm_ms = round(statistics.median(m3_shm_ts), 2)
            q_m3 = compute_image_metrics(r_m3["path"], r_m0["path"], roi=r_m3.get("roi"), seam_width_px=16, before_path=r_gt2["path"])
            chg3 = q_m3.get("changed_region") or {}
            rows.append({
                "mode": "Mode3_FastAI",
                "engine": "Blender_4.5",
                "scene": f"{sname} (Fast AI ROI PNG/SHM)",
                "baseline_ms": m0_ms,
                "ar_ms": m3_ms,
                "ar_shm_ms": m3_shm_ms,
                "speedup": round(m0_ms / m3_ms, 2),
                "shm_speedup": round(m0_ms / m3_shm_ms, 2),
                "max_err": q_m3["max_abs_err"],
                "full_psnr": q_m3["psnr_db"],
                "full_ssim": q_m3["ssim"],
                "chg_psnr": chg3.get("psnr_db"),
                "chg_ssim": chg3.get("ssim"),
                "chg_mae": chg3.get("mae"),
                "verified_tier": q_m3["quality_tier"],
            })
            print(f"[M3 fast_ai       | Blender {sname:9s}] M0={m0_ms:.0f}ms -> PNG={m3_ms:.0f}ms ({m0_ms/m3_ms:.2f}x) | SHM={m3_shm_ms:.0f}ms ({m0_ms/m3_shm_ms:.2f}x) | Full={q_m3['psnr_db']}dB | Chg={chg3.get('psnr_db')}dB SSIM={chg3.get('ssim')} MAE={chg3.get('mae')} | Tier={q_m3['quality_tier']}", flush=True)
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


def run_ue5_3modes(out_dir: str, rows: list):
    uproj = os.environ.get(
        "AGENTRENDER_UE_PROJECT",
        os.path.join(os.path.dirname(ROOT), "RelicShrineUE", "RelicShrineUE.uproject"),
    )
    map_path = "/Game/AgentRenderBench/UE_S2_IndoorGallery"
    # Real static gallery map (/Game/AgentRenderBench/UE_S2_IndoorGallery, zero animated particles -> true Max Diff = 0!)
    cli, proc = AgentRenderClient.connect_or_spawn(
        uproj, port=9975, out_dir=out_dir, ue_map=map_path, ue_hwrt=True, startup_timeout=180.0
    )
    try:
        info = cli.inspect_scene(max_objects=80)
        world_name = str(info.get("world") or "UE_S2_IndoorGallery")
        cands = [
            o for o in info["objects"]
            if o.get("ndc") and 0.2 <= o["ndc"][0] <= 0.8 and 0.2 <= o["ndc"][1] <= 0.8
            and not any(k in o["name"].lower() for k in ("floor", "wall", "sky", "light", "roof", "ground", "ceiling", "backdrop", "stage", "fx", "ember", "particle", "niagara", "fog"))
        ]
        target = cands[0]["name"] if cands else info["objects"][0]["name"]

        # Let UE5 post-boot async shader/DDC queue settle once, then warm up deterministic Mode 1 baseline
        time.sleep(2.0)
        cli.render_explicit("ue_baseline", w=1920, h=1080, deterministic_1px=True, out="ue_w_det0.png")
        time.sleep(1.5)
        cli.render_explicit("ue_baseline", w=1920, h=1080, deterministic_1px=True, out="ue_w_det1.png")
        m0_det_ts = []
        for i in range(3):
            t0 = time.perf_counter()
            r_m0_det = cli.render_explicit("ue_baseline", w=1920, h=1080, deterministic_1px=True, out=f"ue_m0_det_{i}.png")
            m0_det_ts.append((time.perf_counter() - t0) * 1000.0)
        m0_det_ms = round(statistics.median(m0_det_ts), 2)

        # MODE 1: strict_1px (Full-Frame Deterministic Tier-3 C++ FRHIGPUTextureReadback + NEON + RGB24 PNG / SHM!)
        cli.render_auto(RenderIntent.FINAL_RENDER, quality_mode="strict_1px", w=1920, h=1080, out="ue_m1_warm.png")
        m1_ts = []
        for i in range(5):
            t0 = time.perf_counter()
            r_m1 = cli.render_auto(RenderIntent.FINAL_RENDER, quality_mode="strict_1px", w=1920, h=1080, out=f"ue_m1_{i}.png")
            m1_ts.append((time.perf_counter() - t0) * 1000.0)
        m1_ms = round(statistics.median(m1_ts), 2)
        m1_shm_ts = []
        for i in range(5):
            t0 = time.perf_counter()
            cli.render_auto(RenderIntent.FINAL_RENDER, quality_mode="strict_1px", output_format="shm", w=1920, h=1080, out=f"ue_m1_shm_{i}.png")
            m1_shm_ts.append((time.perf_counter() - t0) * 1000.0)
        m1_shm_ms = round(statistics.median(m1_shm_ts), 2)
        q_m1 = compute_image_metrics(r_m1["path"], r_m0_det["path"])
        rows.append({
            "mode": "Mode1_Strict1px",
            "engine": "UE_5.9_HWRT",
            "scene": f"{world_name} (Full Det-Tier0 PNG/SHM)",
            "baseline_ms": m0_det_ms,
            "ar_ms": m1_ms,
            "ar_shm_ms": m1_shm_ms,
            "speedup": round(m0_det_ms / m1_ms, 2),
            "shm_speedup": round(m0_det_ms / m1_shm_ms, 2),
            "max_err": q_m1["max_abs_err"],
            "full_psnr": q_m1["psnr_db"],
            "full_ssim": q_m1["ssim"],
            "chg_psnr": None,
            "chg_ssim": None,
            "chg_mae": None,
            "verified_tier": q_m1["quality_tier"],
        })
        print(f"[M1 strict_1px    | UE5 {world_name}] M0={m0_det_ms:.1f}ms -> PNG={m1_ms:.1f}ms ({m0_det_ms/m1_ms:.2f}x) | SHM={m1_shm_ms:.1f}ms ({m0_det_ms/m1_shm_ms:.2f}x) | Full={q_m1['psnr_db']}dB max_err={q_m1['max_abs_err']} | Tier={q_m1['quality_tier']}", flush=True)

        # Standard Tier-0 M0 Baseline for Mode 2 & Mode 3 (settle VSM switch cleanly once)
        cli.render_explicit("ue_baseline", w=1920, h=1080, deterministic_1px=False, out="ue_w0.png")
        time.sleep(1.5)
        cli.render_explicit("ue_baseline", w=1920, h=1080, deterministic_1px=False, out="ue_w1.png")
        m0_ts = []
        for i in range(3):
            t0 = time.perf_counter()
            r_m0 = cli.render_explicit("ue_baseline", w=1920, h=1080, deterministic_1px=False, out=f"ue_m0_{i}.png")
            m0_ts.append((time.perf_counter() - t0) * 1000.0)
        m0_ms = round(statistics.median(m0_ts), 2)

        # MODE 2: near_lossless (Local Edit Strict ROI PNG + SHM, real 45cm x 30cm move!)
        r_b2 = cli.render_auto(RenderIntent.FINAL_RENDER, quality_mode="near_lossless", w=1920, h=1080, out="ue_m2_base.png")
        for s_w in (1.0, -1.0):
            cli.move(target, dx=45.0 * s_w, dy=30.0 * s_w, dz=0.0)
            cli.render_auto(RenderIntent.LOCAL_EDIT, quality_mode="near_lossless", output_format="shm", w=1920, h=1080, out="ue_m2_warm.png")
        r_b2 = cli.render_auto(RenderIntent.FINAL_RENDER, quality_mode="near_lossless", w=1920, h=1080, out="ue_m2_base.png")
        m2_png_ts, m2_shm_ts = [], []
        for si in range(5):
            sign = 1.0 if si % 2 == 0 else -1.0
            cli.move(target, dx=45.0 * sign, dy=30.0 * sign, dz=0.0)
            t0 = time.perf_counter()
            r_tmp = cli.render_auto(RenderIntent.LOCAL_EDIT, quality_mode="near_lossless", w=1920, h=1080, out=f"ue_m2_ar_{si}.png")
            m2_png_ts.append((time.perf_counter() - t0) * 1000.0)
            if si == 0:
                r_m2 = r_tmp
        m2_ms = round(statistics.median(m2_png_ts), 2)
        for si in range(5):
            sign = -1.0 if si % 2 == 0 else 1.0
            cli.move(target, dx=45.0 * sign, dy=30.0 * sign, dz=0.0)
            t0 = time.perf_counter()
            cli.render_auto(RenderIntent.LOCAL_EDIT, quality_mode="near_lossless", output_format="shm", w=1920, h=1080, out=f"ue_m2_shm_{si}.png")
            m2_shm_ts.append((time.perf_counter() - t0) * 1000.0)
        # Ensure actor is at (+45, +30) matching r_m2 (si=0) for exact GT comparison!
        cli.move(target, dx=45.0, dy=30.0, dz=0.0)
        m2_shm_ms = round(statistics.median(m2_shm_ts), 2)
        r_gt2 = cli.render_explicit("ue_baseline", w=1920, h=1080, deterministic_1px=False, out="ue_m2_gt.png")
        q_m2 = compute_image_metrics(r_m2["path"], r_gt2["path"], roi=r_m2.get("roi"), seam_width_px=16, before_path=r_b2["path"])
        chg2 = q_m2.get("changed_region") or {}
        rows.append({
            "mode": "Mode2_NearLossless",
            "engine": "UE_5.9_HWRT",
            "scene": f"{world_name} (ROI {target} PNG/SHM)",
            "baseline_ms": m0_ms,
            "ar_ms": m2_ms,
            "ar_shm_ms": m2_shm_ms,
            "speedup": round(m0_ms / m2_ms, 2),
            "shm_speedup": round(m0_ms / m2_shm_ms, 2),
            "max_err": q_m2["max_abs_err"],
            "full_psnr": q_m2["psnr_db"],
            "full_ssim": q_m2["ssim"],
            "chg_psnr": chg2.get("psnr_db"),
            "chg_ssim": chg2.get("ssim"),
            "chg_mae": chg2.get("mae"),
            "verified_tier": q_m2["quality_tier"],
        })
        print(f"[M2 near_lossless | UE5 {world_name}] M0={m0_ms:.1f}ms -> PNG={m2_ms:.1f}ms ({m0_ms/m2_ms:.2f}x) | SHM={m2_shm_ms:.1f}ms ({m0_ms/m2_shm_ms:.2f}x) | Full={q_m2['psnr_db']}dB | Chg={chg2.get('psnr_db')}dB SSIM={chg2.get('ssim')} MAE={chg2.get('mae')} | Tier={q_m2['quality_tier']}", flush=True)

        # MODE 3: fast_ai (Dedicated persistent Tier-2 + 10-core NEON Lanczos3 Full PNG/SHM + Fast ROI SHM!)
        cli.render_auto(RenderIntent.FINAL_RENDER, quality_mode="fast_ai", w=1920, h=1080, out="ue_m3_warm.png")
        cli.render_auto(RenderIntent.FINAL_RENDER, quality_mode="fast_ai", output_format="shm", w=1920, h=1080, out="ue_m3_warm_s.png")
        m3_ts, m3_shm_ts = [], []
        for i in range(5):
            t0 = time.perf_counter()
            r_m3_full = cli.render_auto(RenderIntent.FINAL_RENDER, quality_mode="fast_ai", w=1920, h=1080, out=f"ue_m3_full_{i}.png")
            m3_ts.append((time.perf_counter() - t0) * 1000.0)
            t0 = time.perf_counter()
            cli.render_auto(RenderIntent.FINAL_RENDER, quality_mode="fast_ai", output_format="shm", w=1920, h=1080, out=f"ue_m3_shm_{i}.png")
            m3_shm_ts.append((time.perf_counter() - t0) * 1000.0)
        m3_full_ms = round(statistics.median(m3_ts), 2)
        m3_shm_ms = round(statistics.median(m3_shm_ts), 2)
        q_m3f = compute_image_metrics(r_m3_full["path"], r_gt2["path"])
        rows.append({
            "mode": "Mode3_FastAI",
            "engine": "UE_5.9_HWRT",
            "scene": f"{world_name} (FastAI Full Lanczos3 PNG/SHM)",
            "baseline_ms": m0_ms,
            "ar_ms": m3_full_ms,
            "ar_shm_ms": m3_shm_ms,
            "speedup": round(m0_ms / m3_full_ms, 2),
            "shm_speedup": round(m0_ms / m3_shm_ms, 2),
            "max_err": q_m3f["max_abs_err"],
            "full_psnr": q_m3f["psnr_db"],
            "full_ssim": q_m3f["ssim"],
            "chg_psnr": None,
            "chg_ssim": None,
            "chg_mae": None,
            "verified_tier": q_m3f["quality_tier"],
        })
        print(f"[M3 fast_ai Full  | UE5 {world_name}] M0={m0_ms:.1f}ms -> PNG={m3_full_ms:.1f}ms ({m0_ms/m3_full_ms:.2f}x) | SHM={m3_shm_ms:.1f}ms ({m0_ms/m3_shm_ms:.2f}x) | Full={q_m3f['psnr_db']}dB SSIM={q_m3f['ssim']} | Tier={q_m3f['quality_tier']}", flush=True)

        # MODE 3B: UE5 fast_ai Local Edit ROI (Dedicated Tier-2 0.60x Pool + Fused NEON Lanczos3 + Zero-Copy SHM!)
        r_b3 = cli.render_auto(RenderIntent.FINAL_RENDER, quality_mode="near_lossless", w=1920, h=1080, out="ue_m3r_base.png")
        # Warm both move directions in the dedicated Tier-2 0.60x ROI capture pool (parity with Mode 2 warmup)
        for s_w in (-1.0, 1.0):
            cli.move(target, dx=45.0 * s_w, dy=30.0 * s_w, dz=0.0)
            cli.render_explicit("cycles_roi", quality_mode="fast_ai", output_format="shm", w=1920, h=1080, out="ue_m3r_warm.png")
        r_b3 = cli.render_auto(RenderIntent.FINAL_RENDER, quality_mode="near_lossless", w=1920, h=1080, out="ue_m3r_base.png")
        m3r_png_ts, m3r_shm_ts = [], []
        for si in range(5):
            sign = -1.0 if si % 2 == 0 else 1.0
            cli.move(target, dx=45.0 * sign, dy=30.0 * sign, dz=0.0)
            t0 = time.perf_counter()
            r_tmp = cli.render_explicit("cycles_roi", quality_mode="fast_ai", w=1920, h=1080, out=f"ue_m3r_ar_{si}.png")
            m3r_png_ts.append((time.perf_counter() - t0) * 1000.0)
            if si == 0:
                r_m3r = r_tmp
        m3r_ms = round(statistics.median(m3r_png_ts), 2)
        for si in range(5):
            sign = 1.0 if si % 2 == 0 else -1.0
            cli.move(target, dx=45.0 * sign, dy=30.0 * sign, dz=0.0)
            t0 = time.perf_counter()
            cli.render_explicit("cycles_roi", quality_mode="fast_ai", output_format="shm", w=1920, h=1080, out=f"ue_m3r_shm_{si}.png")
            m3r_shm_ts.append((time.perf_counter() - t0) * 1000.0)
        m3r_shm_ms = round(statistics.median(m3r_shm_ts), 2)
        q_m3r = compute_image_metrics(r_m3r["path"], r_m0["path"], roi=r_m3r.get("roi"), seam_width_px=16, before_path=r_b3["path"])
        chg3r = q_m3r.get("changed_region") or {}
        rows.append({
            "mode": "Mode3_FastAI",
            "engine": "UE_5.9_HWRT",
            "scene": f"{world_name} (FastAI ROI PNG/SHM)",
            "baseline_ms": m0_ms,
            "ar_ms": m3r_ms,
            "ar_shm_ms": m3r_shm_ms,
            "speedup": round(m0_ms / m3r_ms, 2),
            "shm_speedup": round(m0_ms / m3r_shm_ms, 2),
            "max_err": q_m3r["max_abs_err"],
            "full_psnr": q_m3r["psnr_db"],
            "full_ssim": q_m3r["ssim"],
            "chg_psnr": chg3r.get("psnr_db"),
            "chg_ssim": chg3r.get("ssim"),
            "chg_mae": chg3r.get("mae"),
            "verified_tier": q_m3r["quality_tier"],
        })
        print(f"[M3 fast_ai ROI   | UE5 {world_name}] M0={m0_ms:.1f}ms -> PNG={m3r_ms:.1f}ms ({m0_ms/m3r_ms:.2f}x) | SHM={m3r_shm_ms:.1f}ms ({m0_ms/m3r_shm_ms:.2f}x) | Full={q_m3r['psnr_db']}dB | Chg={chg3r.get('psnr_db')}dB SSIM={chg3r.get('ssim')} | Tier={q_m3r['quality_tier']}", flush=True)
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


def main():
    out_dir = os.path.join(ROOT, "benchmark_suite", "tier3_benchmark_results")
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    run_blender_3modes(out_dir, rows)
    time.sleep(5.0)  # Let GPU/OS cool briefly between Blender Cycles & UE 5.9
    run_ue5_3modes(out_dir, rows)

    json_path = os.path.join(out_dir, "tier3_benchmark_summary.json")
    with open(json_path, "w") as f:
        json.dump(rows, f, indent=2)

    md_lines = [
        "# AgentRender 3-Mode Quality-Stratified Benchmark Report",
        "",
        "| Mode | Engine | Scene | Baseline (ms) | AR PNG (ms) | **PNG Speedup** | AR SHM (ms) | **SHM Speedup** | Max Err | Full PSNR / SSIM | Changed-Only PSNR / SSIM / MAE | Verified Gate |",
        "| :--- | :--- | :--- | ---: | ---: | :---: | ---: | :---: | ---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        chg_str = "—" if r["chg_psnr"] is None else f"{r['chg_psnr']} dB / {r['chg_ssim']} / {r['chg_mae']}"
        shm_ms_s = "—" if r.get("ar_shm_ms") is None else f"{r['ar_shm_ms']:.1f}"
        shm_sp_s = "—" if r.get("shm_speedup") is None else f"**{r['shm_speedup']:.2f}×**"
        md_lines.append(
            f"| `{r['mode']}` | `{r['engine']}` | {r['scene']} | {r['baseline_ms']:.1f} | {r['ar_ms']:.1f} | **{r['speedup']:.2f}×** | {shm_ms_s} | {shm_sp_s} | {r['max_err']} | {r['full_psnr']} dB / {r['full_ssim']} | {chg_str} | `{r['verified_tier']}` |"
        )
    md_path = os.path.join(out_dir, "TIER3_BENCHMARK_REPORT.md")
    with open(md_path, "w") as f:
        f.write("\n".join(md_lines) + "\n")
    print(f"\nSaved unified 3-mode report to {md_path}", flush=True)


if __name__ == "__main__":
    main()
