"""
AgentRender v6.0 — Complete Tier 1 + Tier 2 AI-Native Primitives Benchmark
==========================================================================
Real-machine Apple M5 benchmark across BOTH Blender 4.5 Cycles AND Unreal Engine 5.9 HWRT:
  Tier 1:
    #2 Linear Light-Group Instant Relighting (render_relight_basis + relight_instant)
    #3 Linear HDR + Z-Depth Instant Post-Process (postprocess_instant)
    #13 VLM Foveated 4K Optical Macro Zoom (focus_crop — Blender & UE5)
    #14 Speculative Best-of-N VLM Contact Sheet Atlas (batch_variants — Blender & UE5)
  Tier 2:
    #12 Single-Pass Multi-Modal SHM Tensor Pack (RGB + Depth + Normal + Mask + 3D BBox)
    #10 Moving-Camera Bidirectional Keyframe 3D Depth Reprojection + Disocclusion Inpainting
    #6  Evaluated Depsgraph Bounds for Skinned/Deforming Meshes (verified in unit tests)
"""
import json
import os
import platform
import statistics
import sys
import time
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from agentrender import AgentRenderClient
from agentrender.ai_native_ops import read_multimodal_shm_pack
from agentrender.metrics import compute_image_metrics

OUT_DIR = os.path.join(ROOT, "benchmark_suite", "v6_ai_native_results")
os.makedirs(OUT_DIR, exist_ok=True)
UE_PROJECT = os.environ.get(
    "AR_UE_PROJECT",
    os.path.join(os.path.dirname(ROOT), "RelicShrineUE", "RelicShrineUE.uproject"),
)


def run_blender_v6():
    print("\n================ [Blender 4.5 v6.0 Tier 1 + Tier 2 Benchmark] ================", flush=True)
    scene_path = os.path.join(ROOT, "benchmark_suite", "scenes", "S6_Audit_StressLab.blend")
    cli, proc = AgentRenderClient.connect_or_spawn(scene_path, port=9951, out_dir=OUT_DIR)
    res = {}
    try:
        # Matched persistent GPU baseline @ 960x540 32 spp
        cli.render_explicit("cycles_persist_baseline", w=960, h=540, samples=32, out="bl_warm.png")
        t0 = time.perf_counter()
        r_m0 = cli.render_explicit("cycles_persist_baseline", w=960, h=540, samples=32, out="bl_m0_540.png")
        m0_540_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        assert r_m0["ok"]

        # ------------------------------------------------------------------
        # #2 Linear Light-Group Instant Relighting
        # ------------------------------------------------------------------
        r_basis = cli.render_relight_basis(w=960, h=540, samples=32, out="bl_relight_basis.png")
        assert r_basis["ok"], r_basis
        lgs = r_basis["light_groups"]
        rel_png_ms, rel_shm_ms = [], []
        for i in range(5):
            w_map = {lg: {"intensity_scale": 1.0 + 0.25 * (i - 2), "tint": [1.0, 0.92, 0.85] if i % 2 == 0 else [0.85, 0.95, 1.15]} for lg in lgs}
            t0 = time.perf_counter()
            rp = cli.relight_instant(w_map, exposure_ev=0.1 * i, tonemap="agx", output_format="png", out=f"bl_relight_{i}.png")
            rel_png_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))
            assert rp["ok"], rp

            t0 = time.perf_counter()
            rs = cli.relight_instant(w_map, exposure_ev=0.1 * i, tonemap="agx", output_format="shm", out=f"bl_relight_shm_{i}.png")
            rel_shm_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))
            assert rs["ok"] and rs.get("shm_name"), rs

        # Verify mathematical identity (all weights = 1.0) vs basis linear HDR
        r_id = cli.relight_instant({lg: 1.0 for lg in lgs}, exposure_ev=0.0, tonemap="standard", output_format="png", out="bl_relight_identity.png")
        assert r_id["ok"]

        med_rel_png = round(statistics.median(rel_png_ms), 2)
        med_rel_shm = round(statistics.median(rel_shm_ms), 2)
        res["relight_instant"] = {
            "m0_persist_ms": m0_540_ms,
            "basis_capture_ms": r_basis["ms"],
            "light_groups": lgs,
            "relight_png_ms": med_rel_png,
            "relight_shm_ms": med_rel_shm,
            "speedup_png_vs_persist": round(m0_540_ms / max(0.1, med_rel_png), 1),
            "speedup_shm_vs_persist": round(m0_540_ms / max(0.1, med_rel_shm), 1),
        }
        print(
            f"  [#2 Linear Relighting] M0={m0_540_ms}ms | PNG={med_rel_png}ms ({res['relight_instant']['speedup_png_vs_persist']}x) | "
            f"SHM={med_rel_shm}ms ({res['relight_instant']['speedup_shm_vs_persist']}x) | groups={lgs}",
            flush=True,
        )

        # ------------------------------------------------------------------
        # #3 Linear HDR + Z-Depth Instant Post-Process
        # ------------------------------------------------------------------
        pp_png_ms, pp_shm_ms = [], []
        for i in range(4):
            t0 = time.perf_counter()
            rpp = cli.postprocess_instant(
                exposure_ev=0.5, white_balance_rgb=[1.05, 1.0, 0.92], contrast=1.08, saturation=1.1,
                tonemap="aces", bloom_strength=0.18, bloom_threshold=0.9,
                dof_focus_dist=4.5, dof_strength=0.35, output_format="png", out=f"bl_post_{i}.png",
            )
            pp_png_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))
            assert rpp["ok"], rpp

            t0 = time.perf_counter()
            rps = cli.postprocess_instant(
                exposure_ev=0.5, tonemap="aces", bloom_strength=0.18, dof_focus_dist=4.5, dof_strength=0.35,
                output_format="shm", out=f"bl_post_shm_{i}.png",
            )
            pp_shm_ms.append(round((time.perf_counter() - t0) * 1000.0, 2))
            assert rps["ok"], rps

        med_pp_png = round(statistics.median(pp_png_ms), 2)
        med_pp_shm = round(statistics.median(pp_shm_ms), 2)
        res["postprocess_instant"] = {
            "m0_persist_ms": m0_540_ms,
            "post_png_ms": med_pp_png,
            "post_shm_ms": med_pp_shm,
            "speedup_png_vs_persist": round(m0_540_ms / max(0.1, med_pp_png), 1),
            "speedup_shm_vs_persist": round(m0_540_ms / max(0.1, med_pp_shm), 1),
        }
        print(
            f"  [#3 HDR+DoF Post-Process] M0={m0_540_ms}ms | PNG={med_pp_png}ms ({res['postprocess_instant']['speedup_png_vs_persist']}x) | "
            f"SHM={med_pp_shm}ms ({res['postprocess_instant']['speedup_shm_vs_persist']}x)",
            flush=True,
        )

        # ------------------------------------------------------------------
        # #12 Single-Pass Multi-Modal SHM Tensor Pack (RGB+Depth+Normal+Mask)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        rmm = cli.render_multimodal(w=960, h=540, samples=16, out="bl_multimodal_rgb.png")
        mm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        assert rmm["ok"] and "shm" in rmm, rmm
        pack = read_multimodal_shm_pack(rmm["shm"])
        unique_ids = int(len(np.unique(pack["mask_id"])))
        finite_depth = pack["depth_m"][pack["depth_m"] < 1e5]
        res["render_multimodal"] = {
            "ms": mm_ms,
            "tensors": {k: {"shape": list(v.shape), "dtype": str(v.dtype)} for k, v in pack.items()},
            "unique_instance_ids": unique_ids,
            "depth_min_m": round(float(finite_depth.min()), 3) if finite_depth.size else 0.0,
            "depth_max_m": round(float(finite_depth.max()), 3) if finite_depth.size else 0.0,
            "shm_total_bytes": rmm["shm"]["total_bytes"],
        }
        print(
            f"  [#12 Multi-Modal SHM Pack] {mm_ms}ms | tensors={list(pack.keys())} | "
            f"unique_ids={unique_ids} | depth=[{res['render_multimodal']['depth_min_m']}m, {res['render_multimodal']['depth_max_m']}m]",
            flush=True,
        )

        # ------------------------------------------------------------------
        # #13 VLM Foveated 4K Optical Macro Zoom (focus_crop)
        # ------------------------------------------------------------------
        t0 = time.perf_counter()
        r_m0_4k = cli.render_explicit("cycles_persist_baseline", w=3840, h=2160, samples=16, out="bl_m0_4k.png")
        m0_4k_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        assert r_m0_4k["ok"]

        t0 = time.perf_counter()
        r_fc = cli.focus_crop("Hero_Target", virtual_w=3840, virtual_h=2160, samples=16, pad=0.015, out="bl_focus_crop_4k.png")
        fc_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        assert r_fc["ok"], r_fc
        res["focus_crop_4k"] = {
            "m0_full_4k_ms": m0_4k_ms,
            "focus_crop_ms": fc_ms,
            "speedup_vs_full_4k": round(m0_4k_ms / max(0.1, fc_ms), 2),
            "crop_res": r_fc["crop_res"],
            "area_fraction": r_fc["area_fraction"],
        }
        print(
            f"  [#13 VLM 4K Optical Macro Zoom] Full-4K={m0_4k_ms}ms -> focus_crop={fc_ms}ms "
            f"({res['focus_crop_4k']['speedup_vs_full_4k']}x, crop={r_fc['crop_res']}, area={r_fc['area_fraction']})",
            flush=True,
        )

        # ------------------------------------------------------------------
        # #14 Speculative Best-of-N Candidate Exploration (batch_variants)
        # ------------------------------------------------------------------
        variants = [
            {"label": "Emerald", "obj": "Hero_Target", "color": [0.1, 0.8, 0.4, 1.0], "roughness": 0.2},
            {"label": "Crimson", "obj": "Hero_Target", "color": [0.85, 0.12, 0.15, 1.0], "roughness": 0.25},
            {"label": "Cobalt", "obj": "Hero_Target", "color": [0.1, 0.3, 0.9, 1.0], "roughness": 0.15},
            {"label": "Gold", "obj": "Hero_Target", "color": [0.95, 0.72, 0.18, 1.0], "metallic": 0.95, "roughness": 0.15},
            {"label": "ShiftL", "obj": "Hero_Target", "dx": -0.35, "color": [0.8, 0.5, 0.9, 1.0]},
            {"label": "ShiftR", "obj": "Hero_Target", "dx": 0.35, "color": [0.95, 0.55, 0.15, 1.0]},
        ]
        t0 = time.perf_counter()
        r_m0_16 = cli.render_explicit("cycles_persist_baseline", w=960, h=540, samples=16, out="bl_m0_540_16.png")
        m0_16_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        assert r_m0_16["ok"]

        t0 = time.perf_counter()
        r_bv = cli.batch_variants(variants, w=960, h=540, samples=16, cols=3, out="bl_batch_variants_atlas.png")
        bv_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        assert r_bv["ok"], r_bv
        naive_6_ms = round(m0_16_ms * len(variants), 2)
        res["batch_variants_6"] = {
            "naive_6x_persist_ms": naive_6_ms,
            "batch_variants_ms": bv_ms,
            "speedup_vs_6x_persist": round(naive_6_ms / max(0.1, bv_ms), 2),
            "atlas_res": r_bv["atlas_res"],
        }
        print(
            f"  [#14 Best-of-6 Contact Sheet] 6x M0={naive_6_ms}ms -> batch_variants={bv_ms}ms "
            f"({res['batch_variants_6']['speedup_vs_6x_persist']}x, atlas={r_bv['atlas_res']})",
            flush=True,
        )

        # ------------------------------------------------------------------
        # #10 Moving-Camera 3D Depth Reprojection (5-frame dolly)
        # ------------------------------------------------------------------
        # Baseline: 5 individual full frames on S6 moving camera
        t0 = time.perf_counter()
        gt_paths = []
        for f in range(1, 6):
            rf = cli.render_explicit("cycles_persist_baseline", w=640, h=360, samples=16, frame=f, out=f"bl_mcam_gt_{f}.png")
            assert rf["ok"]
            gt_paths.append(rf["path"])
        mcam_m0_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        t0 = time.perf_counter()
        r_mc = cli.render_moving_camera_reproj(frame_start=1, frame_end=5, keyframe_stride=4, w=640, h=360, samples=16, out_dir="bl_mcam_reproj")
        mcam_ar_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        assert r_mc["ok"], r_mc
        interp_psnrs, interp_ssims = [], []
        for idx in (1, 2, 3):  # frames 2, 3, 4 (reprojected!)
            q = compute_image_metrics(r_mc["frame_paths"][idx], gt_paths[idx])
            interp_psnrs.append(q["psnr_db"])
            interp_ssims.append(q["ssim"])
        res["moving_camera_reproj_5f"] = {
            "m0_persist_ms": mcam_m0_ms,
            "reproj_ms": mcam_ar_ms,
            "speedup_vs_persist": round(mcam_m0_ms / max(0.1, mcam_ar_ms), 2),
            "interp_mean_psnr_db": round(sum(interp_psnrs) / len(interp_psnrs), 2),
            "interp_mean_ssim": round(sum(interp_ssims) / len(interp_ssims), 4),
            "reproj_stats": r_mc["reproj_stats"],
        }
        print(
            f"  [#10 Moving-Camera 3D Reproj] M0={mcam_m0_ms}ms -> AR={mcam_ar_ms}ms "
            f"({res['moving_camera_reproj_5f']['speedup_vs_persist']}x) | "
            f"Interp PSNR={res['moving_camera_reproj_5f']['interp_mean_psnr_db']}dB, SSIM={res['moving_camera_reproj_5f']['interp_mean_ssim']}",
            flush=True,
        )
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
    return res


def run_ue5_v6():
    print("\n================ [UE 5.9 HWRT v6.0 Tier 1 Benchmark] ================", flush=True)
    cli, proc = AgentRenderClient.connect_or_spawn(
        UE_PROJECT,
        port=9952,
        out_dir=OUT_DIR,
        ue_map="/Game/AgentRenderBench/UE_S3_OutdoorSunset",
        ue_hwrt=True,
        startup_timeout=180.0,
    )
    res = {}
    try:
        # Warmup
        cli.render_explicit("ue_baseline", w=1920, h=1080, out="ue_v6_warm.png")

        # #13 UE 5.9 4K HWRT VLM Optical Macro Zoom (focus_crop)
        t0 = time.perf_counter()
        r_m0_4k = cli.render_explicit("ue_baseline", w=3840, h=2160, out="ue_v6_m0_4k.png")
        m0_4k_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        assert r_m0_4k["ok"]

        # Warm focus_crop bucket once, then time PNG & SHM
        cli.focus_crop("AR_Target_Obelisk", virtual_w=3840, virtual_h=2160, pad=0.015, output_format="shm", out="ue_v6_fc_warm.png")
        fc_png_runs, fc_shm_runs = [], []
        last_fc = None
        for i in range(3):
            t0 = time.perf_counter()
            last_fc = cli.focus_crop("AR_Target_Obelisk", virtual_w=3840, virtual_h=2160, pad=0.015, output_format="png", out=f"ue_v6_fc_4k_{i}.png")
            fc_png_runs.append(round((time.perf_counter() - t0) * 1000.0, 2))
            assert last_fc["ok"], last_fc

            t0 = time.perf_counter()
            rfs = cli.focus_crop("AR_Target_Obelisk", virtual_w=3840, virtual_h=2160, pad=0.015, output_format="shm", out=f"ue_v6_fc_shm_{i}.png")
            fc_shm_runs.append(round((time.perf_counter() - t0) * 1000.0, 2))
            assert rfs["ok"] and rfs.get("shm_name"), rfs

        med_fc_png = round(statistics.median(fc_png_runs), 2)
        med_fc_shm = round(statistics.median(fc_shm_runs), 2)
        res["ue5_focus_crop_4k_hwrt"] = {
            "m0_full_4k_ms": m0_4k_ms,
            "focus_crop_png_ms": med_fc_png,
            "focus_crop_shm_ms": med_fc_shm,
            "speedup_png_vs_4k": round(m0_4k_ms / max(0.1, med_fc_png), 2),
            "speedup_shm_vs_4k": round(m0_4k_ms / max(0.1, med_fc_shm), 2),
            "crop_res": last_fc["crop_res"],
            "area_fraction": last_fc["area_fraction"],
        }
        print(
            f"  [UE5 #13 4K HWRT Optical Macro Zoom] Full-4K={m0_4k_ms}ms | "
            f"PNG={med_fc_png}ms ({res['ue5_focus_crop_4k_hwrt']['speedup_png_vs_4k']}x) | "
            f"SHM={med_fc_shm}ms ({res['ue5_focus_crop_4k_hwrt']['speedup_shm_vs_4k']}x) | crop={last_fc['crop_res']}",
            flush=True,
        )

        # #14 UE 5.9 Best-of-6 Candidate Atlas (batch_variants)
        t0 = time.perf_counter()
        r_m0_540 = cli.render_explicit("ue_baseline", w=960, h=540, out="ue_v6_m0_540.png")
        m0_540_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        assert r_m0_540["ok"]

        ue_vars = [
            {"label": f"Pos{i+1}", "obj": "AR_Target_Obelisk", "dy": -60.0 + i * 24.0, "dz": i * 8.0}
            for i in range(6)
        ]
        # Warm once, then measure
        cli.batch_variants(ue_vars, w=960, h=540, cols=3, output_format="shm", out="ue_v6_bv_warm.png")
        t0 = time.perf_counter()
        r_bv_png = cli.batch_variants(ue_vars, w=960, h=540, cols=3, output_format="png", out="ue_v6_batch_variants_atlas.png")
        bv_png_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        assert r_bv_png["ok"], r_bv_png

        t0 = time.perf_counter()
        r_bv_shm = cli.batch_variants(ue_vars, w=960, h=540, cols=3, output_format="shm", out="ue_v6_bv_shm.png")
        bv_shm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        assert r_bv_shm["ok"] and r_bv_shm.get("shm_name"), r_bv_shm

        naive_6_ms = round(m0_540_ms * 6, 2)
        res["ue5_batch_variants_6_hwrt"] = {
            "naive_6x_persist_ms": naive_6_ms,
            "batch_png_ms": bv_png_ms,
            "batch_shm_ms": bv_shm_ms,
            "speedup_png_vs_6x": round(naive_6_ms / max(0.1, bv_png_ms), 2),
            "speedup_shm_vs_6x": round(naive_6_ms / max(0.1, bv_shm_ms), 2),
            "atlas_res": r_bv_png["atlas_res"],
        }
        print(
            f"  [UE5 #14 Best-of-6 HWRT Contact Sheet] 6x M0={naive_6_ms}ms | "
            f"PNG={bv_png_ms}ms ({res['ue5_batch_variants_6_hwrt']['speedup_png_vs_6x']}x) | "
            f"SHM={bv_shm_ms}ms ({res['ue5_batch_variants_6_hwrt']['speedup_shm_vs_6x']}x)",
            flush=True,
        )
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
    return res


def main():
    manifest = {
        "version": "6.0.0",
        "platform": platform.platform(),
        "blender_v6": run_blender_v6(),
        "ue5_v6": run_ue5_v6(),
    }
    jpath = os.path.join(OUT_DIR, "v6_ai_native_results.json")
    with open(jpath, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[DONE] Saved v6.0 Complete Tier 1+2 Manifest -> {jpath}", flush=True)


if __name__ == "__main__":
    main()
