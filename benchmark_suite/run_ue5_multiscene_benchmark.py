"""
AgentRender v5.1 — Multi-Scene Unreal Engine 5.9 Audited Benchmark Suite (4 Diverse Maps)
=========================================================================================
Benchmarks UE 5.9 C++ Zero-Copy + Metal 3.1 acceleration across 4 distinct scene archetypes:
  1. UE_S1_RelicShrine     (/Game/RelicShrine/RelicShrineMap — Hero shrine, 130 actors)
  2. UE_S2_IndoorGallery   (/Game/AgentRenderBench/UE_S2_IndoorGallery — Enclosed architectural gallery, spotlights)
  3. UE_S3_OutdoorSunset   (/Game/AgentRenderBench/UE_S3_OutdoorSunset — Golden-hour outdoor valley, SkyAtmosphere+Fog, 180+ actors)
  4. UE_S4_MegaStressCity  (/Game/AgentRenderBench/UE_S4_MegaStressCity — Dark multi-light cyberpunk city, 12 lights, 460+ actors)

For EVERY scene, measures:
  - UE_M0_PersistGPU 1080p vs AgentRender-UE5 Strict Full (Bit-Exact 100% native pixels)
  - AgentRender-UE5 Strict Sub-Frustum ROI 1080p (3 forward edits, full/inside/16px-seam/outside PSNR & 11x11 SSIM)
  - AgentRender-UE5 4K UHD (3840x2160) Strict Sub-Frustum ROI
  - AgentRender-UE5 1080p 24-Frame Video (TemporalROI vs M0_PersistGPU Video)
  - Generates a 3-column 1080p Triptych PNG for EVERY SINGLE SCENE!
"""
import json
import os
import platform
import statistics
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from agentrender import AgentRenderClient, RenderIntent
from agentrender.metrics import compute_image_metrics
from benchmark_suite.run_ue5_audited_benchmark import make_triptych, run_ue_cold_cli_once

UE_PROJECT = os.environ.get(
    "AR_UE_PROJECT",
    os.path.join(os.path.dirname(ROOT), "RelicShrineUE", "RelicShrineUE.uproject"),
)
OUT_ROOT = os.path.join(ROOT, "benchmark_suite", "v5_ue5_audited_results")
GAL_DIR = os.path.join(ROOT, "comparison_gallery")
os.makedirs(OUT_ROOT, exist_ok=True)
os.makedirs(GAL_DIR, exist_ok=True)

SCENES = [
    {
        "id": "UE_S1_RelicShrine",
        "map": "/Game/RelicShrine/RelicShrineMap",
        "target": "SM_Deck_Conduit_00",
        "move_delta": (12.0, 0.0, 8.0),
        "video_delta": [0.0, 2.5, 1.5],
        "desc": "Hero Shrine (Emissive + Bloom)",
    },
    {
        "id": "UE_S2_IndoorGallery",
        "map": "/Game/AgentRenderBench/UE_S2_IndoorGallery",
        "target": "AR_Target_Sculpture",
        "move_delta": (0.0, 18.0, 8.0),
        "video_delta": [0.0, 4.0, 1.5],
        "desc": "Indoor Architectural Gallery (Spotlights + Colonnade)",
    },
    {
        "id": "UE_S3_OutdoorSunset",
        "map": "/Game/AgentRenderBench/UE_S3_OutdoorSunset",
        "target": "AR_Target_Obelisk",
        "move_delta": (0.0, 22.0, 6.0),
        "video_delta": [0.0, 4.5, 1.0],
        "desc": "Outdoor Golden-Hour Valley (SkyAtmosphere + Fog + 180 Actors)",
    },
    {
        "id": "UE_S4_MegaStressCity",
        "map": "/Game/AgentRenderBench/UE_S4_MegaStressCity",
        "target": "AR_Target_CyberDrone",
        "move_delta": (0.0, 20.0, 10.0),
        "video_delta": [0.0, 4.0, 2.0],
        "desc": "Cyberpunk Multi-Light City (12 Point Lights + 460+ Actors)",
    },
]


def main():
    print("================ [UE 5.9 4-Scene Audited Benchmark Suite] ================", flush=True)
    cold_cli_ms = run_ue_cold_cli_once(OUT_ROOT)
    print(f"  [UE_M0_ColdCLI] 1080p cold subprocess: {cold_cli_ms:.1f} ms ({cold_cli_ms/1000.0:.2f}s)", flush=True)

    t_boot0 = time.perf_counter()
    cli, proc = AgentRenderClient.connect_or_spawn(
        UE_PROJECT,
        port=9925,
        out_dir=OUT_ROOT,
        ue_map=SCENES[0]["map"],
    )
    boot_ms = round((time.perf_counter() - t_boot0) * 1000.0, 2)
    ping = cli.ping()
    print(f"  [UE_Daemon] Booted in {boot_ms/1000:.2f}s | cpp_zerocopy={ping.get('cpp_zerocopy')} | metal_native={ping.get('metal_native')}", flush=True)

    W, H = 1920, 1080
    W4, H4 = 3840, 2160
    results = {}

    try:
        for idx, sc in enumerate(SCENES):
            sid = sc["id"]
            if idx > 0:
                r_load = cli._call({"op": "load_scene", "map": sc["map"]})
                assert r_load["ok"], f"Failed to load {sc['map']}: {r_load}"
                time.sleep(0.5)
            info = cli.inspect_scene(max_objects=5)
            n_actors = info["total_objects"]
            target = sc["target"]
            dx, dy, dz = sc["move_delta"]

            # 1. Warmup + M0_PersistGPU 1080p (3 runs)
            cli.render_explicit("ue_baseline", w=W, h=H, out=f"{sid}_warm.png")
            persist_runs = []
            for r in range(3):
                t0 = time.perf_counter()
                res_p = cli.render_explicit("ue_baseline", w=W, h=H, out=f"{sid}_m0_{r}.png")
                persist_runs.append(round((time.perf_counter() - t0) * 1000.0, 2))
            persist_med = round(statistics.median(persist_runs), 2)

            # 2. Strict Full-Frame 1080p (Bit-Exact C++ ZeroCopy + 8-Core PNG)
            sf_runs = []
            for r in range(3):
                t0 = time.perf_counter()
                res_sf = cli.render_explicit("cycles_opt", quality_mode="strict", w=W, h=H, out=f"{sid}_sf_{r}.png")
                sf_runs.append(round((time.perf_counter() - t0) * 1000.0, 2))
            sf_med = round(statistics.median(sf_runs), 2)
            sf_q = compute_image_metrics(res_sf["path"], res_p["path"])

            # 3. Strict Sub-Frustum ROI 1080p (3 forward edits, NO undo)
            cli.render_explicit("cycles_opt", quality_mode="strict", w=W, h=H, out=f"{sid}_base.png")
            roi_runs = []
            last_roi = None
            for step in range(3):
                cli.move(target, dx=dx, dy=dy, dz=dz)
                t0 = time.perf_counter()
                last_roi = cli.render_auto(RenderIntent.LOCAL_EDIT, quality_mode="strict", w=W, h=H, out=f"{sid}_roi_{step}.png")
                roi_runs.append(round((time.perf_counter() - t0) * 1000.0, 2))
                assert last_roi["ok"] and not last_roi.get("roi_promoted_to_full"), f"{sid} ROI promoted: {last_roi}"
            roi_med = round(statistics.median(roi_runs), 2)
            res_gt = cli.render_explicit("ue_baseline", w=W, h=H, out=f"{sid}_gt_edited.png")
            roi_q = compute_image_metrics(last_roi["path"], res_gt["path"], roi=last_roi.get("roi"), seam_width_px=16)

            # 3.5 Cross-Process POSIX Shared Memory Zero-Copy ROI (Strict + Turbo Tier 2)
            shm_strict_runs = []
            for step in range(3):
                cli.move(target, dx=dx * 0.3, dy=dy * 0.3, dz=dz * 0.3)
                t0 = time.perf_counter()
                r_shm = cli._call({
                    "op": "render", "mode": "cycles_roi", "quality_mode": "strict",
                    "output_format": "shm", "w": W, "h": H, "out": f"{sid}_shm_{step}.png",
                })
                arr_shm = cli.read_shm_frame(r_shm)
                shm_strict_runs.append(round((time.perf_counter() - t0) * 1000.0, 2))
                assert arr_shm.shape == (H, W, 4)
            shm_strict_med = round(statistics.median(shm_strict_runs), 2)

            cli._call({"op": "render", "mode": "cycles_opt", "quality_mode": "turbo", "output_format": "shm", "w": W, "h": H, "out": f"{sid}_tbase.png"})
            turbo_runs = []
            for step in range(3):
                cli.move(target, dx=dx * 0.3, dy=dy * 0.3, dz=dz * 0.3)
                t0 = time.perf_counter()
                r_tb = cli._call({
                    "op": "render", "mode": "cycles_roi", "quality_mode": "turbo",
                    "output_format": "shm", "w": W, "h": H, "out": f"{sid}_turbo_{step}.png",
                })
                arr_tb = cli.read_shm_frame(r_tb)
                turbo_runs.append(round((time.perf_counter() - t0) * 1000.0, 2))
                assert arr_tb.shape == (H, W, 4)
            turbo_med = round(statistics.median(turbo_runs), 2)

            # 4. 4K UHD (3840x2160) Strict Sub-Frustum ROI
            p4_runs = []
            for r in range(2):
                t0 = time.perf_counter()
                cli.render_explicit("ue_baseline", w=W4, h=H4, out=f"{sid}_m0_4k_{r}.png")
                p4_runs.append(round((time.perf_counter() - t0) * 1000.0, 2))
            p4_med = round(statistics.median(p4_runs), 2)

            cli.render_explicit("cycles_opt", quality_mode="strict", w=W4, h=H4, out=f"{sid}_base_4k.png")
            r4_runs = []
            last_r4 = None
            for step in range(2):
                cli.move(target, dx=dx * 0.5, dy=dy * 0.5, dz=dz * 0.5)
                t0 = time.perf_counter()
                last_r4 = cli.render_auto(RenderIntent.LOCAL_EDIT, quality_mode="strict", w=W4, h=H4, out=f"{sid}_roi_4k_{step}.png")
                r4_runs.append(round((time.perf_counter() - t0) * 1000.0, 2))
                assert last_r4["ok"] and not last_r4.get("roi_promoted_to_full"), f"{sid} 4K ROI promoted: {last_r4}"
            r4_med = round(statistics.median(r4_runs), 2)
            res_gt4 = cli.render_explicit("ue_baseline", w=W4, h=H4, out=f"{sid}_gt_4k.png")
            r4_q = compute_image_metrics(last_r4["path"], res_gt4["path"], roi=last_r4.get("roi"), seam_width_px=16)

            # 5. 1080p 24-Frame Video (TemporalROI vs M0_PersistGPU Video)
            v_m0 = cli._call({
                "op": "render_video", "mode": "video_baseline", "w": W, "h": H,
                "frame_start": 1, "frame_end": 24, "obj": target,
                "delta_per_frame": sc["video_delta"], "out_dir": f"ue_vid_m0_{sid}",
            })
            v_ar = cli._call({
                "op": "render_video", "mode": "video_temporal_roi", "w": W, "h": H,
                "frame_start": 1, "frame_end": 24, "obj": target,
                "delta_per_frame": sc["video_delta"], "out_dir": f"ue_vid_ar_{sid}",
            })
            v_tb = cli._call({
                "op": "render_video", "mode": "video_turbo_roi", "w": W, "h": H,
                "frame_start": 1, "frame_end": 24, "obj": target,
                "delta_per_frame": sc["video_delta"], "out_dir": f"ue_vid_tb_{sid}",
            })
            assert v_m0["ok"] and v_ar["ok"] and v_tb["ok"]
            v_psnrs, v_ssims = [], []
            for fa, fg in zip(v_ar["frames"], v_m0["frames"]):
                mq = compute_image_metrics(fa, fg)
                v_psnrs.append(mq["psnr_db"])
                v_ssims.append(mq["ssim"])
            vid_sp = round(v_m0["ms"] / max(1e-6, v_ar["ms"]), 2)
            vid_tb_sp = round(v_m0["ms"] / max(1e-6, v_tb["ms"]), 2)

            # 6. Generate 1080p Triptych for this scene
            trip_path = os.path.join(GAL_DIR, f"v5_compare_{sid}_1080p_StrictROI.png")
            make_triptych(
                res_gt["path"],
                last_roi["path"],
                trip_path,
                f"UE 5.9 {sid} M0_PersistGPU ({persist_med:.1f} ms | {n_actors} actors)",
                f"AgentRender-UE5 C++ ZeroCopy Strict ROI ({roi_med:.1f} ms, {persist_med/roi_med:.2f}x vs Persist / {cold_cli_ms/roi_med:.0f}x vs Cold)",
                roi=last_roi.get("roi"),
            )

            print(
                f"  [{sid} | {n_actors} actors] "
                f"Full={sf_med}ms ({persist_med/sf_med:.2f}x) | "
                f"ROI-PNG={roi_med}ms ({persist_med/roi_med:.2f}x, {roi_q['psnr_db']}dB) | "
                f"ROI-SHM={shm_strict_med}ms ({persist_med/shm_strict_med:.2f}x) | "
                f"Turbo-SHM={turbo_med}ms ({persist_med/turbo_med:.2f}x) | "
                f"4K-ROI={r4_med}ms ({p4_med/r4_med:.2f}x) | "
                f"24f-Strict={v_ar['fps']} FPS ({vid_sp}x, {statistics.mean(v_psnrs):.1f}dB) | "
                f"24f-Turbo={v_tb['fps']} FPS ({vid_tb_sp}x)",
                flush=True,
            )

            results[sid] = {
                "map": sc["map"],
                "desc": sc["desc"],
                "actors": n_actors,
                "target": target,
                "m0_persist_1080p_ms": persist_med,
                "strict_full_1080p_ms": sf_med,
                "strict_full_speedup_vs_persist": round(persist_med / sf_med, 2),
                "strict_full_psnr_db": sf_q["psnr_db"],
                "strict_full_mae": sf_q["mae"],
                "strict_roi_1080p_ms": roi_med,
                "strict_roi_sub_rt": last_roi.get("sub_rt_res"),
                "strict_roi_speedup_vs_persist": round(persist_med / roi_med, 2),
                "strict_roi_speedup_vs_cold": round(cold_cli_ms / roi_med, 1),
                "strict_roi_quality": roi_q,
                "strict_roi_shm_1080p_ms": shm_strict_med,
                "strict_roi_shm_speedup_vs_persist": round(persist_med / shm_strict_med, 2),
                "turbo_roi_shm_1080p_ms": turbo_med,
                "turbo_roi_shm_fps": round(1000.0 / max(1e-6, turbo_med), 1),
                "turbo_roi_shm_speedup_vs_persist": round(persist_med / turbo_med, 2),
                "turbo_roi_shm_speedup_vs_cold": round(cold_cli_ms / turbo_med, 1),
                "m0_persist_4k_ms": p4_med,
                "strict_roi_4k_ms": r4_med,
                "strict_roi_4k_speedup_vs_persist": round(p4_med / r4_med, 2),
                "strict_roi_4k_psnr_db": r4_q["psnr_db"],
                "strict_roi_4k_ssim": r4_q["ssim"],
                "video_24f_m0_fps": v_m0["fps"],
                "video_24f_ar_fps": v_ar["fps"],
                "video_24f_ar_ms_per_frame": v_ar["ms_per_frame"],
                "video_24f_speedup_vs_persist": vid_sp,
                "video_24f_speedup_vs_cold": round((cold_cli_ms * 24.0) / max(1e-6, v_ar["ms"]), 1),
                "video_24f_mean_psnr_db": round(statistics.mean(v_psnrs), 2),
                "video_24f_min_psnr_db": round(min(v_psnrs), 2),
                "video_24f_mean_ssim": round(statistics.mean(v_ssims), 4),
                "video_24f_turbo_fps": v_tb["fps"],
                "video_24f_turbo_ms_per_frame": v_tb["ms_per_frame"],
                "video_24f_turbo_speedup_vs_persist": vid_tb_sp,
                "video_24f_turbo_speedup_vs_cold": round((cold_cli_ms * 24.0) / max(1e-6, v_tb["ms"]), 1),
                "triptych_path": os.path.relpath(trip_path, ROOT),
            }

        manifest = {
            "backend": "Unreal Engine 5.9 Native C++ Zero-Copy + Apple Metal 3.1",
            "platform": platform.platform(),
            "cpp_zerocopy_plugin": bool(ping.get("cpp_zerocopy")),
            "m0_cold_cli_1080p_ms": cold_cli_ms,
            "daemon_boot_ms": boot_ms,
            "num_scenes": len(results),
            "scenes": results,
        }
        jpath = os.path.join(OUT_ROOT, "ue5_multiscene_audit_results.json")
        with open(jpath, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"[DONE] Saved 4-Scene UE 5.9 Benchmark Manifest -> {jpath}", flush=True)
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
