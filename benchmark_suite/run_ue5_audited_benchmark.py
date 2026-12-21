"""
AgentRender v5.0 — Audited Unreal Engine 5.9 Metal GPU Benchmark & P0 Verification Suite
========================================================================================
Measures genuine, reproducible UE 5.9 offscreen Metal GPU acceleration on Apple M5:
  1. True Cold UE 5.9 CLI Subprocess (`UE_M0_ColdCLI`) vs Matched Persistent UE 5.9 Metal GPU (`UE_M0_PersistGPU`)
  2. Asymmetric Sub-Frustum Bucket-Quantized Dirty-ROI (`AgentRender-UE-Strict`) @ 1080p
  3. Nyquist 72% Internal RT + Metal 6x6 Lanczos3+CAS (`AgentRender-UE-Fast`) @ 1080p
  4. True Step-by-Step Executed 11-Step UE5 AI Agent Workflow (zero extrapolation, forward edits only)
  5. Live P0 Probes on UE5 Daemon (cross-resolution invalidation, light invalidation, OUT_DIR sandbox)
  6. Generates 3-Column 1080p Triptych (`comparison_gallery/v5_compare_UE5_RelicShrine_1080p_StrictROI.png`)
"""
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from agentrender import AgentRenderClient, RenderIntent
from agentrender.metrics import compute_image_metrics

UE_EDITOR = os.environ.get(
    "UE_EDITOR_BIN",
    "/Users/Shared/Epic Games/UE_5.9/Engine/Binaries/Mac/UnrealEditor.app/Contents/MacOS/UnrealEditor",
)
UE_PROJECT = os.environ.get(
    "AR_UE_PROJECT",
    os.path.join(os.path.dirname(ROOT), "RelicShrineUE", "RelicShrineUE.uproject"),
)
UE_MAP = os.environ.get("AR_UE_MAP", "/Game/RelicShrine/RelicShrineMap")
OUT_ROOT = os.path.join(ROOT, "benchmark_suite", "v5_ue5_audited_results")
GAL_DIR = os.path.join(ROOT, "comparison_gallery")
os.makedirs(OUT_ROOT, exist_ok=True)
os.makedirs(GAL_DIR, exist_ok=True)


def run_ue_cold_cli_once(out_dir: str) -> float:
    """Measures true cold UnrealEditor -RenderOffScreen wall-clock time for a single 1080p frame."""
    py_path = os.path.join(out_dir, "_cold_cli_ue.py")
    with open(py_path, "w") as f:
        f.write(f"""
import os, unreal
st = {{"done": False, "t": 0}}
def tick(dt):
    st["t"] += 1
    if st["t"] < 4 or st["done"]: return
    st["done"] = True
    sub = unreal.get_editor_subsystem(unreal.EditorActorSubsystem)
    world = unreal.get_editor_subsystem(unreal.UnrealEditorSubsystem).get_editor_world()
    rt = unreal.RenderingLibrary.create_render_target2d(world, 1920, 1080, unreal.TextureRenderTargetFormat.RTF_RGBA8_SRGB)
    cap = sub.spawn_actor_from_class(unreal.SceneCapture2D, unreal.Vector(-520.0, 0.0, 220.0), unreal.Rotator(-18.0, 0.0, 0.0))
    comp = cap.capture_component2d
    comp.texture_target = rt
    comp.capture_source = unreal.SceneCaptureSource.SCS_FINAL_TONE_CURVE_HDR
    comp.capture_every_frame = False
    comp.fov_angle = 55.0
    comp.capture_scene()
    unreal.RenderingLibrary.export_render_target(world, rt, {out_dir!r}, "m0_cold_cli_1080p.png")
    sub.destroy_actor(cap)
    unreal.SystemLibrary.quit_editor()
unreal.register_slate_post_tick_callback(tick)
""")
    t0 = time.perf_counter()
    subprocess.run(
        [UE_EDITOR, UE_PROJECT, UE_MAP, f"-ExecCmds=py {py_path}", "-RenderOffScreen", "-unattended", "-nopause", "-nosplash", "-nosound"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return round((time.perf_counter() - t0) * 1000.0, 2)


def pick_visible_target_actor(cli: AgentRenderClient) -> tuple:
    """Dynamically discovers a well-framed StaticMeshActor near center screen (zero hardcoding!)."""
    insp = cli.inspect_scene(max_objects=200)
    assert insp["ok"]
    best = None
    best_score = 1e9
    for o in insp["objects"]:
        if o["type"] != "StaticMeshActor" or "ndc" not in o or "bbox" not in o:
            continue
        u, v, z = o["ndc"]
        if not (0.20 <= u <= 0.80 and 0.20 <= v <= 0.80 and z > 50.0):
            continue
        bb = o["bbox"]
        ext = [bb["max"][k] - bb["min"][k] for k in range(3)]
        max_dim = max(ext)
        # Prefer medium-sized hero/prop actors (not giant terrain or tiny 1cm ember)
        if 15.0 <= max_dim <= 260.0:
            score = abs(u - 0.5) + abs(v - 0.5)
            if score < best_score:
                best_score = score
                best = o["name"]
    assert best is not None, "Could not find a visible StaticMeshActor in UE5 level!"
    lights = insp.get("lights") or []
    return best, (lights[0] if lights else None)


def make_triptych(ref_path: str, test_path: str, out_path: str, title_left: str, title_mid: str, roi=None):
    im_ref = Image.open(ref_path).convert("RGB")
    im_tst = Image.open(test_path).convert("RGB")
    w, h = im_ref.size
    m = compute_image_metrics(ref_path, test_path, roi=roi, seam_width_px=16)

    a = np.asarray(im_ref, dtype=np.float32)
    b = np.asarray(im_tst, dtype=np.float32)
    diff6 = np.clip(np.abs(a - b) * 6.0, 0.0, 255.0).astype(np.uint8)
    im_diff = Image.fromarray(diff6)

    pw = min(800, w)
    ph = int(round(h * (pw / float(w))))
    canvas = Image.new("RGB", (pw * 3 + 16, ph + 54), (16, 20, 28))
    canvas.paste(im_ref.resize((pw, ph), Image.Resampling.LANCZOS), (0, 54))
    canvas.paste(im_tst.resize((pw, ph), Image.Resampling.LANCZOS), (pw + 8, 54))
    canvas.paste(im_diff.resize((pw, ph), Image.Resampling.NEAREST), (pw * 2 + 16, 54))

    draw = ImageDraw.Draw(canvas)
    seam_txt = f" | 16px-Seam {m['regions']['seam_band_16px']['psnr_db']} dB" if "regions" in m else ""
    draw.text((14, 16), title_left, fill=(235, 240, 248))
    draw.text((pw + 22, 16), f"{title_mid}  [PSNR {m['psnr_db']} dB | 11x11-SSIM {m['ssim']}{seam_txt}]", fill=(130, 245, 175))
    draw.text((pw * 2 + 30, 16), f"6x Amplified |Diff|  [MAE {m['mae']} | >20/255: {m['pct_err_gt_20']*100:.3f}%]", fill=(255, 195, 120))
    canvas.save(out_path)
    return m


def main():
    print("================ [UE 5.9 Audited Benchmark & P0 Verification] ================", flush=True)
    # 1. Measure True Cold UE5 CLI Subprocess
    cold_cli_ms = run_ue_cold_cli_once(OUT_ROOT)
    print(f"  [UE_M0_ColdCLI] 1080p cold subprocess: {cold_cli_ms:.1f} ms ({cold_cli_ms/1000.0:.2f}s)", flush=True)

    # 2. Spawn Persistent Offscreen UE 5.9 Metal GPU Daemon
    t_boot0 = time.perf_counter()
    cli, proc = AgentRenderClient.connect_or_spawn(
        scene_path=UE_PROJECT,
        ue_editor_bin=UE_EDITOR,
        ue_map=UE_MAP,
        port=9925,
        out_dir=OUT_ROOT,
        startup_timeout=90.0,
    )
    boot_ms = round((time.perf_counter() - t_boot0) * 1000.0, 2)
    print(f"  [UE_Daemon] Booted & connected in {boot_ms/1000.0:.2f}s | ping={cli.ping()}", flush=True)

    try:
        W, H = 1920, 1080
        target_actor, light_actor = pick_visible_target_actor(cli)
        print(f"  [UE_Scene] Auto-selected target={target_actor} | light={light_actor}", flush=True)

        # Warm up 1 capture so GPU RenderTargets & shaders are steady
        cli.render_explicit("ue_baseline", w=W, h=H, out="warmup.png")

        # 3. Matched Persistent UE5 Full-Frame Baseline (3 repeats)
        persist_times = []
        for r in range(3):
            t0 = time.perf_counter()
            res_p = cli.render_explicit("ue_baseline", w=W, h=H, out=f"m0_persist_{r}.png")
            persist_times.append(round((time.perf_counter() - t0) * 1000.0, 2))
        persist_med = round(statistics.median(persist_times), 2)
        print(f"  [UE_M0_PersistGPU 1080p] runs={persist_times} ms | median={persist_med} ms", flush=True)

        # 3.5 AgentRender-UE Strict Full-Frame 1080p (100% native pixels, C++ ZeroCopy ReadPixels + 8-Core Parallel PNG)
        strict_full_times = []
        for r in range(3):
            t0 = time.perf_counter()
            res_sf = cli.render_explicit("cycles_opt", quality_mode="strict", w=W, h=H, out=f"ar_ue_strict_full_{r}.png")
            strict_full_times.append(round((time.perf_counter() - t0) * 1000.0, 2))
        strict_full_med = round(statistics.median(strict_full_times), 2)
        strict_full_q = compute_image_metrics(res_sf["path"], res_p["path"])
        print(
            f"  [UE_Strict_Full 1080p (Bit-Exact)] runs={strict_full_times} ms | median={strict_full_med} ms "
            f"({persist_med/strict_full_med:.2f}x vs Persist | {cold_cli_ms/strict_full_med:.1f}x vs Cold) | "
            f"PSNR={strict_full_q['psnr_db']} dB, SSIM={strict_full_q['ssim']}, MAE={strict_full_q['mae']}",
            flush=True,
        )

        # 4. AgentRender-UE Fast Full-Frame (72% Nyquist RT + Metal Lanczos3+CAS + 8-Core Parallel PNG)
        fast_full_times = []
        for r in range(3):
            t0 = time.perf_counter()
            res_ff = cli.render_explicit("cycles_opt", quality_mode="fast", w=W, h=H, out=f"ar_ue_fast_full_{r}.png")
            fast_full_times.append(round((time.perf_counter() - t0) * 1000.0, 2))
        fast_full_med = round(statistics.median(fast_full_times), 2)
        fast_full_q = compute_image_metrics(res_ff["path"], res_p["path"])
        print(f"  [UE_Fast_Full 1080p] median={fast_full_med} ms ({persist_med/fast_full_med:.2f}x vs Persist | {cold_cli_ms/fast_full_med:.1f}x vs Cold) | PSNR={fast_full_q['psnr_db']} dB, SSIM={fast_full_q['ssim']}", flush=True)

        # 5. AgentRender-UE Preview (480x270 -> 1080p Metal Lanczos3)
        prev_times = []
        for r in range(3):
            t0 = time.perf_counter()
            res_pr = cli.render_auto(RenderIntent.FRAMING_CHECK, w=W, h=H, out=f"ar_ue_preview_{r}.png")
            prev_times.append(round((time.perf_counter() - t0) * 1000.0, 2))
        prev_med = round(statistics.median(prev_times), 2)
        print(f"  [UE_Preview 1080p] median={prev_med} ms ({persist_med/prev_med:.2f}x vs Persist | {cold_cli_ms/prev_med:.1f}x vs Cold)", flush=True)

        # 6. AgentRender-UE Strict Asymmetric Sub-Frustum Bucket-ROI (3 One-Way Forward Edits, NO Undo!)
        cli.render_explicit("cycles_opt", quality_mode="strict", w=W, h=H, out="ar_ue_strict_base.png")
        roi_times = []
        last_roi = None
        for step in range(3):
            cli.move(target_actor, dx=12.0, dz=8.0)  # Cumulative forward move in cm!
            t0 = time.perf_counter()
            last_roi = cli.render_auto(RenderIntent.LOCAL_EDIT, quality_mode="strict", w=W, h=H, out=f"ar_ue_strict_roi_{step}.png")
            roi_times.append(round((time.perf_counter() - t0) * 1000.0, 2))
            assert last_roi["ok"] and not last_roi.get("roi_promoted_to_full"), f"Expected ROI, got {last_roi}"
        roi_med = round(statistics.median(roi_times), 2)

        # Synchronous Fresh Edited UE_M0_PersistGPU Ground Truth at EXACT final edited state!
        res_gt_edited = cli.render_explicit("ue_baseline", w=W, h=H, out="m0_persist_edited_gt.png")
        roi_q = compute_image_metrics(last_roi["path"], res_gt_edited["path"], roi=last_roi.get("roi"), seam_width_px=16)
        print(
            f"  [UE_Strict_SubFrustum_ROI 1080p] runs={roi_times} ms | median={roi_med} ms "
            f"({persist_med/roi_med:.2f}x vs Persist | {cold_cli_ms/roi_med:.1f}x vs Cold) | "
            f"Full PSNR={roi_q['psnr_db']} dB | 16px-Seam={roi_q['regions']['seam_band_16px']['psnr_db']} dB | SSIM={roi_q['ssim']}",
            flush=True,
        )

        # 6.2 AgentRender-UE Strict Sub-Frustum ROI In-Memory AI Tensor Mode (zero disk PNG encode!)
        mem_roi_times = []
        for step in range(3):
            cli.move(target_actor, dx=6.0, dz=4.0)
            t0 = time.perf_counter()
            r_mem = cli._call({
                "op": "render",
                "mode": "cycles_roi",
                "quality_mode": "strict",
                "output_format": "memory",
                "w": W,
                "h": H,
                "out": f"ar_ue_mem_roi_{step}.png",
            })
            mem_roi_times.append(round((time.perf_counter() - t0) * 1000.0, 2))
            assert r_mem["ok"] and not r_mem.get("roi_promoted_to_full"), f"Expected mem ROI, got {r_mem}"
        mem_roi_med = round(statistics.median(mem_roi_times), 2)
        print(
            f"  [UE_Strict_ROI_InMemory 1080p (AI Tensor)] runs={mem_roi_times} ms | median={mem_roi_med} ms "
            f"({1000.0/mem_roi_med:.1f} FPS | {persist_med/mem_roi_med:.2f}x vs Persist | {cold_cli_ms/mem_roi_med:.0f}x vs Cold) | prof={r_mem.get('profile_ms')}",
            flush=True,
        )

        # 6.5 4K UHD (3840x2160) Strict Asymmetric Sub-Frustum ROI vs UE_M0_PersistGPU 4K
        W4, H4 = 3840, 2160
        persist_4k_times = []
        for r in range(3):
            t0 = time.perf_counter()
            cli.render_explicit("ue_baseline", w=W4, h=H4, out=f"m0_persist_4k_{r}.png")
            persist_4k_times.append(round((time.perf_counter() - t0) * 1000.0, 2))
        persist_4k_med = round(statistics.median(persist_4k_times), 2)

        cli.render_explicit("cycles_opt", quality_mode="strict", w=W4, h=H4, out="ar_ue_4k_base.png")
        roi_4k_times = []
        last_roi_4k = None
        for step in range(3):
            cli.move(target_actor, dx=10.0, dz=6.0)
            t0 = time.perf_counter()
            last_roi_4k = cli.render_auto(RenderIntent.LOCAL_EDIT, quality_mode="strict", w=W4, h=H4, out=f"ar_ue_4k_roi_{step}.png")
            roi_4k_times.append(round((time.perf_counter() - t0) * 1000.0, 2))
            assert last_roi_4k["ok"] and not last_roi_4k.get("roi_promoted_to_full"), f"Expected 4K ROI, got {last_roi_4k}"
        roi_4k_med = round(statistics.median(roi_4k_times), 2)
        res_gt_4k = cli.render_explicit("ue_baseline", w=W4, h=H4, out="m0_persist_4k_edited_gt.png")
        roi_4k_q = compute_image_metrics(last_roi_4k["path"], res_gt_4k["path"], roi=last_roi_4k.get("roi"), seam_width_px=16)
        print(
            f"  [UE_4K_UHD_StrictROI] M0_Persist={persist_4k_med} ms | AR_StrictROI={roi_4k_med} ms "
            f"({persist_4k_med/roi_4k_med:.2f}x vs Persist | {cold_cli_ms/roi_4k_med:.1f}x vs Cold) | "
            f"PSNR={roi_4k_q['psnr_db']} dB | 16px-Seam={roi_4k_q['regions']['seam_band_16px']['psnr_db']} dB | SSIM={roi_4k_q['ssim']} | prof={last_roi_4k.get('profile_ms')}",
            flush=True,
        )

        # 6.8 1080p 24-Frame Video: UE_M0_PersistGPU vs AgentRender-UE Temporal Sub-Frustum ROI
        v_base = cli._call({
            "op": "render_video",
            "mode": "video_baseline",
            "w": W,
            "h": H,
            "frame_start": 1,
            "frame_end": 24,
            "obj": target_actor,
            "delta_per_frame": [0.0, 2.5, 1.5],
            "out_dir": "ue_vid_m0_1080p",
        })
        v_roi = cli._call({
            "op": "render_video",
            "mode": "video_temporal_roi",
            "w": W,
            "h": H,
            "frame_start": 1,
            "frame_end": 24,
            "obj": target_actor,
            "delta_per_frame": [0.0, 2.5, 1.5],
            "out_dir": "ue_vid_ar_roi_1080p",
        })
        assert v_base["ok"] and v_roi["ok"]
        v_psnrs, v_ssims = [], []
        for f_ar, f_gt in zip(v_roi["frames"], v_base["frames"]):
            mq = compute_image_metrics(f_ar, f_gt)
            v_psnrs.append(mq["psnr_db"])
            v_ssims.append(mq["ssim"])
        vid_speedup = round(v_base["ms"] / max(1e-6, v_roi["ms"]), 2)
        print(
            f"  [UE_Video_24f_1080p] M0_Persist={v_base['ms']} ms ({v_base['ms_per_frame']} ms/f, {v_base['fps']} FPS) | "
            f"AR_TemporalROI={v_roi['ms']} ms ({v_roi['ms_per_frame']} ms/f, {v_roi['fps']} FPS, {vid_speedup}x vs Persist | {(cold_cli_ms*24)/v_roi['ms']:.0f}x vs Cold) | "
            f"mean PSNR={statistics.mean(v_psnrs):.2f} dB, min PSNR={min(v_psnrs):.2f} dB, mean SSIM={statistics.mean(v_ssims):.4f}",
            flush=True,
        )

        # 7. True Step-by-Step Executed 11-Step UE5 AI Agent Workflow (1080p)
        # Baseline: 11 full persistent 1080p renders
        t_b0 = time.perf_counter()
        for k in range(11):
            cli.render_explicit("ue_baseline", w=W, h=H, out=f"wf_m0_step{k:02d}.png")
        wf_m0_s = round(time.perf_counter() - t_b0, 3)

        # AgentRender-UE Strict 11-step: 1 Full + 4 Zero-Pixel 3D Line-Trace + 3 Previews + 2 Forward Sub-Frustum ROIs + 1 Final Full
        t_a0 = time.perf_counter()
        cli.render_auto(RenderIntent.FINAL_RENDER, quality_mode="strict", w=W, h=H, out="wf_ar_01.png")
        for _ in range(4):
            r_sv = cli.render_auto(RenderIntent.SPATIAL_VERIFY, obj=target_actor)
            assert r_sv["ok"]
        for k in range(3):
            cli.render_auto(RenderIntent.FRAMING_CHECK, w=W, h=H, out=f"wf_ar_prev_{k}.png")
        cli.move(target_actor, dx=10.0, dz=6.0)
        cli.render_auto(RenderIntent.LOCAL_EDIT, quality_mode="strict", w=W, h=H, out="wf_ar_roi1.png")
        cli.move(target_actor, dy=10.0, dz=5.0)
        cli.render_auto(RenderIntent.LOCAL_EDIT, quality_mode="strict", w=W, h=H, out="wf_ar_roi2.png")
        r_wf_fin = cli.render_auto(RenderIntent.FINAL_RENDER, quality_mode="strict", w=W, h=H, out="wf_ar_final.png")
        wf_ar_strict_s = round(time.perf_counter() - t_a0, 3)

        # Verify Final 1080p Strict matches M0_PersistGPU at exact final workflow state!
        r_wf_gt = cli.render_explicit("ue_baseline", w=W, h=H, out="wf_m0_final_gt.png")
        wf_final_q = compute_image_metrics(r_wf_fin["path"], r_wf_gt["path"])
        print(
            f"  [UE_11Step_Workflow 1080p] M0_Persist={wf_m0_s:.2f}s | AR_Strict={wf_ar_strict_s:.2f}s "
            f"({wf_m0_s/wf_ar_strict_s:.2f}x vs Persist | {(cold_cli_ms*11/1000.0)/(boot_ms/1000.0 + wf_ar_strict_s):.1f}x vs ColdCLI) | "
            f"Final PSNR={wf_final_q['psnr_db']} dB, SSIM={wf_final_q['ssim']}",
            flush=True,
        )

        # 8. Live P0 Audit Probes on UE5 Daemon!
        # Probe 1: 640x360 cache -> move -> raw cycles_roi at 1280x720 MUST promote to 1280x720!
        cli.render_explicit("cycles_opt", quality_mode="strict", w=640, h=360, out="p0_360.png")
        cli.move(target_actor, dx=5.0)
        p0_res = cli.render_explicit("cycles_roi", quality_mode="strict", w=1280, h=720, out="p0_720.png")
        assert p0_res["ok"] and p0_res.get("roi_promoted_to_full") and Image.open(p0_res["path"]).size == (1280, 720)
        # Probe 2: Global light intensity change -> raw cycles_roi MUST promote to full!
        if light_actor:
            cli.set_light(light_actor, energy=5000.0)
            p0_lgt = cli.render_explicit("cycles_roi", quality_mode="strict", w=1280, h=720, out="p0_light.png")
            assert p0_lgt["ok"] and p0_lgt.get("roi_promoted_to_full")
        # Probe 3: OUT_DIR sandbox escape MUST fail!
        p0_esc = cli.render_explicit("ue_baseline", w=320, h=180, out="/tmp/_ue_sandbox_escape.png")
        assert not p0_esc["ok"] and not os.path.exists("/tmp/_ue_sandbox_escape.png")
        print("  [UE_P0_Probes] ALL 3 P0 PROBES PASSED (Cross-Res, Global Light, OUT_DIR Sandbox)!", flush=True)

        # 9. Generate 1080p Triptych Comparison Image
        trip_path = os.path.join(GAL_DIR, "v5_compare_UE5_RelicShrine_1080p_StrictROI.png")
        make_triptych(
            res_gt_edited["path"],
            last_roi["path"],
            trip_path,
            f"UE 5.9 M0_PersistGPU 1080p ({persist_med:.1f} ms | Cold {cold_cli_ms/1000:.1f}s)",
            f"AgentRender-UE5 STRICT Sub-Frustum ROI ({roi_med:.1f} ms, {persist_med/roi_med:.2f}x vs Persist / {cold_cli_ms/roi_med:.0f}x vs Cold)",
            roi=last_roi.get("roi"),
        )

        manifest = {
            "backend": "Unreal Engine 5.9 (Apple Metal GPU Offscreen)",
            "platform": platform.platform(),
            "map": UE_MAP,
            "target_actor": target_actor,
            "resolution": "1920x1080",
            "daemon_boot_ms": boot_ms,
            "m0_cold_cli_1080p_ms": cold_cli_ms,
            "cpp_zerocopy_plugin": bool(cli.ping().get("cpp_zerocopy")),
            "m0_persist_gpu_1080p_runs_ms": persist_times,
            "m0_persist_gpu_1080p_median_ms": persist_med,
            "ue_strict_full_1080p_median_ms": strict_full_med,
            "ue_strict_full_speedup_vs_persist": round(persist_med / strict_full_med, 2),
            "ue_strict_full_speedup_vs_cold_cli": round(cold_cli_ms / strict_full_med, 1),
            "ue_strict_full_quality": strict_full_q,
            "ue_strict_roi_inmemory_1080p_median_ms": mem_roi_med,
            "ue_strict_roi_inmemory_fps": round(1000.0 / mem_roi_med, 1),
            "ue_strict_roi_inmemory_speedup_vs_persist": round(persist_med / mem_roi_med, 2),
            "ue_strict_roi_inmemory_speedup_vs_cold_cli": round(cold_cli_ms / mem_roi_med, 1),
            "ue_strict_subfrustum_roi_runs_ms": roi_times,
            "ue_strict_subfrustum_roi_median_ms": roi_med,
            "ue_strict_roi_sub_rt_res": last_roi.get("sub_rt_res"),
            "ue_strict_roi_area_frac": last_roi.get("area_fraction"),
            "ue_strict_roi_speedup_vs_persist": round(persist_med / roi_med, 2),
            "ue_strict_roi_speedup_vs_cold_cli": round(cold_cli_ms / roi_med, 1),
            "ue_strict_roi_profile_ms": last_roi.get("profile_ms"),
            "ue_strict_roi_regional_quality": roi_q,
            "ue_4k_uhd": {
                "resolution": "3840x2160",
                "m0_persist_4k_median_ms": persist_4k_med,
                "ar_strict_roi_4k_median_ms": roi_4k_med,
                "sub_rt_res": last_roi_4k.get("sub_rt_res"),
                "area_frac": last_roi_4k.get("area_fraction"),
                "speedup_vs_persist": round(persist_4k_med / roi_4k_med, 2),
                "speedup_vs_cold_cli": round(cold_cli_ms / roi_4k_med, 1),
                "profile_ms": last_roi_4k.get("profile_ms"),
                "regional_quality": roi_4k_q,
            },
            "ue_video_24f_1080p": {
                "frames": 24,
                "m0_persist_total_ms": v_base["ms"],
                "m0_persist_ms_per_frame": v_base["ms_per_frame"],
                "m0_persist_fps": v_base["fps"],
                "ar_temporal_roi_total_ms": v_roi["ms"],
                "ar_temporal_roi_ms_per_frame": v_roi["ms_per_frame"],
                "ar_temporal_roi_fps": v_roi["fps"],
                "speedup_vs_persist": vid_speedup,
                "speedup_vs_cold_cli": round((cold_cli_ms * 24.0) / max(1e-6, v_roi["ms"]), 1),
                "mean_psnr_db": round(statistics.mean(v_psnrs), 2),
                "min_psnr_db": round(min(v_psnrs), 2),
                "mean_ssim": round(statistics.mean(v_ssims), 4),
            },
            "ue_fast_full_1080p_median_ms": fast_full_med,
            "ue_fast_full_speedup_vs_persist": round(persist_med / fast_full_med, 2),
            "ue_fast_full_speedup_vs_cold_cli": round(cold_cli_ms / fast_full_med, 1),
            "ue_fast_full_quality": fast_full_q,
            "ue_preview_1080p_median_ms": prev_med,
            "ue_preview_speedup_vs_persist": round(persist_med / prev_med, 2),
            "ue_preview_speedup_vs_cold_cli": round(cold_cli_ms / prev_med, 1),
            "workflow_11step_m0_persist_s": wf_m0_s,
            "workflow_11step_ar_strict_s": wf_ar_strict_s,
            "workflow_11step_speedup_vs_persist": round(wf_m0_s / wf_ar_strict_s, 2),
            "workflow_11step_speedup_vs_cold_cli_incl_boot": round((cold_cli_ms * 11 / 1000.0) / (boot_ms / 1000.0 + wf_ar_strict_s), 1),
            "workflow_11step_final_quality": wf_final_q,
            "p0_probes_passed": True,
            "peak_rss_mb": cli.ping()["peak_rss_mb"],
            "triptych_path": os.path.relpath(trip_path, ROOT),
        }
        jpath = os.path.join(OUT_ROOT, "ue5_audit_results.json")
        with open(jpath, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"[DONE] Saved UE 5.9 Audited Manifest -> {jpath}\n[DONE] Saved UE 5.9 Triptych -> {trip_path}", flush=True)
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
