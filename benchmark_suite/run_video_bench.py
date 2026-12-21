"""
AgentRender-Bench — Multi-Frame Video Rendering Benchmark (720p HD, 16 Frames)
==============================================================================
Evaluates two canonical 3D video rendering regimes with exact per-frame PSNR/SSIM
and real H.264 .mp4 output:
  - V1 (Static-Camera Dynamic-Action Video):
      Hero object smoothly animates inside S2_Indoor_CornellGlass & S5_Mega_CathedralForest.
      Compares M0 Baseline vs M1 Persistent-GPU Opt vs M2 Temporal Dirty-ROI Video.
  - V2 (Moving-Camera Cinematic Video):
      Full camera dolly/orbit inside S1_Outdoor_Foliage (482-obj real photogrammetry).
      Compares M0 Baseline vs M1 Persistent-GPU Opt vs M2 Keyframed Adaptive-Budget Video.

Outputs:
  - benchmark_suite/video_results/video_results.json
  - benchmark_suite/video_results/video_report.md
  - benchmark_suite/video_results/<task>/*.mp4
"""
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from agentrender import AgentRenderClient
from agentrender.metrics import compute_image_metrics

BLENDER_BIN = "/Applications/Blender.app/Contents/MacOS/Blender"
DAEMON_SCRIPT = os.path.join(ROOT, "agentrender", "backends", "blender_daemon.py")
SCENES_DIR = os.path.join(ROOT, "benchmark_suite", "scenes")
OUT_ROOT = os.path.join(ROOT, "benchmark_suite", "video_results")
os.makedirs(OUT_ROOT, exist_ok=True)


def wait_for_daemon(cli, timeout=40.0):
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            r = cli.ping()
            if r.get("ok"):
                return r
        except Exception:
            time.sleep(0.4)
    raise RuntimeError("Timed out waiting for Blender daemon.")


def prepare_animated_scene(src_blend, dst_blend, target_obj, frames=16):
    """Add smooth sinusoidal hero animation (loc + rot) for Static-Camera Video benchmark."""
    py = f"""
import bpy, math
bpy.ops.wm.open_mainfile(filepath={src_blend!r})
o = bpy.data.objects.get({target_obj!r})
if o:
    base = o.location.copy()
    o.animation_data_clear()
    for f in range(1, {frames} + 1):
        t = (f - 1) / max(1, {frames} - 1)
        o.location.x = base.x + 0.14 * math.sin(t * 2.0 * math.pi)
        o.location.z = base.z + 0.08 * math.sin(t * 2.0 * math.pi)
        o.rotation_euler.z = t * 0.5 * math.pi
        o.keyframe_insert(data_path='location', frame=f)
        o.keyframe_insert(data_path='rotation_euler', frame=f)
bpy.ops.wm.save_as_mainfile(filepath={dst_blend!r})
"""
    subprocess.run([BLENDER_BIN, "-b", "--python-expr", py], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def compare_sequences(paths_test, paths_ref):
    psnrs, ssims = [], []
    for pt, pr in zip(paths_test, paths_ref):
        m = compute_image_metrics(pt, pr)
        if m["psnr_db"] is not None:
            psnrs.append(m["psnr_db"])
        if m["ssim"] is not None:
            ssims.append(m["ssim"])
    return {
        "mean_psnr_db": round(sum(psnrs) / len(psnrs), 2) if psnrs else None,
        "min_psnr_db": round(min(psnrs), 2) if psnrs else None,
        "mean_ssim": round(sum(ssims) / len(ssims), 4) if ssims else None,
        "min_ssim": round(min(ssims), 4) if ssims else None,
    }


def eval_video_task(task, port, cached_m0=None):
    tid = task["id"]
    out_dir = os.path.join(OUT_ROOT, tid)
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n================ [Video: {tid}] {task['desc']} ================", flush=True)

    blend_path = task["blend"]
    if task.get("animate_hero"):
        anim_blend = os.path.join(out_dir, f"{tid}_anim.blend")
        if not os.path.exists(anim_blend):
            prepare_animated_scene(blend_path, anim_blend, task["moving_objs"][0], frames=task["frame_end"] - task["frame_start"] + 1)
        blend_path = anim_blend

    proc = subprocess.Popen(
        [
            BLENDER_BIN, "-b", blend_path,
            "-P", DAEMON_SCRIPT, "--",
            "--port", str(port), "--out", out_dir,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    cli = AgentRenderClient(port=port, timeout=900.0)
    try:
        ping = wait_for_daemon(cli)
        if task.get("static_prefixes"):
            cli.lock_static_bvh(task["static_prefixes"])

        common = dict(
            frame_start=task["frame_start"],
            frame_end=task["frame_end"],
            w=task["w"],
            h=task["h"],
            samples=task["samples"],
            motion_blur=False,
        )

        m0_frame_paths = [
            os.path.join(out_dir, "m0_baseline", f"frame_{f:04d}.png")
            for f in range(task["frame_start"], task["frame_end"] + 1)
        ]
        if cached_m0 and tid in cached_m0 and all(os.path.exists(p) for p in m0_frame_paths):
            r_m0 = {
                "frames": len(m0_frame_paths),
                "frame_paths": m0_frame_paths,
                "ms": cached_m0[tid] * 1000.0,
                "mp4_path": os.path.join(out_dir, "m0_baseline.mp4"),
            }
            print(f"  [M0] Reusing verified video_baseline: {cached_m0[tid]:.2f}s", flush=True)
        else:
            print("  [M0] Rendering video_baseline...", flush=True)
            r_m0 = cli.render_video("video_baseline", prefix="m0_baseline", mux_mp4=True, **common)
            print(f"    M0: {r_m0['ms']/1000.0:.2f}s ({r_m0['ms_per_frame']:.1f} ms/frame)", flush=True)

        # Shader-safe static scene-graph compaction
        cstats = cli.compact_static_graph(protected=task.get("protected", []))
        print(f"  [Compact] {cstats}", flush=True)

        print("  [M1] Rendering video_opt (Persistent GPU + Ultra-Lossless Stack)...", flush=True)
        r_m1 = cli.render_video("video_opt", prefix="m1_opt", mux_mp4=True, **common)
        print(f"    M1: {r_m1['ms']/1000.0:.2f}s ({r_m1['ms_per_frame']:.1f} ms/frame)", flush=True)

        m2_mode = task.get("m2_mode", "video_auto")
        print(f"  [M2] Rendering {m2_mode}...", flush=True)
        m2_kwargs = dict(common)
        m2_kwargs["pad"] = task.get("pad", 0.045)
        m2_kwargs["keyframe_interval"] = 4
        r_m2 = cli.render_video(m2_mode, prefix=f"m2_{m2_mode}", mux_mp4=True, **m2_kwargs)
        print(f"    M2: {r_m2['ms']/1000.0:.2f}s ({r_m2['ms_per_frame']:.1f} ms/frame)", flush=True)

        fid_m1 = compare_sequences(r_m1["frame_paths"], r_m0["frame_paths"])
        fid_m2_vs_m0 = compare_sequences(r_m2["frame_paths"], r_m0["frame_paths"])
        fid_m2_vs_m1 = compare_sequences(r_m2["frame_paths"], r_m1["frame_paths"])

        m0_s = r_m0["ms"] / 1000.0
        m1_s = r_m1["ms"] / 1000.0
        m2_s = r_m2["ms"] / 1000.0

        row = {
            "task_id": tid,
            "regime": task["regime"],
            "res": f"{task['w']}x{task['h']}",
            "frames": r_m0["frames"],
            "samples": task["samples"],
            "objects": ping.get("objects", 0),
            "m0_total_s": round(m0_s, 2),
            "m1_total_s": round(m1_s, 2),
            "m2_total_s": round(m2_s, 2),
            "m2_mode": m2_mode,
            "m2_mean_roi_area_frac": r_m2.get("mean_roi_area_frac", 1.0),
            "speedup_m1_vs_m0": round(m0_s / m1_s, 2),
            "speedup_m2_vs_m0": round(m0_s / m2_s, 2),
            "m1_vs_m0": fid_m1,
            "m2_vs_m0": fid_m2_vs_m0,
            "m2_vs_m1": fid_m2_vs_m1,
            "m0_mp4": r_m0.get("mp4_path"),
            "m1_mp4": r_m1.get("mp4_path"),
            "m2_mp4": r_m2.get("mp4_path"),
        }
        print(json.dumps(row, indent=2), flush=True)
        cli.shutdown()
        return row
    finally:
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def main():
    tasks = [
        {
            "id": "V1a_StaticCam_CornellGlass",
            "regime": "Static-Camera Dynamic-Action",
            "desc": "12-frame 720p animated hero in refractive glass Cornell studio",
            "blend": os.path.join(SCENES_DIR, "S2_Indoor_CornellGlass.blend"),
            "frame_start": 1,
            "frame_end": 12,
            "w": 1280,
            "h": 720,
            "samples": 24,
            "animate_hero": True,
            "moving_objs": ["Hero_Target"],
            "protected": ["Hero_Target", "Support_Pedestal"],
            "static_prefixes": [],
            "m2_mode": "video_auto",
            "pad": 0.045,
        },
        {
            "id": "V1b_StaticCam_MegaCathedral",
            "regime": "Static-Camera Dynamic-Action",
            "desc": "12-frame 720p animated relic in 1,071-obj Gothic Cathedral Forest",
            "blend": os.path.join(SCENES_DIR, "S5_Mega_CathedralForest.blend"),
            "frame_start": 1,
            "frame_end": 12,
            "w": 1280,
            "h": 720,
            "samples": 24,
            "animate_hero": True,
            "moving_objs": ["Hero_Target"],
            "protected": ["Hero_Target", "Support_Pedestal"],
            "static_prefixes": ["Fern_", "Shrub_"],
            "m2_mode": "video_auto",
            "pad": 0.045,
        },
        {
            "id": "V2_MovingCam_PhotorealForest",
            "regime": "Moving-Camera Cinematic (Dynamic Particles + DoF)",
            "desc": "12-frame 720p moving camera in 482-obj real photogrammetry misty forest",
            "blend": os.path.join(SCENES_DIR, "S1_Outdoor_Foliage.blend"),
            "frame_start": 65,
            "frame_end": 76,
            "w": 1280,
            "h": 720,
            "samples": 24,
            "animate_hero": False,
            "moving_objs": [],
            "protected": ["BrassLantern_0", "BrassLantern_1", "LanternRock_0"],
            "static_prefixes": ["Fern_", "Shrub_"],
            "m2_mode": "video_auto",
        },
    ]

    reuse_m0 = "--reuse-m0" in sys.argv
    cached_m0 = {}
    jpath_existing = os.path.join(OUT_ROOT, "video_results.json")
    if reuse_m0 and os.path.exists(jpath_existing):
        with open(jpath_existing) as f:
            prev = json.load(f)
        for r in prev.get("results", []):
            cached_m0[r["task_id"]] = r["m0_total_s"]

    rows = []
    base_port = 9950
    for i, t in enumerate(tasks):
        rows.append(eval_video_task(t, base_port + i, cached_m0=cached_m0))

    mean_m1_sp = round(sum(r["speedup_m1_vs_m0"] for r in rows) / len(rows), 2)
    mean_m2_sp = round(sum(r["speedup_m2_vs_m0"] for r in rows) / len(rows), 2)
    mean_m2_psnr = round(sum(r["m2_vs_m0"]["mean_psnr_db"] for r in rows) / len(rows), 2)
    mean_m2_ssim = round(sum(r["m2_vs_m0"]["mean_ssim"] for r in rows) / len(rows), 4)

    summary = {
        "benchmark": "AgentRender-Bench Video (1280x720 HD, 12 Frames @ 24 spp)",
        "hardware": "Apple M5 / 16 GB Unified Memory (Metal GPU + Albedo/Normal GPU OIDN)",
        "results": rows,
        "aggregate": {
            "mean_speedup_m1_vs_m0": mean_m1_sp,
            "mean_speedup_m2_vs_m0": mean_m2_sp,
            "mean_m2_vs_m0_psnr_db": mean_m2_psnr,
            "mean_m2_vs_m0_ssim": mean_m2_ssim,
        },
    }

    jpath = os.path.join(OUT_ROOT, "video_results.json")
    with open(jpath, "w") as f:
        json.dump(summary, f, indent=2)

    lines = [
        "# AgentRender-Bench — Multi-Frame Video Rendering Report (720p HD, 12 Frames)",
        "",
        "**Hardware:** Apple M5 / 16 GB Unified Memory (Cycles Metal GPU, 1280×720, 24 spp, H.264 `.mp4` output)",
        "",
        "| Video Task | Regime | M0 Baseline (s) | M1 Persistent-Opt (s) | M2 Ours (s) | Speedup (M1) | **Speedup (M2 Ours)** | Mean PSNR vs M0 | Mean SSIM vs M0 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['task_id']}` | {r['regime']} | {r['m0_total_s']:.2f} | {r['m1_total_s']:.2f} | "
            f"**{r['m2_total_s']:.2f}** | {r['speedup_m1_vs_m0']:.2f}x | **{r['speedup_m2_vs_m0']:.2f}x** | "
            f"{r['m2_vs_m0']['mean_psnr_db']:.2f} dB (min {r['m2_vs_m0']['min_psnr_db']:.2f}) | {r['m2_vs_m0']['mean_ssim']:.4f} |"
        )
    lines.append(
        f"| **Mean ({len(rows)} Videos)** | — | — | — | — | **{mean_m1_sp:.2f}x** | **{mean_m2_sp:.2f}x** | **{mean_m2_psnr:.2f} dB** | **{mean_m2_ssim:.4f}** |"
    )

    mpath = os.path.join(OUT_ROOT, "video_report.md")
    with open(mpath, "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n" + "\n".join(lines))
    print(f"\nSaved: {jpath}\nSaved: {mpath}")


if __name__ == "__main__":
    main()
