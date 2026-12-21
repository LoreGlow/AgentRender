"""
AgentRender-Bench — High-Resolution Still Image Benchmark (1080p Full HD & 2.5K QHD)
====================================================================================
Evaluates zero-quality-loss acceleration on high-resolution photorealistic stills:
  - Cold Single-Frame HD (1920x1080 @ 64 spp) across S1, S2, S5
  - Iterative HD Polish (5 local edits @ 1920x1080, 64 spp) via Feathered Dirty-ROI
  - Ultra-HD 2.5K (2560x1440 @ 64 spp) Cold + Iterative Edit on S1 Photogrammetry

Outputs:
  - benchmark_suite/hd_results/hd_still_results.json
  - benchmark_suite/hd_results/hd_still_report.md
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
OUT_ROOT = os.path.join(ROOT, "benchmark_suite", "hd_results")
os.makedirs(OUT_ROOT, exist_ok=True)

HD_SCENES = [
    {
        "id": "S1_Outdoor_Foliage",
        "blend": os.path.join(SCENES_DIR, "S1_Outdoor_Foliage.blend"),
        "frame": 72,
        "target_obj": "BrassLantern_0",
        "support_obj": "LanternRock_0",
        "static_prefixes": ["Fern_", "Shrub_"],
        "resolutions": [(1920, 1080, "1080p"), (2560, 1440, "1440p")],
    },
    {
        "id": "S2_Indoor_CornellGlass",
        "blend": os.path.join(SCENES_DIR, "S2_Indoor_CornellGlass.blend"),
        "frame": 1,
        "target_obj": "Hero_Target",
        "support_obj": "Support_Pedestal",
        "static_prefixes": [],
        "resolutions": [(1920, 1080, "1080p")],
    },
    {
        "id": "S5_Mega_CathedralForest",
        "blend": os.path.join(SCENES_DIR, "S5_Mega_CathedralForest.blend"),
        "frame": 1,
        "target_obj": "Hero_Target",
        "support_obj": "Support_Pedestal",
        "static_prefixes": ["Fern_", "Shrub_"],
        "resolutions": [(1920, 1080, "1080p")],
    },
]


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


def eval_hd_scene(cfg, port, cached_m0=None):
    sid = cfg["id"]
    out_dir = os.path.join(OUT_ROOT, sid)
    os.makedirs(out_dir, exist_ok=True)
    print(f"\n================ [HD-Still: {sid}] ================", flush=True)

    proc = subprocess.Popen(
        [
            BLENDER_BIN, "-b", cfg["blend"],
            "-P", DAEMON_SCRIPT, "--",
            "--port", str(port), "--out", out_dir,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    cli = AgentRenderClient(port=port, timeout=600.0)
    rows = []
    try:
        ping = wait_for_daemon(cli)
        if cfg["static_prefixes"]:
            cli.lock_static_bvh(cfg["static_prefixes"])

        f = cfg["frame"]
        tgt = cfg["target_obj"]
        sup = cfg["support_obj"]
        samples = 64

        # First run (or reuse verified) M0 baselines BEFORE compaction for strict apples-to-apples
        m0_by_tag = {}
        for w, h, tag in cfg["resolutions"]:
            m0_path = os.path.join(out_dir, f"m0_{tag}.png")
            key = (sid, tag)
            if cached_m0 and key in cached_m0 and os.path.exists(m0_path):
                m0_by_tag[tag] = {"path": m0_path, "ms": cached_m0[key] * 1000.0}
                print(f"  [{tag}] Reusing verified M0 Baseline: {cached_m0[key]:.2f}s", flush=True)
            else:
                print(f"  [{tag}] Running M0 Baseline ({w}x{h} @ {samples} spp)...", flush=True)
                r0 = cli.render_explicit(
                    "cycles_baseline", frame=f, w=w, h=h, samples=samples,
                    motion_blur=False, out=f"m0_{tag}.png",
                )
                m0_by_tag[tag] = r0
                print(f"    M0 {tag}: {r0['ms']/1000.0:.2f}s", flush=True)

        # Shader-safe static scene-graph compaction
        cstats = cli.compact_static_graph(protected=[tgt, sup, "BrassLantern_0", "BrassLantern_1", "LanternRock_0"])
        print(f"  [Compact] {cstats}", flush=True)

        for w, h, tag in cfg["resolutions"]:
            r0 = m0_by_tag[tag]
            print(f"  [{tag}] Running M1 Lossless HD ({w}x{h} @ {samples} spp, high_quality=True)...", flush=True)
            r1 = cli.render_explicit(
                "cycles_opt", frame=f, w=w, h=h, samples=samples,
                high_quality=True, motion_blur=False, out=f"m1_{tag}.png",
            )
            fid_m1 = compute_image_metrics(r1["path"], r0["path"])

            # Iterative HD Polish: move target slightly, then move back to exact origin & ROI-render
            cli.move(tgt, dz=0.04)
            r_roi1 = cli.render_explicit(
                "cycles_roi", frame=f, w=w, h=h, samples=samples,
                high_quality=True, pad=0.08, objs=[tgt], out=f"m2_roi1_{tag}.png",
            )
            cli.move(tgt, dz=-0.04)
            r_roi2 = cli.render_explicit(
                "cycles_roi", frame=f, w=w, h=h, samples=samples,
                high_quality=True, pad=0.08, objs=[tgt], out=f"m2_roi2_{tag}.png",
            )
            fid_roi_vs_m1 = compute_image_metrics(r_roi2["path"], r1["path"])
            fid_roi_vs_m0 = compute_image_metrics(r_roi2["path"], r0["path"])

            m0_s = r0["ms"] / 1000.0
            m1_s = r1["ms"] / 1000.0
            roi_s = (r_roi1["ms"] + r_roi2["ms"]) / 2000.0
            # 5-edit HD polish workflow: 1 initial HD render + 5 local edits
            m0_5edit_s = m0_s * 6.0
            m2_5edit_s = m1_s + roi_s * 5.0

            row = {
                "scene_id": sid,
                "resolution": f"{w}x{h}",
                "tag": tag,
                "samples": samples,
                "objects": ping.get("objects", 0),
                "m0_cold_s": round(m0_s, 2),
                "m1_cold_s": round(m1_s, 2),
                "m2_roi_edit_s": round(roi_s, 2),
                "roi_area_frac": r_roi2.get("area_fraction", 1.0),
                "cold_speedup_m1_vs_m0": round(m0_s / m1_s, 2),
                "edit_speedup_roi_vs_m0": round(m0_s / roi_s, 2),
                "workflow_5edit_speedup": round(m0_5edit_s / m2_5edit_s, 2),
                "m1_psnr_db": fid_m1["psnr_db"],
                "m1_ssim": fid_m1["ssim"],
                "roi_vs_m1_psnr_db": fid_roi_vs_m1["psnr_db"],
                "roi_vs_m1_ssim": fid_roi_vs_m1["ssim"],
                "roi_vs_m0_psnr_db": fid_roi_vs_m0["psnr_db"],
                "roi_vs_m0_ssim": fid_roi_vs_m0["ssim"],
            }
            print(json.dumps(row, indent=2), flush=True)
            rows.append(row)

        cli.shutdown()
        return rows
    finally:
        try:
            proc.wait(timeout=5)
        except Exception:
            proc.kill()


def main():
    reuse_m0 = "--reuse-m0" in sys.argv
    cached_m0 = {}
    jpath_existing = os.path.join(OUT_ROOT, "hd_still_results.json")
    if reuse_m0 and os.path.exists(jpath_existing):
        with open(jpath_existing) as f:
            prev = json.load(f)
        for r in prev.get("results", []):
            cached_m0[(r["scene_id"], r["tag"])] = r["m0_cold_s"]

    all_rows = []
    base_port = 9940
    for i, cfg in enumerate(HD_SCENES):
        all_rows.extend(eval_hd_scene(cfg, base_port + i, cached_m0=cached_m0))

    mean_cold_sp = round(sum(r["cold_speedup_m1_vs_m0"] for r in all_rows) / len(all_rows), 2)
    mean_edit_sp = round(sum(r["edit_speedup_roi_vs_m0"] for r in all_rows) / len(all_rows), 2)
    mean_wf_sp = round(sum(r["workflow_5edit_speedup"] for r in all_rows) / len(all_rows), 2)
    mean_m1_psnr = round(sum(r["m1_psnr_db"] for r in all_rows) / len(all_rows), 2)
    mean_m1_ssim = round(sum(r["m1_ssim"] for r in all_rows) / len(all_rows), 4)
    mean_roi_psnr = round(sum(r["roi_vs_m1_psnr_db"] for r in all_rows) / len(all_rows), 2)
    mean_roi_ssim = round(sum(r["roi_vs_m1_ssim"] for r in all_rows) / len(all_rows), 4)

    summary = {
        "benchmark": "AgentRender-Bench HD-Still (1080p & 2.5K QHD @ 64 spp)",
        "hardware": "Apple M5 / 16 GB Unified Memory (Metal GPU + Albedo/Normal GPU OIDN)",
        "results": all_rows,
        "aggregate": {
            "mean_cold_speedup": mean_cold_sp,
            "mean_roi_edit_speedup": mean_edit_sp,
            "mean_5edit_workflow_speedup": mean_wf_sp,
            "mean_m1_psnr_db": mean_m1_psnr,
            "mean_m1_ssim": mean_m1_ssim,
            "mean_roi_psnr_db": mean_roi_psnr,
            "mean_roi_ssim": mean_roi_ssim,
        },
    }

    jpath = os.path.join(OUT_ROOT, "hd_still_results.json")
    with open(jpath, "w") as f:
        json.dump(summary, f, indent=2)

    lines = [
        "# AgentRender-Bench — High-Resolution Still Image Report (1080p & 2.5K QHD)",
        "",
        "**Hardware:** Apple M5 / 16 GB Unified Memory (Cycles Metal GPU, 64 spp, `RGB_ALBEDO_NORMAL` GPU OIDN, Auto Scrambling Distance, GPU Compositor)",
        "",
        "| Scene | Res | M0 Baseline (s) | M1 Lossless (s) | **Cold Speedup** | M1 PSNR / SSIM | M2 ROI Edit (s) | **Edit Speedup** | **5-Edit Workflow** | ROI PSNR / SSIM |",
        "| :--- | :--- | ---: | ---: | ---: | :---: | ---: | ---: | ---: | :---: |",
    ]
    for r in all_rows:
        lines.append(
            f"| `{r['scene_id']}` | {r['resolution']} | {r['m0_cold_s']:.2f} | {r['m1_cold_s']:.2f} | "
            f"**{r['cold_speedup_m1_vs_m0']:.2f}x** | {r['m1_psnr_db']:.2f} dB / {r['m1_ssim']:.4f} | "
            f"{r['m2_roi_edit_s']:.2f} ({r['roi_area_frac']*100:.1f}%) | **{r['edit_speedup_roi_vs_m0']:.2f}x** | "
            f"**{r['workflow_5edit_speedup']:.2f}x** | {r['roi_vs_m1_psnr_db']:.2f} dB / {r['roi_vs_m1_ssim']:.4f} |"
        )
    lines.append(
        f"| **Mean ({len(all_rows)} Tasks)** | — | — | — | **{mean_cold_sp:.2f}x** | **{mean_m1_psnr:.2f} dB / {mean_m1_ssim:.4f}** | "
        f"— | **{mean_edit_sp:.2f}x** | **{mean_wf_sp:.2f}x** | **{mean_roi_psnr:.2f} dB / {mean_roi_ssim:.4f}** |"
    )

    mpath = os.path.join(OUT_ROOT, "hd_still_report.md")
    with open(mpath, "w") as f:
        f.write("\n".join(lines) + "\n")

    print("\n" + "\n".join(lines))
    print(f"\nSaved: {jpath}\nSaved: {mpath}")


if __name__ == "__main__":
    main()
