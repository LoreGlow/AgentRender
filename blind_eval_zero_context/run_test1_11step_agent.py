"""
Test 1: Blind Zero-Cache 11-Step Autonomous Agent Workflow Benchmark (960x540 @ 16 spp)
=======================================================================================
Compares:
  1. M0_CLI (Default cold headless `blender -b` subprocess per step, no persistent GPU session)
  2. M0_CLI_Metal (Cold headless `blender -b` subprocess per step WITH explicit Metal GPU binding)
  3. M0_GPU (Persistent Metal-GPU daemon running `cycles_baseline` on all 11 steps)
  4. AgentRender v3.0 (`dispatch_tool_call` / `render_auto` doing blind scene inspection,
     zero-pixel spatial verification, autonomous floating-gap grounding repair, dual-scene
     Workbench framing checks, Metal cosine-feathered Delta-ROI edits, and final render).

STRICT BLINDNESS: Zero hardcoded object names or floating Z offsets! All targets and the
exact grounding delta are discovered dynamically from `inspect_scene` + `verify_spatial`.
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

BLENDER_BIN = "/Applications/Blender.app/Contents/MacOS/Blender"
EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
SRC_BLEND = os.path.join(EVAL_DIR, "unseen_cyber_temple.blend")
OUT_ROOT = os.path.join(EVAL_DIR, "outputs_test1_11step")
W, H, SPP = 960, 540, 16


def compute_local_ssim_8x8(path_a: str, path_b: str) -> float:
    """Independent non-overlapping 8x8 patch-mean luminance SSIM to cross-check global SSIM."""
    a = np.asarray(Image.open(path_a).convert("RGB"), dtype=np.float64)
    b = np.asarray(Image.open(path_b).convert("RGB"), dtype=np.float64)
    la = 0.299 * a[:, :, 0] + 0.587 * a[:, :, 1] + 0.114 * a[:, :, 2]
    lb = 0.299 * b[:, :, 0] + 0.587 * b[:, :, 1] + 0.114 * b[:, :, 2]
    h, w = la.shape
    bh, bw = (h // 8) * 8, (w // 8) * 8
    pa = la[:bh, :bw].reshape(bh // 8, 8, bw // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    pb = lb[:bh, :bw].reshape(bh // 8, 8, bw // 8, 8).transpose(0, 2, 1, 3).reshape(-1, 64)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_a = pa.mean(axis=1)
    mu_b = pb.mean(axis=1)
    var_a = pa.var(axis=1)
    var_b = pb.var(axis=1)
    cov = ((pa - mu_a[:, None]) * (pb - mu_b[:, None])).mean(axis=1)
    ssim_map = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2))
    return round(float(ssim_map.mean()), 4)


def blind_discover_scene_targets(inspect_resp: dict):
    """
    100% blind geometric reasoning over `inspect_scene` JSON:
      1. Finds the central in-frame floating hero object + its supporting pedestal underneath.
      2. Finds two nearby secondary foreground props (> 0.8m Z) for local transform & material edits.
      3. Picks a local light source for local lighting adjustment.
    """
    meshes = [o for o in inspect_resp["objects"] if o["type"] == "MESH" and "bbox" in o]

    def center_xy(bb):
        return (0.5 * (bb["min"][0] + bb["max"][0]), 0.5 * (bb["min"][1] + bb["max"][1]))

    def is_supported(sup_cand):
        sb = sup_cand["bbox"]
        scx, scy = center_xy(sb)
        for other in meshes:
            if other["name"] == sup_cand["name"]:
                continue
            ob = other["bbox"]
            if (
                ob["min"][0] <= scx <= ob["max"][0]
                and ob["min"][1] <= scy <= ob["max"][1]
                and abs(sb["min"][2] - ob["max"][2]) < 0.05
            ):
                return True
        return False

    best_pair = None
    best_score = 1e9
    for top in meshes:
        ndc = top.get("ndc", [0.5, 0.5, -1.0])
        if not (0.25 <= ndc[0] <= 0.75 and 0.25 <= ndc[1] <= 0.85 and ndc[2] > 0.0):
            continue
        tb = top["bbox"]
        tcx, tcy = center_xy(tb)
        for sup in meshes:
            if sup["name"] == top["name"]:
                continue
            sb = sup["bbox"]
            scx, scy = center_xy(sb)
            xy_dist = math.hypot(tcx - scx, tcy - scy)
            gap_z = tb["min"][2] - sb["max"][2]
            fits_footprint = (
                tb["min"][0] >= sb["min"][0] - 0.12
                and tb["max"][0] <= sb["max"][0] + 0.12
                and tb["min"][1] >= sb["min"][1] - 0.12
                and tb["max"][1] <= sb["max"][1] + 0.12
            )
            if xy_dist < 0.22 and fits_footprint and (0.10 < gap_z < 1.25) and is_supported(sup):
                screen_center_dist = math.hypot(ndc[0] - 0.5, ndc[1] - 0.5)
                if screen_center_dist < best_score:
                    best_score = screen_center_dist
                    best_pair = (top, sup, gap_z)

    if best_pair is None:
        raise RuntimeError("Blind discovery failed to find a floating hero-pedestal pair!")

    hero_obj, support_obj, approx_gap = best_pair
    hcx, hcy = center_xy(hero_obj["bbox"])

    # Find two nearby flanking props sitting on plinths (z_min > 0.8m, 0.8m..2.2m away in XY)
    flank_cands = []
    for o in meshes:
        if o["name"] in (hero_obj["name"], support_obj["name"]):
            continue
        bb = o["bbox"]
        cx, cy = center_xy(bb)
        d_xy = math.hypot(cx - hcx, cy - hcy)
        vol = (bb["max"][0] - bb["min"][0]) * (bb["max"][1] - bb["min"][1]) * (bb["max"][2] - bb["min"][2])
        if 0.85 <= d_xy <= 2.20 and bb["min"][2] >= 0.85 and vol < 1.0:
            flank_cands.append((d_xy, cx, o["name"]))
    flank_cands.sort(key=lambda x: (round(x[0], 2), x[1]))
    if len(flank_cands) < 2:
        raise RuntimeError(f"Expected >=2 flanking props, got {flank_cands}")
    prop_a, prop_b = flank_cands[0][2], flank_cands[1][2]

    # Pick a local light (prefer non-key/point light)
    lights = inspect_resp.get("lights", [])
    local_light = next((ln for ln in lights if "point" in ln.lower()), lights[-1])
    return hero_obj["name"], support_obj["name"], prop_a, prop_b, local_light


def run_agentrender_11step():
    out_dir = os.path.join(OUT_ROOT, "agentrender_m2")
    os.makedirs(out_dir, exist_ok=True)
    work_blend = os.path.join(out_dir, "work_ar.blend")
    shutil.copy2(SRC_BLEND, work_blend)

    t_spawn0 = time.perf_counter()
    cli, proc = AgentRenderClient.connect_or_spawn(
        scene_path=work_blend, port=9952, out_dir=out_dir
    )
    spawn_sec = time.perf_counter() - t_spawn0

    steps_log = []
    mutations_plan = {}
    try:
        t_wf0 = time.perf_counter()

        # Step 1: Blind Scene Inspection + 2-Tier GPU Virtualization + Initial Full Render
        t0 = time.perf_counter()
        insp = dispatch_tool_call(cli, "inspect_scene", {"max_objects": 600})
        hero, support, prop_a, prop_b, local_light = blind_discover_scene_targets(insp)
        comp = dispatch_tool_call(
            cli, "compact_scene", {"protected": [hero, support, prop_a, prop_b]}
        )
        r1 = dispatch_tool_call(
            cli,
            "render_auto",
            {"intent": "global_edit", "w": W, "h": H, "samples": SPP, "out": "step01.png"},
        )
        steps_log.append({
            "step": 1,
            "desc": "Blind inspect + 2-tier GPU compaction + initial full render",
            "tier": r1["routed_tier"],
            "sec": round(time.perf_counter() - t0, 4),
            "compaction": comp,
        })

        # Step 2: Framing / Camera Silhouette Check
        t0 = time.perf_counter()
        r2 = dispatch_tool_call(
            cli,
            "render_auto",
            {"intent": "framing_check", "w": W, "h": H, "samples": SPP, "out": "step02.png"},
        )
        steps_log.append({
            "step": 2,
            "desc": "Framing & silhouette structural check",
            "tier": r2["routed_tier"],
            "sec": round(time.perf_counter() - t0, 4),
        })

        # Step 3: Zero-Pixel Pre-Fix Spatial Grounding Verification
        t0 = time.perf_counter()
        r3 = dispatch_tool_call(
            cli,
            "render_auto",
            {"intent": "spatial_verify", "obj": hero, "support": support},
        )
        initial_gap_z = float(r3["gap_z_to_support"])
        steps_log.append({
            "step": 3,
            "desc": f"Zero-pixel spatial check ({hero} -> {support}, gap={initial_gap_z:.4f}m)",
            "tier": r3["routed_tier"],
            "gap_z": initial_gap_z,
            "sec": round(time.perf_counter() - t0, 4),
        })

        # Step 4: Coarse Half-Step Descent + Spatial Re-Check
        t0 = time.perf_counter()
        dz_step4 = round(-0.5 * initial_gap_z, 4)
        dispatch_tool_call(cli, "move_object", {"obj": hero, "dz": dz_step4})
        r4 = dispatch_tool_call(
            cli,
            "render_auto",
            {"intent": "spatial_verify", "obj": hero, "support": support},
        )
        mid_gap_z = float(r4["gap_z_to_support"])
        steps_log.append({
            "step": 4,
            "desc": f"Halfway descent ({dz_step4:+.4f}m) + zero-pixel spatial verify (rem={mid_gap_z:.4f}m)",
            "tier": r4["routed_tier"],
            "gap_z": mid_gap_z,
            "sec": round(time.perf_counter() - t0, 4),
        })

        # Step 5: Exact Grounding Snap to 0.0mm + Delta-ROI Visual Render
        t0 = time.perf_counter()
        dz_step5 = round(-mid_gap_z, 4)
        dispatch_tool_call(cli, "move_object", {"obj": hero, "dz": dz_step5})
        v5 = dispatch_tool_call(cli, "verify_spatial", {"obj": hero, "support": support})
        r5 = dispatch_tool_call(
            cli,
            "render_auto",
            {"intent": "local_edit", "w": W, "h": H, "samples": SPP, "out": "step05.png"},
        )
        steps_log.append({
            "step": 5,
            "desc": f"Exact grounding snap ({dz_step5:+.4f}m -> final gap={v5['gap_z_to_support']}m) + ROI render",
            "tier": r5["routed_tier"],
            "roi_area": r5.get("area_fraction"),
            "final_gap_z": v5["gap_z_to_support"],
            "sec": round(time.perf_counter() - t0, 4),
        })

        # Step 6: Hero Pose Fine-Tune (Yaw Rotation + XY Nudge on Pedestal) + ROI Render
        t0 = time.perf_counter()
        dispatch_tool_call(
            cli,
            "transform_object",
            {"obj": hero, "dx": 0.08, "dy": -0.04, "dz": 0.0, "rotation_deg": [0.0, 0.0, 32.0]},
        )
        r6 = dispatch_tool_call(
            cli,
            "render_auto",
            {"intent": "local_edit", "w": W, "h": H, "samples": SPP, "out": "step06.png"},
        )
        steps_log.append({
            "step": 6,
            "desc": f"Hero yaw rotation (32 deg) + pedestal XY tweak + ROI render",
            "tier": r6["routed_tier"],
            "roi_area": r6.get("area_fraction"),
            "sec": round(time.perf_counter() - t0, 4),
        })

        # Step 7: Flanking Dielectric Prop A Reposition + ROI Render
        t0 = time.perf_counter()
        dispatch_tool_call(cli, "move_object", {"obj": prop_a, "dx": 0.12, "dy": -0.06, "dz": 0.0})
        r7 = dispatch_tool_call(
            cli,
            "render_auto",
            {"intent": "local_edit", "w": W, "h": H, "samples": SPP, "out": "step07.png"},
        )
        steps_log.append({
            "step": 7,
            "desc": f"Flanking prop ({prop_a}) local move + ROI render",
            "tier": r7["routed_tier"],
            "roi_area": r7.get("area_fraction"),
            "sec": round(time.perf_counter() - t0, 4),
        })

        # Step 8: Flanking Dielectric Prop B Material Update + ROI Render
        t0 = time.perf_counter()
        dispatch_tool_call(
            cli,
            "set_material",
            {"obj": prop_b, "base_color": [0.72, 0.94, 1.0], "roughness": 0.04, "transmission": 1.0},
        )
        r8 = dispatch_tool_call(
            cli,
            "render_auto",
            {"intent": "local_edit", "w": W, "h": H, "samples": SPP, "out": "step08.png"},
        )
        steps_log.append({
            "step": 8,
            "desc": f"Flanking prop ({prop_b}) dielectric glass tint tweak + ROI render",
            "tier": r8["routed_tier"],
            "roi_area": r8.get("area_fraction"),
            "sec": round(time.perf_counter() - t0, 4),
        })

        # Step 9: Local Point Light Energy Adjustment + ROI Render
        t0 = time.perf_counter()
        dispatch_tool_call(
            cli, "set_light", {"obj": local_light, "energy": 260.0, "is_global": False}
        )
        r9 = dispatch_tool_call(
            cli,
            "render_auto",
            {"intent": "local_edit", "w": W, "h": H, "samples": SPP, "out": "step09.png"},
        )
        steps_log.append({
            "step": 9,
            "desc": f"Local light ({local_light}) energy=260W + ROI render",
            "tier": r9["routed_tier"],
            "roi_area": r9.get("area_fraction"),
            "sec": round(time.perf_counter() - t0, 4),
        })

        # Step 10: Post-Edit Spatial Invariant Check + Framing Proxy Check
        t0 = time.perf_counter()
        v10 = dispatch_tool_call(cli, "verify_spatial", {"obj": hero, "support": support})
        r10 = dispatch_tool_call(
            cli,
            "render_auto",
            {"intent": "framing_check", "w": W, "h": H, "samples": SPP, "out": "step10.png"},
        )
        steps_log.append({
            "step": 10,
            "desc": f"Post-edit spatial invariant (gap={v10['gap_z_to_support']}m) + Workbench framing check",
            "tier": r10["routed_tier"],
            "sec": round(time.perf_counter() - t0, 4),
        })

        # Step 11: Final Production Lossless Full-Frame Render
        t0 = time.perf_counter()
        r11 = dispatch_tool_call(
            cli,
            "render_auto",
            {"intent": "final_render", "w": W, "h": H, "samples": SPP, "out": "step11.png"},
        )
        steps_log.append({
            "step": 11,
            "desc": "Final production full-frame render",
            "tier": r11["routed_tier"],
            "sec": round(time.perf_counter() - t0, 4),
        })

        wf_sec = time.perf_counter() - t_wf0
        mutations_plan = {
            "hero": hero,
            "support": support,
            "prop_a": prop_a,
            "prop_b": prop_b,
            "local_light": local_light,
            "initial_gap_z": initial_gap_z,
            "dz_step4": dz_step4,
            "dz_step5": dz_step5,
            "final_gap_z": v10["gap_z_to_support"],
        }
    finally:
        try:
            cli.shutdown()
        except Exception:
            pass
        if proc:
            proc.wait(timeout=15)

    return {
        "spawn_sec": round(spawn_sec, 4),
        "workflow_11step_sec": round(wf_sec, 4),
        "total_with_cold_spawn_sec": round(spawn_sec + wf_sec, 4),
        "discovered_plan": mutations_plan,
        "steps": steps_log,
        "out_dir": out_dir,
    }


def run_m0_gpu_11step(plan: dict):
    """Run exact same 11 steps & physical mutations on a fresh persistent Metal-GPU daemon (`cycles_baseline`)."""
    out_dir = os.path.join(OUT_ROOT, "m0_gpu")
    os.makedirs(out_dir, exist_ok=True)
    work_blend = os.path.join(out_dir, "work_m0_gpu.blend")
    shutil.copy2(SRC_BLEND, work_blend)

    t_spawn0 = time.perf_counter()
    cli, proc = AgentRenderClient.connect_or_spawn(
        scene_path=work_blend, port=9953, out_dir=out_dir
    )
    spawn_sec = time.perf_counter() - t_spawn0

    step_secs = []
    try:
        t_wf0 = time.perf_counter()
        for s in range(1, 12):
            t0 = time.perf_counter()
            if s == 4:
                dispatch_tool_call(cli, "move_object", {"obj": plan["hero"], "dz": plan["dz_step4"]})
            elif s == 5:
                dispatch_tool_call(cli, "move_object", {"obj": plan["hero"], "dz": plan["dz_step5"]})
            elif s == 6:
                dispatch_tool_call(
                    cli,
                    "transform_object",
                    {"obj": plan["hero"], "dx": 0.08, "dy": -0.04, "dz": 0.0, "rotation_deg": [0.0, 0.0, 32.0]},
                )
            elif s == 7:
                dispatch_tool_call(cli, "move_object", {"obj": plan["prop_a"], "dx": 0.12, "dy": -0.06, "dz": 0.0})
            elif s == 8:
                dispatch_tool_call(
                    cli,
                    "set_material",
                    {"obj": plan["prop_b"], "base_color": [0.72, 0.94, 1.0], "roughness": 0.04, "transmission": 1.0},
                )
            elif s == 9:
                dispatch_tool_call(cli, "set_light", {"obj": plan["local_light"], "energy": 260.0, "is_global": False})

            cli.render_explicit(
                "cycles_baseline",
                frame=1,
                w=W,
                h=H,
                samples=SPP,
                motion_blur=False,
                out=f"step{s:02d}.png",
            )
            step_secs.append(round(time.perf_counter() - t0, 4))
        wf_sec = time.perf_counter() - t_wf0
    finally:
        try:
            cli.shutdown()
        except Exception:
            pass
        if proc:
            proc.wait(timeout=15)

    return {
        "spawn_sec": round(spawn_sec, 4),
        "workflow_11step_sec": round(wf_sec, 4),
        "total_with_cold_spawn_sec": round(spawn_sec + wf_sec, 4),
        "step_secs": step_secs,
        "out_dir": out_dir,
    }


def run_m0_cli_11step(plan: dict, bind_metal_gpu: bool):
    """Run exact same 11 steps via 11 cold headless `blender -b` subprocess invocations."""
    tag = "m0_cli_metal" if bind_metal_gpu else "m0_cli_default"
    out_dir = os.path.join(OUT_ROOT, tag)
    os.makedirs(out_dir, exist_ok=True)
    work_blend = os.path.join(out_dir, f"work_{tag}.blend")
    shutil.copy2(SRC_BLEND, work_blend)

    helper_py = os.path.join(out_dir, "_cli_step_runner.py")
    with open(helper_py, "w") as f:
        f.write(
            """import json, math, sys, bpy
argv = sys.argv[sys.argv.index("--") + 1:]
cfg = json.loads(argv[0])
scene = bpy.context.scene
scene.frame_set(1)
mut = cfg.get("mutation")
if mut:
    kind = mut["kind"]
    o = bpy.data.objects.get(mut["obj"])
    if kind == "move":
        o.location.x += mut.get("dx", 0.0)
        o.location.y += mut.get("dy", 0.0)
        o.location.z += mut.get("dz", 0.0)
    elif kind == "transform":
        o.location.x += mut.get("dx", 0.0)
        o.location.y += mut.get("dy", 0.0)
        o.location.z += mut.get("dz", 0.0)
        o.rotation_euler = tuple(math.radians(v) for v in mut["rotation_deg"])
    elif kind == "material":
        bsdf = next(n for n in o.active_material.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
        bsdf.inputs["Base Color"].default_value = (*mut["base_color"], 1.0)
        bsdf.inputs["Roughness"].default_value = mut["roughness"]
        tw = bsdf.inputs.get("Transmission Weight") or bsdf.inputs.get("Transmission")
        if tw: tw.default_value = mut["transmission"]
    elif kind == "light":
        o.data.energy = mut["energy"]
    bpy.ops.wm.save_mainfile()

scene.render.engine = 'CYCLES'
if cfg["bind_metal_gpu"]:
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = 'METAL'
    prefs.get_devices()
    for d in prefs.devices:
        d.use = (d.type == 'METAL')
    if hasattr(prefs, 'metalrt'):
        prefs.metalrt = 'AUTO'
    scene.cycles.device = 'GPU'
else:
    scene.cycles.device = 'CPU'

scene.render.resolution_x = cfg["w"]
scene.render.resolution_y = cfg["h"]
scene.cycles.samples = cfg["samples"]
scene.cycles.adaptive_threshold = 0.01
scene.cycles.max_bounces = 12
scene.cycles.diffuse_bounces = 4
scene.cycles.glossy_bounces = 4
scene.cycles.transmission_bounces = 12
scene.cycles.transparent_max_bounces = 8
scene.render.use_motion_blur = False
scene.render.image_settings.file_format = 'PNG'
scene.render.filepath = cfg["out_path"]
bpy.ops.render.render(write_still=True)
"""
        )

    step_mutations = {
        4: {"kind": "move", "obj": plan["hero"], "dz": plan["dz_step4"]},
        5: {"kind": "move", "obj": plan["hero"], "dz": plan["dz_step5"]},
        6: {"kind": "transform", "obj": plan["hero"], "dx": 0.08, "dy": -0.04, "dz": 0.0, "rotation_deg": [0.0, 0.0, 32.0]},
        7: {"kind": "move", "obj": plan["prop_a"], "dx": 0.12, "dy": -0.06, "dz": 0.0},
        8: {"kind": "material", "obj": plan["prop_b"], "base_color": [0.72, 0.94, 1.0], "roughness": 0.04, "transmission": 1.0},
        9: {"kind": "light", "obj": plan["local_light"], "energy": 260.0},
    }

    step_secs = []
    t_wf0 = time.perf_counter()
    for s in range(1, 12):
        t0 = time.perf_counter()
        cfg = {
            "w": W,
            "h": H,
            "samples": SPP,
            "bind_metal_gpu": bind_metal_gpu,
            "out_path": os.path.join(out_dir, f"step{s:02d}.png"),
            "mutation": step_mutations.get(s),
        }
        subprocess.run(
            [BLENDER_BIN, "-b", work_blend, "-P", helper_py, "--", json.dumps(cfg)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=True,
        )
        step_secs.append(round(time.perf_counter() - t0, 4))
    wf_sec = time.perf_counter() - t_wf0
    return {
        "workflow_11step_sec": round(wf_sec, 4),
        "step_secs": step_secs,
        "out_dir": out_dir,
    }


def main():
    if os.path.exists(OUT_ROOT):
        shutil.rmtree(OUT_ROOT)
    os.makedirs(OUT_ROOT, exist_ok=True)

    print("[Test 1] Running AgentRender v3.0 blind 11-step autonomous workflow...", flush=True)
    ar_res = run_agentrender_11step()
    print(f"  -> AgentRender 11-step={ar_res['workflow_11step_sec']:.3f}s (cold spawn={ar_res['spawn_sec']:.3f}s)", flush=True)
    print(f"  -> Blindly discovered targets: {ar_res['discovered_plan']}", flush=True)

    print("[Test 1] Running M0_GPU (persistent Metal-GPU `cycles_baseline`) 11-step workflow...", flush=True)
    m0_gpu_res = run_m0_gpu_11step(ar_res["discovered_plan"])
    print(f"  -> M0_GPU 11-step={m0_gpu_res['workflow_11step_sec']:.3f}s (cold spawn={m0_gpu_res['spawn_sec']:.3f}s)", flush=True)

    print("[Test 1] Running M0_CLI_Metal (11 cold `blender -b` subprocesses w/ Metal GPU)...", flush=True)
    m0_cli_metal_res = run_m0_cli_11step(ar_res["discovered_plan"], bind_metal_gpu=True)
    print(f"  -> M0_CLI_Metal 11-step={m0_cli_metal_res['workflow_11step_sec']:.3f}s", flush=True)

    print("[Test 1] Running M0_CLI (11 cold default `blender -b` subprocesses)...", flush=True)
    m0_cli_def_res = run_m0_cli_11step(ar_res["discovered_plan"], bind_metal_gpu=False)
    print(f"  -> M0_CLI (Default) 11-step={m0_cli_def_res['workflow_11step_sec']:.3f}s", flush=True)

    # Exact quality metrics (PSNR / SSIM via compute_image_metrics + independent 8x8 local SSIM)
    cycles_steps = [1, 5, 6, 7, 8, 9, 11]
    quality_by_step = {}
    for s in cycles_steps:
        ref_p = os.path.join(m0_gpu_res["out_dir"], f"step{s:02d}.png")
        ar_p = os.path.join(ar_res["out_dir"], f"step{s:02d}.png")
        m = compute_image_metrics(ref_p, ar_p)
        m["local_ssim_8x8"] = compute_local_ssim_8x8(ref_p, ar_p)
        quality_by_step[f"step{s:02d}"] = m

    roi_steps = ["step05", "step06", "step07", "step08", "step09"]
    mean_roi_psnr = round(sum(quality_by_step[k]["psnr_db"] for k in roi_steps) / len(roi_steps), 2)
    mean_roi_ssim = round(sum(quality_by_step[k]["ssim"] for k in roi_steps) / len(roi_steps), 4)
    mean_roi_local_ssim = round(sum(quality_by_step[k]["local_ssim_8x8"] for k in roi_steps) / len(roi_steps), 4)
    warm_roi_ms = [st["sec"] * 1000.0 for st in ar_res["steps"] if st["tier"] == "cycles_roi"]

    summary = {
        "resolution": f"{W}x{H}",
        "samples": SPP,
        "agentrender": ar_res,
        "m0_gpu": m0_gpu_res,
        "m0_cli_metal": m0_cli_metal_res,
        "m0_cli_default": m0_cli_def_res,
        "speedups": {
            "vs_m0_gpu_workflow": round(m0_gpu_res["workflow_11step_sec"] / ar_res["workflow_11step_sec"], 2),
            "vs_m0_gpu_incl_cold_spawn": round(m0_gpu_res["total_with_cold_spawn_sec"] / ar_res["total_with_cold_spawn_sec"], 2),
            "vs_m0_cli_metal": round(m0_cli_metal_res["workflow_11step_sec"] / ar_res["workflow_11step_sec"], 2),
            "vs_m0_cli_default": round(m0_cli_def_res["workflow_11step_sec"] / ar_res["workflow_11step_sec"], 2),
        },
        "mean_warm_roi_ms": round(sum(warm_roi_ms) / len(warm_roi_ms), 2),
        "quality_vs_m0_gpu": quality_by_step,
        "mean_roi_psnr_db": mean_roi_psnr,
        "mean_roi_ssim": mean_roi_ssim,
        "mean_roi_local_ssim_8x8": mean_roi_local_ssim,
    }

    out_json = os.path.join(EVAL_DIR, "results_test1_11step.json")
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[Test 1] Saved full results -> {out_json}", flush=True)
    print(json.dumps({
        "speedups": summary["speedups"],
        "mean_warm_roi_ms": summary["mean_warm_roi_ms"],
        "mean_roi_psnr_db": mean_roi_psnr,
        "mean_roi_ssim": mean_roi_ssim,
        "mean_roi_local_ssim_8x8": mean_roi_local_ssim,
        "final_step11_metrics": quality_by_step["step11"],
    }, indent=2))


if __name__ == "__main__":
    main()
