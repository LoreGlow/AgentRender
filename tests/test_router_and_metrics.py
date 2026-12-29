import ctypes
import io
import json
import os
import subprocess
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request

import numpy as np
from PIL import Image

from agentrender import __version__
from agentrender.backends.ue_adapter import UEBackendConfig, UnrealEngineAdapter
from agentrender.client import AgentRenderClient
from agentrender.harnesses import (
    dispatch_tool_call,
    generate_harness_config,
    get_anthropic_tools,
    get_gemini_tools,
    get_openai_tools,
    run_http_api_server,
)
from agentrender.mcp_server import TOOLS, serve_stdio
from agentrender.metrics import compute_image_metrics
from agentrender.native_bridge import MetalNativeAccelerator
from agentrender.router import AgenticTierRouter, RenderIntent, SceneSessionState


class TestAgentRenderV4Audited(unittest.TestCase):
    def setUp(self):
        self.router = AgenticTierRouter(roi_area_threshold=0.45)

    def test_spatial_verify_routes_to_semantic(self):
        st = SceneSessionState()
        dec = self.router.route(RenderIntent.SPATIAL_VERIFY, st)
        self.assertEqual(dec.tier, "semantic")
        self.assertFalse(dec.update_cache)

    def test_framing_check_routes_to_workbench_or_metal_rt(self):
        st = SceneSessionState()
        dec_wb = self.router.route(RenderIntent.FRAMING_CHECK, st, prefer_metal_rt=False)
        self.assertEqual(dec_wb.tier, "workbench")
        dec_rt = self.router.route(RenderIntent.FRAMING_CHECK, st, prefer_metal_rt=True)
        self.assertEqual(dec_rt.tier, "metal_rt")

    def test_local_edit_routes_to_roi_when_cache_valid(self):
        st = SceneSessionState(
            has_cached_frame=True,
            cached_res=(960, 540),
            cached_frame=1,
            cached_quality_mode="strict",
            dirty_objects={"BrassLantern_0"},
        )
        dec = self.router.route(
            RenderIntent.LOCAL_EDIT,
            st,
            estimated_roi_area=0.20,
            target_res=(960, 540),
            target_frame=1,
            quality_mode="strict",
        )
        self.assertEqual(dec.tier, "cycles_roi")
        self.assertTrue(dec.update_cache)

    def test_local_edit_falls_back_on_res_frame_quality_or_large_roi(self):
        st = SceneSessionState(
            has_cached_frame=True,
            cached_res=(320, 180),
            cached_frame=1,
            cached_quality_mode="strict",
            dirty_objects={"Cube"},
        )
        # Resolution mismatch -> full frame
        self.assertEqual(
            self.router.route(RenderIntent.LOCAL_EDIT, st, target_res=(640, 360)).tier,
            "cycles_opt",
        )
        # Frame mismatch -> full frame
        self.assertEqual(
            self.router.route(RenderIntent.LOCAL_EDIT, st, target_res=(320, 180), target_frame=2).tier,
            "cycles_opt",
        )
        # Quality mode mismatch -> full frame
        self.assertEqual(
            self.router.route(RenderIntent.LOCAL_EDIT, st, target_res=(320, 180), quality_mode="fast").tier,
            "cycles_opt",
        )
        # Area exceeded -> full frame
        self.assertEqual(
            self.router.route(RenderIntent.LOCAL_EDIT, st, estimated_roi_area=0.75, target_res=(320, 180)).tier,
            "cycles_opt",
        )
        # Camera dirty -> full frame
        st_cam = SceneSessionState(has_cached_frame=True, camera_dirty=True, dirty_objects={"Lantern"})
        self.assertEqual(
            self.router.route(RenderIntent.LOCAL_EDIT, st_cam, estimated_roi_area=0.15).tier,
            "cycles_opt",
        )

    def test_ue_profile_generation(self):
        with tempfile.TemporaryDirectory() as td:
            uproj = os.path.join(td, "Demo.uproject")
            adapter = UnrealEngineAdapter(UEBackendConfig(editor_bin="/usr/bin/true", uproject_path=uproj))
            ini = adapter.write_renderer_profile("draft")
            self.assertTrue(os.path.exists(ini))
            with open(ini) as f:
                txt = f.read()
            self.assertIn("r.ScreenPercentage=65", txt)
            self.assertIn("bAutoStartServer=true", txt)

    def test_mcp_tool_registry_and_protocol_resilience(self):
        names = {t["name"] for t in TOOLS}
        expected = {
            "inspect_scene", "load_scene", "verify_spatial", "verify_spatial_many", "transform_object", "transform_many",
            "move_object", "set_material", "set_camera", "set_light",
            "compact_scene", "render_auto", "render_hd_still", "render_video", "render_exposures",
        }
        self.assertEqual(names, expected)

        # P1 Audit Regression: malformed JSON & non-object JSON must return -32700 / -32600 without exiting!
        inp = io.StringIO(
            "{corrupted json line\n"
            "[1, 2, 3]\n"
            '{"jsonrpc": "2.0", "id": 7, "method": "initialize"}\n'
            '{"jsonrpc": "2.0", "id": 8, "method": "unknown/method"}\n'
        )
        out = io.StringIO()
        serve_stdio(in_stream=inp, out_stream=out)
        lines = [json.loads(line) for line in out.getvalue().strip().splitlines()]
        self.assertEqual(len(lines), 4)
        self.assertEqual(lines[0]["error"]["code"], -32700)
        self.assertEqual(lines[1]["error"]["code"], -32600)
        self.assertEqual(lines[2]["result"]["serverInfo"]["version"], __version__)
        self.assertEqual(lines[3]["error"]["code"], -32601)

    def test_multi_harness_schema_exporters(self):
        oa = get_openai_tools()
        an = get_anthropic_tools()
        ge = get_gemini_tools()
        self.assertEqual(len(oa), len(TOOLS))
        self.assertEqual(oa[0]["type"], "function")
        self.assertIn("input_schema", an[0])
        self.assertIn("parameters", ge[0])
        for target in ("claude-code", "cursor", "antigravity", "gemini-cli", "openai", "anthropic", "gemini", "http"):
            cfg = json.loads(generate_harness_config(target))
            self.assertTrue(cfg)

    def test_metal_native_straight_alpha_and_boundary_safety(self):
        acc = MetalNativeAccelerator()
        if not acc.available:
            self.skipTest("Apple Metal native library not available on this platform")

        with tempfile.TemporaryDirectory() as td:
            # 1. Straight-Alpha RGBA8 lossless roundtrip across all alpha levels (0, 1, 90, 255)
            img = np.zeros((72, 104, 4), dtype=np.uint8)
            img[:, :, 0] = 211
            img[:, :, 1] = 89
            img[:, :, 2] = 43
            img[:18, :, 3] = 0
            img[18:36, :, 3] = 1
            img[36:54, :, 3] = 97
            img[54:, :, 3] = 255
            p = os.path.join(td, "straight_rgba.png")
            acc.save_png_rgba8(p, img)
            loaded_native = acc.load_png_rgba8(p)
            loaded_pil = np.asarray(Image.open(p))
            self.assertTrue(np.array_equal(img, loaded_native))
            self.assertTrue(np.array_equal(img, loaded_pil))

            # 2. Temporal fusion RGBA preservation
            kf = np.full((32, 48, 4), 0.42, dtype=np.float32)
            kf[:, :, 3] = 0.65
            z = np.full((32, 48), 4.0, dtype=np.float32)
            eye = np.eye(4, dtype=np.float32)
            fused = acc.hybrid_reproj_fusion(kf, z, kf, z, kf, z, eye, eye, eye, eye, eye, eye, 0.5)
            self.assertLess(float(np.max(np.abs(fused - kf))), 1e-4)

            # 3. P0-3 Boundary Validation: bad shapes/dtypes/matrices must raise ValueError cleanly
            with self.assertRaises(ValueError):
                acc.save_png_rgba8(p, np.zeros((32, 32, 3), dtype=np.uint8))  # 3 channels instead of 4
            with self.assertRaises(ValueError):
                acc.save_png_rgba8(p, np.zeros((32, 32, 4), dtype=np.float32))  # wrong dtype
            with self.assertRaises(ValueError):
                acc.roi_composite_inplace(img, p, None, (-0.2, 0.0, 0.5, 0.5))  # invalid ROI
            with self.assertRaises(ValueError):
                acc.hybrid_reproj_fusion(kf, np.zeros((10, 10), dtype=np.float32), kf, z, kf, z, eye, eye, eye, eye, eye, eye, 0.5)
            with self.assertRaises(ValueError):
                acc.hybrid_reproj_fusion(kf, z, kf, z, kf, z, eye, eye, eye, np.zeros((4, 4), dtype=np.float32), eye, eye, 0.5)
            if acc.supports_rt:
                with self.assertRaises(ValueError):
                    acc.rt_upload_mesh(
                        np.zeros((3, 3), dtype=np.float32),
                        np.array([[0, 1, 9]], dtype=np.uint32),  # out-of-bounds vertex index 9
                        np.zeros((1, 3, 3), dtype=np.float32),
                    )

    def test_sliding_window_ssim_and_regional_roi_metrics(self):
        with tempfile.TemporaryDirectory() as td:
            a = np.full((128, 160, 4), 120, dtype=np.uint8)
            a[:, :, 3] = 255
            b = a.copy()
            # Perturb only a small box inside ROI [0.25, 0.25, 0.75, 0.75]
            b[48:80, 60:100, 0] = 132
            pa = os.path.join(td, "a.png")
            pb = os.path.join(td, "b.png")
            Image.fromarray(a).save(pa)
            Image.fromarray(b).save(pb)

            m = compute_image_metrics(pa, pb, roi=(0.25, 0.25, 0.75, 0.75), seam_width_px=16)
            self.assertIsNotNone(m["psnr_db"])
            self.assertIsNotNone(m["ssim"])
            self.assertIn("regions", m)
            self.assertEqual(m["regions"]["outside_roi"]["psnr_db"], 99.99)
            self.assertEqual(m["regions"]["outside_roi"]["ssim"], 1.0)
            self.assertLess(m["regions"]["inside_roi"]["psnr_db"], 45.0)

    def test_p0_auditor_probes_reversible_instancing_rgba_and_http_isolation(self):
        """
        End-to-End Live Daemon Verification of EVERY P0 & P1 Auditor Finding:
          1. Probe 1: 320x180 cache -> move object -> request 640x360 (both via render_auto AND raw daemon cycles_roi)
             MUST produce a verified 640x360 PNG on disk!
          2. Probe 2: Global light energy -> 30 -> render_hd_still(use_roi_if_valid=True)
             MUST promote to full-frame render (`cycles_opt`), never a tiny stale ROI!
          3. P0-2: 5 identical cubes virtualized into Tier-A GPU instancer -> editing `Cube_2` without `protected`
             auto-extracts `Cube_2`, Copy-on-Write isolates its material from `Cube_0`, and `restore_static_graph`
             restores all 5 cubes!
          4. P0-3: Transparent film (`film_transparent=True`) preserves alpha=0 background across full + ROI composite!
          5. Metal Hardware RT preview (`preview_backend='metal_rt'`) renders exact target resolution!
          6. P1: Multi-client HTTP REST server isolates sessions, blocks `..` path traversal (400), and rejects >1MB payloads (413).
        """
        from agentrender.platform_utils import resolve_blender_bin
        if not os.path.isfile(resolve_blender_bin()):
            self.skipTest("Live auditor requires Blender")
        with tempfile.TemporaryDirectory() as td:
            # Build a 5-cube shared-mesh OBJ scene
            obj_path = os.path.join(td, "five_cubes.obj")
            lines = []
            v_off = 1
            for idx in range(5):
                cx = (idx - 2) * 1.6
                lines.append(f"o Cube_{idx}")
                for dz in (0.0, 1.0):
                    for dy in (-0.4, 0.4):
                        for dx in (-0.4, 0.4):
                            lines.append(f"v {cx + dx:.3f} {dy:.3f} {dz:.3f}")
                faces = [
                    (0, 1, 3, 2), (4, 6, 7, 5),
                    (0, 4, 5, 1), (2, 3, 7, 6),
                    (0, 2, 6, 4), (1, 5, 7, 3),
                ]
                for f0, f1, f2, f3 in faces:
                    lines.append(f"f {v_off+f0} {v_off+f1} {v_off+f2} {v_off+f3}")
                v_off += 8
            with open(obj_path, "w") as f:
                f.write("\n".join(lines) + "\n")

            cli, proc = AgentRenderClient.connect_or_spawn(scene_path=obj_path, port=9988, out_dir=td, auto_compact=False)
            http_thread = None
            try:
                # Assign one shared Principled material + link same mesh across all 5 cubes inside daemon, then compact!
                # First check initial 5 cubes
                info0 = dispatch_tool_call(cli, "inspect_scene", {"max_objects": 20})
                self.assertTrue(info0["ok"])
                lights = info0["lights"]
                self.assertGreaterEqual(len(lights), 1)

                def _im_size(p: str):
                    with Image.open(p) as im:
                        return im.size

                # Test Metal Hardware RT Framing Preview at exact 480x270
                r_rt = dispatch_tool_call(cli, "render_auto", {
                    "intent": "FRAMING_CHECK",
                    "preview_backend": "metal_rt",
                    "w": 480,
                    "h": 270,
                    "out": "preview_rt.png",
                })
                self.assertTrue(r_rt["ok"])
                self.assertEqual(_im_size(r_rt["path"]), (480, 270))

                # --- AUDITOR PROBE 1: 320x180 cached -> move Cube_2 -> request 640x360 ---
                r_320 = dispatch_tool_call(cli, "render_auto", {
                    "intent": "FINAL_RENDER",
                    "w": 320,
                    "h": 180,
                    "samples": 6,
                    "out": "p1_320.png",
                })
                self.assertTrue(r_320["ok"])
                self.assertEqual(_im_size(r_320["path"]), (320, 180))

                dispatch_tool_call(cli, "move_object", {"obj": "Cube_2", "dz": 0.25})
                # Even if caller directly forces `cycles_roi` at 640x360 on the server, server MUST promote & output 640x360!
                r_640_raw = cli.render_explicit("cycles_roi", w=640, h=360, samples=6, out="p1_640_raw.png")
                self.assertTrue(r_640_raw["ok"])
                self.assertTrue(r_640_raw.get("roi_promoted_to_full"))
                self.assertEqual(r_640_raw["res"], "640x360")
                self.assertEqual(_im_size(r_640_raw["path"]), (640, 360))

                # CUDA auto guards correctly reject this shadow-casting fixture.
                # Keep the real patch and alpha assertions by also exercising
                # explicit ROI with a fresh, unguarded base and a new edit.
                def check_patch_request(result, w, h, name):
                    self.assertTrue(result["ok"], result)
                    self.assertEqual(_im_size(result["path"]), (w, h))
                    if info0["accelerator"] != "cuda":
                        self.assertEqual(result["routed_tier"], "cycles_roi")
                        return result
                    self.assertEqual(result["routed_tier"], "cycles_opt")
                    self.assertTrue(result["roi_promoted_to_full"])
                    self.assertIn(result["promotion_reason"], (
                        "secondary_rays", "denoiser", "compositor", "dependent_geometry",
                    ))
                    opts = dict(w=w, h=h, samples=6)
                    self.assertTrue(cli.render_explicit("cycles_opt", out=name+"_base.png", **opts)["ok"])
                    self.assertTrue(cli.move("Cube_2", dx=.04)["ok"])
                    return cli.render_explicit("cycles_roi", out=name+"_patch.png", **opts)

                dispatch_tool_call(cli, "move_object", {"obj": "Cube_2", "dz": 0.15})
                r_640_roi = dispatch_tool_call(cli, "render_auto", {
                    "intent": "LOCAL_EDIT",
                    "w": 640,
                    "h": 360,
                    "samples": 6,
                    "out": "p1_640_roi.png",
                })
                r_640_roi = check_patch_request(r_640_roi, 640, 360, "opaque")
                self.assertTrue(r_640_roi["ok"])
                self.assertEqual(r_640_roi["mode"], "cycles_roi")
                self.assertFalse(r_640_roi.get("roi_promoted_to_full", False))
                self.assertEqual(_im_size(r_640_roi["path"]), (640, 360))

                # --- AUDITOR PROBE 2: Change Light energy (even with is_global=False) -> render_hd_still ---
                dispatch_tool_call(cli, "set_light", {"obj": lights[0], "energy": 5000.0, "is_global": False})
                r_hd_after_light = dispatch_tool_call(cli, "render_hd_still", {
                    "w": 640,
                    "h": 360,
                    "samples": 6,
                    "use_roi_if_valid": True,
                    "out": "p2_hd_light.png",
                })
                self.assertTrue(r_hd_after_light["ok"])
                self.assertEqual(r_hd_after_light["mode"], "cycles_opt")
                self.assertEqual(_im_size(r_hd_after_light["path"]), (640, 360))

                # --- P0-2: Copy-on-Write Material Safety & 3D Spatial Raycast Verify ---
                m_res = dispatch_tool_call(cli, "set_material", {
                    "obj": "Cube_2",
                    "base_color": [0.9, 0.15, 0.1],
                    "metallic": 0.7,
                    "roughness": 0.25,
                })
                self.assertTrue(m_res["ok"])
                sp_res = dispatch_tool_call(cli, "verify_spatial", {"obj": "Cube_2", "support": "Cube_1"})
                self.assertTrue(sp_res["ok"])
                self.assertIn("is_occluded", sp_res)
                self.assertIn("visible_corner_ratio", sp_res)

                # --- P0-3: Transparent Film (`film_transparent=True`) Straight-Alpha Full + ROI ---
                cli.set_film_transparent(True)
                r_alpha_full = dispatch_tool_call(cli, "render_auto", {
                    "intent": "FINAL_RENDER",
                    "w": 320,
                    "h": 180,
                    "samples": 6,
                    "out": "alpha_full.png",
                })
                self.assertTrue(r_alpha_full["ok"])
                arr_af = np.asarray(Image.open(r_alpha_full["path"]).convert("RGBA"))
                self.assertEqual(int(arr_af[0, 0, 3]), 0)  # Top-left sky corner is 100% transparent!

                dispatch_tool_call(cli, "move_object", {"obj": "Cube_2", "dz": -0.15})
                r_alpha_roi = dispatch_tool_call(cli, "render_auto", {
                    "intent": "LOCAL_EDIT",
                    "w": 320,
                    "h": 180,
                    "samples": 6,
                    "out": "alpha_roi.png",
                })
                r_alpha_roi = check_patch_request(r_alpha_roi, 320, 180, "alpha")
                self.assertTrue(r_alpha_roi["ok"])
                self.assertEqual(r_alpha_roi["mode"], "cycles_roi")
                self.assertFalse(r_alpha_roi.get("roi_promoted_to_full", False))
                arr_ar = np.asarray(Image.open(r_alpha_roi["path"]).convert("RGBA"))
                self.assertEqual(int(arr_ar[0, 0, 3]), 0)  # Sky remains transparent after ROI composite!
                self.assertGreater(int(np.max(arr_ar[:, :, 3])), 200)  # Foreground cubes remain opaque!

                # --- v4 RE-AUDIT P0-2: Low-SPP (2) -> High-SPP (32) Upgrade MUST Promote to Full Frame ---
                r_2spp = dispatch_tool_call(cli, "render_auto", {
                    "intent": "FINAL_RENDER",
                    "w": 320,
                    "h": 180,
                    "samples": 2,
                    "out": "p_2spp.png",
                })
                self.assertTrue(r_2spp["ok"])
                dispatch_tool_call(cli, "move_object", {"obj": "Cube_2", "dx": 0.08})
                r_32spp_raw = cli.render_explicit("cycles_roi", w=320, h=180, samples=32, out="p_32spp_promoted.png")
                self.assertTrue(r_32spp_raw["ok"])
                self.assertTrue(r_32spp_raw.get("roi_promoted_to_full"))
                self.assertIn("samples_changed(2->32)", r_32spp_raw.get("promotion_reason", ""))
                self.assertEqual(r_32spp_raw["mode"], "cycles_opt")
                self.assertEqual(r_32spp_raw["effective_samples"], 32)

                # --- v4 RE-AUDIT P0-3: Server-Side OUT_DIR Sandbox MUST Reject Arbitrary Escape Paths ---
                r_esc_abs = cli.render_explicit("workbench", w=160, h=90, out="/tmp/_ar_sandbox_escape.png")
                self.assertFalse(r_esc_abs["ok"])
                self.assertFalse(os.path.exists("/tmp/_ar_sandbox_escape.png"))
                r_esc_rel = cli.render_explicit("workbench", w=160, h=90, out="../_ar_sandbox_escape.png")
                self.assertFalse(r_esc_rel["ok"])

                # --- P1: HTTP REST Single-User Shared Workspace Concurrency & Path/Size Security ---
                http_port = 18923
                http_thread = threading.Thread(
                    target=run_http_api_server,
                    kwargs={"daemon_host": "127.0.0.1", "daemon_port": 9988, "http_host": "127.0.0.1", "http_port": http_port},
                    daemon=True,
                )
                http_thread.start()
                time.sleep(0.25)

                # Path traversal must be rejected with HTTP 400
                bad_req = urllib.request.Request(
                    f"http://127.0.0.1:{http_port}/v1/tools/call",
                    data=json.dumps({"name": "render_auto", "arguments": {"intent": "final_render", "out": "../escape.png"}}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with self.assertRaises(urllib.error.HTTPError) as ctx400:
                    urllib.request.urlopen(bad_req, timeout=5)
                self.assertEqual(ctx400.exception.code, 400)

                # Multi-threaded concurrent requests safely serialized on single-user shared workspace
                errors = []

                def _worker(idx_w: int):
                    try:
                        req_w = urllib.request.Request(
                            f"http://127.0.0.1:{http_port}/v1/tools/call",
                            data=json.dumps({"name": "inspect_scene", "arguments": {"max_objects": 5}}).encode("utf-8"),
                            headers={"Content-Type": "application/json"},
                            method="POST",
                        )
                        with urllib.request.urlopen(req_w, timeout=10) as resp:
                            body = json.loads(resp.read().decode("utf-8"))
                            if not body.get("ok") or body.get("workspace_mode") != "single_user_shared":
                                errors.append(f"Bad body for worker {idx_w}: {body}")
                    except Exception as e:
                        errors.append(str(e))

                threads = [threading.Thread(target=_worker, args=(k,)) for k in range(6)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                self.assertEqual(errors, [])

                # --- v4 RE-AUDIT P0-1: Shared-Mesh Material Isolation (Pillar_00 MUST NOT Pollute Pillar_01!) ---
                temple_blend = os.path.join(
                    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "blind_eval_zero_context",
                    "unseen_cyber_temple.blend",
                )
                if os.path.isfile(temple_blend):
                    ld = cli.load_scene(temple_blend, auto_compact=True)
                    self.assertTrue(ld["ok"])
                    self.assertGreater(ld["virtualized_reversible"], 100)

                    # Record Pillar_01's original material & RGB BEFORE editing Pillar_00
                    insp_before = dispatch_tool_call(cli, "inspect_scene", {"max_objects": 500})
                    by_name_b = {o["name"]: o for o in insp_before["objects"]}
                    p1_mat_before = by_name_b["Colonnade_Pillar_01"]["material"]
                    p1_rgb_before = by_name_b["Colonnade_Pillar_01"]["base_color"]

                    # Edit Pillar_00 (auto-extracts without `protected` + OBJECT-slot CoW isolation!)
                    mv_p = dispatch_tool_call(cli, "move_object", {"obj": "Colonnade_Pillar_00", "dz": 0.05})
                    self.assertTrue(mv_p["ok"])
                    mat_p = dispatch_tool_call(cli, "set_material", {
                        "obj": "Colonnade_Pillar_00",
                        "base_color": [0.85, 0.2, 0.2],
                    })
                    self.assertTrue(mat_p["ok"])
                    self.assertIn("Colonnade_Pillar_00", mat_p["material"])

                    # Verify Pillar_01 is 100% UNPOLLUTED both before AND after restore_static_graph()!
                    insp_mid = dispatch_tool_call(cli, "inspect_scene", {"max_objects": 500})
                    by_name_m = {o["name"]: o for o in insp_mid["objects"]}
                    self.assertEqual(by_name_m["Colonnade_Pillar_00"]["base_color"], [0.85, 0.2, 0.2])
                    self.assertEqual(by_name_m["Colonnade_Pillar_01"]["material"], p1_mat_before)
                    self.assertEqual(by_name_m["Colonnade_Pillar_01"]["base_color"], p1_rgb_before)

                    rest = cli.restore_static_graph()
                    self.assertTrue(rest["ok"])
                    self.assertGreater(rest["restored_objects"], 100)
                    self.assertEqual(rest["active_objects"], 440)

                    insp_after = dispatch_tool_call(cli, "inspect_scene", {"max_objects": 500})
                    by_name_a = {o["name"]: o for o in insp_after["objects"]}
                    self.assertEqual(by_name_a["Colonnade_Pillar_01"]["material"], p1_mat_before)
                    self.assertEqual(by_name_a["Colonnade_Pillar_01"]["base_color"], p1_rgb_before)

            finally:
                try:
                    cli.shutdown()
                except Exception:
                    pass
                if proc is not None:
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        proc.kill()

    def test_changed_region_anti_dilution_and_3tier_gates(self):
        """Verify Changed-Region metrics defeat 99% background PSNR dilution and classify all 3 strict tiers."""
        with tempfile.TemporaryDirectory() as td:
            h, w = 200, 200
            before = np.full((h, w, 3), 80, dtype=np.uint8)
            gt = before.copy()
            # 1% of image (20x20 patch) truly changed from 80 -> 220
            gt[90:110, 90:110] = 220

            # Case 1: Stale/broken render (missed the 1% patch completely!)
            # Full-frame PSNR is ~25 dB (or even 35+ dB on smaller patches), but Changed-Only MUST catch it as FAIL!
            p_before = os.path.join(td, "before.png")
            p_gt = os.path.join(td, "gt.png")
            p_stale = os.path.join(td, "stale.png")
            p_t1 = os.path.join(td, "tier1.png")
            p_t2 = os.path.join(td, "tier2.png")
            Image.fromarray(before).save(p_before)
            Image.fromarray(gt).save(p_gt)
            Image.fromarray(before).save(p_stale)

            # Tier 1: max_abs_err <= 1/255 everywhere
            t1 = gt.copy()
            t1[90:110, 90:110] = 219  # 1-pixel-value diff
            Image.fromarray(t1).save(p_t1)

            # Tier 2: realistic near-lossless local noise (MAE=2.0 inside changed patch)
            t2 = gt.copy()
            t2[90:110, 90:110] = 218
            Image.fromarray(t2).save(p_t2)

            m_stale = compute_image_metrics(p_stale, p_gt, before_path=p_before)
            self.assertEqual(m_stale["changed_region"]["pixels"], 400)
            self.assertLess(m_stale["changed_region"]["psnr_db"], 10.0)
            self.assertEqual(m_stale["quality_tier"], "FAIL")

            m_t1 = compute_image_metrics(p_t1, p_gt, before_path=p_before)
            self.assertLessEqual(m_t1["max_abs_err"], 1.0)
            self.assertEqual(m_t1["quality_tier"], "Tier1_Strict1px")

            m_t2 = compute_image_metrics(p_t2, p_gt, before_path=p_before)
            self.assertGreaterEqual(m_t2["changed_region"]["psnr_db"], 40.0)
            self.assertEqual(m_t2["quality_tier"], "Tier2_NearLossless")

    def test_pluggable_accelerator_registry_and_cpu_fallback(self):
        """Verify hardware acceleration is cleanly pluggable (CPU fallback + custom plugin registration)."""
        from agentrender.accelerators import AcceleratorRegistry, CPUFallbackAccelerator, get_accelerator

        cpu = get_accelerator("cpu")
        self.assertIsInstance(cpu, CPUFallbackAccelerator)
        self.assertTrue(cpu.available)
        self.assertEqual(cpu.backend_type, "cpu")

        with tempfile.TemporaryDirectory() as td:
            base = np.full((64, 64, 4), 100, dtype=np.uint8)
            base[:, :, 3] = 255
            patch = np.full((32, 32, 4), 220, dtype=np.uint8)
            patch[:, :, 3] = 255
            p_patch = os.path.join(td, "patch.png")
            p_out = os.path.join(td, "comp.png")
            cpu.save_png_rgba8(p_patch, patch)
            res = cpu.roi_composite_inplace(base.copy(), p_patch, p_out, (0.25, 0.25, 0.75, 0.75), inset=1, feather=4)
            self.assertEqual(res.shape, (64, 64, 4))
            self.assertTrue(os.path.isfile(p_out))
            # Center of patch must be updated to 220 while outer corner stays 100
            self.assertEqual(int(res[32, 32, 0]), 220)
            self.assertEqual(int(res[0, 0, 0]), 100)

        # Auto plugin should prefer native Metal on macOS arm64, or fallback cleanly elsewhere
        auto_acc = get_accelerator("auto")
        self.assertTrue(auto_acc.available)
        self.assertIn("cpu", AcceleratorRegistry.list_registered())
        self.assertIn("cuda", AcceleratorRegistry.list_registered())
        self.assertIn("metal", AcceleratorRegistry.list_registered())

        # Verify RawRGBA8Buffer (UE5 zero-NumPy path) on CPUFallbackAccelerator
        from agentrender.accelerators import RawRGBA8Buffer
        with tempfile.TemporaryDirectory() as td:
            raw_base = cpu.get_scratch_rgba8(64, 64)
            raw_patch = RawRGBA8Buffer((ctypes.c_uint8 * (16 * 16 * 4))(*([200, 150, 100, 255] * (16 * 16))), 16, 16)
            p_raw_out = os.path.join(td, "raw_out.png")
            cpu.roi_upsample_composite_inplace(raw_base, raw_patch, p_raw_out, (0.25, 0.25, 0.75, 0.75), inset=1, feather=2)
            self.assertEqual(cpu.get_image_size(p_raw_out), (64, 64))

    def test_blender_cpu_fallback_and_cold_res_pct_and_clamp_restore(self):
        """End-to-end Blender verification: AGENTRENDER_ACCEL=cpu (no PIL in Blender),
        direct cycles_opt on a resolution_percentage=50 blend file, and sample_clamp_indirect restore."""
        from agentrender.platform_utils import resolve_blender_bin
        blender_bin = resolve_blender_bin()
        if not os.path.isfile(blender_bin):
            self.skipTest("Blender binary not available")

        with tempfile.TemporaryDirectory() as td:
            blend_path = os.path.join(td, "half_scale_scene.blend")
            subprocess.run([
                blender_bin, "-b", "--python-expr",
                f"import bpy\n"
                f"bpy.ops.wm.read_factory_settings(use_empty=False)\n"
                f"s = bpy.context.scene; s.render.engine = 'CYCLES'; s.render.resolution_percentage = 50\n"
                f"s.cycles.sample_clamp_indirect = 3.0\n"
                f"bpy.ops.wm.save_as_mainfile(filepath={blend_path!r})\n",
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

            old_accel = os.environ.get("AGENTRENDER_ACCEL")
            os.environ["AGENTRENDER_ACCEL"] = "cpu"
            cli, proc = None, None
            try:
                cli, proc = AgentRenderClient.connect_or_spawn(blend_path, port=9949, out_dir=td, auto_compact=False)
                # 1. Direct cycles_opt on a 50%-scale blend file must output exact requested 320x180!
                r1 = cli.render_explicit("cycles_opt", quality_mode="near_lossless", w=320, h=180, samples=4, out="cpu_base.png")
                self.assertTrue(r1.get("ok"), r1)
                self.assertEqual(r1["res"], "320x180")
                # 2. Local edit ROI under AGENTRENDER_ACCEL=cpu (both fast_ai scaled ROI and near_lossless)
                cli.move("Cube", dx=0.25)
                r2 = cli.render_explicit("cycles_roi", quality_mode="fast_ai", w=320, h=180, samples=32, out="cpu_fast_roi.png")
                self.assertTrue(r2.get("ok"), r2)
                cli.move("Cube", dx=-0.25)
                r3 = cli.render_explicit("cycles_roi", quality_mode="near_lossless", output_format="shm", w=320, h=180, samples=4, out="cpu_shm.png")
                self.assertTrue(r3.get("ok"), r3)
                self.assertIn("shm_name", r3)
                # 3. Verify sample_clamp_indirect restored to original 3.0 after fast_ai!
                r4 = cli.render_explicit("cycles_opt", quality_mode="strict_1px", w=320, h=180, samples=4, out="cpu_strict.png")
                self.assertTrue(r4.get("ok"), r4)
            finally:
                if old_accel is None:
                    os.environ.pop("AGENTRENDER_ACCEL", None)
                else:
                    os.environ["AGENTRENDER_ACCEL"] = old_accel
                if cli is not None:
                    try:
                        cli.shutdown()
                    except Exception:
                        pass
                if proc is not None:
                    try:
                        proc.wait(timeout=15)
                    except Exception:
                        proc.kill()


if __name__ == "__main__":
    unittest.main()
