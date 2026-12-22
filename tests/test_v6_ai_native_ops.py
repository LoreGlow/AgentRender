import json
import os
import unittest
import numpy as np

from agentrender.ai_native_ops import (
    MultiModalSHMPublisher,
    apply_linear_hdr_postprocess,
    compute_disocclusion_roi_boxes,
    pack_contact_sheet_rgba8,
    read_multimodal_shm_pack,
    recompose_light_groups,
    reproject_frame_3d,
)

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class TestV6AINativeOps(unittest.TestCase):
    def test_linear_light_group_relighting_exact_identity(self):
        rng = np.random.default_rng(42)
        l1 = rng.uniform(0.0, 0.8, (32, 48, 3)).astype(np.float32)
        l2 = rng.uniform(0.0, 0.6, (32, 48, 3)).astype(np.float32)
        hdr, rgba8 = recompose_light_groups(
            {"Sun": l1, "Fill": l2},
            {"Sun": (1.5, (1.0, 0.9, 0.8)), "Fill": (0.5, (0.8, 0.9, 1.0))},
            exposure_ev=0.0,
            tonemap="standard",
        )
        expected = l1 * np.array([1.5, 1.35, 1.2], dtype=np.float32) + l2 * np.array([0.4, 0.45, 0.5], dtype=np.float32)
        self.assertLess(float(np.abs(hdr - expected).max()), 1e-5)
        self.assertEqual(rgba8.shape, (32, 48, 4))
        self.assertEqual(rgba8.dtype, np.uint8)

    def test_hdr_instant_postprocess_with_bloom_and_dof(self):
        hdr = np.full((64, 64, 3), 0.25, dtype=np.float32)
        hdr[28:36, 28:36] = 4.0  # bright emissive core
        depth = np.full((64, 64), 10.0, dtype=np.float32)
        depth[24:40, 24:40] = 3.0
        out = apply_linear_hdr_postprocess(
            hdr, exposure_ev=0.5, tonemap="aces", bloom_strength=0.25,
            depth_m=depth, dof_focus_dist=3.0, dof_strength=0.4,
        )
        self.assertEqual(out.shape, (64, 64, 4))
        self.assertEqual(out.dtype, np.uint8)
        self.assertGreater(int(out[32, 32, 0]), int(out[0, 0, 0]))

    def test_multimodal_shm_zero_copy_roundtrip(self):
        pub = MultiModalSHMPublisher("ar_test_mm")
        try:
            rgb = np.arange(16 * 16 * 4, dtype=np.uint8).reshape((16, 16, 4))
            depth = np.linspace(1.0, 20.0, 16 * 16, dtype=np.float32).reshape((16, 16))
            normal = np.zeros((16, 16, 3), dtype=np.float32)
            normal[:, :, 2] = 1.0
            mask = np.eye(16, dtype=np.int32)
            desc = pub.publish({"rgb": rgb, "depth_m": depth, "normal": normal, "mask_id": mask})
            rec = read_multimodal_shm_pack(desc)
            np.testing.assert_array_equal(rec["rgb"], rgb)
            np.testing.assert_array_equal(rec["depth_m"], depth)
            np.testing.assert_array_equal(rec["normal"], normal)
            np.testing.assert_array_equal(rec["mask_id"], mask)
        finally:
            pub.close()

    def test_contact_sheet_atlas_packing(self):
        tiles = [np.full((40, 60, 4), i * 30, dtype=np.uint8) for i in range(6)]
        atlas = pack_contact_sheet_rgba8(tiles, cols=3, pad_px=4)
        self.assertEqual(atlas.shape, (2 * 40 + 3 * 4, 3 * 60 + 4 * 4, 4))

    def test_3d_depth_reprojection_identity_and_disocclusion(self):
        h, w = 48, 64
        rgb = np.full((h, w, 4), 180, dtype=np.uint8)
        depth = np.full((h, w), 5.0, dtype=np.float32)
        eye = np.eye(4, dtype=np.float32)
        warped, valid = reproject_frame_3d(rgb, depth, eye, eye, fx=50.0, fy=50.0, cx=w * 0.5, cy=h * 0.5, src_depth_m=depth)
        self.assertGreater(float(valid.mean()), 0.90)
        self.assertEqual(int(warped[h // 2, w // 2, 0]), 180)
        boxes = compute_disocclusion_roi_boxes(valid)
        self.assertIsInstance(boxes, list)

    def test_v6_real_machine_manifest_invariants(self):
        jpath = os.path.join(ROOT, "benchmark_suite", "v6_ai_native_results", "v6_ai_native_results.json")
        if not os.path.isfile(jpath):
            self.skipTest("v6.0 benchmark manifest not generated on this machine.")
        with open(jpath) as f:
            m = json.load(f)
        self.assertGreaterEqual(m["blender_v6"]["relight_instant"]["speedup_shm_vs_persist"], 50.0)
        self.assertGreaterEqual(m["blender_v6"]["postprocess_instant"]["speedup_shm_vs_persist"], 50.0)
        self.assertGreaterEqual(m["blender_v6"]["render_multimodal"]["unique_instance_ids"], 5)
        self.assertGreaterEqual(m["blender_v6"]["moving_camera_reproj_5f"]["interp_mean_psnr_db"], 38.0)
        self.assertGreaterEqual(m["ue5_v6"]["ue5_focus_crop_4k_hwrt"]["speedup_shm_vs_4k"], 20.0)

    def test_agentrender_bench_v1_manifest_invariants(self):
        jpath = os.path.join(ROOT, "benchmark_suite", "agentrender_bench_v1", "agentrender_bench_results.json")
        if not os.path.isfile(jpath):
            self.skipTest("AgentRender-Bench v1.0 manifest not generated on this machine.")
        with open(jpath) as f:
            m = json.load(f)
        self.assertGreaterEqual(m["summary"]["total_rows"], 18)
        self.assertGreaterEqual(m["summary"]["gates_passed"], 18)
        self.assertGreaterEqual(m["summary"]["geomean_speedup_png"], 5.0)
        self.assertGreaterEqual(m["summary"]["geomean_speedup_shm"], 6.0)


if __name__ == "__main__":
    unittest.main()
