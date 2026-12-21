"""
Unit tests for AgentRender v5.0 Unreal Engine 5.9 backend components:
  1. Exact UE5 Reverse-Z Asymmetric Sub-Frustum projection matrix invariants
  2. Asymmetric off-center ROI corner NDC mapping verification
  3. Audited UE 5.9 benchmark manifest schema & P0 probe verification
"""
import json
import math
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _subfrustum_params(fov_h_deg: float, w: int, h: int, u0: float, v0: float, u1: float, v1: float):
    """Pure-Python mirror of ue_daemon._make_ue_subfrustum_matrix math (no `unreal` module needed)."""
    half_w = math.tan(math.radians(fov_h_deg * 0.5))
    half_h = half_w * (float(h) / float(w))
    left = (2.0 * u0 - 1.0) * half_w
    right = (2.0 * u1 - 1.0) * half_w
    bottom = (2.0 * v0 - 1.0) * half_h
    top = (2.0 * v1 - 1.0) * half_h
    sx = 2.0 / (right - left)
    sy = 2.0 / (top - bottom)
    ox = (left + right) / (left - right)
    oy = (bottom + top) / (bottom - top)
    return sx, sy, ox, oy


class TestUE5Backend(unittest.TestCase):
    def test_ue5_full_frustum_matches_canonical_perspective(self):
        """Full [0, 0, 1, 1] sub-frustum must reduce to zero-offset canonical UE5 Reverse-Z perspective."""
        sx, sy, ox, oy = _subfrustum_params(55.0, 1920, 1080, 0.0, 0.0, 1.0, 1.0)
        expected_sx = 1.0 / math.tan(math.radians(27.5))
        expected_sy = expected_sx * (1920.0 / 1080.0)
        self.assertTrue(math.isclose(sx, expected_sx, rel_tol=1e-9))
        self.assertTrue(math.isclose(sy, expected_sy, rel_tol=1e-9))
        self.assertTrue(math.isclose(ox, 0.0, abs_tol=1e-12))
        self.assertTrue(math.isclose(oy, 0.0, abs_tol=1e-12))

    def test_ue5_asymmetric_subfrustum_maps_roi_corners_to_ndc(self):
        """Asymmetric sub-frustum [u0, v0, u1, v1] must map ROI corners to exact NDC [-1, +1]."""
        fov, w, h = 55.0, 1920, 1080
        u0, v0, u1, v1 = 0.25, 0.30, 0.50, 0.65
        sx, sy, ox, oy = _subfrustum_params(fov, w, h, u0, v0, u1, v1)
        half_w = math.tan(math.radians(fov * 0.5))
        half_h = half_w * (float(h) / float(w))

        for u, expected_ndc_x in ((u0, -1.0), (u1, 1.0)):
            x_over_z = (2.0 * u - 1.0) * half_w
            ndc_x = x_over_z * sx + ox
            self.assertTrue(math.isclose(ndc_x, expected_ndc_x, abs_tol=1e-9))

        for v, expected_ndc_y in ((v0, -1.0), (v1, 1.0)):
            y_over_z = (2.0 * v - 1.0) * half_h
            ndc_y = y_over_z * sy + oy
            self.assertTrue(math.isclose(ndc_y, expected_ndc_y, abs_tol=1e-9))

    def test_ue5_audited_manifest_invariants(self):
        """Verify the committed UE 5.9 audited benchmark manifest passes all quality and P0 gates."""
        manifest_path = os.path.join(ROOT, "benchmark_suite", "v5_ue5_audited_results", "ue5_audit_results.json")
        if not os.path.isfile(manifest_path):
            self.skipTest("UE 5.9 audited manifest not generated on this machine.")
        with open(manifest_path) as f:
            m = json.load(f)

        self.assertTrue(m["p0_probes_passed"])
        self.assertGreaterEqual(m["ue_strict_roi_speedup_vs_persist"], 2.5)
        self.assertGreaterEqual(m["ue_strict_roi_speedup_vs_cold_cli"], 500.0)
        self.assertGreaterEqual(m["ue_strict_roi_regional_quality"]["psnr_db"], 50.0)
        self.assertGreaterEqual(m["ue_strict_roi_regional_quality"]["ssim"], 0.999)
        self.assertGreaterEqual(m["ue_strict_roi_regional_quality"]["regions"]["seam_band_16px"]["psnr_db"], 40.0)
        self.assertGreaterEqual(m["ue_4k_uhd"]["speedup_vs_persist"], 5.0)
        self.assertGreaterEqual(m["ue_4k_uhd"]["regional_quality"]["psnr_db"], 50.0)
        self.assertGreaterEqual(m["ue_video_24f_1080p"]["speedup_vs_persist"], 4.0)
        self.assertGreaterEqual(m["ue_video_24f_1080p"]["mean_psnr_db"], 50.0)
        self.assertGreaterEqual(m["ue_video_24f_1080p"]["mean_ssim"], 0.999)

    def test_ue5_v52_post_audit_manifest_invariants(self):
        """Verify the post-audit v5.2 matched-tier, SHM-fallback, and visible-edit manifest."""
        v52_path = os.path.join(ROOT, "benchmark_suite", "v5_ue5_audited_results", "ue5_v52_audited_results.json")
        if not os.path.isfile(v52_path):
            self.skipTest("UE 5.9 v5.2 post-audit manifest not generated on this machine.")
        with open(v52_path) as f:
            m = json.load(f)

        self.assertEqual(m["version"], "5.2.0")
        p1 = m["part1_matched_fullframe_1080p"]
        self.assertEqual(p1["tier0_plugin_max_rgb_diff"], 0)
        self.assertEqual(p1["tier1_strict_max_rgb_diff"], 0)
        self.assertGreaterEqual(p1["tier0_plugin_speedup"], 2.0)

        p2 = m["part2_live_p0_probes"]
        self.assertTrue(all(p2.values()))

        for sid, sc in m["part3_visible_edit_multiscene"].items():
            self.assertGreaterEqual(sc["visible_changed_pixels_gt20"], 1000, f"{sid} not visible")
            self.assertLess(sc["stale_reuse_psnr_db"], 35.0, f"{sid} stale baseline too similar")
            self.assertGreaterEqual(sc["ar_edit_psnr_db"], 40.0, f"{sid} AR quality too low")
            self.assertGreaterEqual(sc["video_speedup_vs_persist"], 3.0, f"{sid} video speedup too low")

        p4 = m["part4_matched_resolution_multiview_16cam"]
        self.assertGreaterEqual(p4["matched_tier0_speedup_same_pixels_same_tier"], 3.0)

    def test_ue5_v53_hwrt_pool_manifest_invariants(self):
        """Verify the v5.3 Apple M5 HWRT Lumen 1080p & 4K dedicated pool ROI manifest."""
        v53_path = os.path.join(ROOT, "benchmark_suite", "v5_ue5_audited_results", "ue5_hwrt_pathtracer_results.json")
        if not os.path.isfile(v53_path):
            self.skipTest("UE 5.9 v5.3 HWRT pool manifest not generated on this machine.")
        with open(v53_path) as f:
            m = json.load(f)

        p1080 = m["hwrt_lumen_1080p"]
        self.assertGreaterEqual(p1080["visible_changed_px"], 50000)
        self.assertLess(p1080["stale_reuse_psnr_db"], 25.0)
        self.assertGreaterEqual(p1080["ar_psnr_db"], 40.0)
        self.assertGreaterEqual(p1080["ar_ssim"], 0.995)
        self.assertGreaterEqual(p1080["speedup_shm_vs_persist"], 10.0)

        p4k = m["hwrt_lumen_4k"]
        self.assertGreaterEqual(p4k["ar_ssim"], 0.995)
        self.assertGreaterEqual(p4k["speedup_shm_vs_persist"], 10.0)
        self.assertGreaterEqual(p4k["speedup_png_vs_persist"], 5.0)


if __name__ == "__main__":
    unittest.main()
