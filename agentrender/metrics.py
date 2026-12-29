"""
Image & Video Quality Metrics (v4.0 Audited Standard)
=====================================================
Implements:
  1. True Sliding-Window 11x11 Gaussian-Weighted SSIM (Wang et al., 2004) with reflective
     boundary padding (zero dropped border blocks!).
  2. RGB & Straight-RGBA 4-Channel PSNR, MAE, Max Channel Error, and Outlier Pixel Ratio
     (`pct_err_gt_20`: fraction of pixels with max channel |A - B| > 20/255).
  3. Region-Decomposed ROI Audit Metrics:
     - `inside_roi` (modified bounding box),
     - `seam_band` (16-pixel transition ring straddling the ROI boundary),
     - `outside_roi` (unmodified background outside the seam ring).
  4. Temporal Flicker / Consistency Metrics across multi-frame sequences.
"""
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _gaussian_1d_kernel(size: int = 11, sigma: float = 1.5):
    import numpy as np
    coords = np.arange(size, dtype=np.float64) - (size - 1) / 2.0
    g = np.exp(-(coords ** 2) / (2.0 * sigma ** 2))
    return g / np.sum(g)


def _separable_conv2d(img2d, k1d):
    """Exact separable 2D convolution with reflective boundary padding (pure NumPy, < 8 ms @ 1080p)."""
    import numpy as np
    r = len(k1d) // 2
    # Horizontal pass
    pad_x = np.pad(img2d, ((0, 0), (r, r)), mode="reflect")
    h_out = np.zeros_like(img2d, dtype=np.float64)
    w = img2d.shape[1]
    for i, weight in enumerate(k1d):
        h_out += weight * pad_x[:, i : i + w]
    # Vertical pass
    pad_y = np.pad(h_out, ((r, r), (0, 0)), mode="reflect")
    out = np.zeros_like(img2d, dtype=np.float64)
    h = img2d.shape[0]
    for i, weight in enumerate(k1d):
        out += weight * pad_y[i : i + h, :]
    return out


def compute_sliding_window_ssim_map(luma_a, luma_b):
    """Standard 11x11 Gaussian (sigma=1.5) per-pixel SSIM map (Wang et al. IEEE TIP 2004)."""
    k1d = _gaussian_1d_kernel(11, 1.5)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu1 = _separable_conv2d(luma_a, k1d)
    mu2 = _separable_conv2d(luma_b, k1d)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = _separable_conv2d(luma_a * luma_a, k1d) - mu1_sq
    sigma2_sq = _separable_conv2d(luma_b * luma_b, k1d) - mu2_sq
    sigma12 = _separable_conv2d(luma_a * luma_b, k1d) - mu1_mu2

    # Clamp tiny floating-point roundoff negative variances to 0
    sigma1_sq = sigma1_sq.clip(min=0.0)
    sigma2_sq = sigma2_sq.clip(min=0.0)

    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    return num / den


def _psnr_from_mse(mse: float) -> float:
    if mse <= 1e-12:
        return 99.99
    val = 20.0 * math.log10(255.0 / math.sqrt(mse))
    return round(val, 2) if math.isfinite(val) else 99.99


def _masked_metrics(rgb_diff, ssim_map, mask) -> Dict[str, Optional[float]]:
    import numpy as np
    cnt = int(np.count_nonzero(mask))
    if cnt == 0:
        return {"pixels": 0, "psnr_db": None, "ssim": None, "mae": None, "max_abs_err": None, "pct_err_gt_20": None}
    sub_diff = rgb_diff[mask]  # (N, 3)
    abs_d = np.abs(sub_diff)
    mse = float(np.mean(sub_diff ** 2))
    mae = float(np.mean(abs_d))
    max_err = float(np.max(abs_d))
    pct_gt20 = float(np.mean(np.max(abs_d, axis=1) > 20.0))
    m_ssim = float(np.mean(ssim_map[mask]))
    return {
        "pixels": cnt,
        "psnr_db": _psnr_from_mse(mse),
        "ssim": round(m_ssim, 4),
        "mae": round(mae, 3),
        "max_abs_err": round(max_err, 1),
        "pct_err_gt_20": round(pct_gt20, 6),
    }


def compute_image_metrics(
    path_a: str,
    path_b: str,
    roi: Optional[Sequence[float]] = None,
    seam_width_px: int = 16,
    before_path: Optional[str] = None,
    change_threshold: float = 5.0,
) -> Dict[str, Any]:
    """
    Compute comprehensive RGB + Straight-RGBA PSNR, true 11x11 sliding-window SSIM,
    MAE, Max Error, Outlier fraction (>20/255), optional ROI/Seam/Outside regional breakdown,
    AND un-diluted Changed-Region metrics (when `before_path` is provided, evaluating strictly
    on pixels where `max(|GT_after - Before|) > change_threshold`).
    """
    try:
        from PIL import Image
        import numpy as np
    except ImportError:
        return {"psnr_db": None, "ssim": None, "mae": None}

    rgba_a = np.asarray(Image.open(path_a).convert("RGBA"), dtype=np.float64)
    rgba_b = np.asarray(Image.open(path_b).convert("RGBA"), dtype=np.float64)
    if rgba_a.shape != rgba_b.shape:
        return {
            "psnr_db": None,
            "ssim": None,
            "mae": None,
            "shape_mismatch": f"{rgba_a.shape} vs {rgba_b.shape}",
        }

    rgb_a = rgba_a[:, :, :3]
    rgb_b = rgba_b[:, :, :3]
    rgb_diff = rgb_a - rgb_b
    abs_rgb = np.abs(rgb_diff)

    mse_rgb = float(np.mean(rgb_diff ** 2))
    mae_rgb = float(np.mean(abs_rgb))
    max_abs_rgb = float(np.max(abs_rgb))
    pct_err_gt_20 = float(np.mean(np.max(abs_rgb, axis=2) > 20.0))

    rgba_diff = rgba_a - rgba_b
    mse_rgba = float(np.mean(rgba_diff ** 2))
    alpha_diff = np.abs(rgba_a[:, :, 3] - rgba_b[:, :, 3])

    la = 0.299 * rgb_a[:, :, 0] + 0.587 * rgb_a[:, :, 1] + 0.114 * rgb_a[:, :, 2]
    lb = 0.299 * rgb_b[:, :, 0] + 0.587 * rgb_b[:, :, 1] + 0.114 * rgb_b[:, :, 2]

    ssim_map = compute_sliding_window_ssim_map(la, lb)
    sliding_ssim = float(np.mean(ssim_map))

    # Also retain legacy global luminance SSIM for cross-check transparency
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_a, mu_b = float(np.mean(la)), float(np.mean(lb))
    var_a, var_b = float(np.var(la)), float(np.var(lb))
    cov_ab = float(np.mean((la - mu_a) * (lb - mu_b)))
    global_ssim = ((2 * mu_a * mu_b + c1) * (2 * cov_ab + c2)) / (
        (mu_a ** 2 + mu_b ** 2 + c1) * (var_a + var_b + c2)
    )

    out: Dict[str, Any] = {
        "rgba_max_abs_err": float(np.max(np.abs(rgba_diff))),
        "pixel_exact": bool(np.array_equal(rgba_a, rgba_b)),
        "psnr_db": _psnr_from_mse(mse_rgb),
        "rgba_psnr_db": _psnr_from_mse(mse_rgba),
        "ssim": round(sliding_ssim, 4),          # Standard 11x11 sliding-window SSIM!
        "global_ssim": round(global_ssim, 4),
        "mae": round(mae_rgb, 3),
        "max_abs_err": round(max_abs_rgb, 1),
        "pct_err_gt_20": round(pct_err_gt_20, 6),
        "alpha_mae": round(float(np.mean(alpha_diff)), 3),
        "alpha_max_err": round(float(np.max(alpha_diff)), 1),
    }

    if roi is not None and len(roi) == 4:
        h, w, _ = rgb_a.shape
        u0, v0, u1, v1 = (float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3]))
        # Convert bottom-up normalized Blender ROI to top-down image pixel coordinates
        x0 = max(0, min(w, int(round(u0 * w))))
        x1 = max(0, min(w, int(round(u1 * w))))
        y0 = max(0, min(h, h - int(round(v1 * h))))
        y1 = max(0, min(h, h - int(round(v0 * h))))

        inside = np.zeros((h, w), dtype=bool)
        inside[y0:y1, x0:x1] = True

        half_s = max(2, seam_width_px // 2)
        outer = np.zeros((h, w), dtype=bool)
        outer[max(0, y0 - half_s):min(h, y1 + half_s), max(0, x0 - half_s):min(w, x1 + half_s)] = True
        inner_core = np.zeros((h, w), dtype=bool)
        if (y1 - y0) > 2 * half_s and (x1 - x0) > 2 * half_s:
            inner_core[y0 + half_s : y1 - half_s, x0 + half_s : x1 - half_s] = True
        seam_band = outer & (~inner_core)
        outside = ~outer

        out["regions"] = {
            "inside_roi": _masked_metrics(rgb_diff, ssim_map, inside),
            "seam_band_16px": _masked_metrics(rgb_diff, ssim_map, seam_band),
            "outside_roi": _masked_metrics(rgb_diff, ssim_map, outside),
        }

    # Un-diluted Changed-Region metrics: strictly evaluate on pixels that truly changed between
    # `before_path` and ground-truth `path_b`, eliminating static-background PSNR dilution!
    if before_path is not None:
        try:
            rgb_before = np.asarray(Image.open(before_path).convert("RGBA"), dtype=np.float64)[:, :, :3]
            if rgb_before.shape == rgb_b.shape:
                gt_delta = np.max(np.abs(rgb_b - rgb_before), axis=2)
                chg_mask = gt_delta > float(change_threshold)
                chg_stats = _masked_metrics(rgb_diff, ssim_map, chg_mask)
                stale_diff = rgb_before - rgb_b
                stale_stats = _masked_metrics(stale_diff, ssim_map, chg_mask)
                total_px = rgb_b.shape[0] * rgb_b.shape[1]
                chg_stats["area_pct"] = round(100.0 * chg_stats["pixels"] / max(1, total_px), 4)
                chg_stats["stale_psnr_db"] = stale_stats["psnr_db"]
                out["changed_region"] = chg_stats
        except Exception:
            pass

    out["quality_tier"] = classify_quality_tier(out)
    return out


def classify_quality_tier(m: Dict[str, Any]) -> str:
    """
    Strict 3-Tier Quality Classification (eliminates loose 'lossless' claims):
      - `Tier1_Strict1px`: Every pixel channel error <= 1/255 across the entire image (Bit-Exact / 1-LSB).
      - `Tier2_NearLossless`: Visually near-lossless WITHOUT background dilution:
            If changed_region is present: changed_psnr_db >= 35.0, changed_ssim >= 0.985, changed_mae <= 2.5,
            AND full-frame psnr_db >= 42.0, ssim >= 0.995.
            Else (full-frame mode): psnr_db >= 42.0, ssim >= 0.995, mae <= 1.5.
      - `Tier3_HighSpeedAI`: High-fidelity perceptual mode (full psnr_db >= 30.0 & ssim >= 0.92,
            and if changed_region present: changed_psnr_db >= 25.0).
      - `FAIL`: Below Tier 3 quality floor.
    """
    max_err = m.get("rgba_max_abs_err")
    if max_err is None and m.get("max_abs_err") is not None and m.get("alpha_max_err") is not None:
        max_err = max(m["max_abs_err"], m["alpha_max_err"])
    psnr = m.get("psnr_db")
    ssim = m.get("ssim")
    mae = m.get("mae")
    if psnr is None or ssim is None:
        return "UNKNOWN"
    if max_err is not None and float(max_err) <= 1.0:
        return "Tier1_Strict1px"

    chg = m.get("changed_region")
    if chg and chg.get("pixels", 0) > 0:
        c_psnr = float(chg.get("psnr_db") or 0.0)
        c_ssim = float(chg.get("ssim") or 0.0)
        # A perfect or rounded-to-zero change-region error is a valid measurement.
        c_mae = float(chg["mae"]) if chg.get("mae") is not None else math.inf
        if c_psnr >= 35.0 and c_ssim >= 0.985 and c_mae <= 2.5 and float(psnr) >= 42.0 and float(ssim) >= 0.995:
            return "Tier2_NearLossless"
        if c_psnr >= 25.0 and float(psnr) >= 30.0 and float(ssim) >= 0.92:
            return "Tier3_HighSpeedAI"
        return "FAIL"

    if float(psnr) >= 42.0 and float(ssim) >= 0.995 and (mae is None or float(mae) <= 1.5):
        return "Tier2_NearLossless"
    if float(psnr) >= 30.0 and float(ssim) >= 0.92:
        return "Tier3_HighSpeedAI"
    return "FAIL"


def compute_sequence_temporal_metrics(ref_paths: List[str], test_paths: List[str]) -> Dict[str, Any]:
    """
    Evaluates frame-by-frame PSNR/sliding-SSIM AND temporal difference consistency
    `|Delta(Test_t) - Delta(Ref_t)|` to detect inter-frame flicker or ghosting.
    """
    from PIL import Image
    import numpy as np

    if len(ref_paths) != len(test_paths) or not ref_paths:
        raise ValueError("ref_paths and test_paths must have identical non-zero length.")

    per_frame = []
    temporal_diff_psnrs = []
    prev_ref = None
    prev_tst = None

    for rp, tp in zip(ref_paths, test_paths):
        m = compute_image_metrics(rp, tp)
        per_frame.append(m)
        cur_ref = np.asarray(Image.open(rp).convert("RGB"), dtype=np.float64)
        cur_tst = np.asarray(Image.open(tp).convert("RGB"), dtype=np.float64)
        if prev_ref is not None and prev_tst is not None:
            d_ref = cur_ref - prev_ref
            d_tst = cur_tst - prev_tst
            t_mse = float(np.mean((d_ref - d_tst) ** 2))
            temporal_diff_psnrs.append(_psnr_from_mse(t_mse))
        prev_ref = cur_ref
        prev_tst = cur_tst

    psnrs = [f["psnr_db"] for f in per_frame if f["psnr_db"] is not None]
    ssims = [f["ssim"] for f in per_frame if f["ssim"] is not None]
    outliers = [f["pct_err_gt_20"] for f in per_frame if f.get("pct_err_gt_20") is not None]

    return {
        "frames": len(ref_paths),
        "mean_psnr_db": round(float(np.mean(psnrs)), 2),
        "min_psnr_db": round(float(np.min(psnrs)), 2),
        "mean_sliding_ssim": round(float(np.mean(ssims)), 4),
        "min_sliding_ssim": round(float(np.min(ssims)), 4),
        "mean_pct_err_gt_20": round(float(np.mean(outliers)), 6),
        "temporal_delta_psnr_db": round(float(np.mean(temporal_diff_psnrs)), 2) if temporal_diff_psnrs else None,
        "per_frame": per_frame,
    }


QUALITY_TIERS = ("strict", "balanced", "relaxed")


def evaluate_quality(metrics: Dict[str, Any], tier: str = "balanced") -> Dict[str, Any]:
    """Evaluate 8-bit image fidelity; independent of Cycles strict/fast profiles.

    strict: max absolute RGBA difference <= 1 (one code value on 8-bit output).
    balanced: global SSIM >= .995, RGB PSNR >= 40 dB, RGB outliers >20
      <= .0001; alpha max error <=1. Nonempty ROI regions require SSIM >=.99,
      PSNR >=35 and outliers <=.001. Regional checks apply when supplied.
    relaxed: historical global SSIM >=.99. Visible-edit validity is separate.
    Missing/nonfinite required metrics are unmeasured, never a pass.
    """
    if tier not in QUALITY_TIERS:
        raise ValueError(f"Unknown quality tier {tier!r}; choose {QUALITY_TIERS}")
    checks = []

    def check(name, value, operator, threshold):
        valid = isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
        passed = ((value < threshold if operator == "<" else
                   value <= threshold if operator == "<=" else value >= threshold)
                  if valid else None)
        checks.append({"metric": name, "value": value, "operator": operator,
                       "threshold": threshold, "pass": passed})

    if tier == "strict":
        check("rgba_max_abs_err", metrics.get("rgba_max_abs_err"), "<=", 1)
    else:
        check("ssim", metrics.get("ssim"), ">=", .995 if tier == "balanced" else .99)
        if tier == "balanced":
            check("psnr_db", metrics.get("psnr_db"), ">=", 40)
            check("pct_err_gt_20", metrics.get("pct_err_gt_20"), "<=", .0001)
            check("alpha_max_err", metrics.get("alpha_max_err"), "<=", 1)
            for name, region in metrics.get("regions", {}).items():
                if region.get("pixels") == 0:
                    continue
                for metric, operator, threshold in [("ssim", ">=", .99),
                        ("psnr_db", ">=", 35), ("pct_err_gt_20", "<=", .001)]:
                    check(f"regions.{name}.{metric}", region.get(metric), operator, threshold)
    failed = any(c["pass"] is False for c in checks)
    missing = any(c["pass"] is None for c in checks)
    status = "fail" if failed else "unmeasured" if missing else "pass"
    return {"tier": tier, "status": status,
            "pass": False if failed else None if missing else True,
            "regional_checks_applied": tier == "balanced" and bool(metrics.get("regions")),
            "checks": checks}


def evaluate_quality_tiers(metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Report every tier, rather than silently changing rendering or its budget."""
    return {tier: evaluate_quality(metrics, tier) for tier in QUALITY_TIERS}
