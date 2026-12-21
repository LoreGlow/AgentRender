"""
Generates 3-Column Audited Visual Comparison Gallery for AgentRender v4.0:
  [Left: Fair Matched M0_PersistGPU Ground Truth] | [Center: AgentRender v4.0 Output] | [Right: 6x Amplified |Diff| Heatmap]
"""
import json
import os
import sys
import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from agentrender.metrics import compute_image_metrics

GAL_DIR = os.path.join(ROOT, "comparison_gallery")
os.makedirs(GAL_DIR, exist_ok=True)


def make_triptych(ref_path: str, test_path: str, out_path: str, title_left: str, title_mid: str, roi=None):
    im_ref = Image.open(ref_path).convert("RGB")
    im_tst = Image.open(test_path).convert("RGB")
    w, h = im_ref.size
    m = compute_image_metrics(ref_path, test_path, roi=roi, seam_width_px=16)

    a = np.asarray(im_ref, dtype=np.float32)
    b = np.asarray(im_tst, dtype=np.float32)
    diff6 = np.clip(np.abs(a - b) * 6.0, 0.0, 255.0).astype(np.uint8)
    im_diff = Image.fromarray(diff6)

    # Downscale panel width to max 800px so 3-panel triptych is crisp ~2400px wide
    pw = min(800, w)
    ph = int(round(h * (pw / float(w))))
    p_ref = im_ref.resize((pw, ph), Image.Resampling.LANCZOS)
    p_tst = im_tst.resize((pw, ph), Image.Resampling.LANCZOS)
    p_dif = im_diff.resize((pw, ph), Image.Resampling.NEAREST)

    bar_h = 54
    canvas = Image.new("RGB", (pw * 3 + 16, ph + bar_h), (18, 20, 26))
    canvas.paste(p_ref, (0, bar_h))
    canvas.paste(p_tst, (pw + 8, bar_h))
    canvas.paste(p_dif, (pw * 2 + 16, bar_h))

    draw = ImageDraw.Draw(canvas)
    seam_txt = ""
    if "regions" in m and m["regions"]["seam_band_16px"]["psnr_db"] is not None:
        seam_txt = f" | 16px-Seam {m['regions']['seam_band_16px']['psnr_db']} dB"
    draw.text((14, 16), title_left, fill=(235, 238, 245))
    draw.text((pw + 22, 16), f"{title_mid}  [PSNR {m['psnr_db']} dB | 11x11-SSIM {m['ssim']}{seam_txt}]", fill=(130, 245, 175))
    draw.text((pw * 2 + 30, 16), f"6x Amplified |Diff|  [MAE {m['mae']} | >20/255: {m['pct_err_gt_20']*100:.3f}%]", fill=(255, 195, 120))
    canvas.save(out_path)
    return m


def main():
    res_json = os.path.join(ROOT, "benchmark_suite", "v4_audited_results", "v4_audit_results.json")
    data = json.load(open(res_json))

    hd_by_id = {r["scene_id"]: r for r in data["part_c_hd_1080p"]}

    # 1. S6_Audit_StressLab 1080p Strict Forward-Edit ROI (Mirror + Glass + Thin Wires + Cast Shadow + Volume + Glare)
    s6 = hd_by_id["S6_Audit_StressLab"]
    make_triptych(
        s6["paths"]["m0_persist_edited"],
        s6["paths"]["strict_edited_roi"],
        os.path.join(GAL_DIR, "v4_compare_1_StressLab_1080p_StrictROI.png"),
        f"M0_PersistGPU 1080p@64spp ({s6['m0_persist_edit_s']}s)",
        f"AgentRender v4.0 STRICT ROI ({s6['strict_roi_edit_s']}s, {s6['strict_roi_speedup_vs_persist']}x vs Persist / {s6['strict_roi_speedup_vs_cold']}x vs Cold)",
    )

    # 2. S5_Mega_CathedralForest 1080p Strict Forward-Edit ROI (1,071 Objects + 16 Glass Windows)
    s5 = hd_by_id["S5_Mega_CathedralForest"]
    make_triptych(
        s5["paths"]["m0_persist_edited"],
        s5["paths"]["strict_edited_roi"],
        os.path.join(GAL_DIR, "v4_compare_2_S5_MegaCathedral_1080p_StrictROI.png"),
        f"M0_PersistGPU 1080p@64spp ({s5['m0_persist_edit_s']}s)",
        f"AgentRender v4.0 STRICT ROI ({s5['strict_roi_edit_s']}s, {s5['strict_roi_speedup_vs_persist']}x vs Persist / {s5['strict_roi_speedup_vs_cold']}x vs Cold)",
    )

    # 3. Unseen_CyberTemple 1080p Fast Forward-Edit ROI
    ut = hd_by_id["Unseen_CyberTemple"]
    make_triptych(
        ut["paths"]["m0_persist_edited"],
        ut["paths"]["fast_edited_roi"],
        os.path.join(GAL_DIR, "v4_compare_3_UnseenTemple_1080p_FastROI.png"),
        f"M0_PersistGPU 1080p@64spp ({ut['m0_persist_edit_s']}s)",
        f"AgentRender v4.0 FAST ROI ({ut['fast_roi_edit_s']}s, {ut['fast_roi_speedup_vs_persist']}x vs Persist / {ut['fast_roi_speedup_vs_cold']}x vs Cold)",
    )
    print("Generated 3 v4.0 audited triptych comparisons in", GAL_DIR)


if __name__ == "__main__":
    main()
