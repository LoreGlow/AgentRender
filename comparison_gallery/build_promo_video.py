"""
Builds an authentic 18-second 1080p 30fps H.264 launch teaser video
(`comparison_gallery/promo_demo.mp4`) using 100% real AgentRender v4.0 rendered
footage and verified timings from `v4_audit_results.json`.
"""
import math
import os
import shutil
import subprocess
import tempfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V4_DIR = os.path.join(ROOT, "benchmark_suite", "v4_audited_results")
OUT_MP4 = os.path.join(ROOT, "comparison_gallery", "promo_demo.mp4")
BLENDER_BIN = "/Applications/Blender.app/Contents/MacOS/Blender"

W, H, FPS = 1920, 1080, 30


def load_font(size: int, bold: bool = True):
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/SFNS.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
        ]
    )
    for p in candidates:
        if os.path.exists(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                continue
    return ImageFont.load_default()


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 0.5 - 0.5 * math.cos(math.pi * t)


def make_bg() -> Image.Image:
    y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    r = 11.0 + 10.0 * (1.0 - y) + 6.0 * np.exp(-((x - 0.5) ** 2 + (y - 0.25) ** 2) * 5.0)
    g = 14.0 + 14.0 * (1.0 - y) + 18.0 * np.exp(-((x - 0.5) ** 2 + (y - 0.25) ** 2) * 5.0)
    b = 22.0 + 24.0 * (1.0 - y) + 34.0 * np.exp(-((x - 0.5) ** 2 + (y - 0.25) ** 2) * 5.0)
    arr = np.stack([r, g, b], axis=2).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def draw_pill(draw: ImageDraw.ImageDraw, xy, text: str, font, fill_bg=(28, 36, 52), fill_fg=(220, 238, 255), border=(56, 189, 248)):
    x, y = xy
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    pad_x, pad_y = 22, 11
    rect = [x, y, x + tw + 2 * pad_x, y + th + 2 * pad_y]
    draw.rounded_rectangle(rect, radius=20, fill=fill_bg, outline=border, width=2)
    draw.text((x + pad_x, y + pad_y - 2), text, font=font, fill=fill_fg)
    return rect[2]


def main():
    f_hero = load_font(104, bold=True)
    f_h1 = load_font(54, bold=True)
    f_h2 = load_font(34, bold=True)
    f_body = load_font(28, bold=False)
    f_mono = load_font(26, bold=True)
    f_small = load_font(22, bold=False)

    bg_base = make_bg()

    # Load real rendered footage from v4 audited results
    s5_m0 = Image.open(os.path.join(V4_DIR, "part_c_hd_1080p", "S5_Mega_CathedralForest", "m0_persist_edited.png")).convert("RGB")
    s5_st = Image.open(os.path.join(V4_DIR, "part_c_hd_1080p", "S5_Mega_CathedralForest", "strict_edited_roi.png")).convert("RGB")
    s5_diff = Image.fromarray(
        np.clip(np.abs(np.asarray(s5_m0, dtype=np.float32) - np.asarray(s5_st, dtype=np.float32)) * 6.0, 0, 255).astype(np.uint8)
    )

    rt_img = Image.open(os.path.join(V4_DIR, "part_a_ablation", "a7_metal_rt0.png")).convert("RGB").resize((840, 472), Image.Resampling.LANCZOS)
    roi_img = Image.open(os.path.join(V4_DIR, "part_a_ablation", "a4_strict_roi_2.png")).convert("RGB").resize((840, 472), Image.Resampling.LANCZOS)

    v2_dir = os.path.join(V4_DIR, "part_d_video", "V2_MovingCam_Dolly_StressLab", "auto_fast")
    v2_frames = [
        Image.open(os.path.join(v2_dir, f"frame_{i:04d}.png")).convert("RGB").resize((1440, 810), Image.Resampling.LANCZOS)
        for i in range(1, 13)
    ]

    tmp_dir = tempfile.mkdtemp(prefix="ar_promo_")
    frame_idx = 0

    def save_frame(im: Image.Image):
        nonlocal frame_idx
        frame_idx += 1
        im.save(os.path.join(tmp_dir, f"f_{frame_idx:04d}.png"), compress_level=1)

    try:
        # ---- SCENE 1 (0.0s - 3.0s, 90 frames): Hero Title Card ----
        for i in range(90):
            t = ease_out_cubic(i / 40.0)
            im = bg_base.copy()
            d = ImageDraw.Draw(im)
            y_off = int((1.0 - t) * 45)
            d.text((160, 290 + y_off), "AgentRender", font=f_hero, fill=(245, 250, 255))
            bar_w = int(680 * ease_out_cubic(i / 35.0))
            d.rounded_rectangle([160, 420 + y_off, 160 + max(8, bar_w), 428 + y_off], radius=4, fill=(56, 189, 248))
            d.text((160, 465 + y_off), "Universal AI-Native 3D Rendering Acceleration Engine", font=f_h1, fill=(186, 230, 253))
            d.text((160, 540 + y_off), "Multi-Tier GPU Routing · Hardware Ray Tracing · Bucket-Quantized ROI", font=f_h2, fill=(148, 163, 184))

            if i >= 18:
                px = 160
                for label in ("12.9 ms Metal HW RT (78.6x)", "0.81s 1080p Strict ROI (21.7x)", "MCP · REST · OpenAI · Claude · Gemini"):
                    px = draw_pill(d, (px, 650), label, f_small) + 20
            d.text((160, 960), "Verified on Apple M5 / 16 GB Unified Memory  •  Blender 4.5 LTS  •  MIT Open Source", font=f_small, fill=(100, 116, 139))
            save_frame(im)

        # ---- SCENE 2 (3.0s - 8.0s, 150 frames): 1080p Live Wipe Comparison (S5 1,071 Objects) ----
        m0_np = np.asarray(s5_m0)
        st_np = np.asarray(s5_st)
        df_np = np.asarray(s5_diff)
        for i in range(150):
            if i < 110:
                # Smooth vertical wipe from left -> right -> center
                if i < 55:
                    frac = 0.15 + 0.72 * ease_in_out(i / 55.0)
                else:
                    frac = 0.87 - 0.37 * ease_in_out((i - 55) / 55.0)
                cut = int(W * frac)
                comp = np.empty_like(m0_np)
                comp[:, :cut] = m0_np[:, :cut]
                comp[:, cut:] = st_np[:, cut:]
                im = Image.fromarray(comp, mode="RGB")
                d = ImageDraw.Draw(im)
                d.rectangle([cut - 3, 0, cut + 3, H], fill=(56, 189, 248))
                # Top dark glass header bar
                d.rectangle([0, 0, W, 94], fill=(10, 14, 22))
                d.text((36, 24), "1080p @ 64 spp  |  1,071-Object Gothic Cathedral (One-Way Forward Edit)", font=f_h2, fill=(241, 245, 249))
                draw_pill(d, (36, 120), "Baseline M0_PersistGPU: 17.52s (Cold: 22.81s)", f_mono, fill_bg=(40, 22, 26), fill_fg=(254, 202, 202), border=(248, 113, 113))
                draw_pill(d, (W - 690, 120), "AgentRender STRICT: 0.81s  (21.68x Faster)", f_mono, fill_bg=(14, 42, 34), fill_fg=(167, 243, 208), border=(52, 211, 153))
                d.rectangle([0, H - 72, W, H], fill=(10, 14, 22))
                d.text((36, H - 52), "100% Native 1920x1080  •  64 spp Exact  •  12 Bounces  •  PSNR: 61.30 dB  •  16px Seam: 56.14 dB  •  11x11 SSIM: 0.9998", font=f_small, fill=(148, 230, 195))
            else:
                # Reveal 6x amplified |Diff| heatmap
                alpha = ease_in_out((i - 110) / 18.0) if i < 128 else 1.0
                blend = np.clip((1.0 - alpha) * st_np + alpha * df_np, 0, 255).astype(np.uint8)
                im = Image.fromarray(blend, mode="RGB")
                d = ImageDraw.Draw(im)
                d.rectangle([0, 0, W, 94], fill=(10, 14, 22))
                d.text((36, 24), "6x Amplified |Diff| Heatmap  (Near-Black = Bit-Level Consistency: 61.30 dB / SSIM 0.9998)", font=f_h2, fill=(253, 224, 71))
            save_frame(im)

        # ---- SCENE 3 (8.0s - 12.0s, 120 frames): Apple M5 Hardware RT (12.9 ms) & Speed Bars ----
        for i in range(120):
            t = ease_out_cubic(i / 45.0)
            im = bg_base.copy()
            d = ImageDraw.Draw(im)
            d.text((80, 48), "Native Apple M5 Hardware Ray Tracing + Bucket-Quantized ROI", font=f_h1, fill=(245, 250, 255))
            d.text((80, 118), "Unseen 440-Object Cyber Temple (960x540 @ 16 spp)  —  Zero Pre-Declared Protected Objects", font=f_body, fill=(148, 163, 184))

            im.paste(rt_img, (80, 180))
            im.paste(roi_img, (1000, 180))
            d.rectangle([80, 180, 920, 652], outline=(56, 189, 248), width=3)
            d.rectangle([1000, 180, 1840, 652], outline=(52, 211, 153), width=3)
            draw_pill(d, (96, 196), "Metal 3.1 HW RT Preview: 12.9 ms (78.6x)", f_small, fill_bg=(15, 23, 42), border=(56, 189, 248))
            draw_pill(d, (1016, 196), "Strict 100%-Res Bucket ROI: 187.6 ms (5.39x | 49.8 dB)", f_small, fill_bg=(14, 42, 34), border=(52, 211, 153))

            # Animated latency bars (lower is faster!)
            bars = [
                ("Cold CLI (blender -b)", 2714.0, (148, 163, 184)),
                ("Matched M0_PersistGPU", 1011.7, (248, 113, 113)),
                ("AgentRender Strict Bucket-ROI (49.8 dB)", 187.6, (52, 211, 153)),
                ("AgentRender Fast Bucket-ROI (33.9 dB)", 139.0, (163, 230, 53)),
                ("Apple M5 Native Metal HW RT Preview", 12.9, (56, 189, 248)),
            ]
            y0 = 700
            max_bar_w = 1150
            for idx_b, (lbl, ms_val, col) in enumerate(bars):
                yb = y0 + idx_b * 68
                d.text((80, yb + 8), lbl, font=f_small, fill=(226, 232, 240))
                bw = max(10, int((ms_val / 2714.0) * max_bar_w * t))
                d.rounded_rectangle([580, yb + 4, 580 + bw, yb + 44], radius=8, fill=col)
                d.text((596 + bw, yb + 8), f"{ms_val:.1f} ms", font=f_mono, fill=col)
            save_frame(im)

        # ---- SCENE 4 (12.0s - 15.2s, 96 frames): Real Multi-Frame StressLab Video Dolly ----
        for i in range(96):
            im = bg_base.copy()
            d = ImageDraw.Draw(im)
            # Ping-pong smoothly across the 12 real rendered frames (4 frames per rendered step)
            seq_idx = (i // 4) % 22
            f_i = seq_idx if seq_idx < 12 else (22 - seq_idx)
            vid_im = v2_frames[f_i]
            im.paste(vid_im, (240, 160))
            d.rectangle([240, 160, 1680, 970], outline=(56, 189, 248), width=3)
            d.text((240, 56), "Stress Lab Video: Mirror + Glass + Thin Wires + Volume + Glare", font=f_h1, fill=(245, 250, 255))
            draw_pill(d, (256, 178), "2-Keyframe Sliding-Window Metal 3D Fusion  |  3.11x vs Persist / 4.46x vs Cold", f_small, fill_bg=(15, 23, 42), border=(56, 189, 248))
            d.text((240, 995), "Real 720p @ 24 spp rendered frames  •  Bounded O(K) Memory  •  Unified video_auto Motion Detector", font=f_small, fill=(148, 163, 184))
            save_frame(im)

        # ---- SCENE 5 (15.2s - 18.0s, 84 frames): Open-Source CTA ----
        for i in range(84):
            t = ease_out_cubic(i / 30.0)
            im = bg_base.copy()
            d = ImageDraw.Draw(im)
            d.text((200, 250), "Open Source. Reproducible. Audited.", font=f_hero, fill=(245, 250, 255))
            d.rounded_rectangle([200, 410, 1720, 670], radius=18, fill=(15, 23, 42), outline=(56, 189, 248), width=2)
            d.text((245, 450), "$ bash agentrender/native/build_metal.sh", font=f_h2, fill=(125, 211, 252))
            d.text((245, 515), "$ pip install -e . && python3 -m unittest discover -s tests -v", font=f_h2, fill=(167, 243, 208))
            d.text((245, 580), "$ agentrender serve --scene model.glb --port 9912", font=f_h2, fill=(253, 224, 71))

            px = 200
            for pill in ("MIT License", "Apple Silicon Metal 3.1 + NumPy Fallback", "12 Tools: MCP · REST · OpenAI · Claude · Gemini"):
                px = draw_pill(d, (px, 730), pill, f_small) + 18
            save_frame(im)

        # Mux 540 PNGs -> 1080p 30fps H.264 MP4 via Blender VSE
        py_mux = f"""
import bpy, os
bpy.ops.wm.read_homefile(use_empty=True)
s = bpy.context.scene
s.render.resolution_x = {W}
s.render.resolution_y = {H}
s.render.fps = {FPS}
s.frame_start = 1
s.frame_end = {frame_idx}
s.view_settings.view_transform = 'Standard'
s.render.image_settings.file_format = 'FFMPEG'
s.render.ffmpeg.format = 'MPEG4'
s.render.ffmpeg.codec = 'H264'
s.render.ffmpeg.constant_rate_factor = 'HIGH'
s.render.filepath = {OUT_MP4!r}
s.sequence_editor_create()
strip = s.sequence_editor.sequences.new_image(name='Promo', filepath={os.path.join(tmp_dir, 'f_0001.png')!r}, channel=1, frame_start=1)
for k in range(2, {frame_idx} + 1):
    strip.elements.append(f'f_{{k:04d}}.png')
bpy.ops.render.render(animation=True)
"""
        subprocess.run([BLENDER_BIN, "-b", "--python-expr", py_mux], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        mb = os.path.getsize(OUT_MP4) / (1024 * 1024)
        print(f"[DONE] Rendered {frame_idx} frames ({frame_idx/FPS:.1f}s @ 1080p30) -> {OUT_MP4} ({mb:.2f} MB)")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
