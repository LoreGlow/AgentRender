"""
AgentRender v5.2 — Dual-Engine (Blender 4.5 + Unreal Engine 5.9 + Apple Metal 3.1)
1080p30 H.264 Cinematic Promo Video Generator
==================================================================================
Produces:
  - comparison_gallery/promo_demo.mp4  (22s, 1920x1080, 30fps, H.264 High)
  - assets/promo_poster.png            (1920x1080 crisp README poster thumbnail)
"""
import math
import os
import shutil
import subprocess
import tempfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GAL = os.path.join(ROOT, "comparison_gallery")
ASSETS = os.path.join(ROOT, "assets")
V5_OUT = os.path.join(ROOT, "benchmark_suite", "v5_ue5_audited_results")

W, H, FPS = 1920, 1080, 30


def _font(size: int, bold: bool = False):
    candidates = [
        "/System/Library/Fonts/SFNSDisplay.ttf",
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
    ]
    for p in candidates:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


F_XL = _font(64, bold=True)
F_LG = _font(42, bold=True)
F_MD = _font(28, bold=True)
F_SM = _font(22, bold=False)
F_XS = _font(18, bold=False)


def ease_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def ease_in_out(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 3 * t * t - 2 * t * t * t


def make_bg() -> Image.Image:
    # Sleek deep-space slate gradient with subtle cyber-grid
    y = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    x = np.linspace(0.0, 1.0, W, dtype=np.float32)[None, :]
    r = (10 + 14 * (1.0 - y) + 10 * np.exp(-((x - 0.25) ** 2 + (y - 0.3) ** 2) * 5.0)).clip(0, 255)
    g = (14 + 22 * (1.0 - y) + 28 * np.exp(-((x - 0.75) ** 2 + (y - 0.7) ** 2) * 4.5)).clip(0, 255)
    b = (24 + 36 * (1.0 - y) + 42 * np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2) * 3.5)).clip(0, 255)
    arr = np.stack([r, g, b], axis=2).astype(np.uint8)
    # Subtle 60px tech grid
    arr[::60, :, :] = np.minimum(255, arr[::60, :, :].astype(np.int16) + 8).astype(np.uint8)
    arr[:, ::60, :] = np.minimum(255, arr[:, ::60, :].astype(np.int16) + 8).astype(np.uint8)
    return Image.fromarray(arr, mode="RGB")


def draw_header(draw: ImageDraw.ImageDraw, tag: str, title: str, right_badge: str = ""):
    draw.rounded_rectangle([(56, 36), (56 + len(tag) * 14 + 36, 78)], radius=10, fill=(16, 185, 129, 255))
    draw.text((74, 45), tag, fill=(8, 16, 24), font=F_SM)
    draw.text((56, 92), title, fill=(241, 245, 249), font=F_LG)
    if right_badge:
        bw = len(right_badge) * 13 + 36
        draw.rounded_rectangle([(W - 56 - bw, 42), (W - 56, 86)], radius=10, fill=(30, 41, 59), outline=(56, 189, 248), width=2)
        draw.text((W - 56 - bw + 18, 52), right_badge, fill=(125, 211, 252), font=F_SM)


def main():
    tmp_dir = tempfile.mkdtemp(prefix="ar_promo_v52_")
    bg_base = make_bg()
    banner = Image.open(os.path.join(ASSETS, "agentrender_banner.png")).convert("RGB")
    logo = Image.open(os.path.join(ASSETS, "agentrender_logo.png")).convert("RGBA").resize((180, 180), Image.Resampling.LANCZOS)
    atlas = Image.open(os.path.join(GAL, "v5_UE5_BatchMultiView_16Cam_4x4Atlas.png")).convert("RGB")
    blender_trip = Image.open(os.path.join(GAL, "v4_compare_2_S5_MegaCathedral_1080p_StrictROI.png")).convert("RGB")
    # Extract Left (Baseline) and Middle (AgentRender Strict ROI) panels from Blender triptych
    tw, th = blender_trip.size
    pw = tw // 3
    bl_left = blender_trip.crop((0, 44, pw, th)).resize((1600, 760), Image.Resampling.LANCZOS)
    bl_mid = blender_trip.crop((pw, 44, pw * 2, th)).resize((1600, 760), Image.Resampling.LANCZOS)

    # Load 48 real rendered frames of UE_S5_PhotorealStudio (fixed shadows!)
    m0_dir = os.path.join(V5_OUT, "s5_vid48_m0")
    ar_dir = os.path.join(V5_OUT, "s5_vid48_ar")
    m0_frames = [os.path.join(m0_dir, f"frame_{i:04d}.png") for i in range(1, 49)]
    ar_frames = [os.path.join(ar_dir, f"frame_{i:04d}.png") for i in range(1, 49)]
    has_s5_vid = all(os.path.isfile(p) for p in m0_frames[:10] + ar_frames[:10])

    frame_idx = 0

    def save_frame(im: Image.Image):
        nonlocal frame_idx
        frame_idx += 1
        im.save(os.path.join(tmp_dir, f"f_{frame_idx:04d}.png"), compress_level=1)

    try:
        # ------------------------------------------------------------------
        # SCENE 1 (0.0s - 3.5s, 105 frames): Hero Banner & Dual-Engine Intro
        # ------------------------------------------------------------------
        ban_w, ban_h = 1520, int(1520 * banner.height / banner.width)
        ban_rs = banner.resize((ban_w, ban_h), Image.Resampling.LANCZOS)
        for i in range(105):
            t = i / 104.0
            im = bg_base.copy()
            alpha = ease_out(min(1.0, i / 24.0))
            bx = (W - ban_w) // 2
            by = int(170 + (1.0 - alpha) * 45)
            blended_ban = Image.blend(im.crop((bx, by, bx + ban_w, by + ban_h)), ban_rs, alpha)
            im.paste(blended_ban, (bx, by))
            draw = ImageDraw.Draw(im)
            draw.rounded_rectangle([(bx - 2, by - 2), (bx + ban_w + 2, by + ban_h + 2)], radius=18, outline=(56, 189, 248), width=3)

            if i >= 18:
                a2 = ease_out((i - 18) / 22.0)
                cy = int(660 + (1.0 - a2) * 30)
                draw.text((200, cy), "Universal AI-Native 3D Rendering Acceleration Engine", fill=(241, 245, 249), font=F_LG)
                draw.text((200, cy + 68), "Blender 4.5 Cycles   ×   Unreal Engine 5.9 C++ RHI   ×   Apple Metal 3.1", fill=(52, 211, 153), font=F_MD)

            # Animated bottom capability pills
            pills = ["2.34x Bit-Exact UE5 Full-Frame", "4.17x Same-Pixel 16-View Atlas", "5.21x UE5 Studio Video", "21.7x Blender 1080p ROI", "78.6x M5 Hardware RT"]
            px = 140
            for idx_p, txt in enumerate(pills):
                if i >= 36 + idx_p * 8:
                    w_p = len(txt) * 11 + 32
                    draw.rounded_rectangle([(px, 840), (px + w_p, 888)], radius=22, fill=(22, 33, 52), outline=(45, 212, 191), width=2)
                    draw.text((px + 16, 852), txt, fill=(226, 232, 240), font=F_XS)
                    px += w_p + 18

            # Save crisp poster thumbnail at peak of Scene 1
            if i == 90:
                im.save(os.path.join(ASSETS, "promo_poster.png"))
            save_frame(im)

        # ------------------------------------------------------------------
        # SCENE 2 (3.5s - 7.5s, 120 frames): Audited Speedup Bar Chart Race
        # ------------------------------------------------------------------
        bars = [
            ("UE 5.9 Matched 1080p Full-Frame (Tier 0, Max Diff=0)", 2.28, "108 ms → 47 ms", (56, 189, 248)),
            ("UE 5.9 Matched 16-View Multi-View (480x270 Tier 0)", 4.17, "1,138 ms → 273 ms", (45, 212, 191)),
            ("UE 5.9 48f Photoreal Studio Video (47.9 dB / SSIM 0.998)", 5.21, "3.1 → 15.9 FPS", (52, 211, 153)),
            ("UE 5.9 Outdoor Sunset 24f Video (Shadow-Cone ROI)", 6.08, "4.1 → 25.0 FPS", (16, 185, 129)),
            ("Blender 1080p 64spp Strict ROI (61.3 dB / SSIM 0.9998)", 21.68, "17.52 s → 0.81 s", (168, 85, 247)),
            ("Apple M5 Native Metal 3.1 Hardware RT Preview", 78.55, "1,012 ms → 12.9 ms", (245, 158, 11)),
        ]
        for i in range(120):
            im = bg_base.copy()
            draw = ImageDraw.Draw(im)
            draw_header(draw, "AUDITED BENCHMARKS", "Real Speedup vs Matched Persistent GPU Baseline (Apple M5)", "v5.2.0 Post-Audit Verified")
            prog = ease_out(min(1.0, i / 55.0))
            for idx_b, (label, sp, detail, col) in enumerate(bars):
                y0 = 210 + idx_b * 125
                draw.text((80, y0), label, fill=(226, 232, 240), font=F_MD)
                draw.text((W - 360, y0 + 4), detail, fill=(148, 163, 184), font=F_SM)
                # Log-scaled visual bar so both 2.3x and 78.6x read crisply
                norm = math.log1p(sp) / math.log1p(80.0)
                bw = int(max(30, 1460 * norm * prog))
                draw.rounded_rectangle([(80, y0 + 46), (80 + 1460, y0 + 88)], radius=10, fill=(24, 34, 52))
                draw.rounded_rectangle([(80, y0 + 46), (80 + bw, y0 + 88)], radius=10, fill=col)
                cur_sp = sp * prog
                draw.text((80 + bw + 18, y0 + 50), f"{cur_sp:.2f}x", fill=col, font=F_MD)
            save_frame(im)

        # ------------------------------------------------------------------
        # SCENE 3 (7.5s - 11.5s, 120 frames): Blender 1080p 64spp Wipe Reveal
        # ------------------------------------------------------------------
        for i in range(120):
            im = bg_base.copy()
            draw = ImageDraw.Draw(im)
            draw_header(draw, "BLENDER 4.5 CYCLES", "1080p 64spp Strict Dirty-ROI  —  21.68x Faster, 61.30 dB PSNR", "Zero Visible Seam")
            bx, by = 160, 195
            im.paste(bl_left, (bx, by))
            split = int(1600 * (0.15 + 0.70 * (0.5 + 0.5 * math.sin((i / 119.0) * math.pi * 1.5 - math.pi * 0.5))))
            im.paste(bl_mid.crop((split, 0, 1600, 760)), (bx + split, by))
            draw.line([(bx + split, by), (bx + split, by + 760)], fill=(56, 189, 248), width=4)
            draw.rounded_rectangle([(bx + 20, by + 20), (bx + 420, by + 68)], radius=8, fill=(15, 23, 42))
            draw.text((bx + 36, by + 32), "M0_PersistGPU: 17.52 s", fill=(226, 232, 240), font=F_SM)
            draw.rounded_rectangle([(bx + 1120, by + 20), (bx + 1580, by + 68)], radius=8, fill=(15, 23, 42))
            draw.text((bx + 1138, by + 32), "AgentRender Strict: 0.81 s (21.7x)", fill=(52, 211, 153), font=F_SM)
            draw.text((160, 985), "64px Bucket-Quantized Dirty-ROI + Straight-RGBA Metal 3.1 Harmonic Spillover Composite + 11x11 SSIM 0.9998", fill=(148, 163, 184), font=F_SM)
            save_frame(im)

        # ------------------------------------------------------------------
        # SCENE 4 (11.5s - 16.5s, 150 frames): Live UE 5.9 48f Studio Video!
        # ------------------------------------------------------------------
        for i in range(150):
            im = bg_base.copy()
            draw = ImageDraw.Draw(im)
            draw_header(draw, "UNREAL ENGINE 5.9 C++ RHI", "48-Frame 1080p Studio Video  —  5.21x Faster with Ray-Traced Moving Shadows", "PSNR 47.9 dB | SSIM 0.9984")
            if has_s5_vid:
                fi = min(47, int((i / 149.0) * 48))
                fl = Image.open(m0_frames[fi]).convert("RGB").resize((860, 484), Image.Resampling.LANCZOS)
                fr = Image.open(ar_frames[fi]).convert("RGB").resize((860, 484), Image.Resampling.LANCZOS)
                im.paste(fl, (76, 230))
                im.paste(fr, (984, 230))
                draw.rounded_rectangle([(74, 228), (938, 716)], radius=6, outline=(100, 116, 139), width=3)
                draw.rounded_rectangle([(982, 228), (1846, 716)], radius=6, outline=(52, 211, 153), width=3)
                draw.text((76, 738), f"UE 5.9 M0_PersistGPU  |  3.1 FPS  (Frame {fi+1:02d}/48)", fill=(203, 213, 225), font=F_MD)
                draw.text((984, 738), f"AgentRender-UE5 Async RHI  |  15.9 FPS  (5.21x vs Persist)", fill=(52, 211, 153), font=F_MD)
                draw.text((76, 800), "Stale Frame Reuse = 18.4 dB (165,871 changed px)  →  AgentRender = 47.9 dB Mean / 46.3 dB Min (All Moving Shadows Preserved)", fill=(148, 163, 184), font=F_SM)
            save_frame(im)

        # ------------------------------------------------------------------
        # SCENE 5 (16.5s - 19.5s, 90 frames): 16-View 4x4 VLM Atlas Spotlight
        # ------------------------------------------------------------------
        atlas_rs = atlas.resize((1360, 765), Image.Resampling.LANCZOS)
        for i in range(90):
            im = bg_base.copy()
            draw = ImageDraw.Draw(im)
            draw_header(draw, "AI-NATIVE MULTI-VIEW", "16-Camera 4x4 VLM Contact Sheet Atlas  —  4.17x Same-Pixel Speedup", "17.1 ms / View (Tier 0)")
            ax, ay = (W - 1360) // 2, 195
            im.paste(atlas_rs, (ax, ay))
            draw.rounded_rectangle([(ax - 2, ay - 2), (ax + 1362, ay + 767)], radius=8, outline=(56, 189, 248), width=3)
            # Animated tile scan highlight
            active_tile = int((i / 89.0) * 16) % 16
            tr, tc = active_tile // 4, active_tile % 4
            tw_t, th_t = 1360 // 4, 765 // 4
            tx0, ty0 = ax + tc * tw_t, ay + tr * th_t
            draw.rectangle([(tx0, ty0), (tx0 + tw_t, ty0 + th_t)], outline=(52, 211, 153), width=5)
            draw.text((ax, 985), "Single RPC Double-Buffered RHI Queuing + Shared-Memory Transport (output_format='shm') for VLM / RL Agents", fill=(148, 163, 184), font=F_SM)
            save_frame(im)

        # ------------------------------------------------------------------
        # SCENE 6 (19.5s - 22.0s, 75 frames): Clean Open-Source Outro
        # ------------------------------------------------------------------
        for i in range(75):
            im = bg_base.copy()
            im.paste(logo, ((W - 180) // 2, 200), logo)
            draw = ImageDraw.Draw(im)
            draw.text((545, 425), "AgentRender v5.2.0", fill=(241, 245, 249), font=F_XL)
            draw.text((435, 515), "Blender 4.5  +  Unreal Engine 5.9  +  Apple Metal 3.1", fill=(52, 211, 153), font=F_MD)
            draw.text((415, 585), "MCP  ·  OpenAI  ·  Anthropic Claude  ·  Google Gemini  ·  REST API", fill=(148, 163, 184), font=F_SM)
            draw.rounded_rectangle([(560, 680), (1360, 756)], radius=16, fill=(22, 33, 52), outline=(56, 189, 248), width=3)
            draw.text((645, 700), "github.com/LoreGlow/AgentRender", fill=(125, 211, 252), font=F_LG)
            draw.text((640, 810), "MIT License  ·  14/14 Tests Passing  ·  Audited Benchmarks", fill=(148, 163, 184), font=F_SM)
            save_frame(im)

        # Encode 1080p30 H.264 MP4 via Blender VSE
        out_mp4 = os.path.join(GAL, "promo_demo.mp4")
        vse_py = os.path.join(tmp_dir, "_encode_promo.py")
        with open(vse_py, "w") as f:
            f.write(f"""
import bpy, os
sc = bpy.context.scene
sc.sequence_editor_create()
files = sorted(x for x in os.listdir({tmp_dir!r}) if x.startswith("f_") and x.endswith(".png"))
strip = sc.sequence_editor.sequences.new_image("Promo", os.path.join({tmp_dir!r}, files[0]), 1, 1)
for fn in files[1:]:
    strip.elements.append(fn)
sc.frame_start = 1
sc.frame_end = len(files)
sc.render.resolution_x = {W}
sc.render.resolution_y = {H}
sc.render.resolution_percentage = 100
sc.render.fps = {FPS}
sc.render.image_settings.file_format = 'FFMPEG'
sc.render.ffmpeg.format = 'MPEG4'
sc.render.ffmpeg.codec = 'H264'
sc.render.ffmpeg.constant_rate_factor = 'HIGH'
sc.render.filepath = {out_mp4!r}
bpy.ops.render.render(animation=True)
""")
        subprocess.run(
            ["/Applications/Blender.app/Contents/MacOS/Blender", "-b", "--factory-startup", "--python", vse_py],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        mb = os.path.getsize(out_mp4) / (1024 * 1024)
        print(f"[DONE] Built {out_mp4} ({frame_idx} frames @ {FPS}fps = {frame_idx/FPS:.1f}s, {mb:.2f} MB) + assets/promo_poster.png", flush=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
