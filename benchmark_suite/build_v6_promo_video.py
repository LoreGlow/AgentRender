"""
Build High-Resolution (1920x1080 @ 30fps) High-Information-Density Promo Video
& Crisp 1280x720 Animated WebP Preview for AgentRender v6.0 + AgentRender-Bench v1.0.
"""
import glob
import math
import os
import subprocess
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FRAMES_DIR = os.path.join(ROOT, "benchmark_suite", "_v6_promo_frames")
OUT_MP4 = os.path.join(ROOT, "comparison_gallery", "promo_demo.mp4")
OUT_POSTER = os.path.join(ROOT, "assets", "promo_poster.png")
OUT_WEBP = os.path.join(ROOT, "assets", "promo_preview.webp")
DOCS_MP4 = os.path.join(ROOT, "docs", "media", "promo_demo.mp4")

W, H = 1920, 1080
FPS = 30

BG = (9, 13, 22)
CARD = (17, 24, 39)
CARD2 = (23, 33, 52)
BORDER = (45, 62, 92)
TEXT = (241, 245, 249)
MUTED = (148, 163, 184)
EMERALD = (16, 185, 129)
CYAN = (56, 189, 248)
AMBER = (245, 158, 11)
ROSE = (244, 63, 94)


def _font(size: int, bold: bool = False):
    cands = (
        ["/System/Library/Fonts/Supplemental/Arial Bold.ttf", "/System/Library/Fonts/Helvetica.ttc"]
        if bold else
        ["/System/Library/Fonts/Supplemental/Arial.ttf", "/System/Library/Fonts/Helvetica.ttc"]
    )
    for p in cands:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


F_HERO = _font(64, True)
F_H1 = _font(44, True)
F_H2 = _font(32, True)
F_H3 = _font(24, True)
F_BODY = _font(21, False)
F_SMALL = _font(17, False)
F_KPI = _font(52, True)
F_TAG = _font(18, True)


def _load_fit(path: str, tw: int, th: int) -> Image.Image:
    im = Image.open(path).convert("RGB")
    iw, ih = im.size
    scale = min(tw / iw, th / ih)
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (tw, th), CARD)
    canvas.paste(im, ((tw - nw) // 2, (th - nh) // 2))
    return canvas


def _load_fill(path: str, tw: int, th: int) -> Image.Image:
    im = Image.open(path).convert("RGB")
    iw, ih = im.size
    scale = max(tw / iw, th / ih)
    nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
    im = im.resize((nw, nh), Image.Resampling.LANCZOS)
    x0 = (nw - tw) // 2
    y0 = (nh - th) // 2
    return im.crop((x0, y0, x0 + tw, y0 + th))


def _rounded_card(draw: ImageDraw.ImageDraw, xy, fill=CARD, outline=BORDER, radius=18, width=2):
    draw.rounded_rectangle(xy, radius=radius, fill=fill, outline=outline, width=width)


def _header(draw: ImageDraw.ImageDraw, tag: str, title: str, subtitle: str, tag_color=EMERALD):
    draw.rounded_rectangle([64, 38, 64 + len(tag) * 12 + 34, 72], radius=14, fill=(16, 42, 46), outline=tag_color, width=2)
    draw.text((82, 44), tag, fill=tag_color, font=F_TAG)
    draw.text((64, 86), title, fill=TEXT, font=F_H1)
    draw.text((64, 142), subtitle, fill=MUTED, font=F_BODY)
    draw.line([(64, 178), (W - 64, 178)], fill=BORDER, width=2)


def _footer(draw: ImageDraw.ImageDraw, scene_idx: int, total_scenes: int, progress: float):
    draw.line([(64, H - 56), (W - 64, H - 56)], fill=BORDER, width=1)
    draw.text((64, H - 42), "AgentRender v6.0  |  Blender 4.5 Cycles + Unreal Engine 5.9 HWRT + Apple Metal 3.1  |  github.com/LoreGlow/AgentRender", fill=MUTED, font=F_SMALL)
    bar_w = 240
    bx0 = W - 64 - bar_w
    draw.rounded_rectangle([bx0, H - 36, bx0 + bar_w, H - 24], radius=6, fill=CARD2)
    draw.rounded_rectangle([bx0, H - 36, bx0 + int(bar_w * max(0.05, progress)), H - 24], radius=6, fill=EMERALD)
    draw.text((bx0 - 90, H - 42), f"{scene_idx}/{total_scenes}", fill=CYAN, font=F_TAG)


def main():
    os.makedirs(FRAMES_DIR, exist_ok=True)
    for f in glob.glob(os.path.join(FRAMES_DIR, "*.png")):
        os.remove(f)

    # Preload real rendered assets
    img_s5_trip = _load_fit(os.path.join(ROOT, "comparison_gallery", "v4_compare_2_S5_MegaCathedral_1080p_StrictROI.png"), 1792, 410)
    img_relight = _load_fill(os.path.join(ROOT, "benchmark_suite", "v6_ai_native_results", "bl_relight_0.png"), 560, 320)
    img_post = _load_fill(os.path.join(ROOT, "benchmark_suite", "v6_ai_native_results", "bl_post_0.png"), 560, 320)
    img_bl_atlas = _load_fill(os.path.join(ROOT, "benchmark_suite", "v6_ai_native_results", "bl_batch_variants_atlas.png"), 560, 320)

    img_ue_4k_trip = _load_fit(os.path.join(ROOT, "comparison_gallery", "v5_compare_UE_S3_HWRT_Lumen_4K.png"), 1792, 410)
    img_ue_fc = _load_fit(os.path.join(ROOT, "benchmark_suite", "v6_ai_native_results", "ue_v6_fc_4k_0.png"), 420, 320)
    img_ue_atlas = _load_fill(os.path.join(ROOT, "benchmark_suite", "v6_ai_native_results", "ue_v6_batch_variants_atlas.png"), 640, 320)
    sbs_vid_frames = sorted(glob.glob(os.path.join(ROOT, "benchmark_suite", "v5_ue5_audited_results", "_sbs_video_frames", "*.png")))
    sbs_imgs = [_load_fit(p, 640, 320) for p in sbs_vid_frames[:48]] if sbs_vid_frames else []

    frame_idx = 0
    total_frames = 22 * FPS  # 660 frames @ 30fps = 22 seconds

    def save_frame(im: Image.Image):
        nonlocal frame_idx
        im.save(os.path.join(FRAMES_DIR, f"f_{frame_idx:04d}.png"), compress_level=1)
        frame_idx += 1

    # =====================================================================
    # SCENE 1 (0.0s - 4.0s, 120f): Title + Value Proposition + 4 Headline KPIs
    # =====================================================================
    kpis = [
        ("6.82× – 7.56×", "20-Track Geomean Speedup", "Across 10 Scenes (PNG / SHM) vs PersistGPU", EMERALD),
        ("18.1× – 21.7×", "Blender 1080p Strict ROI", "64 spp Full-Budget · 58–61 dB · SSIM 0.9998", CYAN),
        ("19.8× / 31.0×", "UE 5.9 4K HWRT / FocusCrop", "Apple M5 Hardware RT · Dedicated Pool + SHM", AMBER),
        ("82.8× / 68.6×", "Relighting & HDR+DoF", "Linear Light-Group AOVs · Mathematically Exact", (167, 139, 250)),
    ]
    for i in range(120):
        t = i / 119.0
        im = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(im)
        # Subtle grid lines
        for gx in range(0, W, 120):
            draw.line([(gx, 0), (gx, H)], fill=(15, 22, 36), width=1)
        for gy in range(0, H, 120):
            draw.line([(0, gy), (W, gy)], fill=(15, 22, 36), width=1)

        draw.rounded_rectangle([64, 68, 420, 108], radius=18, fill=(16, 42, 46), outline=EMERALD, width=2)
        draw.text((88, 76), "OPEN-SOURCE  ·  MIT  ·  v6.0", fill=EMERALD, font=F_TAG)

        draw.text((64, 132), "AgentRender", fill=TEXT, font=F_HERO)
        draw.text((495, 148), "Universal AI-Native 3D Rendering Acceleration Engine", fill=CYAN, font=F_H2)
        draw.text((64, 218), "Lossless & Near-Lossless Acceleration for Autonomous 3D AI Agents across Blender 4.5 & Unreal Engine 5.9", fill=MUTED, font=F_H3)

        # 4 KPI Cards with staggered slide-in
        cw, ch = 424, 240
        for idx, (val, lbl, sub, col) in enumerate(kpis):
            reveal = max(0.0, min(1.0, (t * 2.2) - idx * 0.18))
            y_off = int((1.0 - reveal) * 45)
            x0 = 64 + idx * (cw + 32)
            y0 = 310 + y_off
            _rounded_card(draw, [x0, y0, x0 + cw, y0 + ch], fill=CARD, outline=col if reveal > 0.8 else BORDER, radius=20, width=2)
            draw.text((x0 + 28, y0 + 34), val, fill=col, font=F_KPI)
            draw.text((x0 + 28, y0 + 114), lbl, fill=TEXT, font=F_H3)
            draw.text((x0 + 28, y0 + 156), sub, fill=MUTED, font=F_SMALL)

        # Bottom summary strip of what makes it different
        _rounded_card(draw, [64, 610, W - 64, 960], fill=CARD, outline=BORDER, radius=20)
        draw.text((96, 638), "WHY TRADITIONAL 3D RENDERERS ARE SLOW FOR AI AGENTS  →  HOW AGENTRENDER FIXES IT", fill=AMBER, font=F_H3)
        pairs = [
            ("Cold CLI & BVH Rebuilds (3–31s/call)", "Persistent Metal GPU Daemon + Zero-RNA-Dirty Guard (0 ms overhead)"),
            ("Single-Threaded Disk PNG (60–110ms)", "C++ ARM64 NEON SIMD + 8-Core Parallel PNG + POSIX SHM Zero-Copy"),
            ("Re-Tracing 90% Unchanged Pixels", "Asymmetric Sub-Frustum ROI Pool + Shadow-Cone Raycast (10×–31×)"),
            ("Full Re-Render on Light/Exposure Tweaks", "Linear Light-Group AOVs + Linear HDR+Depth Post-Process (68×–83×)"),
            ("Full-Frame GPU SIMD Warp Divergence", "Two-Pass Variance-Adaptive Full-Frame Path Tracing (2×–3×, 0 cache)"),
        ]
        for pi, (bad, good) in enumerate(pairs):
            py = 692 + pi * 50
            draw.text((96, py), f"[-]  {bad}", fill=ROSE, font=F_BODY)
            draw.text((760, py), "->", fill=CYAN, font=F_H3)
            draw.text((810, py), f"[+]  {good}", fill=EMERALD, font=F_BODY)

        _footer(draw, 1, 5, frame_idx / total_frames)
        if i == 75:
            im.save(OUT_POSTER)
        save_frame(im)

    # =====================================================================
    # SCENE 2 (4.0s - 8.5s, 135f): System Architecture & 6 Core Innovations
    # =====================================================================
    modules = [
        ("01 · C++ RHI & ARM64 NEON + SHM", "UE 5.9 Native C++ Plugin (`FRHIGPUTextureReadback` ping-pong, NEON `vld4q_u8` 16-px swizzle) + 8-core GCD PNG + POSIX SHM zero-copy.", "3.63×–3.88× Bit-Exact Full-Frame", EMERALD),
        ("02 · Dedicated Persistent ROI Pool", "Per-bucket persistent `SceneCapture2D` pool (zero `FSceneViewState` rebuilds) + Disjoint Actor/Shadow Sub-Frustum & Blender Cropped ROI.", "10.3×–21.7× Near-Lossless Local Edit", CYAN),
        ("03 · Full-Frame Variance-Adaptive", "Pass 1 pilot (8 spp) exports `|Noisy - Denoised|` residual -> clusters high-variance tiles -> Pass 2 refines ONLY noisy regions at 64 spp.", "2.02×–2.95× Full-Frame (0 Cache)", AMBER),
        ("04 · Linear Relight & HDR+DoF Post", "Cycles Light-Group AOVs (`I = Σ c_k L_k`) + Linear Float32 HDR & Z-Depth cache -> Exposure, ACES/AgX, Bloom & Bokeh in <50 ms.", "68.6×–82.8× Mathematically Exact", (167, 139, 250)),
        ("05 · VLM-Native Rendering Primitives", "`focus_crop` 4K optical macro zoom (31×), `batch_variants` Best-of-6 Contact Sheet, and Single-Pass 4-Modal SHM Pack (RGB+Depth+Normal+Mask).", "Up to 31.02× VLM Efficiency", EMERALD),
        ("06 · Metal 3.1 HW RT Multi-Bounce GI", "Custom Apple M5 `MTLAccelerationStructure` (BLAS+TLAS) kernel with 2-bounce indirect GI, glossy reflections & GGX PBR.", "78.6× Framing Preview (12.9 ms)", CYAN),
    ]
    for i in range(135):
        t = i / 134.0
        im = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(im)
        _header(draw, "WHAT WE BUILT · ARCHITECTURE", "6 Core Systems & Algorithmic Innovations (Zero-Cheat, Audit-Grade)", "Every optimization is backed by server-side cache validation, visible-edit proofs, and 11×11 sliding-window SSIM.")

        cw, ch = 876, 224
        for idx, (title, desc, metric, col) in enumerate(modules):
            col_i = idx % 2
            row_i = idx // 2
            x0 = 64 + col_i * (cw + 40)
            y0 = 212 + row_i * (ch + 28)
            active = (t * 6.0) >= idx
            _rounded_card(draw, [x0, y0, x0 + cw, y0 + ch], fill=CARD if active else (13, 18, 30), outline=col if active else BORDER, radius=18, width=2)
            draw.text((x0 + 28, y0 + 24), title, fill=col if active else MUTED, font=F_H2)
            # Wrap desc cleanly at ~68 chars
            words = desc.split(" ")
            lines_w, cur = [], ""
            for w_tok in words:
                if len(cur) + len(w_tok) + 1 > 68:
                    lines_w.append(cur)
                    cur = w_tok
                else:
                    cur = (cur + " " + w_tok).strip()
            if cur:
                lines_w.append(cur)
            for li, ltxt in enumerate(lines_w[:3]):
                draw.text((x0 + 28, y0 + 74 + li * 30), ltxt, fill=TEXT if active else MUTED, font=F_BODY)
            draw.rounded_rectangle([x0 + 28, y0 + ch - 52, x0 + 440, y0 + ch - 18], radius=10, fill=(16, 40, 44), outline=col, width=1)
            draw.text((x0 + 42, y0 + ch - 46), metric, fill=col, font=F_TAG)

        _footer(draw, 2, 5, frame_idx / total_frames)
        save_frame(im)

    # =====================================================================
    # SCENE 3 (8.5s - 13.0s, 135f): Blender 4.5 Cycles Real Visual Evidence
    # =====================================================================
    for i in range(135):
        im = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(im)
        _header(draw, "BLENDER 4.5 CYCLES · REAL FOOTAGE", "1080p 64 spp Strict ROI (21.68×, 61.3 dB) + Instant Relight (82.8×) + Contact Sheet", "All images rendered on Apple M5 Metal GPU against matched persistent-GPU Cycles baseline.")

        # Top: Full-width S5 Cathedral Triptych
        _rounded_card(draw, [60, 198, W - 60, 622], fill=CARD, outline=CYAN, radius=16)
        im.paste(img_s5_trip, (64, 204))
        draw.rounded_rectangle([80, 574, 1020, 610], radius=10, fill=(9, 13, 22), outline=EMERALD, width=1)
        draw.text((96, 581), "S5_Mega_CathedralForest (1,071 objs, 1080p 64spp): 17.52s -> 0.81s (21.68×) | 61.3 dB | SSIM 0.9998", fill=EMERALD, font=F_TAG)

        # Bottom 3 real v6.0 visual cards
        cards_b = [
            (img_relight, "#2 Relighting", "48.7 ms SHM (82.8× Exact)", EMERALD),
            (img_post, "#3 HDR+DoF Post", "58.7 ms SHM (68.6× Zero Re-Render)", CYAN),
            (img_bl_atlas, "#14 Best-of-6 Atlas", "2.86× GPU · 6 Variants in 1 VLM Call", AMBER),
        ]
        for ci, (cim, ctitle, csub, col) in enumerate(cards_b):
            x0 = 64 + ci * 608
            y0 = 642
            _rounded_card(draw, [x0 - 4, y0 - 4, x0 + 564, y0 + 368], fill=CARD, outline=col, radius=14)
            im.paste(cim, (x0, y0))
            draw.text((x0 + 12, y0 + 326), f"{ctitle}  —  {csub}", fill=col, font=F_SMALL)

        _footer(draw, 3, 5, frame_idx / total_frames)
        save_frame(im)

    # =====================================================================
    # SCENE 4 (13.0s - 18.0s, 150f): Unreal Engine 5.9 HWRT Real Visual + Live Video
    # =====================================================================
    for i in range(150):
        im = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(im)
        _header(draw, "UNREAL ENGINE 5.9 HWRT · REAL FOOTAGE", "4K HWRT Pool-ROI (19.82×) + 31.02× Optical Macro Zoom + Live Moving-Shadow Video", "Apple M5 Hardware Ray-Traced Lumen (`r.RayTracing=1, r.Lumen.HardwareRayTracing=1`) + C++ NEON Plugin.")

        # Top: Full-width UE5 4K HWRT Triptych
        _rounded_card(draw, [60, 198, W - 60, 622], fill=CARD, outline=EMERALD, radius=16)
        im.paste(img_ue_4k_trip, (64, 204))
        draw.rounded_rectangle([80, 574, 1080, 610], radius=10, fill=(9, 13, 22), outline=EMERALD, width=1)
        draw.text((96, 581), "UE 5.9 4K UHD HWRT Lumen (3840×2160): 1059.6 ms -> 53.5 ms SHM (19.82×) / 114 ms PNG (9.29×) | SSIM 0.9968", fill=EMERALD, font=F_TAG)

        # Bottom 3 live UE5 cards (including animated 48-frame moving shadow video!)
        x_fc = 64
        _rounded_card(draw, [x_fc - 4, 638, x_fc + 424, 1010], fill=CARD, outline=AMBER, radius=14)
        im.paste(img_ue_fc, (x_fc, 642))
        draw.text((x_fc + 10, 968), "#13 4K Optical FocusCrop: 34.2 ms (31.02×)", fill=AMBER, font=F_SMALL)

        x_vid = 516
        _rounded_card(draw, [x_vid - 4, 638, x_vid + 644, 1010], fill=CARD, outline=CYAN, radius=14)
        if sbs_imgs:
            v_im = sbs_imgs[(i // 3) % len(sbs_imgs)]
            im.paste(v_im, (x_vid, 642))
        draw.text((x_vid + 10, 968), "Live UE 5.9 48f Photoreal Video (Left M0 vs Right AR: 47.9 dB)", fill=CYAN, font=F_SMALL)

        x_at = 1192
        _rounded_card(draw, [x_at - 4, 638, x_at + 644, 1010], fill=CARD, outline=EMERALD, radius=14)
        im.paste(img_ue_atlas, (x_at, 642))
        draw.text((x_at + 10, 968), "#14 UE 5.9 HWRT Best-of-6 Contact Sheet (189.6 ms SHM)", fill=EMERALD, font=F_SMALL)

        _footer(draw, 4, 5, frame_idx / total_frames)
        save_frame(im)

    # =====================================================================
    # SCENE 5 (18.0s - 22.0s, 120f): AgentRender-Bench v1.0 Scorecard & CTA
    # =====================================================================
    bars = [
        ("Blender Linear Relighting (SHM)", 82.8, "99.99 dB · Exact", (167, 139, 250)),
        ("Blender HDR + Z-Depth DoF Post (SHM)", 68.6, "99.99 dB · Exact", CYAN),
        ("UE 5.9 4K HWRT Optical FocusCrop (SHM)", 31.02, "4K Native Density", AMBER),
        ("UE 5.9 4K UHD HWRT Pool-ROI (SHM)", 19.82, "SSIM 0.9968", EMERALD),
        ("Blender S5 Mega Cathedral 1080p ROI", 18.11, "58.45 dB · SSIM 0.9996", EMERALD),
        ("Blender S3 Arch Daylight 1080p ROI (SHM)", 14.79, "48.99 dB · SSIM 0.9990", CYAN),
        ("UE 5.9 24f 1080p HWRT Video (SHM)", 8.83, "49.05 dB · 37.9 FPS", EMERALD),
        ("UE 5.9 1080p Full-Frame Bit-Exact (SHM)", 3.88, "0 RGB Diff · SSIM 1.0", AMBER),
        ("Blender 1080p 64spp Full-Frame Adaptive", 2.02, "SSIM 0.9925 · 0 Cache", CYAN),
    ]
    for i in range(120):
        t = min(1.0, i / 55.0)
        im = Image.new("RGB", (W, H), BG)
        draw = ImageDraw.Draw(im)
        _header(draw, "AGENTRENDER-BENCH v1.0 · SCORECARD", "2 Engines × 10 Scenes × 20 Tracks — Geomean 6.82× (PNG) / 7.56× (SHM)", "Reproducible via `python3 benchmark_suite/agentrender_bench.py --profile full` · 22/22 Tests Passing.")

        # Animated horizontal log-scaled bar chart
        max_log = math.log10(100.0)
        for bi, (name, sp, qual, col) in enumerate(bars):
            y0 = 216 + bi * 74
            draw.text((64, y0 + 10), name, fill=TEXT, font=F_H3)
            bx0, bx1 = 660, 1480
            draw.rounded_rectangle([bx0, y0 + 6, bx1, y0 + 44], radius=10, fill=CARD2)
            frac = min(1.0, (math.log10(max(1.1, sp)) / max_log) * t)
            fill_w = max(24, int((bx1 - bx0) * frac))
            draw.rounded_rectangle([bx0, y0 + 6, bx0 + fill_w, y0 + 44], radius=10, fill=col)
            draw.text((bx1 + 20, y0 + 8), f"{sp:.2f}×", fill=col, font=F_H2)
            draw.text((bx1 + 150, y0 + 14), qual, fill=MUTED, font=F_BODY)

        _rounded_card(draw, [64, 902, W - 64, 992], fill=(16, 42, 46), outline=EMERALD, radius=16, width=2)
        draw.text((96, 926), "pip install -e .   |   MCP · REST · OpenAI · Claude · Gemini   |   https://loreglow.github.io/AgentRender/", fill=TEXT, font=F_H3)

        _footer(draw, 5, 5, frame_idx / total_frames)
        save_frame(im)

    print(f"Rendered {frame_idx} crisp 1080p frames -> encoding MP4 + 720p HD WebP...", flush=True)

    # Encode 1080p30 H.264 MP4 via Blender VSE
    vse_py = os.path.join(FRAMES_DIR, "_encode_v6_mp4.py")
    with open(vse_py, "w") as f:
        f.write(f"""
import bpy, os, glob
scene = bpy.context.scene
scene.render.resolution_x = {W}
scene.render.resolution_y = {H}
scene.render.resolution_percentage = 100
scene.render.fps = {FPS}
scene.frame_start = 1
scene.frame_end = {frame_idx}
scene.render.image_settings.file_format = 'FFMPEG'
scene.render.ffmpeg.format = 'MPEG4'
scene.render.ffmpeg.codec = 'H264'
scene.render.ffmpeg.constant_rate_factor = 'HIGH'
scene.render.filepath = {OUT_MP4!r}
scene.sequence_editor_create()
files = sorted(glob.glob(os.path.join({FRAMES_DIR!r}, "f_*.png")))
strip = scene.sequence_editor.sequences.new_image("Promo", files[0], 1, 1)
for p in files[1:]:
    strip.elements.append(os.path.basename(p))
bpy.ops.render.render(animation=True)
""")
    subprocess.run(
        ["/Applications/Blender.app/Contents/MacOS/Blender", "-b", "--python", vse_py],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    os.makedirs(os.path.dirname(DOCS_MP4), exist_ok=True)
    import shutil
    shutil.copy2(OUT_MP4, DOCS_MP4)

    # Build crisp 1280x720 HD animated WebP (sampling every 4th frame -> 165 frames @ 7.5 fps = 22s!)
    webp_frames = []
    for k in range(0, frame_idx, 4):
        im_f = Image.open(os.path.join(FRAMES_DIR, f"f_{k:04d}.png")).resize((1280, 720), Image.Resampling.LANCZOS)
        webp_frames.append(im_f)
    webp_frames[0].save(
        OUT_WEBP,
        save_all=True,
        append_images=webp_frames[1:],
        duration=int(round(1000.0 / (FPS / 4.0))),
        loop=0,
        quality=82,
        method=4,
    )
    shutil.rmtree(FRAMES_DIR, ignore_errors=True)
    print(
        f"[DONE] MP4: {OUT_MP4} ({os.path.getsize(OUT_MP4)/1e6:.2f} MB) | "
        f"HD 720p WebP: {OUT_WEBP} ({os.path.getsize(OUT_WEBP)/1e6:.2f} MB) | Poster: {OUT_POSTER}",
        flush=True,
    )


if __name__ == "__main__":
    main()
