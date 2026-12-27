#!/usr/bin/env python3
"""
Generate AgentRender's animated GitHub-safe cinematic SVG banner (`assets/banner.svg`).
Uses pure CSS @keyframes (zero JS, 100% compatible with GitHub Camo & dark/light themes):
  - ~1,800 photon-ray micro-darts swoop in from the 3D studio scene to crystallize "AGENTRENDER"
  - Silhouetted 3D scenes (Blender architectural hall, AI camera rig, faceted crystal prism with
    animated Strict-ROI scanner box & ray-tracing laser beams, UE5 HWRT skyline)
  - Reflective obsidian/water floor with shimmering glints & subtle 3D perspective grid
"""
import math
import os
import random
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_SVG = os.path.join(ROOT, "assets", "banner.svg")


def dart_path(cx: float, cy: float, angle_rad: float, size: float) -> str:
    """4-point sleek photon dart / ray shard centered near (cx, cy) pointing along angle_rad."""
    ca, sa = math.cos(angle_rad), math.sin(angle_rad)
    # Tip, left wing, tail notch, right wing
    pts = [
        (size * 1.15, 0.0),
        (-size * 0.72, size * 0.56),
        (-size * 0.30, 0.0),
        (-size * 0.72, -size * 0.56),
    ]
    out = []
    for x, y in pts:
        rx = cx + x * ca - y * sa
        ry = cy + x * sa + y * ca
        out.append(f"{rx:.1f} {ry:.1f}")
    return f"M{out[0]}L{out[1]}L{out[2]}L{out[3]}z"


def load_bold_font(size: int):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Black.ttf",
        "/System/Library/Fonts/Supplemental/Impact.ttf",
        "/System/Library/Fonts/HelveticaNeue.ttc",
        "/System/Library/Fonts/Helvetica.ttc",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    return ImageFont.load_default()


def sample_wordmark_darts(rng: random.Random):
    """Rasterize 'AGENTRENDER' into a mask and sample crisp, evenly-spaced photon darts."""
    W, H = 1280, 300
    img = Image.new("L", (W, H), 0)
    draw = ImageDraw.Draw(img)
    text = "AGENTRENDER"
    font = load_bold_font(124)
    # Render with generous tracking so every letter is razor-sharp & monumental
    tracking = 12
    widths = []
    for ch in text:
        bb = draw.textbbox((0, 0), ch, font=font)
        widths.append(bb[2] - bb[0])
    total_w = sum(widths) + tracking * (len(text) - 1)
    x_cur = (W - total_w) // 2
    y_top = 62
    for ch, cw in zip(text, widths):
        bb = draw.textbbox((0, 0), ch, font=font)
        draw.text((x_cur - bb[0], y_top - bb[1]), ch, fill=255, font=font)
        x_cur += cw + tracking

    px = img.load()
    # Grid-jittered sampling inside the mask for uniform letter legibility
    # Two-tone wordmark: "AGENT" (warm starlight white & gold) + "RENDER" (electric cyan & ice white)
    split_x = W * 0.455
    buckets = []  # list of (cls, dx, dy, rot, delay, path_list)
    n_groups = 36
    palette_left = ["w", "w", "w", "g", "g", "c"]   # crisp bright white, gold, amber
    palette_right = ["w", "w", "k", "k", "k", "p"]  # crisp bright white, electric cyan, violet

    group_meta = []
    for gi in range(n_groups):
        side = "L" if gi < n_groups // 2 else "R"
        cls = rng.choice(palette_left if side == "L" else palette_right)
        # Swoop in from the 3D scene below (prism / camera / skyline)
        dx = rng.randint(-320, 320)
        dy = rng.randint(150, 310)
        rot = rng.randint(-42, 42)
        delay = round(0.05 + (gi % 18) * 0.08 + rng.uniform(0.0, 0.06), 2)
        group_meta.append((cls, dx, dy, rot, delay, []))

    step = 5.4
    y = 48.0
    while y < 220.0:
        x = 40.0
        while x < 1240.0:
            jx = x + rng.uniform(-2.1, 2.1)
            jy = y + rng.uniform(-2.1, 2.1)
            ix, iy = int(round(jx)), int(round(jy))
            if 0 <= ix < W and 0 <= iy < H and px[ix, iy] > 140:
                is_left = jx < split_x
                gi = rng.randint(0, n_groups // 2 - 1) if is_left else rng.randint(n_groups // 2, n_groups - 1)
                # Point slightly toward center-right / upward flow
                ang = math.atan2(jy - 380.0, jx - 640.0) + rng.uniform(-0.35, 0.35)
                sz = rng.uniform(3.1, 4.7)
                group_meta[gi][5].append(dart_path(jx, jy, ang, sz))
            x += step
        y += step

    return group_meta


def sample_ambient_stream(rng: random.Random):
    """Ambient drifting photon flocks flowing from camera/prism/skyline up into the sky."""
    streams = []
    # 6 drifting layers with staggered durations & delays
    specs = [
        ("u", -4.2, 6.8, (250, 440), (310, 440), 42),
        ("v", -1.8, 8.2, (460, 760), (275, 370), 48),
        ("q", -5.5, 7.4, (740, 1080), (265, 390), 50),
        ("u", -2.9, 9.1, (1040, 1260), (140, 320), 44),
        ("q", -6.1, 6.3, (40, 260), (160, 340), 38),
    ]
    for cls, delay, dur, xr, yr, count in specs:
        ds = []
        for _ in range(count):
            cx = rng.uniform(xr[0], xr[1])
            cy = rng.uniform(yr[0], yr[1])
            ang = rng.uniform(-math.pi * 0.85, -math.pi * 0.15)
            sz = rng.uniform(2.5, 4.4)
            ds.append(dart_path(cx, cy, ang, sz))
        streams.append((cls, delay, dur, "".join(ds)))
    return streams


def build_svg():
    rng = random.Random(20260405)

    # Stars in upper midnight sky
    stars = []
    for _ in range(85):
        sx = rng.randint(12, 1268)
        sy = rng.randint(8, 295)
        sr = round(rng.uniform(0.5, 1.3), 1)
        stars.append(f'<circle cx="{sx}" cy="{sy}" r="{sr}"/>')

    # Shimmering horizontal reflections on obsidian/water floor (y = 460..556)
    glints_gold = []
    glints_cyan = []
    for row_i in range(28):
        gy = 460 + row_i * 3.4
        spread = 80 + row_i * 12
        for _ in range(3):
            gx = int(640 + rng.uniform(-spread, spread))
            gw = rng.randint(14, 54)
            if rng.random() < 0.55:
                glints_cyan.append(f'<path d="M{gx} {gy:.1f}h{gw}"/>')
            else:
                glints_gold.append(f'<path d="M{gx} {gy:.1f}h{gw}"/>')

    # Perspective 3D wireframe floor grid (y = 456..560)
    grid_lines = []
    # Horizontal perspective lines
    for t in [0.04, 0.10, 0.18, 0.29, 0.43, 0.61, 0.82]:
        gy = 456 + t * 104
        grid_lines.append(f'<path d="M0 {gy:.1f}H1280"/>')
    # Vanishing-point perspective rays from (640, 420)
    for k in range(-12, 13):
        x_bot = 640 + k * 115
        x_top = 640 + k * 28
        grid_lines.append(f'<path d="M{x_top} 456L{x_bot} 560"/>')

    # Glowing architectural windows on left gallery & right UE5 skyline
    windows = []
    # Left modern studio/gallery hall windows
    for wx in [78, 96, 114, 152, 170, 188, 224, 242]:
        for wy in [342, 366, 390]:
            if rng.random() < 0.72:
                windows.append(f'<rect x="{wx}" y="{wy}" width="7" height="12" rx="1.2"/>')
    # Right UE5 metropolis towers windows
    towers = [(1078, 326, 26), (1110, 276, 34), (1150, 310, 24), (1180, 246, 38), (1224, 294, 34)]
    for tx, ty, tw in towers:
        for wy in range(ty + 14, 444, 14):
            for wx in range(tx + 5, tx + tw - 6, 8):
                if rng.random() < 0.58:
                    windows.append(f'<rect x="{wx}" y="{wy}" width="3.8" height="5.5" rx="0.8"/>')

    wordmark_groups = sample_wordmark_darts(rng)
    ambient_streams = sample_ambient_stream(rng)

    wordmark_svg = []
    for cls, dx, dy, rot, delay, paths in wordmark_groups:
        if not paths:
            continue
        wordmark_svg.append(
            f'<path class="t {cls}" style="--x:{dx}px;--y:{dy}px;--r:{rot}deg;animation-delay:{delay}s" d="{"".join(paths)}"/>'
        )

    stream_svg = []
    for cls, delay, dur, d_str in ambient_streams:
        stream_svg.append(
            f'<path class="f {cls}" style="animation-delay:{delay}s;animation-duration:{dur}s" d="{d_str}"/>'
        )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1280 560" role="img" aria-label="AgentRender: Universal AI-Native 3D Rendering Acceleration Engine — animated photon-ray shards forming AGENTRENDER above a 3D ray-traced studio scene">
<style>
.t{{transform-box:fill-box;transform-origin:center;animation:in 2.4s cubic-bezier(.16,.84,.24,1) both}}
.w{{fill:#f4f8ff}}
.g{{fill:#ffc857}}
.c{{fill:#ff7b54}}
.k{{fill:#38bdf8}}
.p{{fill:#a78bfa}}
.f{{animation:dr 7.5s ease-in-out infinite alternate}}
.u{{fill:#ffd996;opacity:.75}}
.v{{fill:#ff8b5e;opacity:.68}}
.q{{fill:#5eead4;opacity:.78}}
.lamp{{animation:la 2.8s ease-in-out infinite alternate}}
.gl{{animation:dr 5s ease-in-out infinite alternate}}
.gl2{{animation:dr 6.5s ease-in-out infinite alternate-reverse}}
.ray{{stroke-dasharray:14 260;stroke-dashoffset:274;animation:beam 2.8s linear infinite}}
.ray2{{stroke-dasharray:10 220;stroke-dashoffset:230;animation:beam 2.2s linear infinite;animation-delay:-1.1s}}
.ray3{{stroke-dasharray:12 240;stroke-dashoffset:252;animation:beam 3.1s linear infinite;animation-delay:-0.6s}}
.scan{{animation:sc 3.2s ease-in-out infinite alternate}}
.roi{{animation:pulse 2.4s ease-in-out infinite alternate}}
.prism{{transform-box:fill-box;transform-origin:center;animation:float 4.2s ease-in-out infinite alternate}}
.sub{{opacity:0;animation:fade 1.2s ease-out 1.6s forwards}}
.pill{{opacity:0;animation:fade 1.2s ease-out 2.0s forwards}}
@keyframes in{{from{{transform:translate(var(--x),var(--y)) rotate(var(--r)) scale(.45);opacity:0}}38%{{opacity:1}}to{{transform:none;opacity:1}}}}
@keyframes dr{{from{{transform:translate(-8px,3px)}}to{{transform:translate(10px,-4px)}}}}
@keyframes la{{from{{opacity:.58}}to{{opacity:1}}}}
@keyframes beam{{to{{stroke-dashoffset:0}}}}
@keyframes sc{{from{{transform:translateY(0px)}}to{{transform:translateY(118px)}}}}
@keyframes pulse{{from{{opacity:.62}}to{{opacity:1}}}}
@keyframes float{{from{{transform:translateY(-4px)}}to{{transform:translateY(5px)}}}}
@keyframes fade{{from{{opacity:0;transform:translateY(6px)}}to{{opacity:1;transform:none}}}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}.sub,.pill{{opacity:1}}}}
</style>
<defs>
<linearGradient id="sky" x1="0" y1="0" x2="0" y2="1">
  <stop offset="0" stop-color="#050b18"/>
  <stop offset=".38" stop-color="#0d1f3c"/>
  <stop offset=".68" stop-color="#28234f"/>
  <stop offset=".87" stop-color="#8b3b52"/>
  <stop offset="1" stop-color="#f28f4e"/>
</linearGradient>
<linearGradient id="floor" x1="0" y1="0" x2="0" y2="1">
  <stop offset="0" stop-color="#2a2140"/>
  <stop offset=".28" stop-color="#111b33"/>
  <stop offset="1" stop-color="#040812"/>
</linearGradient>
<radialGradient id="sun" cx="50%" cy="50%" r="50%">
  <stop offset="0" stop-color="#fff4cf" stop-opacity=".95"/>
  <stop offset=".26" stop-color="#ffb85c" stop-opacity=".68"/>
  <stop offset=".62" stop-color="#38bdf8" stop-opacity=".20"/>
  <stop offset="1" stop-color="#050b18" stop-opacity="0"/>
</radialGradient>
<radialGradient id="prismGlow" cx="50%" cy="50%" r="50%">
  <stop offset="0" stop-color="#67e8f9" stop-opacity=".95"/>
  <stop offset=".4" stop-color="#38bdf8" stop-opacity=".35"/>
  <stop offset="1" stop-color="#38bdf8" stop-opacity="0"/>
</radialGradient>
<linearGradient id="prismFace1" x1="0" y1="0" x2="1" y2="1">
  <stop offset="0" stop-color="#e0f2fe"/>
  <stop offset=".5" stop-color="#38bdf8"/>
  <stop offset="1" stop-color="#1d4ed8"/>
</linearGradient>
<linearGradient id="prismFace2" x1="0" y1="0" x2="0" y2="1">
  <stop offset="0" stop-color="#fde68a"/>
  <stop offset=".55" stop-color="#f59e0b"/>
  <stop offset="1" stop-color="#7c2d12"/>
</linearGradient>
<linearGradient id="scanGrad" x1="0" y1="0" x2="1" y2="0">
  <stop offset="0" stop-color="#38bdf8" stop-opacity="0"/>
  <stop offset=".5" stop-color="#67e8f9" stop-opacity=".95"/>
  <stop offset="1" stop-color="#38bdf8" stop-opacity="0"/>
</linearGradient>
<clipPath id="skyClip"><rect width="1280" height="456"/></clipPath>
</defs>

<!-- Deep Cosmic Studio Twilight Sky -->
<rect width="1280" height="456" fill="url(#sky)"/>
<g fill="#e2e8f0" opacity=".55">{"".join(stars)}</g>

<!-- Horizon Volumetric Core Glow -->
<g clip-path="url(#skyClip)">
  <ellipse cx="640" cy="456" rx="440" ry="170" fill="url(#sun)"/>
  <circle cx="640" cy="456" r="54" fill="#fff3c4" opacity=".88"/>
</g>

<!-- Distant Layered 3D Terrain / Studio Horizon -->
<path fill="#1b1b3a" opacity=".78" d="M0 456V406l105-42 90 34 115-58 95 46 105-32 130 48 130-48 105 32 95-46 115 58 90-34 105 42v50z"/>

<!-- Reflective Obsidian 3D Studio Floor -->
<rect y="456" width="1280" height="104" fill="url(#floor)"/>
<g stroke="#38bdf8" stroke-width="0.7" opacity=".16">{"".join(grid_lines)}</g>
<g class="gl" stroke="#ffd28a" stroke-width="1.5" stroke-linecap="round" opacity=".52">{"".join(glints_gold)}</g>
<g class="gl2" stroke="#38bdf8" stroke-width="1.3" stroke-linecap="round" opacity=".42">{"".join(glints_cyan)}</g>

<!-- Silhouette Layer: Left Blender Architectural Hall + Center Camera Rig + Right UE5 Skyline -->
<g fill="#081020">
  <!-- Left: Architectural Pavilion & Studio Hall (Classroom / Barcelona homage) -->
  <path d="M0 458V398h44v-74h220v134zM36 324h236v8H36zM62 324v-22h168v22zM264 458v-86h56v86zM258 372h68v6h-68z"/>
  <!-- Cinema / AI Agent Camera Rig (left-center, pointing toward hero prism) -->
  <path d="M396 458l14-66h8l14 66h-8l-10-48-10 48zM411 392h6v66h-6z"/>
  <rect x="386" y="366" width="54" height="28" rx="4"/>
  <path d="M440 370l22-6v32l-22-6z"/>
  <circle cx="400" cy="356" r="11"/><circle cx="424" cy="358" r="9"/>
  <!-- Pedestal under Hero 3D Prism -->
  <path d="M590 458l14-36h72l14 36zM608 422h64v8h-64z"/>
  <!-- Sports Car Silhouette (BMW27 homage) -->
  <g transform="translate(808 416) scale(.86)">
    <path d="M2 34q-3-9 5-12l30-6 30-13q34-6 62 1l30 13 34 5q10 3 10 12l-3 6h-20a15 15 0 0 0-30 0H64a15 15 0 0 0-30 0H8q-5-1-6-6z"/>
    <circle cx="49" cy="38" r="12"/><circle cx="165" cy="38" r="12"/>
  </g>
  <!-- Right: UE 5.9 Metropolis Skyline -->
  <path d="M1044 458v-96h28v96zM1076 458v-134h30v134zM1108 458v-184h38v184zM1148 458v-150h28v150zM1178 458v-214h42v214zM1222 458v-166h38v166zM1262 458v-112h22v112z"/>
  <path d="M1197 244v-30h3.5v30zM1125 274v-22h3v22z"/>
  <!-- Studio Ground Horizon Strip -->
  <rect y="454" width="1280" height="5"/>
</g>

<!-- Glowing Windows & Camera Tally Light -->
<g class="lamp" fill="#ffc857">{"".join(windows)}</g>
<circle cx="394" cy="374" r="3" fill="#38bdf8" class="lamp"/>
<g fill="#38bdf8" opacity=".85"><circle cx="850" cy="449" r="3.2"/><circle cx="950" cy="449" r="3.2"/></g>

<!-- Hero Levitating 3D Faceted Ray-Tracing Prism -->
<g class="prism">
  <circle cx="640" cy="356" r="56" fill="url(#prismGlow)" opacity=".6"/>
  <!-- Outer wireframe octahedron aura -->
  <polygon points="640,298 688,356 640,408 592,356" fill="none" stroke="#67e8f9" stroke-width="1.2" opacity=".65"/>
  <!-- Faceted shaded 3D crystal faces -->
  <polygon points="640,308 676,356 640,370" fill="url(#prismFace1)" opacity=".92"/>
  <polygon points="640,308 604,356 640,370" fill="#e0f2fe" opacity=".88"/>
  <polygon points="640,370 676,356 640,398" fill="#0369a1" opacity=".92"/>
  <polygon points="640,370 604,356 640,398" fill="url(#prismFace2)" opacity=".88"/>
  <line x1="640" y1="308" x2="640" y2="398" stroke="#ffffff" stroke-width="1" opacity=".7"/>
</g>

<!-- Animated Hardware Ray-Tracing Beams (Camera -> Hero Prism -> Bounces) -->
<g fill="none" stroke-linecap="round">
  <!-- Static faint beam guides -->
  <path d="M462 374L606 356L758 286" stroke="#38bdf8" stroke-width="1.2" opacity=".24"/>
  <path d="M462 380L616 368L838 424" stroke="#ffc857" stroke-width="1.1" opacity=".22"/>
  <path d="M462 386L632 386L766 446" stroke="#a78bfa" stroke-width="1.1" opacity=".20"/>
  <!-- Animated photon pulses travelling along rays -->
  <path class="ray" d="M462 374L606 356L758 286" stroke="#67e8f9" stroke-width="2.4"/>
  <path class="ray2" d="M462 380L616 368L838 424" stroke="#fde047" stroke-width="2.1"/>
  <path class="ray3" d="M462 386L632 386L766 446" stroke="#c4b5fd" stroke-width="2.0"/>
</g>

<!-- Pulsing Strict-ROI Acceleration Bounding Box + Laser Scanline -->
<g class="roi">
  <rect x="572" y="290" width="136" height="128" fill="#38bdf8" fill-opacity=".06" stroke="#38bdf8" stroke-width="1" stroke-dasharray="5 4" opacity=".7"/>
  <!-- Corner Brackets -->
  <path d="M572 306V290h16M692 290h16v16M572 402v16h16M692 418h16v-16" fill="none" stroke="#67e8f9" stroke-width="2.4" stroke-linecap="round"/>
  <!-- Animated Horizontal Scan Line -->
  <rect class="scan" x="574" y="294" width="132" height="2.4" fill="url(#scanGrad)"/>
  <text x="576" y="283" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="10.5" font-weight="700" fill="#67e8f9" letter-spacing="1.2">STRICT ROI · 89.7×</text>
</g>

<!-- Ambient Drifting Photon Stream -->
<g>{"".join(stream_svg)}</g>

<!-- Crystallized Photon-Dart Wordmark: AGENTRENDER -->
<g>{"".join(wordmark_svg)}</g>

<!-- Crisp Subtitle & Engine Pills -->
<text class="sub" x="640" y="232" text-anchor="middle" font-family="-apple-system,BlinkMacSystemFont,Segoe UI,Helvetica,Arial,sans-serif" font-size="16" font-weight="600" fill="#cbd5e1" letter-spacing="5.2">UNIVERSAL AI-NATIVE 3D RENDERING ACCELERATION ENGINE</text>

<g class="pill" font-family="ui-monospace,SFMono-Regular,Menlo,monospace" font-size="11.5" font-weight="600" text-anchor="middle">
  <rect x="218" y="498" width="186" height="28" rx="14" fill="#0f172a" fill-opacity=".82" stroke="#38bdf8" stroke-opacity=".45"/>
  <text x="311" y="516" fill="#e0f2fe">BLENDER 4.5 · 89.7× SHM</text>

  <rect x="422" y="498" width="194" height="28" rx="14" fill="#0f172a" fill-opacity=".82" stroke="#ffc857" stroke-opacity=".50"/>
  <text x="519" y="516" fill="#fef3c7">UE 5.9 HWRT · 8.0ms ROI</text>

  <rect x="634" y="498" width="206" height="28" rx="14" fill="#0f172a" fill-opacity=".82" stroke="#34d399" stroke-opacity=".48"/>
  <text x="737" y="516" fill="#d1fae5">3-TIER GATES · ≤1PX STRICT</text>

  <rect x="858" y="498" width="204" height="28" rx="14" fill="#0f172a" fill-opacity=".82" stroke="#a78bfa" stroke-opacity=".48"/>
  <text x="960" y="516" fill="#ede9fe">METAL · CUDA · CPU PLUGIN</text>
</g>
</svg>
'''
    os.makedirs(os.path.dirname(OUT_SVG), exist_ok=True)
    with open(OUT_SVG, "w", encoding="utf-8") as f:
        f.write(svg)
    print(f"Generated {OUT_SVG} ({len(svg):,} bytes, {sum(len(g[5]) for g in wordmark_groups)} wordmark darts)")


if __name__ == "__main__":
    build_svg()
