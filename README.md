<div align="center">

<p align="center">
  <img src="assets/agentrender_banner.png" alt="AgentRender: Universal AI-Native 3D Rendering Acceleration Engine" width="100%" />
</p>

# AgentRender: Universal AI-Native 3D Rendering Acceleration Engine

**English** | [简体中文](README_CN.md) | [🌐 Live Interactive Website](https://loreglow.github.io/AgentRender/)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](pyproject.toml)
[![Blender 4.x](https://img.shields.io/badge/Blender-4.5%20LTS-E87D0D.svg)](agentrender/backends/blender_daemon.py)
[![Unreal Engine 5.9](https://img.shields.io/badge/Unreal%20Engine-5.9%20C%2B%2B%20RHI-313131.svg)](ue5_plugin/AgentRenderUE5)
[![Apple Metal 3.1 RT](https://img.shields.io/badge/Apple%20Silicon-Metal%203.1%20HW%20RT-000000.svg)](agentrender/native/kernels.metal)
[![Protocols](https://img.shields.io/badge/Protocols-MCP%20%7C%20REST%20%7C%20OpenAI%20%7C%20Claude%20%7C%20Gemini-10B981.svg)](agentrender/harnesses.py)

*Accelerate autonomous 3D authoring loops across **Blender 4.5** & **Unreal Engine 5.9** on consumer hardware — **12.9 ms** native Metal hardware ray-traced framing previews (`78.6×`), **3.4× – 21.7×** Blender 1080p full-budget local edits (`0.81s` at `61.3 dB`), and **UE 5.9** matched full-frame (`2.28×–2.34×`, bit-exact), 16-view multi-view (`4.17×`), 1080p video (`5.21×–6.08×` at `47.9 dB`), and **Apple M5 Hardware Ray-Traced Lumen Pool-ROI (`10.82×` @ 1080p SHM `46.06 dB`, `13.24×–20.76×` @ 4K UHD SHM `SSIM 0.9959`)** against matched persistent-GPU baselines.*

[Quickstart](#-60-second-quickstart) • [Visual Comparisons](#-visual-fidelity-side-by-side-with-6-diff-heatmaps) • [Benchmarks](#-audited-benchmarks-apple-m5--16-gb) • [AI Harness Integration](#-ai-harness-integration) • [Audit & Limitations](#-scope-honest-limitations--roadmap) • [Citation](#-citation)

</div>

---

## Showcase Video & Visual Fidelity

<p align="center">
  <a href="comparison_gallery/promo_demo.mp4">
    <img src="assets/promo_preview.webp" alt="AgentRender v5.2 Dual-Engine Promo Preview (Auto-Playing Animated WebP — Click for Full 1080p30 MP4)" width="100%" />
  </a>
</p>

> **Watch 22s 1080p30 Dual-Engine Promo Video**: [`comparison_gallery/promo_demo.mp4`](comparison_gallery/promo_demo.mp4) (`6.72 MB`, 100% real measured Blender 4.5 + Unreal Engine 5.9 footage & timings on Apple M5)  
> **Watch UE 5.9 48-Frame Photorealistic Studio Side-by-Side Video**: [`comparison_gallery/v5_UE5_Photoreal_SideBySide_1080p.mp4`](comparison_gallery/v5_UE5_Photoreal_SideBySide_1080p.mp4) (`5.21×` vs Persist, `47.9 dB / SSIM 0.9984`, all moving shadows preserved)

**1,071-Object Gothic Cathedral (`S5_Mega_CathedralForest`, 1080p @ 64 spp, One-Way Forward Edit):**
`M0_PersistGPU`: **17.52s** (`M0_Cold`: 22.81s) → `AgentRender-Strict` (100% Native Res, 64 spp, 12 Bounces): **0.81s (`21.68×` vs Persist / `28.22×` vs Cold)** — **61.30 dB**, 16px Seam **56.14 dB**, 11×11 Sliding SSIM **0.9998**.

![S5 Mega Cathedral 1080p Strict ROI Triptych](comparison_gallery/v4_compare_2_S5_MegaCathedral_1080p_StrictROI.png)

**Stress Lab (`S6_Audit_StressLab` — Chrome Mirror + Dielectric Glass + 6 Thin Copper Wires + Volumetric Scatter + Fog Glow Glare, 1080p @ 64 spp):**
`M0_PersistGPU`: **18.95s** → `AgentRender-Strict`: **5.60s (`3.38×`)** — Inside-ROI **47.49 dB**, 16px Seam **52.15 dB**, SSIM **0.9963** *(notice the 0.15% off-ROI reflection in the left chrome mirror, which automatically updates on full-frame `FINAL_RENDER` at **68.79 dB / SSIM 1.0000**)*.

![S6 StressLab 1080p Strict ROI Triptych](comparison_gallery/v4_compare_1_StressLab_1080p_StrictROI.png)

---

## Why AgentRender?

Offline 3D renderers like Blender Cycles are designed for human interactive viewports—not autonomous AI agents. When an AI agent checks placement, adjusts framing, tweaks a prop, and re-verifies 10+ times per scene, traditional pipelines waste >80% of GPU time on:
- Cold process startups & GPU BVH evictions on engine switches,
- Full-frame Monte Carlo path tracing for simple 3D grounding or framing checks,
- `~270 ms/edit` Cycles/OIDN `RenderBuffers` reallocations caused by per-edit ROI pixel jitter and redundant Blender RNA dirty writes,
- Single-threaded `libpng` encoding stalls (`60–110 ms` per 1080p frame).

**AgentRender** introduces a **4-layer AI-native rendering runtime** that cleanly separates **three explicit, auditable fidelity tiers**:

| Tier | Mode | What It Does | Typical Latency (Apple M5) |
| :--- | :--- | :--- | :--- |
| **Tier 1: Zero-Pixel Semantic Gate** | `SPATIAL_VERIFY` | 3D BVH raycast occlusion, downward contact gap, AABB intersection & frustum corner ratio | **`< 0.6 ms`** |
| **Tier 2: Native Metal Hardware RT** | `mode="metal_rt"` | Custom Metal 3.1 `MTLAccelerationStructure` (BLAS + TLAS) direct shadows + 2-ray AO + GGX PBR | **`12.9 ms`** *(540p)* / **`12.2 ms`** *(1080p)* |
| **Tier 3A: Full-Budget `Strict`** *(Default)* | `quality_mode="strict"` | **100% native res, 100% exact samples, 12 bounces** + Reversible Tier-A GPU Instancing + 64px Bucket-Quantized ROI + 8-Core Parallel Straight-RGBA PNG | **`188 ms`** *(540p ROI)* / **`0.81s–5.60s`** *(1080p ROI)* |
| **Tier 3B: Bounded-Approx `Fast`** | `quality_mode="fast"` | Explicit preview/fast tier: Variance-solved samples + Nyquist scale + Metal Lanczos-3+CAS + Sliding-Window Hybrid 3D Video Fusion | **`139 ms`** *(540p ROI)* / **`0.66s–3.32s`** *(1080p ROI)* |

---

## Architecture

```text
AI Agent / Harness (Claude Code · Cursor · Antigravity · OpenAI · Anthropic · Gemini · HTTP REST)
  │  12 Canonical 3D Tools (inspect_scene, load_scene, verify_spatial, transform_object,
  │  set_material [OBJECT-slot CoW], set_camera, set_light, render_auto, render_hd_still, render_video)
  ▼
AgenticTierRouter + Authoritative Server-Side Cache Validator (res/frame/samples/camera/lights/world)
  ├─ Layer 0: Native C++17 / ObjC++ + Apple Metal 3.1 Library (`libagentrender_metal.dylib`)
  │    ├─ Kernel 1 `feathered_roi_composite`  : Straight-RGBA C1 cosine feather + 4×4 Harmonic spillover
  │    ├─ Kernel 2 `hybrid_3d_temporal_fusion`: Backward 3D depth reprojection + 3×3 SVGF variance clamp
  │    ├─ Kernel 3 `lanczos3_cas_upsample`    : 6×6 2D Lanczos-3 sinc + local extrema clamp + micro-CAS
  │    ├─ Kernel 4 `metal_rt_direct_preview`  : Hardware BLAS+TLAS ray-traced shadows + 2-ray AO + GGX
  │    └─ 8-Core GCD Parallel `Z_SYNC_FLUSH` Lossless Straight-RGBA PNG Codec (4.4 ms @ 1080p, atomic rename)
  ├─ Layer 1: Non-Destructive Reversible Tier-A GPU Instancing (`<1.5 ms` auto-extraction on edit)
  ├─ Layer 2: Zero-Pixel 3D Raycast Spatial & Occlusion Gate (`<0.6 ms`)
  ├─ Layer 3: 64px Bucket-Quantized Sliding-Window Cropped ROI (eliminates 270 ms OIDN reallocations)
  └─ Layer 4: Persistent Metal GPU Cycles Session + Zero-RNA-Dirty Guard + Straight-RGBA Pipeline
```

---

## 60-Second Quickstart

> **Prerequisites**: Blender 4.x (tested on Blender 4.5.17 LTS) and Python 3.9+. Native Metal acceleration builds automatically on Apple Silicon macOS; Linux/Windows fall back transparently to pure NumPy.

```bash
# 1. Clone & compile deterministic @rpath Apple Metal 3.1 shaders + C++/ObjC++ library (~2s)
bash agentrender/native/build_metal.sh

# 2. Install package & CLI
pip install -e ".[dev]"

# 3. Verify all 10 unit, live-daemon P0-probe, RGBA, shared-mesh CoW & sandbox tests (~6s)
python3 -m unittest discover -s tests -v
```

### Python SDK (Works on `.blend`, `.glb`, `.gltf`, `.usd/.usdz`, `.fbx`, `.obj`, `.ply`, `.stl`)

```python
from agentrender import AgentRenderClient, RenderIntent

# Auto-spawns persistent GPU daemon, frames camera & studio lighting if missing
cli, proc = AgentRenderClient.connect_or_spawn("blind_eval_zero_context/unseen_shrine_raw.glb")
try:
    # 1. <0.6 ms zero-pixel 3D raycast grounding & occlusion check
    print(cli.verify_spatial("RelicCore"))

    # 2. ~12 ms native Apple M5 hardware ray-traced framing preview
    cli.render_auto(RenderIntent.FRAMING_CHECK, preview_backend="metal_rt", w=960, h=540, out="preview.png")

    # 3. Full-budget Strict base render (100% native res, exact samples)
    cli.render_auto(RenderIntent.FINAL_RENDER, w=1920, h=1080, samples=64, out="base.png")

    # 4. Local forward edit -> 64px bucket-quantized Strict Dirty-ROI (~0.8s–1.4s @ 1080p!)
    cli.move("RelicCore", dx=0.10, dz=0.05)
    cli.render_auto(RenderIntent.LOCAL_EDIT, w=1920, h=1080, samples=64, out="edited.png")
finally:
    cli.shutdown()
    if proc: proc.wait()
```

---

## AI Harness Integration

Generate ready-to-paste tool configs for any AI agent framework:

```bash
# MCP stdio server (Claude Code, Cursor, Antigravity, Windsurf, Cline, Gemini CLI)
agentrender harness-config --target claude-code

# Function-calling schemas (OpenAI, Anthropic Claude, Google Gemini)
agentrender harness-config --target openai

# Start persistent GPU daemon + single-user shared-workspace HTTP REST API
agentrender serve --scene path/to/scene.glb --port 9912
agentrender api --port 8090 --daemon-port 9912
```

---

## Audited Benchmarks (Apple M5 / 16 GB)

All metrics below are reproduced verbatim from [`benchmark_suite/v4_audited_results/v4_audit_results.json`](benchmark_suite/v4_audited_results/v4_audit_results.json) (RNG Seed `20261220`) with **zero `×11`/`×6` extrapolation**, **one-way forward edits only**, **zero pre-declared `protected` lists**, and **standard 11×11 Gaussian sliding-window SSIM** against a **fair matched persistent-GPU baseline (`M0_PersistGPU`: `use_persistent_data=True`, GPU OIDN, GPU Compositor, identical bounces/samples)**.

### 1. Complete 8-Stage Cumulative Ablation (`Unseen_CyberTemple`, 960×540, 16 spp)

| Stage | Warm Median (ms) | Speedup vs Matched `M0_PersistGPU` | Speedup vs Cold CLI (`2714 ms`) | PSNR (dB) | 11×11 Sliding SSIM |
| :--- | ---: | :---: | :---: | ---: | ---: |
| `A0_ColdCLI_Subprocess` (fresh `blender -b`) | 2714.0 | 0.37× | 1.00× | 66.54 | 0.9999 |
| `A1_Daemon_ColdSession` (`use_persistent_data=False`) | 2096.2 | 0.48× | 1.29× | — | — |
| `A2_Matched_PersistGPU` (`use_persistent_data=True` + GPU OIDN) | **1011.7** | **1.00×** | 2.68× | — | — |
| `A3_AgentRender_Strict_Full` *(interleaved w/ A5; consecutive same-mode ~1.01×)* | 1819.1 | 0.56×* | 1.49× | **62.81** | **0.9999** |
| `A4_AgentRender_Strict_BucketROI` (100% Res, 16 spp, 12-Bounce) | **187.6** | **5.39×** | **14.47×** | **49.76** | **0.9988** |
| `A5_AgentRender_Fast_Full` *(interleaved w/ A3)* | 1005.3 | 1.01×* | 2.70× | 33.65 | 0.9668 |
| `A6_AgentRender_Fast_BucketROI` (Bounded Approx Local Edit, height-aligned) | **139.0** | **7.28×** | **19.53×** | 33.87 | 0.9674 |
| `A7_Native_Apple_M5_Hardware_RT_Preview` (`MTLAccelerationStructure`, preview tier) | **12.9** | **78.55×** | **210.72×** | *(preview)* | — |

*\*`A3` and `A5` were randomly interleaved on the same Cycles session, triggering a resolution/light-tree buffer re-sync on mode switch; consecutive same-mode `Strict` full-frame matches `M0_PersistGPU` (`~1.01×`, `62.9 dB`).*

### 2. True Step-by-Step Executed 11-Step Agent Workflows (5 Scenes, 960×540 @ 16 spp)

| Scene | Matched `M0_PersistGPU` (In-Session / Incl. Boot) | `AgentRender-Strict` (In-Session / Incl. Boot) | **`Strict` Speedup** | **`Strict` Final PSNR / SSIM** | `AgentRender-Fast` (In-Session / Incl. Boot) | **`Fast` Speedup** |
| :--- | ---: | ---: | :---: | :---: | ---: | :---: |
| `S1_Outdoor_Foliage` (482 objs) | 32.37s / 33.66s | **9.37s** / 10.68s | **3.46×** *(3.15× boot)* | **66.48 dB / 0.9999** | **7.69s** / 8.74s | **4.21×** *(3.85× boot)* |
| `S2_Indoor_CornellGlass` | 10.88s / 11.64s | **3.22s** / 3.99s | **3.37×** *(2.92× boot)* | **68.55 dB / 0.9999** | **2.90s** / 3.42s | **3.75×** *(3.41× boot)* |
| `S5_Mega_CathedralForest` (1,071 objs) | 17.54s / 18.31s | **6.25s** / 7.40s | **2.81×** *(2.47× boot)* | **66.15 dB / 1.0000** | **5.27s** / 6.15s | **3.33×** *(2.98× boot)* |
| `S6_Audit_StressLab` *(mirror/glass/wires/vol/glare)* | 22.91s / 23.68s | **5.26s** / 6.04s | **4.35×** *(3.92× boot)* | **68.79 dB / 1.0000** | **5.55s** / 6.07s | **4.13×** *(3.90× boot)* |
| `Unseen_CyberTemple` (440 objs, zero `protected`) | 11.71s / 12.48s | **3.39s** / 4.18s | **3.46×** *(2.98× boot)* | **62.86 dB / 0.9999** | **2.37s** / 2.91s | **4.95×** *(4.28× boot)* |

*Attribution: ~82% of workflow savings come from intent-based tier routing (zero-pixel 3D raycast + Metal RT framing preview), and ~1.47× on the 4 path-traced steps (scaling to `3.4×–21.7×` on 1080p localized ROI edits below).*

### 3. 1080p (`1920×1080 @ 64 spp`) One-Way Forward-Edit Regional Seam & Straight-RGBA Audit

| Scene | `M0_Persist` / `M0_Cold` | `Strict` ROI Edit | **`Strict` Speedup (`vs Persist` / `vs Cold`)** | **`Strict` Full / Inside-ROI / 16px Seam / Outside PSNR (11×11 SSIM)** | `Fast` ROI Edit | **`Fast` Speedup (`vs Persist` / `vs Cold`)** |
| :--- | ---: | ---: | :---: | :--- | ---: | :---: |
| `S1_Outdoor_Foliage` | 24.73s / 29.14s | **5.12s** | **4.83×** / 5.70× | 37.66 / 33.75 / **43.02** / 39.23 dB (`0.9963`) | **3.32s** | **7.45×** / 8.78× |
| `S5_Mega_CathedralForest` | 17.52s / 22.81s | **0.81s** | **21.68×** / **28.22×** | **61.30** / 47.69 / **56.14** / 63.49 dB (`0.9998`) | **0.66s** | **26.57×** / **34.60×** |
| `S6_Audit_StressLab` *(mirror+glass+wires)* | 18.95s / 22.08s | **5.60s** | **3.38×** / 3.94× | 37.12 / **47.49** / **52.15** / 35.75 dB (`0.9963`) | **2.54s** | **7.47×** / 8.70× |
| `Unseen_CyberTemple` | 13.52s / 21.97s | **1.41s** | **9.59×** / **15.58×** | **51.42** / 51.72 / **56.88** / 51.36 dB (`0.9990`) | **1.02s** | **13.30×** / **21.61×** |

*1080p `film_transparent=True` Straight-RGBA audit on `S6`: **`alpha_mae = 0.000 / 255`**, **16px Seam PSNR `51.35 dB`** (`0.000%` pixels `>20/255`), **RGBA PSNR `38.38 dB`**.*

### 4. Unified `video_auto` (`1280×720`, `24 spp`, 12 Frames, H.264 `.mp4`)

| Video Task | `M0_Persist` / `M0_Cold` | `video_auto` (`Strict`) | `Strict` Speedup | `Strict` PNG PSNR (SSIM) | `video_auto` (`Fast`) | `Fast` Speedup | `Fast` PNG PSNR (SSIM) |
| :--- | ---: | ---: | :---: | :---: | ---: | :---: | :---: |
| `V1_StaticCam_RoundTrip_StressLab` | 48.55s / 69.20s | **23.26s** (`video_temporal_roi`) | **2.09×** *(2.97× cold)* | **37.06 dB** (`0.9889`) | **12.46s** (`video_temporal_roi`) | **3.90×** *(5.56× cold)* | 34.46 dB (`0.9678`) |
| `V2_MovingCam_Dolly_StressLab` | 47.89s / 68.60s | 50.92s (`video_opt`) | 0.94× *(1.35× cold)* | **42.31 dB** (`0.9932`) | **15.38s** (`video_hybrid_metal`) | **3.11×** *(4.46× cold)* | 33.87 dB (`0.9569`) |

### 5. Unreal Engine 5.9 Editor Technical Preview (`v5.2.0`, Apple M5 — Post-Audit Verified)

All UE 5.9 metrics below are reproduced verbatim from [`benchmark_suite/v5_ue5_audited_results/ue5_v52_audited_results.json`](benchmark_suite/v5_ue5_audited_results/ue5_v52_audited_results.json) (run via `benchmark_suite/run_ue5_v52_audited_suite.py`) using our **Persistent Offscreen UE 5.9 Editor Daemon** (`agentrender/backends/ue_daemon.py`), **C++ Plugin Direct Readback** (`ue5_plugin/AgentRenderUE5`, bypassing UE's intermediate PNG export), **Double-Buffered RHI Queuing (`FRHIGPUTextureReadback`)**, **Shared-Memory Transport (`output_format="shm"`)**, and **Shadow-Cone Raycast Heuristic ROI** (all 4 live P0 probes passed, including SHM fallback contract; standalone single-frame cold CLI = `31.04 s`, no cold-CLI multiplication extrapolated):

- **Matched-Tier Randomized Full-Frame 1080p PNG** *(7 randomized runs, identical camera & scene)*:
  - `Tier 0 UE export_render_target`: `107.96 ms` (`P95 120.33 ms`, `1.00×`)
  - **`Tier 0 Plugin Readback + 8-Core PNG`** *(exact same Tier 0 `ShowFlags`)*: **`47.32 ms`** (**`2.28×`**, **`max RGB channel diff = 0`**, bit-exact!)
  - **`Tier 1 Strict`**: **`46.06 ms`** (**`2.34×`**, **`max RGB channel diff = 0`**, bit-exact!)
- **Matched-Resolution 16-View Multi-View (`16 × 480×270`, same pixel count & Tier 0 ShowFlags)**: `1,137.6 ms` (`71.1 ms/view`) → **`273.0 ms` (`17.06 ms/view`, `4.17×`)**.

| Visible-Edit UE 5.9 Scene | Visible Changed Pixels (`>20/255`) | Stale Reuse PSNR | 1080p `Strict` Edit (`vs Persist`, `roi_hits`) | Edit PSNR / 11×11 SSIM | 1080p Video (`vs Persist`) | Video Stale → `AR` Mean / Min PSNR |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| **`UE_S2_IndoorGallery`** | 66,610 px | 21.24 dB | **39.9 ms** (**2.28×**, `0/3` promoted) | **99.99 dB** / **1.0000** | **40.7 FPS** (**3.53×**, 24f) | 21.4 → **83.5 / 43.4 dB** |
| **`UE_S3_OutdoorSunset`** | 89,380 px | 20.04 dB | **69.3 ms** (**3.99×**, `3/3` ROI) | **43.02 dB** / **0.9972** | **25.0 FPS** (**6.08×**, 24f) | 20.6 → **36.9 / 30.6 dB** |
| **`UE_S4_MegaStressCity`** *(461 actors)* | 65,221 px | 21.56 dB | **91.5 ms** (**2.43×**, `0/3` promoted) | **99.99 dB** / **1.0000** | **23.2 FPS** (**4.75×**, 24f) | 21.5 → **97.6 / 42.5 dB** |
| **`UE_S5_PhotorealStudio`** | 165,871 px | 20.65 dB | **106.1 ms** (**2.83×**, `0/3` promoted) | **99.99 dB** / **1.0000** | **15.9 FPS** (**5.21×**, 48f) | 18.4 → **47.9 / 46.3 dB** |

- **v5.3 Apple M5 Hardware Ray-Traced Lumen (`r.RayTracing=1, r.Lumen.HardwareRayTracing=1`) with Dedicated Persistent `SceneCapture2D` Pool** ([`ue5_hwrt_pathtracer_results.json`](benchmark_suite/v5_ue5_audited_results/ue5_hwrt_pathtracer_results.json), `UE_S3_OutdoorSunset`, `89,703` visible changed pixels, stale reuse `20.24 dB`):
  - **1080p HWRT Lumen**: `M0_PersistGPU = 268.6 ms` → **`37.4 ms` PNG (`7.18×`)** / **`24.8 ms` SHM Zero-Copy (`10.82×`)** — **`PSNR 46.06 dB`**, **`11×11 SSIM 0.9987`**, **`16px-Seam 42.57 dB`**.
  - **4K UHD (`3840×2160`) HWRT Lumen**: `M0_PersistGPU = 546.6–1086.2 ms` *(two independent runs)* → **`88.4–125.0 ms` PNG (`6.18×–8.69×`)** / **`41.3–52.3 ms` SHM Zero-Copy (`13.24×–20.76×`)** — **`SSIM 0.9959`**, **`16px-Seam 42.92 dB`**.

![Unreal Engine 5.9 1080p HWRT Lumen Pool-ROI vs M0_PersistGPU](comparison_gallery/v5_compare_UE_S3_HWRT_Lumen_1080p.png)
![Unreal Engine 5.9 4K UHD HWRT Lumen Pool-ROI vs M0_PersistGPU](comparison_gallery/v5_compare_UE_S3_HWRT_Lumen_4K.png)

> Launch UE 5.9 via the exact same SDK & CLI: `agentrender serve --scene path/to/Project.uproject --ue-map /Game/Path/Map --port 9922` (or `AgentRenderClient.connect_or_spawn("Project.uproject", ue_map="/Game/...")`).

---

## Scope, Honest Limitations & Roadmap

- **Deployment Scope (`v0.5.0-ue`)**: Designed as a **trusted single-user local preview & authoring accelerator** for **Blender 4.x** and **Unreal Engine 5.9** (Apple Silicon Metal 3.1 primary, Linux/Windows NumPy fallback). One daemon owns one shared 3D workspace; multi-user isolation requires spawning one daemon per user (`--port` + `--out`).
- **Physical ROI Boundary**: `cycles_roi` / `ue_roi` reuses cached pixels outside the dirty bounding box + shadow cone; off-ROI mirror reflections or distant global bounce shifts update when running full-frame `FINAL_RENDER`.
- **Roadmap (`v0.6+`)**:
  - [x] **Unreal Engine 5.9 persistent offscreen Metal GPU daemon + Reverse-Z Asymmetric Sub-Frustum Dirty-ROI + 43.3 FPS Temporal-ROI Video** *(shipped in `v0.5.0-ue`!)*
  - [ ] UE 5.9 C++ `FSceneViewExtension` zero-copy GPU readback plugin (eliminating remaining `15 ms` PNG export overhead)
  - [ ] CUDA / OptiX native C++ backend for Linux/Windows NVIDIA GPUs
  - [ ] Multi-tenant worker pool & live VLM agent task-success benchmark suite

---

## Citation

If you use AgentRender in your research or AI agent pipeline, please cite:

```bibtex
@software{agentrender2026,
  title   = {AgentRender: Universal AI-Native 3D Rendering Acceleration Engine},
  author  = {AgentRender Authors},
  year    = {2026},
  version = {4.0.0},
  license = {MIT}
}
```

## License

MIT License — see [LICENSE](LICENSE).
