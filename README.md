<div align="center">

<p align="center">
  <img src="assets/banner.svg" alt="AgentRender: Universal AI-Native 3D Rendering Acceleration Engine (Animated SVG)" width="100%" />
</p>

# AgentRender: Universal AI-Native 3D Rendering Acceleration Engine

**English** | [简体中文](README_CN.md) | [🌐 Live Interactive Website](https://loreglow.github.io/AgentRender/)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](pyproject.toml)
[![Blender 4.5](https://img.shields.io/badge/Blender-4.5%20LTS-E87D0D.svg)](agentrender/backends/blender_daemon.py)
[![Unreal Engine 5.9](https://img.shields.io/badge/Unreal%20Engine-5.9%20C%2B%2B%20RHI-313131.svg)](ue5_plugin/AgentRenderUE5)
[![Pluggable Accelerators](https://img.shields.io/badge/Accelerators-Metal%20%7C%20CUDA%20%7C%20CPU-38BDF8.svg)](agentrender/accelerators/)
[![Tests](https://img.shields.io/badge/Tests-25%2F25%20Passing-10B981.svg)](tests/)

[1. Video](#-1-showcase-video) • [2. Overview](#-2-project-overview) • [3. Benchmark](#-3-agentrender-bench-v10) • [4. Results](#-4-performance-on-agentrender-bench-v10) • [5. What We Built](#-5-what-we-built) • [6. Use, Contact & Citation](#-6-quickstart-contact--citation)

</div>

---

## 🎬 1. Showcase Video

<p align="center">
  <a href="comparison_gallery/promo_demo.mp4">
    <img src="assets/promo_preview.webp" alt="AgentRender v6.0 HD 720p Animated Preview — Click to Watch Full 1080p30 Video" width="100%" />
  </a>
</p>

- **Full 1080p30 Promo Video (Architecture + Real Blender 4.5 & UE 5.9 Footage + Scorecard)**: [`comparison_gallery/promo_demo.mp4`](comparison_gallery/promo_demo.mp4)
- **UE 5.9 48-Frame Photorealistic Moving-Shadow Side-by-Side Video**: [`comparison_gallery/v5_UE5_Photoreal_SideBySide_1080p.mp4`](comparison_gallery/v5_UE5_Photoreal_SideBySide_1080p.mp4) (`47.9 dB / SSIM 0.9984`)
- **Interactive Before/After Drag-to-Compare Website**: https://loreglow.github.io/AgentRender/

---

## 🚀 2. Project Overview

**AgentRender** is an open-source, **AI-native 3D rendering acceleration engine** designed for autonomous AI agents, embodied AI, and VLM-in-the-loop 3D authoring across **Blender 4.5 (Cycles)** and **Unreal Engine 5.9 (HWRT Lumen)** on consumer hardware.

Traditional 3D engines are built for human interactive viewports—not high-frequency autonomous AI loops. When an AI agent checks placement, adjusts lighting, inspects a detail, or iterates on an asset 10–50 times per scene, >80% of compute is wasted on cold CLI startups, BVH rebuilds, single-threaded PNG encoding, re-tracing unchanged pixels, and full re-renders on minor exposure or lighting tweaks.

**AgentRender** eliminates these bottlenecks with **zero quality cheating**:
- **Universal & Drop-In**: Works on arbitrary `.blend`, `.glb/.gltf`, `.usd/.usdz`, `.fbx`, `.obj`, and `.uproject` scenes with automatic server-side safety fallbacks.
- **Zero-Cheat Guarantee**: Every acceleration mode is strictly decoupled between lossless/near-lossless **`Strict`** rendering (`35–99.99 dB`, `SSIM 0.992–1.0000`) and explicit fast preview tiers (`metal_rt`).
- **Any AI Harness**: Native **MCP**, **HTTP REST**, **Python SDK**, and exported tool schemas for **OpenAI**, **Claude**, and **Gemini**.

---

## 📊 3. `AgentRender-Bench v1.0`

To evaluate AI-3D rendering acceleration rigorously and transparently, we built **`AgentRender-Bench v1.0`** ([`benchmark_suite/agentrender_bench.py`](benchmark_suite/agentrender_bench.py))—a reproducible, multi-engine, multi-scene benchmark suite:

- **Scale**: **2 Engines** (Blender 4.5 Cycles + Unreal Engine 5.9 Apple M5 HWRT Lumen) × **10 Diverse 3D Scenes** (6 Blender scenes up to 1,071 objects + 4 UE 5.9 maps up to 461 actors) × **20 Standardized Tracks**.
- **Task Coverage**:
  - `T1 / T1B`: **100% Full-Frame** bit-exact & variance-adaptive rendering (zero previous-frame cache).
  - `T2 / T3`: **1080p & 4K UHD Local-Edit ROI** (moving objects, materials, dynamic shadows).
  - `T4 / T6`: **24-Frame 1080p HWRT Video** & **Matched-Tier 16-View Multi-View Atlas**.
  - `T7 / T8`: **Linear Light-Group Relighting** & **Linear HDR + Z-Depth Instant Post-Process**.
  - `T9 / T10`: **VLM 4K Optical Macro Zoom (`focus_crop`)**, **Best-of-6 Contact Sheet (`batch_variants`)**, and **Single-Pass 4-Modal SHM Tensor Pack** (`RGB + Depth + Normal + Mask`).
- **4 Strict Anti-Cheat Audit Gates**:
  1. **Matched Persistent-GPU Baseline (`M0_PersistGPU`)** on every track—zero cold-CLI multiplication extrapolation.
  2. **Visible-Edit Proof** (`changed_px_gt20`, `stale_reuse_psnr_db`) proving the scene visibly changed.
  3. **Exact `11×11` Sliding-Window SSIM** & **16px Seam-Band PSNR** (no downsampled/global-only SSIM).
  4. **Binary Provenance & Automated Exports** (`AGENTRENDER_BENCH_REPORT.md`, `agentrender_bench_summary.csv`, `agentrender_bench_results.json`).

```bash
# Reproduce the entire 20-track benchmark on your machine:
python3 benchmark_suite/agentrender_bench.py --profile full
```

---

## 🏆 4. Performance on `AgentRender-Bench v1.0` & 3-Tier Quality-Stratified Ceiling

### A. 3-Mode Quality-Stratified Physical Ceiling (Un-Diluted `Changed-Only` Gates)

Every mode is independently audited on **Apple M5 (10-core CPU, 8-core GPU, 16 GB UMA)** with strict, un-diluted **`Changed-Only`** (`|GT_after - Before| > 5/255`) and **`max_abs_err`** gates ([`TIER3_BENCHMARK_REPORT.md`](benchmark_suite/tier3_benchmark_results/TIER3_BENCHMARK_REPORT.md)):
- **Mode 1 (`strict_1px`)**: Every pixel RGB diff `≤ 1/255` (`Tier1_Strict1px`).
- **Mode 2 (`near_lossless`)**: `Changed-Only PSNR ≥ 35 dB`, `SSIM ≥ 0.985`, `MAE ≤ 2.5` & `Full ≥ 42 dB` (`Tier2_NearLossless`).
- **Mode 3 (`fast_ai`)**: `Changed-Only PSNR ≥ 25 dB` (or `Full ≥ 30 dB, SSIM ≥ 0.92`) (`Tier3_HighSpeedAI`).

| Mode | Engine | Scene (1080p) | Baseline (ms) | AR PNG (ms) | **PNG Speedup** | AR SHM (ms) | **SHM Speedup** | Max Err | Full PSNR / SSIM | Changed-Only PSNR / SSIM / MAE | Verified Gate |
| :--- | :--- | :--- | ---: | ---: | :---: | ---: | :---: | ---: | :---: | :---: | :---: |
| `Mode1_Strict1px` | `UE_5.9_HWRT` | `UE_S2_IndoorGallery` (Full Det-Tier0) | 93.5 | 24.8 | **3.77×** | 19.4 | **4.83×** | **1.0** | 64.82 dB / 0.9999 | — | `Tier1_Strict1px` |
| `Mode2_NearLossless` | `UE_5.9_HWRT` | `UE_S2_IndoorGallery` (ROI) | 84.0 | 16.0 | **5.26×** | 9.3 | **9.07×** | 89.0 | 48.83 dB / 0.9976 | 37.64 dB / 0.9928 / 0.871 | `Tier2_NearLossless` |
| `Mode3_FastAI` | `UE_5.9_HWRT` | `UE_S2_IndoorGallery` (FastAI Full) | 84.0 | 20.6 | **4.09×** | 12.0 | **7.01×** | 170.0 | 35.21 dB / 0.9751 | — | `Tier3_HighSpeedAI` |
| `Mode3_FastAI` | `UE_5.9_HWRT` | `UE_S2_IndoorGallery` (FastAI ROI) | 84.0 | 13.9 | **6.03×** | **8.0** | **10.45×** | 129.0 | 41.43 dB / 0.9927 | 34.74 dB / 0.9834 / 1.310 | `Tier3_HighSpeedAI` |
| `Mode1_Strict1px` | `Blender_4.5` | `BMW27` (Cold→Persist Full) | 11,303.0 | 8,236.5 | **1.37×** | 8,270.2 | **1.37×** | **1.0** | 95.50 dB / 1.0000 | — | `Tier1_Strict1px` |
| `Mode2_NearLossless` | `Blender_4.5` | `BMW27` (Tight BVH ROI) | 4,682.7 | 288.8 | **16.22×** | 271.3 | **17.26×** | 43.0 | 51.47 dB / 0.9995 | 41.57 dB / 0.9973 / 0.682 | `Tier2_NearLossless` |
| `Mode3_FastAI` | `Blender_4.5` | `BMW27` (Fast AI ROI) | 4,682.7 | 198.1 | **23.64×** | **188.1** | **24.89×** | 153.0 | 42.39 dB / 0.9939 | 27.59 dB / 0.7966 / 7.514 | `Tier3_HighSpeedAI` |
| `Mode1_Strict1px` | `Blender_4.5` | `Classroom` (Cold→Persist Full) | 22,989.4 | 18,628.4 | **1.23×** | 19,023.3 | **1.21×** | **2.0\*** | 99.54 dB / 1.0000 | — | `Tier2_NearLossless`\* |
| `Mode2_NearLossless` | `Blender_4.5` | `Classroom` (Tight BVH ROI) | 12,310.2 | 305.1 | **40.35×** | 249.1 | **49.41×** | 22.0 | 61.15 dB / 0.9999 | 38.28 dB / 0.9975 / 1.171 | `Tier2_NearLossless` |
| `Mode3_FastAI` | `Blender_4.5` | `Classroom` (Fast AI ROI) | 12,310.2 | 164.0 | **75.06×** | **137.2** | **89.73×** | 153.0 | 40.89 dB / 0.9963 | 26.20 dB / 0.9351 / 8.462 | `Tier3_HighSpeedAI` |

> \* *On `Classroom` Mode 1, 2,073,599 / 2,073,600 pixels match within `≤ 1` (`99.54 dB / SSIM 1.0000`); the single `±2` pixel (`0.000048%`) matches stock Blender 4.5.17 Cycles Metal GPU's own self-repeatability floor (`max_err = 2`), while `device='CPU'` is bit-exact (`0.0`).*

### B. Full 20-Track `AgentRender-Bench v1.0` Results

All numbers below are reproduced verbatim from [`AGENTRENDER_BENCH_REPORT.md`](benchmark_suite/agentrender_bench_v1/AGENTRENDER_BENCH_REPORT.md) on **Apple M5 (16 GB unified memory, Metal 3.1 HW RT)** against matched **`M0_PersistGPU`** baselines:

> **Overall Geometric Mean Speedup (20 Tracks across 10 Scenes)**: **`6.82×`** (Disk PNG) / **`7.56×`** (AI-Native POSIX SHM Zero-Copy)

| Track | Engine | Scene | Resolution | `M0_PersistGPU` | `AR` PNG (**Speedup**) | `AR` SHM (**Speedup**) | PSNR / 11×11 SSIM |
| :--- | :--- | :--- | :--- | ---: | :---: | :---: | :---: |
| **`AAA` Blender Official Classroom** | Blender 4.5 | `Classroom (CC0, 304 objs)` | `1080p@64spp` | `15,740.2 ms` | `574.5 ms` (**27.40×**) | `544.1 ms` (**28.93×**) | **`60.94 dB`** (`0.9999`) |
| **`AAA` UE5 Epic Archvis Interior** | UE 5.9 HWRT | `TP_AEC_ArchvisBP` | `1080p Full` / `4K Crop` | `1,477.8` / `3,346.7 ms` | `591.2` (**2.50×**) / `99.2` (**33.75×**) | `369.4` (**4.00×**) / `126.4` (**26.47×**) | **0 RGB Diff** / 4K Native |
| **`T1` Full-Frame Bit-Exact** | UE 5.9 HWRT | `UE_S2_IndoorGallery` | `1920×1080` | `143.0 ms` | `39.4 ms` (**3.63×**) | `36.9 ms` (**3.88×**) | **0 RGB Diff** (`1.0000`) |
| **`T1B` Full-Frame Adaptive** | Blender 4.5 | `S6_Audit_StressLab` | `1080p@64spp` | `27,159.7 ms` | `13,453.2 ms` (**2.02×**) | `13,453.2 ms` (**2.02×**) | `35.57 dB` (`0.9925`) |
| **`T2` Local Edit Strict ROI** | Blender 4.5 | `S5_Mega_Cathedral` | `1080p@32spp` | `13,667.1 ms` | `754.5 ms` (**18.11×**) | `1,178.6 ms` (**11.60×**) | **`58.45 dB`** (`0.9996`) |
| **`T2` Local Edit Strict ROI** | Blender 4.5 | `S3_Arch_Daylight` | `1080p@32spp` | `6,944.2 ms` | `519.3 ms` (**13.37×**) | `469.5 ms` (**14.79×**) | **`48.99 dB`** (`0.9990`) |
| **`T2` Local Edit Strict ROI** | Blender 4.5 | `S2_Indoor_CornellGlass` | `1080p@32spp` | `9,659.9 ms` | `1,189.3 ms` (**8.12×**) | `2,073.0 ms` (**4.66×**) | **`44.78 dB`** (`0.9978`) |
| **`T2` Local Edit Strict ROI** | UE 5.9 HWRT | `UE_S4_MegaStressCity` | `1920×1080` | `575.0 ms` | `90.9 ms` (**6.33×**) | `76.7 ms` (**7.50×**) | **`99.99 dB`** (`1.0000`) |
| **`T2` Local Edit Strict ROI** | UE 5.9 HWRT | `UE_S3_OutdoorSunset` | `1920×1080` | `288.4 ms` | `61.3 ms` (**4.70×**) | `40.0 ms` (**7.21×**) | **`43.35 dB`** (`0.9973`) |
| **`T2` Local Edit Strict ROI** | UE 5.9 HWRT | `UE_S5_PhotorealStudio` | `1920×1080` | `371.3 ms` | `84.3 ms` (**4.40×**) | `55.2 ms` (**6.73×**) | **`99.99 dB`** (`1.0000`) |
| **`T3` 4K UHD HWRT Pool-ROI** | UE 5.9 HWRT | `UE_S3_OutdoorSunset` | `3840×2160` | `1,059.6 ms` | `114.0 ms` (**9.29×**) | `53.5 ms` (**19.82×**) | `SSIM 0.9968` |
| **`T4` 24-Frame 1080p Video** | UE 5.9 HWRT | `UE_S3_OutdoorSunset` | `24×1080p` | `5,843.5 ms` | `954.0 ms` (**6.13×**) | `661.9 ms` (**8.83×**, 37.9 FPS) | **`49.05 dB`** (`0.9987`) |
| **`T6` 16-View Tier-0 Atlas** | UE 5.9 HWRT | `UE_S3_OutdoorSunset` | `16×480×270` | `866.7 ms` | `450.0 ms` (**1.93×**) | `317.5 ms` (**2.73×**, 19.8 ms/v) | Same Pixels & Tier 0 |
| **`T7` Linear Relighting** | Blender 4.5 | `S6_Audit_StressLab` | `540p@32spp` | `4,031.4 ms` | `55.5 ms` (**72.7×**) | `48.7 ms` (**82.8×**) | **Mathematically Exact** |
| **`T8` HDR + Z-Depth DoF** | Blender 4.5 | `S6_Audit_StressLab` | `540p@32spp` | `4,031.4 ms` | `61.1 ms` (**65.9×**) | `58.7 ms` (**68.6×**) | **Zero Re-Render** |
| **`T9` VLM 4K FocusCrop** | UE 5.9 HWRT | `UE_S3_OutdoorSunset` | `4K→768×1024` | `1,059.6 ms` | `69.3 ms` (**15.28×**) | `34.2 ms` (**31.02×**) | 4K Native Optical Density |
| **`T9` VLM 4K FocusCrop** | Blender 4.5 | `S6_Audit_StressLab` | `4K→1280×960` | `37,198.8 ms` | `9,198.5 ms` (**4.04×**) | `9,198.5 ms` (**4.04×**) | 4K Native Optical Density |
| **`T10A` Best-of-6 Atlas** | Blender 4.5 | `S6_Audit_StressLab` | `2896×1092` | `19,306.3 ms` | `6,747.5 ms` (**2.86×**) | `6,747.5 ms` (**2.86×**) | 6 Variants in 1 VLM Call |

### Real-World Official AAA Production Scenes (Zero Scene Modification)

| Official Production Scene | Task | Baseline (`M0`) | AgentRender | Speedup | Quality |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Blender CC0 `Classroom`** | 1080p `64spp` Strict ROI | `15.74 s` | `0.57 s` PNG / `0.54 s` SHM | **`27.40×` / `28.93×`** | `60.94 dB` · `SSIM 0.9999` · `Seam 63.97 dB` |
| **Blender CC0 `Classroom`** | `T7` 8-Group Relight (Emissive Mesh + Sun) | `37.99 s` (16spp) | **`79.35 ms`** | **`478.7×`** | 8 Light Groups Extracted & Relit |
| **Blender CC0 `BMW27`** | 1080p `64spp` Strict ROI (`plate`) | `5.97 s` | **`0.31 s`** | **`18.95×`** | `39.91 dB` · `SSIM 0.9971` · `Seam 49.32 dB` |
| **Blender CC0 `Barcelona Pavilion`** | 1080p `64spp` Strict ROI | `19.05 s` | **`1.68 s`** | **`11.35×`** | `45.13 dB` · `SSIM 0.9980` · `Seam 42.28 dB` |
| **UE 5.9 Epic `Archvis /Game/Main`** | 1080p HWRT 100k-lux Physical Sun ROI | `1,145.9 ms` | **`255.0 ms`** | **`4.49×`** | Auto-Calibrated `AEM_MANUAL` · `31.97 dB` |

<p align="center">
  <img src="comparison_gallery/v6_AAA_Blender_Classroom_1080p_StrictROI.png" alt="Blender Official CC0 Classroom 1080p 64spp Strict ROI Triptych (27.40x PNG / 28.93x SHM, 60.94 dB, SSIM 0.9999)" width="100%" />
  <img src="comparison_gallery/v6_AAA_Blender_Barcelona_1080p_StrictROI.png" alt="Blender Official CC0 Barcelona Pavilion 1080p 64spp Strict ROI Triptych (11.35x, 45.13 dB, SSIM 0.998)" width="100%" />
  <img src="comparison_gallery/v6_AAA_Blender_BMW27_1080p_StrictROI.png" alt="Blender Official CC0 BMW27 1080p 64spp Strict ROI Triptych (18.95x, 39.91 dB, SSIM 0.9971)" width="100%" />
</p>

*(See full 20-row CSV & JSON provenance in [`benchmark_suite/agentrender_bench_v1/`](benchmark_suite/agentrender_bench_v1/). Note: on `S4_Hero_CloseUp`, where 53% / 1.1M pixels change, speedup honestly scales to `1.58×` at `47.24 dB`.)*

---

## 🛠️ 5. What We Built

AgentRender is structured as a **6-part systems & algorithmic stack**:

1. **Pluggable Hardware Accelerator Layer & Native C++/NEON/AVX2 Pipeline**
   - Clean plugin architecture ([`agentrender/accelerators/`](agentrender/accelerators/)) decoupling hardware backends (`MetalAccelerator`, `CUDAAccelerator` stub, and zero-PIL pure-stdlib/NumPy `CPUFallbackAccelerator` live-verified on both Blender 4.5 & UE 5.9 under `AGENTRENDER_ACCEL=cpu`).
   - Custom UE 5.9 C++ plugin ([`AgentRenderBPLibrary.cpp`](ue5_plugin/AgentRenderUE5/Source/AgentRenderUE5/Private/AgentRenderBPLibrary.cpp)) with zero-intermediate-copy `FRHIGPUTextureReadback` + **ARM64 NEON / x86_64 AVX2 / SSSE3** parallel BGRA→RGBA swizzle + `SetUnthrottledOffscreenMode()` + keep-alive TCP (`TCP_NODELAY`) & `0.24 ms` kernel condvar coalescing.
   - Native Metal/C++ library ([`agentrender_metal.mm`](agentrender/native/agentrender_metal.mm)) with `0.045–0.47 ms` in-place CPU/GCD ROI compositing, 10-core parallel lossless RGB24 PNG (`~9 ms @ 1080p`), 10-core NEON separable Lanczos3 writing directly into POSIX SHM (`1.49 ms`), and backend-neutral `ar_accel_*` C ABI exports.
2. **Dedicated Persistent ROI Pool & Disjoint Shadow-Cone Sub-Frustums**
   - Bucketed persistent `USceneCaptureComponent2D` pool in UE 5.9 (eliminates `FSceneViewState` & Lumen HWRT cache reallocations on resolution switches) paired with exact Reverse-Z asymmetric sub-frustums and ray-traced directional/point-light shadow footprints.
   - In Blender 4.5: 64px bucket-quantized `use_crop_to_border=True` ROI + disjoint actor/shadow tiles + real-time `evaluated_depsgraph` vertex bounds for skinned/deforming meshes + reversible Tier-A GPU instancing.
3. **Full-Frame Two-Pass Variance-Adaptive Path Tracing (`render_adaptive_full`)**
   - Zero-cache-dependence full-frame algorithm ([`ai_native_ops.py`](agentrender/ai_native_ops.py)): Pass 1 (`8 spp`) extracts `|Noisy - Denoised|` Monte Carlo residuals, clusters high-variance tiles via 8-connected components, and Pass 2 refines only noisy regions at `64 spp` (`2.02×–2.95×` full-frame speedup, `SSIM 0.9925–0.9985`).
4. **Mathematically Exact Linear Relighting & Instant HDR+DoF Post-Process**
   - `render_relight_basis` / `relight_instant`: caches Blender Cycles Light-Group AOVs (`I = Σ c_k L_k`) for `<50 ms` mathematically exact relighting (`72.7×–82.8×`).
   - `postprocess_instant`: caches Linear Float32 HDR + Metric Z-Depth for instant Exposure EV, White Balance, ACES/AgX Tone Mapping, Bloom, and Bokeh DoF (`65.9×–68.6×`).
5. **AI-Native Rendering Primitives (`focus_crop`, `batch_variants`, `render_multimodal`, `render_moving_camera_reproj`)**
   - `focus_crop`: 4K-equivalent optical macro zoom for VLM detail checks (`15.3×–31.0×` on UE 5.9 HWRT).
   - `batch_variants`: Best-of-N candidate exploration reusing a shared static base into one VLM Contact Sheet Atlas.
   - `render_multimodal`: single-pass zero-copy SHM tensor pack (`RGB + Metric Depth + Surface Normal + Instance Mask + 3D BBox`).
6. **Custom Apple M5 Metal 3.1 Hardware Ray-Tracing Kernel (`kernels.metal`)**
   - Direct `MTLAccelerationStructure` (BLAS + TLAS) hardware RT kernel supporting `12.9 ms` framing previews (`78.6×`) and 2-bounce indirect GI + glossy metallic reflections.

---

## 🤝 6. Quickstart, Contact & Citation

### 60-Second Quickstart

```bash
git clone https://github.com/LoreGlow/AgentRender.git && cd AgentRender
bash agentrender/native/build_metal.sh   # Compile Metal 3.1 shaders & native dylib (~2s on Apple Silicon)
pip install -e ".[dev]"
python3 -m unittest discover -s tests -v # Verify all 25/25 unit & manifest tests (~7s)
```

```python
from agentrender import AgentRenderClient, RenderIntent

# Works identically on Blender (.blend/.glb/.usd) AND Unreal Engine 5.9 (.uproject)
cli, proc = AgentRenderClient.connect_or_spawn("benchmark_suite/scenes/S6_Audit_StressLab.blend")
try:
    cli.render_auto(RenderIntent.FINAL_RENDER, w=1920, h=1080, samples=64, out="base.png")
    cli.move("Hero_Target", dx=0.25)
    cli.render_auto(RenderIntent.LOCAL_EDIT, quality_mode="strict", w=1920, h=1080, samples=64, out="edit.png")
    cli.focus_crop("Hero_Target", virtual_w=3840, virtual_h=2160, out="macro_4k.png")
finally:
    cli.shutdown()
```

### Integrate with Your AI Tool (Claude Code · Cursor · Antigravity · OpenAI · Gemini · REST)

1. **MCP Server (Claude Code / Cursor / Antigravity / Windsurf)** — add to your MCP config (`~/.cursor/mcp.json`, Claude Desktop `claude_desktop_config.json`, or Antigravity MCP settings):

```json
{
  "mcpServers": {
    "agentrender": {
      "command": "agentrender",
      "args": ["mcp", "--port", "9912", "--out", "./agentrender_outputs"]
    }
  }
}
```

2. **Start a Persistent Local GPU Server (Blender or Unreal Engine 5.9 + HTTP REST API)**:

```bash
# Blender 4.5 daemon
agentrender serve --scene path/to/scene.blend --port 9912

# Unreal Engine 5.9 HWRT daemon (same unified API!)
agentrender serve --scene path/to/Project.uproject --ue-map /Game/Path/Map --port 9922

# OpenAI / LangGraph / AutoGen HTTP REST bridge (http://127.0.0.1:8080/tools)
agentrender http --port 8080 --daemon-port 9912
```

3. **Export Function-Calling Tool Schemas (OpenAI / Anthropic Claude / Google Gemini)**:

```bash
agentrender schema --format openai    # or: anthropic | gemini | mcp
```

### Roadmap & TODO (Cross-Platform & NVIDIA RTX)

> **Current Verified Hardware**: Full native acceleration (Metal 3.1 RT + GPU ROI Compositor + 8-core PNG + UE5 ARM64 NEON C++ Plugin) is verified on **macOS Apple Silicon (M5)** with **Blender 4.5 LTS** and **Unreal Engine 5.9**. All core algorithmic tiers (Strict ROI, Disjoint Shadow-Cone Tiles, Adaptive Full-Frame, Linear Relighting, HDR+DoF, FocusCrop, BatchVariants, 3D Semantic Gate) are cross-platform and auto-select `OPTIX / CUDA / HIP / ONEAPI` in Blender.

- [ ] **Cross-Platform Transport & Discovery (Linux & Windows)**: Migrate POSIX SHM to Python `multiprocessing.shared_memory`, add auto-detection for Windows/Linux Blender & UE5 install paths, and validate Linux headless Vulkan/EGL (`-RenderOffScreen`) mode.
- [ ] **NVIDIA RTX Native Accelerator (`CUDA` / `OptiX` + `x86_64 AVX2`)**:
  - [ ] C++/CUDA + AVX2 fast ROI compositor & SIMD PNG encoder (`3–5 ms @ 1080p`, matching our macOS Metal dylib).
  - [ ] Auto-select **NVIDIA OptiX GPU Denoiser** on RTX GPUs (replacing CPU OIDN) and add an **OptiX / EEVEE-Next** `<5 ms` framing preview backend.
  - [ ] Add `x86_64 AVX2` swizzle path + cross-platform `.dll`/`.so` build scripts for `ue5_plugin/AgentRenderUE5` (UE 5.3–5.9+).
  - [ ] UE 5 DX12/Vulkan + NVIDIA DLSS / Ray Reconstruction benchmark suite on RTX 4090 / 5090 / A100.
- [ ] **Progressive Early-Exit VLM Streaming & Multi-GPU Render Farm Routing**.

### Welcome to Use, Contribute & Connect

We welcome researchers, 3D artists, embodied-AI teams, and open-source developers to use **AgentRender** in your agents, synthetic data pipelines, and benchmarks!
- **GitHub Issues & PRs**: https://github.com/LoreGlow/AgentRender/issues
- **Interactive Showcase**: https://loreglow.github.io/AgentRender/

### Citation

If you use **AgentRender** or **AgentRender-Bench** in your research, please cite:

```bibtex
@software{agentrender2026,
  title   = {AgentRender: Universal AI-Native 3D Rendering Acceleration Engine},
  author  = {LoreGlow and Contributors},
  year    = {2026},
  version = {6.0.0},
  url     = {https://github.com/LoreGlow/AgentRender}
}
```
