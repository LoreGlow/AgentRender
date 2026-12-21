# AgentRender v5.2.0 — Unreal Engine 5.9 Post-Audit Verified Package

> **Package Root**: `/Users/zheng/Documents/Gemini/Daily/AIGpuRenderer`
> **UE 5.9 Test Project**: `/Users/zheng/Documents/Gemini/Daily/RelicShrineUE/RelicShrineUE.uproject`
> **Hardware / OS**: Apple M5 (10-core CPU, Metal 3.1 + Hardware RT, 16 GB Unified Memory), macOS 26.6.2 (`arm64`), Unreal Engine 5.9.0, Blender 4.5.17 LTS.
> **Scope**: Single-user local Unreal Engine 5.9 Editor technical preview (`Editor` plugin module; not a packaged-game runtime or multi-tenant server).
> **Git State**: Local post-audit overhaul complete (not yet pushed to GitHub).

---

## 1. Resolution of Every External Audit Finding (`UE52-review/REPORT.md`)

| Audit Finding | Resolution Implemented & Verified in `v5.2.0` |
| :--- | :--- |
| **1. SHM fallback lost `shm_name` (P0)** | Every full-frame promotion branch in `ue_daemon.py` now forwards `output_format` and returns `shm_name` + monotonic `shm_rev`. Verified live in Probe 4 (`640×360 → 1280×720` SHM fallback). |
| **2. Video / multi-view error-success paths (P0)** | `render_video` and `batch_multiview` now check every `enqueue_capture_and_copy` and `resolve_readback_to_ptr` return code, clean stale `frame_*.png` before writing, and verify every frame exists and is non-empty before returning `ok: True`. |
| **3. S1 invisible edit target (P0)** | Replaced with a 4-scene **visible-edit verified suite** (`S2`, `S3`, `S4`, `S5`) asserting `visible_changed_pixels_gt20 >= 1000` (measured `65,221 – 165,871 px`) and `stale_reuse_psnr_db < 35 dB` (`18.4 – 21.6 dB`) on every scene. |
| **4. Multi-scene `assert not roi_promoted_to_full` crash** | Removed hard ROI assertion; natural promotion to bit-exact full-frame is allowed and reported explicitly via `roi_hits_of_3`. |
| **5. Un-averaged `render_cinematic_hq` 8× prototype** | Removed un-averaged 8× HQ op and claims completely from `ue_daemon.py` and documentation. |
| **6. Unmatched baseline & multi-view resolution** | Added `ue_tier0_plugin` (exact same Tier 0 `ShowFlags` as `M0_PersistGPU`, 7-run randomized interleaved P50/P95) and matched-resolution `16 × 480×270` Tier-0 vs Tier-0 `batch_multiview` using client wall-clock ms/view. |
| **7. Cold-CLI multiplication extrapolation** | Removed all `×11`/`×24`/`×48` cold-CLI extrapolations; single-frame cold CLI (`31.04 s`) is reported standalone only. |
| **8. Overstated terminology & `build_ue5_benchmark_scenes.py` safety** | Updated terminology to **bypassing UE intermediate PNG export**, **double-buffered RHI queuing**, **shared-memory transport**, and **shadow-cone raycast heuristic**. Removed prefix-based actor cleanup and gated map creation behind `AR_ALLOW_BENCH_BUILD=1` + `AR_OVERWRITE_BENCH_MAPS=1`. Unified version `5.2.0` across `pyproject.toml`, `AgentRenderUE5.uplugin`, and `ue_daemon.py`. |

---

## 2. One-Line Verification Commands

```bash
cd /Users/zheng/Documents/Gemini/Daily/AIGpuRenderer

# 1. Run all 14 unit, live-daemon P0-probe, and v5.2 manifest invariant tests (~6.5s)
python3 -m unittest discover -s tests -v

# 2. Re-run the complete post-audit v5.2 UE 5.9 suite (Part 1-4, ~140s)
python3 benchmark_suite/run_ue5_v52_audited_suite.py
```

---

## 3. Verbatim `v5.2.0` Audited Results (`benchmark_suite/v5_ue5_audited_results/ue5_v52_audited_results.json`)

- **Standalone Single-Frame Cold CLI (`1920×1080`)**: `31,038.5 ms` (`31.04 s`) *(not multiplied or extrapolated)*.
- **4 Live P0 Probes**: Cross-Resolution Promotion ✅ · Global Light Invalidation ✅ · `OUT_DIR` Sandbox Escape Blocked ✅ · **SHM Fallback Contract ✅**.

### Part 1 — Matched Full-Frame 1080p PNG (7-Run Randomized Interleaved, Same Camera & Scene)
| Path | P50 Median (ms) | P95 (ms) | Speedup vs UE Native Export | Max RGB Channel Diff vs M0 |
| :--- | ---: | ---: | :---: | :---: |
| `Tier 0 UE export_render_target` (Baseline) | 107.96 | 120.33 | **1.00×** | 0 |
| **`Tier 0 Plugin Readback + 8-Core PNG`** *(same Tier 0 ShowFlags)* | **47.32** | 49.04 | **2.28×** | **0** *(bit-exact)* |
| **`Tier 1 Strict`** *(strips static-camera motion blur / TAA jitter)* | **46.06** | 48.08 | **2.34×** | **0** *(bit-exact)* |

### Part 2 — 4-Scene Visible-Edit Verified Suite (1080p Stills + 24f/48f Video)
| Scene | Visible Changed Pixels (`>20/255`) | Stale-Frame Reuse PSNR | `M0_Persist` → `AR_Strict` Edit (`roi_hits`) | `AR` Edit PSNR / 11×11 SSIM | Video `M0` → `AR` FPS (`Speedup`) | Video End Stale PSNR → `AR` Mean / Min PSNR |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| **`UE_S2_IndoorGallery`** | 66,610 px | 21.24 dB | 91.2 → **39.9 ms** (**2.28×**, `0/3` promoted) | **99.99 dB** / **1.0000** | 11.5 → **40.7 FPS** (**3.53×**, 24f) | 21.4 dB → **83.5 / 43.4 dB** |
| **`UE_S3_OutdoorSunset`** | 89,380 px | 20.04 dB | 276.4 → **69.3 ms** (**3.99×**, `3/3` ROI) | **43.02 dB** / **0.9972** | 4.1 → **25.0 FPS** (**6.08×**, 24f) | 20.6 dB → **36.9 / 30.6 dB** |
| **`UE_S4_MegaStressCity`** (461 actors) | 65,221 px | 21.56 dB | 222.4 → **91.5 ms** (**2.43×**, `0/3` promoted) | **99.99 dB** / **1.0000** | 4.9 → **23.2 FPS** (**4.75×**, 24f) | 21.5 dB → **97.6 / 42.5 dB** |
| **`UE_S5_PhotorealStudio`** | 165,871 px | 20.65 dB | 300.4 → **106.1 ms** (**2.83×**, `0/3` promoted) | **99.99 dB** / **1.0000** | 3.1 → **15.9 FPS** (**5.21×**, 48f) | 18.4 dB → **47.9 / 46.3 dB** |

### Part 3 — Matched-Resolution 16-View Batch Multi-View (`16 × 480×270`, Client Wall-Clock)
| Path | Total Client Time (ms) | Client ms / View | Speedup (Same Pixel Count!) |
| :--- | ---: | ---: | :---: |
| `16 × 480×270 Tier 0 UE export` (16 RPCs) | 1,137.62 | 71.10 ms | **1.00×** |
| **`16 × 480×270 Tier 0 batch_multiview`** *(same Tier 0 ShowFlags!)* | **272.97** | **17.06 ms** | **4.17×** |
| **`16 × 480×270 Tier 2 batch_multiview`** *(AI fast exploration)* | **292.63** | **18.29 ms** | **3.89×** |
