# AgentRender v4.0.0 — Re-Audit Experimental & Ablation Report

## 1. Environment & Binary Provenance
- **Platform**: `macOS-26.6.2-arm64-arm-64bit`
- **GPU Device**: `Apple M5` (Metal Native + Hardware Ray Tracing = `ON`)
- **`kernels.metallib` SHA-256**: `005b98066304c052ec5d09fdc61453abeff5218d144ec3f82bfdce02df636c1a`
- **`libagentrender_metal.dylib` SHA-256**: `fdede307915c2866a0b04567dbdca9fd0d135313eda1667e9fecd02ddcafdea3`
- **RNG Seed**: `20261220`

## 2. Part A — 8-Stage Cumulative Factor Ablation (`Unseen_CyberTemple`, `960x540`, `16 spp`, Randomized Interleaved Repeats)
| Stage | Cold First (ms) | Warm Median (ms) | Warm P95 (ms) | Speedup vs Matched `PersistGPU` | Speedup vs Cold CLI | PSNR (dB) | 11x11 Sliding SSIM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `A0_ColdCLI_Subprocess` | 3365.8 | 2714.0 | 3365.8 | **0.37×** | 1.0× | 66.54 | 0.9999 |
| `A1_Daemon_ColdSession (use_persistent_data=False)` | 2171.8 | 2096.2 | 3385.0 | **0.48×** | 1.29× | — | — |
| `A2_Matched_PersistGPU (use_persistent_data=True + GPU OIDN)` | 1685.6 | 1011.7 | 1537.1 | **1.0×** | 2.68× | — | — |
| `A3_AgentRender_Strict_Full (100% Res, 16spp, 12-Bounce + Reversible GPU Instancing + Parallel PNG)` | 1614.8 | 1819.1 | 1970.7 | **0.56×** | 1.49× | 62.81 | 0.9999 |
| `A4_AgentRender_Strict_BucketROI (100% Res, 16spp, 12-Bounce + 64px Quantized Shadow-ROI)` | 605.7 | 187.6 (steady 186.2) | 605.7 | **5.39×** | 14.57× | 49.76 | 0.9988 |
| `A5_AgentRender_Fast_Full (Bounded Approx: Variance SPP + Nyquist Metal Lanczos3+CAS)` | 803.6 | 1005.3 | 1355.4 | **1.01×** | 2.7× | 33.65 | 0.9668 |
| `A6_AgentRender_Fast_BucketROI (Bounded Approx Local Edit)` | 408.6 | 139.0 (steady 139.0) | 408.6 | **7.28×** | 19.53× | 33.87 | 0.9674 |
| `A7_Native_Apple_M5_Hardware_RT_Preview (MTLAccelerationStructure BLAS+TLAS @ 960x540)` | 25.1 | 12.9 | 23.4 | **78.55×** | 210.72× | — | — |

## 3. Part B — True Step-by-Step Executed 11-Step Agent Workflows (No Multiplication Extrapolation, Forward Edits Only)
| Scene | Matched `PersistGPU` (In-Session / Incl. Boot) | `AgentRender-Strict` (In-Session / Incl. Boot) | `Strict` Speedup | `Strict` Final PSNR / SSIM | `AgentRender-Fast` (In-Session / Incl. Boot) | `Fast` Speedup | `Fast` Final PSNR / SSIM |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `S1_Outdoor_Foliage` | 32.37s / 33.66s | 9.37s / 10.68s | **3.46×** (3.15× boot) | 66.48 dB / 0.9999 | 7.69s / 8.74s | **4.21×** (3.85× boot) | 32.05 dB / 0.958 |
| `S2_Indoor_CornellGlass` | 10.88s / 11.64s | 3.22s / 3.99s | **3.37×** (2.92× boot) | 68.55 dB / 0.9999 | 2.90s / 3.42s | **3.75×** (3.41× boot) | 34.6 dB / 0.9921 |
| `S5_Mega_CathedralForest` | 17.54s / 18.31s | 6.25s / 7.40s | **2.81×** (2.47× boot) | 66.15 dB / 1.0 | 5.27s / 6.15s | **3.33×** (2.98× boot) | 30.85 dB / 0.9138 |
| `S6_Audit_StressLab` | 22.91s / 23.68s | 5.26s / 6.04s | **4.35×** (3.92× boot) | 68.79 dB / 1.0 | 5.55s / 6.07s | **4.13×** (3.9× boot) | 36.28 dB / 0.9677 |
| `Unseen_CyberTemple` | 11.71s / 12.48s | 3.39s / 4.18s | **3.46×** (2.98× boot) | 62.86 dB / 0.9999 | 2.37s / 2.91s | **4.95×** (4.28× boot) | 33.77 dB / 0.967 |

## 4. Part C — 1080p (`1920x1080 @ 64 spp`) One-Way Forward-Edit Regional Seam Audit
| Scene | `M0_Persist` / `M0_Cold` | `Strict` ROI Edit | `Strict` Speedup (vs Persist / Cold) | `Strict` Full / Inside-ROI / 16px Seam / Outside PSNR | `Fast` ROI Edit | `Fast` Speedup (vs Persist / Cold) | `Fast` Full / Inside-ROI / 16px Seam PSNR |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| `S1_Outdoor_Foliage` | 24.73s / 29.14s | 5.12s | **4.83×** / 5.7× | 37.66 / 33.75 / 43.02 / 39.23 dB (SSIM 0.9963) | 3.32s | **7.45×** / 8.78× | 35.02 / 30.6 / 36.6 dB (SSIM 0.9792) |
| `S5_Mega_CathedralForest` | 17.52s / 22.81s | 0.81s | **21.68×** / 28.22× | 61.3 / 47.69 / 56.14 / 63.49 dB (SSIM 0.9998) | 0.66s | **26.57×** / 34.6× | 31.83 / 34.07 / 34.51 dB (SSIM 0.9194) |
| `S6_Audit_StressLab` | 18.95s / 22.08s | 5.6s | **3.38×** / 3.94× | 37.12 / 47.49 / 52.15 / 35.75 dB (SSIM 0.9963) | 2.54s | **7.47×** / 8.7× | 35.09 / 39.47 / 39.04 dB (SSIM 0.9757) |
| `Unseen_CyberTemple` | 13.52s / 21.97s | 1.41s | **9.59×** / 15.58× | 51.42 / 51.72 / 56.88 / 51.36 dB (SSIM 0.999) | 1.02s | **13.3×** / 21.61× | 36.86 / 40.4 / 38.62 dB (SSIM 0.9805) |

## 5. Part D — Unified `video_auto` (`1280x720`, `24 spp`) + Decoded H.264 MP4 Quality & Flicker Audit
| Video Task | `M0_Persist` / `M0_Cold` | `video_auto` (`Strict`) | `Strict` Speedup | `Strict` PNG / Decoded MP4 PSNR (SSIM) | `video_auto` (`Fast`) | `Fast` Speedup | `Fast` PNG / Decoded MP4 PSNR (SSIM) |
| :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| `V1_StaticCam_RoundTrip_StressLab` | 48.55s / 69.2s | 23.26s (`video_temporal_roi`) | **2.09×** (2.97× cold) | 37.06 / 24.99 dB (0.9889) | 12.46s (`video_temporal_roi`) | **3.9×** (5.56× cold) | 34.46 / 25.72 dB (0.9678) |
| `V2_MovingCam_Dolly_StressLab` | 47.89s / 68.6s | 50.92s (`video_opt`) | **0.94×** (1.35× cold) | 42.31 / 25.07 dB (0.9932) | 15.38s (`video_hybrid_metal`) | **3.11×** (4.46× cold) | 33.87 / 25.49 dB (0.9569) |
