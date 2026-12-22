# AgentRender-Bench v1.0 — Comprehensive Dual-Engine Audited Benchmark Report

## 1. Hardware & Binary Provenance
- **Profile**: `full`
- **Platform**: `macOS-26.6.2-arm64-arm-64bit`
- **Git SHA**: `3d434bc`
- **`libagentrender_metal.dylib` SHA-256**: `07b6459e3fea04e5`
- **`kernels.metallib` SHA-256**: `bd61fd9c3b04c623`
- **Total Tracks Evaluated**: `20` (`19/20` audit gates passed)
- **Overall Geometric Mean Speedup (vs Matched `M0_PersistGPU`)**: **`6.82×`** (PNG) / **`7.56×`** (AI-Native SHM)

## 2. Complete Multi-Scene & Multi-Track Scorecard
| Track | Engine | Scene | Resolution | `M0_PersistGPU` (ms) | `AR` PNG (ms) | **PNG Speedup** | `AR` SHM (ms) | **SHM Speedup** | PSNR (dB) | 11×11 SSIM | Visible Changed px | Gate |
| :--- | :--- | :--- | :--- | ---: | ---: | :---: | ---: | :---: | ---: | ---: | ---: | :---: |
| `T2_LocalEdit_StrictROI` | `Blender_4.5` | `S1_Outdoor_Foliage` | `1920x1080@32spp` | 15694.3 | 639.7 | **24.53×** | 615.8 | **25.49×** | 39.42 | 0.9987 | 220 | CHECK |
| `T2_LocalEdit_StrictROI` | `Blender_4.5` | `S2_Indoor_CornellGlass` | `1920x1080@32spp` | 9659.9 | 1189.3 | **8.12×** | 2073.0 | **4.66×** | 44.78 | 0.9978 | 10663 | PASS |
| `T2_LocalEdit_StrictROI` | `Blender_4.5` | `S3_Arch_Daylight` | `1920x1080@32spp` | 6944.2 | 519.3 | **13.37×** | 469.5 | **14.79×** | 48.99 | 0.9990 | 56711 | PASS |
| `T2_LocalEdit_StrictROI` | `Blender_4.5` | `S4_Hero_CloseUp` | `1920x1080@32spp` | 6822.2 | 4310.1 | **1.58×** | 5983.8 | **1.14×** | 47.24 | 0.9976 | 1104404 | PASS |
| `T2_LocalEdit_StrictROI` | `Blender_4.5` | `S5_Mega_CathedralForest` | `1920x1080@32spp` | 13667.1 | 754.5 | **18.11×** | 1178.6 | **11.6×** | 58.45 | 0.9996 | 1243 | PASS |
| `T2_LocalEdit_StrictROI` | `Blender_4.5` | `S6_Audit_StressLab` | `1920x1080@32spp` | 14064.8 | 4068.7 | **3.46×** | 4301.9 | **3.27×** | 35.17 | 0.9927 | 174061 | PASS |
| `T7_LinearRelighting` | `Blender_4.5` | `S6_Audit_StressLab` | `960x540@32spp` | 4031.4 | 55.5 | **72.7×** | 48.7 | **82.8×** | 99.99 | 1.0000 | — | PASS |
| `T8_HDR_DoF_PostProcess` | `Blender_4.5` | `S6_Audit_StressLab` | `960x540@32spp` | 4031.4 | 61.1 | **65.9×** | 58.7 | **68.6×** | 99.99 | 1.0000 | — | PASS |
| `T9_VLM_4K_FocusCrop` | `Blender_4.5` | `S6_Audit_StressLab` | `3840x2160->1280x960` | 37198.8 | 9198.5 | **4.04×** | 9198.5 | **4.04×** | 99.99 | 1.0000 | — | PASS |
| `T10A_BestOf6_Atlas` | `Blender_4.5` | `S6_Audit_StressLab` | `2896x1092` | 19306.3 | 6747.5 | **2.86×** | 6747.5 | **2.86×** | 99.99 | 1.0000 | — | PASS |
| `T1B_FullFrame_Adaptive64` | `Blender_4.5` | `S6_Audit_StressLab` | `1920x1080@64spp` | 27159.7 | 13453.2 | **2.02×** | 13453.2 | **2.02×** | 35.57 | 0.9925 | — | PASS |
| `T1_FullFrame_BitExact` | `UE_5.9_HWRT` | `UE_S2_IndoorGallery` | `1920x1080` | 143.0 | 39.4 | **3.63×** | 36.9 | **3.88×** | 99.99 | 1.0000 | — | PASS |
| `T2_LocalEdit_StrictROI` | `UE_5.9_HWRT` | `UE_S2_IndoorGallery` | `1920x1080` | 137.7 | 68.8 | **2.0×** | 78.7 | **1.75×** | 99.99 | 1.0000 | 62795 | PASS |
| `T2_LocalEdit_StrictROI` | `UE_5.9_HWRT` | `UE_S3_OutdoorSunset` | `1920x1080` | 288.4 | 61.3 | **4.7×** | 40.0 | **7.21×** | 43.35 | 0.9973 | 86724 | PASS |
| `T3_4K_UHD_HWRT_ROI` | `UE_5.9_HWRT` | `UE_S3_OutdoorSunset` | `3840x2160` | 1059.6 | 114.0 | **9.29×** | 53.5 | **19.82×** | 34.60 | 0.9968 | — | PASS |
| `T4_Video_24f_1080p` | `UE_5.9_HWRT` | `UE_S3_OutdoorSunset` | `24x1920x1080` | 5843.5 | 954.0 | **6.13×** | 661.9 | **8.83×** | 49.05 | 0.9987 | — | PASS |
| `T6_16View_Tier0_Atlas` | `UE_5.9_HWRT` | `UE_S3_OutdoorSunset` | `16x480x270` | 866.7 | 450.0 | **1.93×** | 317.5 | **2.73×** | 99.99 | 1.0000 | — | PASS |
| `T9_VLM_4K_FocusCrop` | `UE_5.9_HWRT` | `UE_S3_OutdoorSunset` | `3840x2160->768x1024` | 1059.6 | 69.3 | **15.28×** | 34.2 | **31.02×** | 99.99 | 1.0000 | — | PASS |
| `T2_LocalEdit_StrictROI` | `UE_5.9_HWRT` | `UE_S4_MegaStressCity` | `1920x1080` | 575.0 | 90.9 | **6.33×** | 76.7 | **7.5×** | 99.99 | 1.0000 | 56105 | PASS |
| `T2_LocalEdit_StrictROI` | `UE_5.9_HWRT` | `UE_S5_PhotorealStudio` | `1920x1080` | 371.3 | 84.3 | **4.4×** | 55.2 | **6.73×** | 99.99 | 1.0000 | 149378 | PASS |
