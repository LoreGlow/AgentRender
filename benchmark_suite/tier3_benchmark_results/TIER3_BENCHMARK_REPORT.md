# AgentRender 3-Mode Quality-Stratified Benchmark Report

| Mode | Engine | Scene | Baseline (ms) | AR PNG (ms) | **PNG Speedup** | AR SHM (ms) | **SHM Speedup** | Max Err | Full PSNR / SSIM | Changed-Only PSNR / SSIM / MAE | Verified Gate |
| :--- | :--- | :--- | ---: | ---: | :---: | ---: | :---: | ---: | :---: | :---: | :---: |
| `Mode1_Strict1px` | `Blender_4.5` | Classroom (Cold->Persist Full PNG/SHM) | 22989.4 | 18628.4 | **1.23×** | 19023.3 | **1.21×** | 2.0 | 99.54 dB / 1.0 | — | `Tier2_NearLossless` |
| `Mode2_NearLossless` | `Blender_4.5` | Classroom (Tight BVH ROI PNG/SHM) | 12310.2 | 305.1 | **40.35×** | 249.1 | **49.41×** | 22.0 | 61.15 dB / 0.9999 | 38.28 dB / 0.9975 / 1.171 | `Tier2_NearLossless` |
| `Mode3_FastAI` | `Blender_4.5` | Classroom (Fast AI ROI PNG/SHM) | 12310.2 | 164.0 | **75.06×** | 137.2 | **89.73×** | 153.0 | 40.89 dB / 0.9963 | 26.2 dB / 0.9351 / 8.462 | `Tier3_HighSpeedAI` |
| `Mode1_Strict1px` | `Blender_4.5` | BMW27 (Cold->Persist Full PNG/SHM) | 11303.0 | 8236.5 | **1.37×** | 8270.2 | **1.37×** | 1.0 | 95.5 dB / 1.0 | — | `Tier1_Strict1px` |
| `Mode2_NearLossless` | `Blender_4.5` | BMW27 (Tight BVH ROI PNG/SHM) | 4682.7 | 288.8 | **16.22×** | 271.3 | **17.26×** | 43.0 | 51.47 dB / 0.9995 | 41.57 dB / 0.9973 / 0.682 | `Tier2_NearLossless` |
| `Mode3_FastAI` | `Blender_4.5` | BMW27 (Fast AI ROI PNG/SHM) | 4682.7 | 198.1 | **23.64×** | 188.1 | **24.89×** | 153.0 | 42.39 dB / 0.9939 | 27.59 dB / 0.7966 / 7.514 | `Tier3_HighSpeedAI` |
| `Mode1_Strict1px` | `UE_5.9_HWRT` | UE_S2_IndoorGallery (Full Det-Tier0 PNG/SHM) | 93.5 | 24.8 | **3.77×** | 19.4 | **4.83×** | 1.0 | 64.82 dB / 0.9999 | — | `Tier1_Strict1px` |
| `Mode2_NearLossless` | `UE_5.9_HWRT` | UE_S2_IndoorGallery (ROI Hero_Pedestal PNG/SHM) | 84.0 | 16.0 | **5.26×** | 9.3 | **9.07×** | 89.0 | 48.83 dB / 0.9976 | 37.64 dB / 0.9928 / 0.871 | `Tier2_NearLossless` |
| `Mode3_FastAI` | `UE_5.9_HWRT` | UE_S2_IndoorGallery (FastAI Full Lanczos3 PNG/SHM) | 84.0 | 20.6 | **4.09×** | 12.0 | **7.01×** | 170.0 | 35.21 dB / 0.9751 | — | `Tier3_HighSpeedAI` |
| `Mode3_FastAI` | `UE_5.9_HWRT` | UE_S2_IndoorGallery (FastAI ROI PNG/SHM) | 84.0 | 13.9 | **6.03×** | 8.0 | **10.45×** | 129.0 | 41.43 dB / 0.9927 | 34.74 dB / 0.9834 / 1.31 | `Tier3_HighSpeedAI` |
