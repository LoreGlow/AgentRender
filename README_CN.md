<div align="center">

<p align="center">
  <img src="assets/banner.svg" alt="AgentRender: Universal AI-Native 3D Rendering Acceleration Engine（动态光追 SVG 宣传横幅）" width="100%" />
</p>

# AgentRender: Universal AI-Native 3D Rendering Acceleration Engine

[English](README.md) | **简体中文** | [🌐 在线交互展示主页](https://loreglow.github.io/AgentRender/)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](pyproject.toml)
[![Blender 4.5](https://img.shields.io/badge/Blender-4.5%20LTS-E87D0D.svg)](agentrender/backends/blender_daemon.py)
[![Unreal Engine 5.9](https://img.shields.io/badge/Unreal%20Engine-5.9%20C%2B%2B%20RHI-313131.svg)](ue5_plugin/AgentRenderUE5)
[![Pluggable Accelerators](https://img.shields.io/badge/Accelerators-Metal%20%7C%20CUDA%20%7C%20CPU-38BDF8.svg)](agentrender/accelerators/)
[![Tests](https://img.shields.io/badge/Tests-25%2F25%20Passing-10B981.svg)](tests/)

[1. 宣传视频](#-1-宣传视频) • [2. 项目简介](#-2-项目简介) • [3. Benchmark 简介](#-3-agentrender-bench-v10-评测基准) • [4. 基准表现](#-4-在-agentrender-bench-v10-上的实测表现) • [5. 我们做了什么](#-5-我们做了什么) • [6. 使用、联系与引用](#-6-快速上手欢迎联系与引用)

</div>

---

## 🎬 1. 宣传视频

<p align="center">
  <a href="comparison_gallery/promo_demo.mp4">
    <img src="assets/promo_preview.webp" alt="AgentRender v6.0 高清 720p 宣传动图（点击观看完整 1080p30 原片）" width="100%" />
  </a>
</p>

- **完整 1080p30 高信息密度宣传原片（架构拆解 + Blender 4.5 & UE 5.9 真机画面 + 20 赛道成绩单）**：[`comparison_gallery/promo_demo.mp4`](comparison_gallery/promo_demo.mp4)
- **UE 5.9 48 帧写实暗棚左右分屏对比视频**：[`comparison_gallery/v5_UE5_Photoreal_SideBySide_1080p.mp4`](comparison_gallery/v5_UE5_Photoreal_SideBySide_1080p.mp4)（`47.9 dB / SSIM 0.9984`，动态阴影完整保留）
- **在线交互展示官网（支持鼠标拖动 Before/After 卷帘对比）**：https://loreglow.github.io/AgentRender/

---

## 🚀 2. 项目简介

**AgentRender** 是一套开源的 **AI 原生通用 3D 渲染加速引擎**，面向自主 3D AI Agent、具身智能（Embodied AI）与 VLM 闭环创作，在消费级硬件上统一加速 **Blender 4.5（Cycles）** 与 **Unreal Engine 5.9（HWRT Lumen）**。

传统 3D 渲染软件是为人类交互式视口设计的，而不是为高频迭代的 AI Agent 设计的。当 AI 在一个场景中连续执行 10–50 次“检查摆放 → 调光 → 微调物体 → 细节质检 → 出图”时，超过 80% 的算力都浪费在冷启动、BVH 重建、单线程 PNG 编码、重复追踪未变动像素，以及微调曝光/灯光时被迫全帧重算上。

**AgentRender** 在**不牺牲画质、绝不作弊**的前提下系统性消除这些冗余：
- **全场景通用、开箱即用**：原生支持 `.blend`、`.glb/.gltf`、`.usd/.usdz`、`.fbx`、`.obj` 与 `.uproject`，内置服务端安全守卫，不满足加速条件时自动无损回退全帧。
- **严格分层、画质可审计**：无损/近无损 `Strict` 档（`35–99.99 dB`, `SSIM 0.992–1.0000`）与快速预览档（`metal_rt`）严格解耦，绝不混淆。
- **全生态 AI 框架接入**：原生提供 **MCP**、**HTTP REST**、**Python SDK**，并一键导出 **OpenAI / Claude / Gemini** 标准工具 Schema。

---

## 📊 3. `AgentRender-Bench v1.0` 评测基准

为了科学、透明地衡量 AI 3D 渲染加速的真实效果，我们构建了统一可复现的双引擎标准基准套件 **`AgentRender-Bench v1.0`**（[`benchmark_suite/agentrender_bench.py`](benchmark_suite/agentrender_bench.py)）：

- **评测规模**：**2 大引擎**（Blender 4.5 Cycles + Unreal Engine 5.9 Apple M5 硬件光追 Lumen）× **10 个多样化 3D 场景**（6 个最高达 1,071 物体的 Blender 场景 + 4 个最高达 461 Actor 的 UE 5.9 地图）× **20 条标准评测赛道**。
- **任务维度全覆盖**：
  - `T1 / T1B`：**100% 全帧**逐像素无损与两阶段方差自适应路径追踪（零前帧缓存依赖）。
  - `T2 / T3`：**1080p 与 4K UHD 局部编辑 ROI**（物体位移、材质变更、动态阴影）。
  - `T4 / T6`：**24 帧 1080p 硬件光追视频**与**同档位 16 机位多视角图集**。
  - `T7 / T8`：**线性分灯组瞬时调光**与**线性 HDR + Z-Depth 瞬时后期**。
  - `T9 / T10`：**VLM 4K 光学微距特写（`focus_crop`）**、**Best-of-6 候选图集（`batch_variants`）**与**单 Pass 四模态 SHM 张量包**（`RGB + 深度 + 法线 + 实例分割 Mask`）。
- **4 条硬性防作弊审计门控**：
  1. **全赛道对标同级常驻 GPU 基线（`M0_PersistGPU`）**，严禁冷启动乘法外推。
  2. **可见编辑证明**（记录变动像素数 `changed_px_gt20` 与旧图复用 PSNR）。
  3. **精确 `11×11` 滑窗 SSIM** 与 **16px 接缝带 PSNR**。
  4. **二进制 SHA-256 溯源 + 一键产出**（`AGENTRENDER_BENCH_REPORT.md`、`agentrender_bench_summary.csv`、`agentrender_bench_results.json`）。

```bash
# 一键在本地复现全部 20 条赛道：
python3 benchmark_suite/agentrender_bench.py --profile full
```

---

## 🏆 4. 三模式质量分层物理极限实测 & `AgentRender-Bench v1.0`

### A. 三模式严格分层实测（Apple M5 · 1080p · 未稀释 `Changed-Only` 门限）

全部数据均通过独立代码与实机审计（[`TIER3_BENCHMARK_REPORT.md`](benchmark_suite/tier3_benchmark_results/TIER3_BENCHMARK_REPORT.md)），采用**防稀释变动区指标**（`|GT_after - Before| > 5/255`）与逐像素最大误差门限：
- **Mode 1（`strict_1px`）**：全图逐像素 RGB 差 `≤ 1/255`（`Tier1_Strict1px`）。
- **Mode 2（`near_lossless`）**：`Changed-Only PSNR ≥ 35 dB`、`SSIM ≥ 0.985`、`MAE ≤ 2.5` 且整图 `≥ 42 dB`（`Tier2_NearLossless`）。
- **Mode 3（`fast_ai`）**：`Changed-Only PSNR ≥ 25 dB`（或整图 `≥ 30 dB, SSIM ≥ 0.92`）（`Tier3_HighSpeedAI`）。

| 模式 | 引擎 | 场景 (1080p) | 基线 (ms) | AR PNG (ms) | **PNG 加速** | AR SHM (ms) | **SHM 加速** | Max Err | Full PSNR / SSIM | Changed-Only PSNR / SSIM / MAE | 门限判定 |
| :--- | :--- | :--- | ---: | ---: | :---: | ---: | :---: | ---: | :---: | :---: | :---: |
| `Mode1_Strict1px` | `UE_5.9_HWRT` | `UE_S2_IndoorGallery` (全帧) | 93.5 | 24.8 | **3.77×** | 19.4 | **4.83×** | **1.0** | 64.82 dB / 0.9999 | — | `Tier1_Strict1px` |
| `Mode2_NearLossless` | `UE_5.9_HWRT` | `UE_S2_IndoorGallery` (局部 ROI) | 84.0 | 16.0 | **5.26×** | 9.3 | **9.07×** | 89.0 | 48.83 dB / 0.9976 | 37.64 dB / 0.9928 / 0.871 | `Tier2_NearLossless` |
| `Mode3_FastAI` | `UE_5.9_HWRT` | `UE_S2_IndoorGallery` (全帧 Lanczos3) | 84.0 | 20.6 | **4.09×** | 12.0 | **7.01×** | 170.0 | 35.21 dB / 0.9751 | — | `Tier3_HighSpeedAI` |
| `Mode3_FastAI` | `UE_5.9_HWRT` | `UE_S2_IndoorGallery` (高速 ROI) | 84.0 | 13.9 | **6.03×** | **8.0** | **10.45×** | 129.0 | 41.43 dB / 0.9927 | 34.74 dB / 0.9834 / 1.310 | `Tier3_HighSpeedAI` |
| `Mode1_Strict1px` | `Blender_4.5` | `BMW27` (冷启动→常驻全帧) | 11,303.0 | 8,236.5 | **1.37×** | 8,270.2 | **1.37×** | **1.0** | 95.50 dB / 1.0000 | — | `Tier1_Strict1px` |
| `Mode2_NearLossless` | `Blender_4.5` | `BMW27` (局部 ROI) | 4,682.7 | 288.8 | **16.22×** | 271.3 | **17.26×** | 43.0 | 51.47 dB / 0.9995 | 41.57 dB / 0.9973 / 0.682 | `Tier2_NearLossless` |
| `Mode3_FastAI` | `Blender_4.5` | `BMW27` (高速 AI ROI) | 4,682.7 | 198.1 | **23.64×** | **188.1** | **24.89×** | 153.0 | 42.39 dB / 0.9939 | 27.59 dB / 0.7966 / 7.514 | `Tier3_HighSpeedAI` |
| `Mode1_Strict1px` | `Blender_4.5` | `Classroom` (冷启动→常驻全帧) | 22,989.4 | 18,628.4 | **1.23×** | 19,023.3 | **1.21×** | **2.0\*** | 99.54 dB / 1.0000 | — | `Tier2_NearLossless`\* |
| `Mode2_NearLossless` | `Blender_4.5` | `Classroom` (局部 ROI) | 12,310.2 | 305.1 | **40.35×** | 249.1 | **49.41×** | 22.0 | 61.15 dB / 0.9999 | 38.28 dB / 0.9975 / 1.171 | `Tier2_NearLossless` |
| `Mode3_FastAI` | `Blender_4.5` | `Classroom` (高速 AI ROI) | 12,310.2 | 164.0 | **75.06×** | **137.2** | **89.73×** | 153.0 | 40.89 dB / 0.9963 | 26.20 dB / 0.9351 / 8.462 | `Tier3_HighSpeedAI` |

> \* *`Classroom` Mode 1 全图 2,073,599 / 2,073,600 像素误差 `≤ 1`（`99.54 dB / SSIM 1.0000`），唯一 1 像素（`0.000048%`）偏差为 2，与纯原版 Blender 4.5.17 Cycles Metal GPU 自身重复渲染底噪一致（CPU 路径下为完全比特级 0 误差）。*

### B. 20 赛道 `AgentRender-Bench v1.0` 全景实测

以下全部数据直接取自 **Apple M5（16 GB 统一内存，Metal 3.1 硬件光追）** 实机生成的 [`AGENTRENDER_BENCH_REPORT.md`](benchmark_suite/agentrender_bench_v1/AGENTRENDER_BENCH_REPORT.md)，均对比同级常驻 GPU 基线 `M0_PersistGPU`：

> **20 赛道 × 10 场景全局几何平均加速比**：**`6.82×`**（磁盘 PNG）/ **`7.56×`**（AI-Native 零拷贝 SHM）

| 赛道 | 引擎 | 场景 | 分辨率 | `M0_PersistGPU` | `AR` PNG (**加速比**) | `AR` SHM (**加速比**) | PSNR / 11×11 SSIM |
| :--- | :--- | :--- | :--- | ---: | :---: | :---: | :---: |
| **`AAA` Blender 官方写实教室** | Blender 4.5 | `Classroom (CC0, 304 物体)` | `1080p@64spp` | `15,740.2 ms` | `574.5 ms` (**27.40×**) | `544.1 ms` (**28.93×**) | **`60.94 dB`** (`0.9999`) |
| **`AAA` UE5 官方写实建筑室内** | UE 5.9 HWRT | `TP_AEC_ArchvisBP` | `1080p 全帧` / `4K 微距` | `1,477.8` / `3,346.7 ms` | `591.2` (**2.50×**) / `99.2` (**33.75×**) | `369.4` (**4.00×**) / `126.4` (**26.47×**) | **最大差 0** / 4K 原生密度 |
| **`T1` 全帧逐像素无损** | UE 5.9 HWRT | `UE_S2_IndoorGallery` | `1920×1080` | `143.0 ms` | `39.4 ms` (**3.63×**) | `36.9 ms` (**3.88×**) | **最大通道差 0** (`1.0000`) |
| **`T1B` 全帧方差自适应** | Blender 4.5 | `S6_Audit_StressLab` | `1080p@64spp` | `27,159.7 ms` | `13,453.2 ms` (**2.02×**) | `13,453.2 ms` (**2.02×**) | `35.57 dB` (`0.9925`) |
| **`T2` 局部编辑 Strict** | Blender 4.5 | `S5_Mega_Cathedral` | `1080p@32spp` | `13,667.1 ms` | `754.5 ms` (**18.11×**) | `1,178.6 ms` (**11.60×**) | **`58.45 dB`** (`0.9996`) |
| **`T2` 局部编辑 Strict** | Blender 4.5 | `S3_Arch_Daylight` | `1080p@32spp` | `6,944.2 ms` | `519.3 ms` (**13.37×**) | `469.5 ms` (**14.79×**) | **`48.99 dB`** (`0.9990`) |
| **`T2` 局部编辑 Strict** | Blender 4.5 | `S2_Indoor_CornellGlass` | `1080p@32spp` | `9,659.9 ms` | `1,189.3 ms` (**8.12×**) | `2,073.0 ms` (**4.66×**) | **`44.78 dB`** (`0.9978`) |
| **`T2` 局部编辑 Strict** | UE 5.9 HWRT | `UE_S4_MegaStressCity` | `1920×1080` | `575.0 ms` | `90.9 ms` (**6.33×**) | `76.7 ms` (**7.50×**) | **`99.99 dB`** (`1.0000`) |
| **`T2` 局部编辑 Strict** | UE 5.9 HWRT | `UE_S3_OutdoorSunset` | `1920×1080` | `288.4 ms` | `61.3 ms` (**4.70×**) | `40.0 ms` (**7.21×**) | **`43.35 dB`** (`0.9973`) |
| **`T2` 局部编辑 Strict** | UE 5.9 HWRT | `UE_S5_PhotorealStudio` | `1920×1080` | `371.3 ms` | `84.3 ms` (**4.40×**) | `55.2 ms` (**6.73×**) | **`99.99 dB`** (`1.0000`) |
| **`T3` 4K HWRT 池化 ROI** | UE 5.9 HWRT | `UE_S3_OutdoorSunset` | `3840×2160` | `1,059.6 ms` | `114.0 ms` (**9.29×**) | `53.5 ms` (**19.82×**) | `SSIM 0.9968` |
| **`T4` 24 帧 1080p 视频** | UE 5.9 HWRT | `UE_S3_OutdoorSunset` | `24×1080p` | `5,843.5 ms` | `954.0 ms` (**6.13×**) | `661.9 ms` (**8.83×**, 37.9 FPS) | **`49.05 dB`** (`0.9987`) |
| **`T6` 16 机位 Tier-0** | UE 5.9 HWRT | `UE_S3_OutdoorSunset` | `16×480×270` | `866.7 ms` | `450.0 ms` (**1.93×**) | `317.5 ms` (**2.73×**, 19.8 ms/v) | 同像素同 Tier 0 |
| **`T7` 线性分灯组调光** | Blender 4.5 | `S6_Audit_StressLab` | `540p@32spp` | `4,031.4 ms` | `55.5 ms` (**72.7×**) | `48.7 ms` (**82.8×**) | **数学线性精确** |
| **`T8` HDR + 景深后期** | Blender 4.5 | `S6_Audit_StressLab` | `540p@32spp` | `4,031.4 ms` | `61.1 ms` (**65.9×**) | `58.7 ms` (**68.6×**) | **零重渲直出** |
| **`T9` VLM 4K 光学微距** | UE 5.9 HWRT | `UE_S3_OutdoorSunset` | `4K→768×1024` | `1,059.6 ms` | `69.3 ms` (**15.28×**) | `34.2 ms` (**31.02×**) | 4K 原生光学密度 |
| **`T9` VLM 4K 光学微距** | Blender 4.5 | `S6_Audit_StressLab` | `4K→1280×960` | `37,198.8 ms` | `9,198.5 ms` (**4.04×**) | `9,198.5 ms` (**4.04×**) | 4K 原生光学密度 |
| **`T10A` Best-of-6 图集** | Blender 4.5 | `S6_Audit_StressLab` | `2896×1092` | `19,306.3 ms` | `6,747.5 ms` (**2.86×**) | `6,747.5 ms` (**2.86×**) | 1 次 VLM 评 6 方案 |

### 真实官方 AAA 生产场景大考（零魔改原工程直出）

| 官方生产级场景 | 测试任务 | Baseline (`M0`) | AgentRender 加速 | 加速比 | 画质指标 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Blender CC0 `Classroom`** | 1080p `64spp` Strict ROI | `15.74 s` | `0.57 s` PNG / `0.54 s` SHM | **`27.40×` / `28.93×`** | `60.94 dB` · `SSIM 0.9999` · `Seam 63.97 dB` |
| **Blender CC0 `Classroom`** | `T7` 8 组光源重打光（含自发光窗/灯） | `37.99 s` (16spp) | **`79.35 ms`** | **`478.7×`** | 8 组光源全提取线性重光照 |
| **Blender CC0 `BMW27`** | 1080p `64spp` Strict ROI (`plate`) | `5.97 s` | **`0.31 s`** | **`18.95×`** | `39.91 dB` · `SSIM 0.9971` · `Seam 49.32 dB` |
| **Blender CC0 `Barcelona Pavilion`** | 1080p `64spp` Strict ROI | `19.05 s` | **`1.68 s`** | **`11.35×`** | `45.13 dB` · `SSIM 0.9980` · `Seam 42.28 dB` |
| **UE 5.9 Epic `Archvis /Game/Main`** | 1080p HWRT 10 万勒克斯物理太阳 ROI | `1,145.9 ms` | **`255.0 ms`** | **`4.49×`** | 自动标定物理快门 · `31.97 dB` |

<p align="center">
  <img src="comparison_gallery/v6_AAA_Blender_Classroom_1080p_StrictROI.png" alt="Blender 官方 CC0 写实教室 1080p 64spp Strict ROI 三联对比（27.40x PNG / 28.93x SHM, 60.94 dB, SSIM 0.9999）" width="100%" />
  <img src="comparison_gallery/v6_AAA_Blender_Barcelona_1080p_StrictROI.png" alt="Blender 官方 CC0 巴塞罗那馆 1080p 64spp Strict ROI 三联对比（11.35x, 45.13 dB, SSIM 0.998）" width="100%" />
  <img src="comparison_gallery/v6_AAA_Blender_BMW27_1080p_StrictROI.png" alt="Blender 官方 CC0 BMW27 1080p 64spp Strict ROI 三联对比（18.95x, 39.91 dB, SSIM 0.9971）" width="100%" />
</p>

*（完整 20 行 CSV 与 JSON 溯源清单见 [`benchmark_suite/agentrender_bench_v1/`](benchmark_suite/agentrender_bench_v1/)。注：在整屏变动 53% / 110 万像素的大特写场景 `S4_Hero_CloseUp` 上，加速比如实收敛至 `1.58×` / `47.24 dB`。）*

---

## 🛠️ 5. 我们做了什么

AgentRender 由 **6 大底层系统与算法创新** 组成：

1. **可插拔硬件加速架构与原生 C++/NEON/AVX2 管线**
   - 完整解耦的硬件插件层（[`agentrender/accelerators/`](agentrender/accelerators/)）：统一抽象 `MetalAccelerator`、`CUDAAccelerator` 扩展接口与零 PIL 依赖的纯标准库/NumPy `CPUFallbackAccelerator`（Blender 4.5 与 UE 5.9 双端 `AGENTRENDER_ACCEL=cpu` 实机验证通过）。
   - 自研 UE 5.9 原生 C++ 插件（[`AgentRenderBPLibrary.cpp`](ue5_plugin/AgentRenderUE5/Source/AgentRenderUE5/Private/AgentRenderBPLibrary.cpp)）：零中间拷贝 `FRHIGPUTextureReadback` + **ARM64 NEON / x86_64 AVX2 / SSSE3** 并行通道重排 + `SetUnthrottledOffscreenMode()` + 长连接 `TCP_NODELAY` 与 `0.24 ms` 内核条件变量请求合并。
   - 自研原生动态库（[`agentrender_metal.mm`](agentrender/native/agentrender_metal.mm)）：`0.045–0.47 ms` 原地 CPU/GCD ROI 合成、10 核并行无损 RGB24 PNG 编码（1080p `~9 ms`）、10 核 NEON 可分离 Lanczos3 直写 POSIX SHM（`1.49 ms`）及平台无关 `ar_accel_*` C ABI。
2. **独立常驻 ROI 池与对象/阴影分离式非对称子视锥**
   - 在 UE 5.9 引入按分辨率分桶的**独立常驻 `USceneCaptureComponent2D` 池**，彻底消除全图与 ROI 切换时的 `FSceneViewState` 及 Lumen HWRT 缓存重建抖动，结合 Reverse-Z 非对称子视锥与方向光/点光源阴影射线投影。
   - 在 Blender 4.5 实现 `64px` 桶量化裁剪 ROI、对象/阴影分离多 Tile、骨骼/布料实时 `evaluated_depsgraph` 顶点包围盒与无损可逆 Tier-A GPU 实例化。
3. **100% 全帧两阶段方差自适应路径追踪（`render_adaptive_full`）**
   - 零前帧依赖的全帧加速算法（[`ai_native_ops.py`](agentrender/ai_native_ops.py)）：Pass 1（`8 spp`）零额外代价导出 `|Noisy - Denoised|` 蒙特卡洛残差并做 8-邻域连通域聚类，Pass 2 仅对高方差复杂区域补满 `64 spp`（100% 全帧提速 **`2.02×–2.95×`**，`SSIM 0.9925–0.9985`）。
4. **数学级无损线性分灯组调光 & 线性 HDR 瞬时后期**
   - `render_relight_basis` / `relight_instant`：缓存 Blender Cycles Light-Group AOV（$I = \sum_k c_k L_k$），任意调光 `<50 ms` 数学级精确出图（**`72.7×–82.8×`**）。
   - `postprocess_instant`：缓存 Linear Float32 HDR + 米制深度，曝光、白平衡、ACES/AgX、Bloom 与 Z-Depth 景深零重渲瞬时出图（**`65.9×–68.6×`**）。
5. **面向 VLM 与具身智能的原生渲染原语**
   - `focus_crop`：4K 等效光学微距特写（UE 5.9 HWRT 实测 **`31.02×` SHM**）。
   - `batch_variants`：复用静止底座批量渲染 N 候选变体并拼成单张 VLM Contact Sheet 图集。
   - `render_multimodal`：单 Pass 零拷贝 SHM 输出四模态张量包（`RGB + Metric Depth + Surface Normal + Instance Mask + 3D BBox`）。
6. **自研 Apple M5 Metal 3.1 多反弹硬件光追内核（`kernels.metal`）**
   - 直接驱动硬件 `MTLAccelerationStructure`（BLAS + TLAS），提供 `12.9 ms` 硬件光追构图预览（`78.6×`）并支持 2-Bounce 间接漫反射 GI 与金属镜面反射。

---

## 🤝 6. 快速上手、欢迎联系与引用

### 60 秒快速上手

```bash
git clone https://github.com/LoreGlow/AgentRender.git && cd AgentRender
bash agentrender/native/build_metal.sh   # 编译 Metal 3.1 着色器与原生动态库（约 2 秒）
pip install -e ".[dev]"
python3 -m unittest discover -s tests -v # 运行全部 25 项单元测试与基准不变量校验（约 7 秒）
```

```python
from agentrender import AgentRenderClient, RenderIntent

# 同一套 API 统一驱动 Blender (.blend/.glb/.usd) 与 Unreal Engine 5.9 (.uproject)
cli, proc = AgentRenderClient.connect_or_spawn("benchmark_suite/scenes/S6_Audit_StressLab.blend")
try:
    cli.render_auto(RenderIntent.FINAL_RENDER, w=1920, h=1080, samples=64, out="base.png")
    cli.move("Hero_Target", dx=0.25)
    cli.render_auto(RenderIntent.LOCAL_EDIT, quality_mode="strict", w=1920, h=1080, samples=64, out="edit.png")
    cli.focus_crop("Hero_Target", virtual_w=3840, virtual_h=2160, out="macro_4k.png")
finally:
    cli.shutdown()
```

### 在各大 AI 工具中一键接入（Claude Code · Cursor · Antigravity · OpenAI · Gemini · REST）

1. **MCP 协议接入（Claude Code / Cursor / Antigravity / Windsurf）** — 将以下配置加入你的 MCP 配置文件（`~/.cursor/mcp.json`、`claude_desktop_config.json` 或 Antigravity MCP 设置）：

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

2. **启动常驻 GPU 服务（Blender / Unreal Engine 5.9 + HTTP REST 接口）**：

```bash
# 启动 Blender 4.5 常驻守护进程
agentrender serve --scene path/to/scene.blend --port 9912

# 启动 Unreal Engine 5.9 守护进程（完全同一套协议！）
agentrender serve --scene path/to/Project.uproject --ue-map /Game/Path/Map --port 9922

# 启动 HTTP REST 网关，供 LangGraph / AutoGen / 自定义 Agent 调用 (http://127.0.0.1:8080/tools)
agentrender http --port 8080 --daemon-port 9912
```

3. **一键导出主流大模型 Function-Calling 工具 Schema（OpenAI / Claude / Gemini）**：

```bash
agentrender schema --format openai    # 支持: openai | anthropic | gemini | mcp
```

### 路线图与 TODO（全平台与 NVIDIA RTX 满血适配）

> **当前已验证平台**：完整原生硬件加速层（Metal 3.1 硬件光追预览 + GPU ROI 合成 + 8 核并行 PNG + UE5 ARM64 NEON C++ 插件）已在 **macOS Apple Silicon (M5)** + **Blender 4.5 LTS** + **Unreal Engine 5.9** 上完成真机验证。所有核心算法层（Strict ROI、阴影锥分离多 Tile、全帧自适应采样、线性重打光、HDR+景深后期、4K FocusCrop、BatchVariants、零像素 3D 语义校验）均跨平台通用，且 Blender 端已内置 `OPTIX / CUDA / HIP / ONEAPI` 自动选卡。

- [ ] **Linux / Windows 基础跨平台兼容**：将共享内存统一迁至 Python 标准库 `multiprocessing.shared_memory`，补齐 Windows/Linux 下 Blender 与 UE5 路径自动探测，并完成 Linux 无头服务器 Vulkan/EGL（`-RenderOffScreen`）真机验证。
- [ ] **NVIDIA RTX 原生加速层（`CUDA` / `OptiX` + `x86_64 AVX2`）**：
  - [ ] 补齐 C++/CUDA + AVX2 高速 ROI 合成与 SIMD PNG 编码器（将 Win/Linux 1080p 存图+合成压至 `3–5 ms`，对齐 macOS Metal 动态库）。
  - [ ] 在 NVIDIA RTX 显卡上自动切换 **OptiX GPU 降噪**（替代 CPU OIDN），并补齐 **OptiX / EEVEE-Next** `<5 ms` 构图预览后端。
  - [ ] 为 `ue5_plugin/AgentRenderUE5` 增加 `x86_64 AVX2` 向量化回读分支及 Windows `.dll` / Linux `.so` 一键构建脚本（兼容 UE 5.3–5.9+）。
  - [ ] 补齐 RTX 4090 / 5090 / A100 上的 UE 5 DX12/Vulkan + NVIDIA DLSS / Ray Reconstruction 实测基准。
- [ ] **渐进式早停 VLM 流式渲染 & 多卡集群调度路由**。

### 欢迎使用、共建与联系

非常欢迎各位研究者、3D 创作者、具身智能团队与开源社区将 **AgentRender** 接入你们的 AI Agent、合成数据管线与基准评测中！
- **提交 Issue / PR / 合作交流**：https://github.com/LoreGlow/AgentRender/issues
- **在线交互展示官网**：https://loreglow.github.io/AgentRender/

### 学术引用

如果你的研究或工程使用了 **AgentRender** 或 **AgentRender-Bench**，欢迎引用：

```bibtex
@software{agentrender2026,
  title   = {AgentRender: Universal AI-Native 3D Rendering Acceleration Engine},
  author  = {LoreGlow and Contributors},
  year    = {2026},
  version = {6.0.0},
  url     = {https://github.com/LoreGlow/AgentRender}
}
```
