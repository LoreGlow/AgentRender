<div align="center">

<p align="center">
  <img src="assets/agentrender_banner.png" alt="AgentRender: Universal AI-Native 3D Rendering Acceleration Engine" width="100%" />
</p>

# AgentRender: Universal AI-Native 3D Rendering Acceleration Engine

[English](README.md) | **简体中文** | [🌐 在线交互展示主页](https://loreglow.github.io/AgentRender/)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB.svg)](pyproject.toml)
[![Blender 4.x](https://img.shields.io/badge/Blender-4.5%20LTS-E87D0D.svg)](agentrender/backends/blender_daemon.py)
[![Unreal Engine 5.9](https://img.shields.io/badge/Unreal%20Engine-5.9%20C%2B%2B%20RHI-313131.svg)](ue5_plugin/AgentRenderUE5)
[![Apple Metal 3.1 RT](https://img.shields.io/badge/Apple%20Silicon-Metal%203.1%20HW%20RT-000000.svg)](agentrender/native/kernels.metal)
[![Protocols](https://img.shields.io/badge/Protocols-MCP%20%7C%20REST%20%7C%20OpenAI%20%7C%20Claude%20%7C%20Gemini-10B981.svg)](agentrender/harnesses.py)

*面向自主 AI Agent 的通用双引擎 3D 渲染加速框架（**Blender 4.5 + Unreal Engine 5.9 + Apple Metal 3.1**）— 消费级显卡即可获得 **`12.9 ms`** 原生 Metal 硬件光追构图预览（`78.6×`）、**`3.4× – 21.7×`** Blender 1080p 满预算局部编辑提速（`0.81s` / `61.3 dB`），以及经独立复审验证的 UE 5.9 同档位无损全帧 **`2.28×–2.34×`**（最大通道差 `0`）、16 机位多视角 **`4.17×`**、1080p 视频 **`3.53×–6.08×`**，与 **Apple M5 硬件光追 Lumen 独立常驻子视锥池（1080p SHM `10.82×` / `46.06 dB`，4K UHD SHM `13.24×–20.76×` / `SSIM 0.9959`）**。*

[60 秒快速上手](#-60-秒快速上手) • [视觉对比与残差图](#-视觉保真度对比含-6-残差热力图) • [权威基准评测](#-严谨基准评测apple-m5--16-gb) • [AI 框架接入](#-ai-agent-框架接入) • [适用边界与路线图](#-适用范围诚实边界与路线图) • [学术引用](#-学术引用)

</div>

---

## 宣传视频与视觉保真度对比

<p align="center">
  <a href="comparison_gallery/promo_demo.mp4">
    <img src="assets/promo_preview.webp" alt="AgentRender v5.2 双引擎宣传动图（自动循环播放，点击观看 1080p30 原片）" width="100%" />
  </a>
</p>

> **点击播放 22 秒 1080p30 双引擎宣传视频**：[`comparison_gallery/promo_demo.mp4`](comparison_gallery/promo_demo.mp4)（`6.72 MB`，100% 真实 Blender 4.5 + Unreal Engine 5.9 实机渲染帧与实测计时）  
> **点击播放 UE 5.9 48 帧写实暗棚左右分屏视频**：[`comparison_gallery/v5_UE5_Photoreal_SideBySide_1080p.mp4`](comparison_gallery/v5_UE5_Photoreal_SideBySide_1080p.mp4)（`5.21× vs Persist`，`47.9 dB / SSIM 0.9984`，全部点光源动态阴影完整同步）

**1,071 物体哥特教堂森林（`S5_Mega_CathedralForest`，1080p @ 64 spp，单向正向编辑）：**
匹配基线 `M0_PersistGPU`：**17.52s**（冷启动 `M0_Cold`：22.81s）→ `AgentRender-Strict`（100% 原生分辨率、64 spp、12 次反弹）：**0.81s（vs 持久 GPU `21.68×` / vs 冷启动 `28.22×`）** — 整图 **61.30 dB**、16px 接缝带 **56.14 dB**、11×11 滑窗 SSIM **0.9998**。

![S5 哥特教堂 1080p Strict ROI 三联对比](comparison_gallery/v4_compare_2_S5_MegaCathedral_1080p_StrictROI.png)

**极限压力实验室（`S6_Audit_StressLab` — 镀铬镜面 + 折射玻璃球 + 6 根细铜线 + 体积雾 + Glare 辉光，1080p @ 64 spp）：**
`M0_PersistGPU`：**18.95s** → `AgentRender-Strict`：**5.60s（`3.38×`）** — 框内 **47.49 dB**、16px 接缝带 **52.15 dB**、SSIM **0.9963** *（右图左侧镜面中可见 0.15% 的框外反射残差，在执行全帧 `FINAL_RENDER` 时自动更新至 **68.79 dB / SSIM 1.0000**）*。

![S6 压力实验室 1080p Strict ROI 三联对比](comparison_gallery/v4_compare_1_StressLab_1080p_StrictROI.png)

---

## 为什么需要 AgentRender？

传统离线 3D 渲染器（Blender Cycles、Unreal Engine 等）是为人类交互式视口设计的，而不是为高频迭代的自主 AI Agent 设计的。当 AI Agent 在一个场景里连续执行 10+ 次“检查摆放 → 调整构图 → 微调物体 → 复核出图”时，传统管线超过 80% 的 GPU 算力都浪费在：
- 进程冷启动与切换引擎导致的 GPU BVH 频繁驱逐；
- 用全画幅蒙特卡洛路径追踪去回答简单的 3D 贴地/遮挡或构图问题；
- 局部编辑时 ROI 像素尺寸抖动与重复 RNA 写入触发 Cycles/OIDN 每步 `~270 ms` 缓冲重分配；
- 单线程 `libpng` 编码阻塞（1080p 单帧 `60–110 ms`）。

**AgentRender** 提供了一套 **4 层 AI 原生渲染运行时**，并将质量层级严格拆分为**三个清晰、可审计的档位**（绝不混淆近似预览与满预算终稿）：

| 层级 | 模式 | 核心机制 | 实测延迟（Apple M5） |
| :--- | :--- | :--- | :--- |
| **第一层：零像素语义验证** | `SPATIAL_VERIFY` | 3D BVH 射线遮挡检测、向下接触间隙射线、AABB 碰撞与视锥角点可见率 | **`< 0.6 ms`** |
| **第二层：原生硬件光追预览** | `mode="metal_rt"` | 自研 Metal 3.1 `MTLAccelerationStructure`（BLAS + TLAS）真实硬件阴影 + 双射线 AO + GGX PBR | **`12.9 ms`** *(540p)* / **`12.2 ms`** *(1080p)* |
| **第三层 A：满预算 `Strict`** *(默认)* | `quality_mode="strict"` | **100% 原生分辨率、100% 原样本数、12 次反弹** + 可逆 Tier-A GPU 实例化 + 64px 分桶滑窗 ROI + 8 核并行 Straight-RGBA PNG | **`188 ms`** *(540p ROI)* / **`0.81s–5.60s`** *(1080p ROI)* |
| **第三层 B：有界近似 `Fast`** | `quality_mode="fast"` | 显式快速近似档：方差等价采样 + Nyquist 缩放 + Metal 6×6 Lanczos3+CAS + 双关键帧滑窗视频融合 | **`139 ms`** *(540p ROI)* / **`0.66s–3.32s`** *(1080p ROI)* |

---

## 系统架构

```text
AI Agent / Harness (Claude Code · Cursor · Antigravity · OpenAI · Anthropic · Gemini · HTTP REST)
  │  12 个统一 3D 工具 (inspect_scene, load_scene, verify_spatial, transform_object,
  │  set_material [OBJECT 槽位写时复制], set_camera, set_light, render_auto, render_hd_still, render_video)
  ▼
AgenticTierRouter + 服务端权威缓存校验器 (分辨率 / 帧号 / 采样数 / 相机 / 全局灯光 / 世界着色器)
  ├─ Layer 0：原生 C++17 / ObjC++ + Apple Metal 3.1 库 (`libagentrender_metal.dylib`)
  │    ├─ Kernel 1 `feathered_roi_composite`  ：Straight-RGBA C1 余弦羽化 + 4×4 谐波辉光溢出补偿
  │    ├─ Kernel 2 `hybrid_3d_temporal_fusion`：无空洞反向 3D 深度重投影 + 3×3 SVGF 方差钳制
  │    ├─ Kernel 3 `lanczos3_cas_upsample`    ：6×6 二维 Lanczos-3 Sinc 重建 + 局部极值防振铃 + 微锐化
  │    ├─ Kernel 4 `metal_rt_direct_preview`  ：硬件 BLAS+TLAS 光追阴影 + 双射线 AO + Cook-Torrance GGX
  │    └─ 8 核 GCD 并行 `Z_SYNC_FLUSH` 无损 Straight-RGBA PNG 编解码器（1080p 仅 4.4 ms，原子落盘）
  ├─ Layer 1：无损可逆 Tier-A GPU 硬件实例化（编辑任意物体时 `< 1.5 ms` 自动解虚拟化，零删除）
  ├─ Layer 2：零像素 3D 射线空间接地与遮挡验证门控（`< 0.6 ms`）
  ├─ Layer 3：64px 分桶量化滑窗裁剪 ROI（消除 Cycles/OIDN 每步 270 ms 缓冲重建开销）
  └─ Layer 4：持久化 Metal GPU Cycles 会话 + 零 RNA 脏写守卫 + Straight-RGBA 全链路透传
```

---

## 60 秒快速上手

> **环境要求**：Blender 4.x（已在 Blender 4.5.17 LTS 实测通过）与 Python 3.9+。Apple Silicon macOS 自动编译启用 Metal 3.1 原生加速；Linux/Windows 自动无感回退至纯 NumPy 后端。

```bash
# 1. 编译确定性 @rpath Apple Metal 3.1 着色器与 C++/ObjC++ 动态库（约 2 秒）
bash agentrender/native/build_metal.sh

# 2. 安装包与命令行工具
pip install -e ".[dev]"

# 3. 运行全部 10 项单元测试与实时守护进程 P0 回归测试（约 5 秒）
python3 -m unittest discover -s tests -v
```

### Python SDK（原生支持 `.blend`、`.glb/.gltf`、`.usd/.usdz`、`.fbx`、`.obj`、`.ply`、`.stl`）

```python
from agentrender import AgentRenderClient, RenderIntent

# 自动拉起常驻 GPU 守护进程；若无相机/灯光则自动按 3D 包围盒构图并补光
cli, proc = AgentRenderClient.connect_or_spawn("blind_eval_zero_context/unseen_shrine_raw.glb")
try:
    # 1. <0.6 ms 零像素 3D 射线接地与遮挡校验
    print(cli.verify_spatial("RelicCore"))

    # 2. ~12 ms Apple M5 原生硬件光追构图预览
    cli.render_auto(RenderIntent.FRAMING_CHECK, preview_backend="metal_rt", w=960, h=540, out="preview.png")

    # 3. 满预算 Strict 基准终稿（100% 原生分辨率、原样本数）
    cli.render_auto(RenderIntent.FINAL_RENDER, w=1920, h=1080, samples=64, out="base.png")

    # 4. 单向局部编辑 -> 64px 分桶量化 Strict Dirty-ROI（1080p 仅 ~0.8s–1.4s）
    cli.move("RelicCore", dx=0.10, dz=0.05)
    cli.render_auto(RenderIntent.LOCAL_EDIT, w=1920, h=1080, samples=64, out="edited.png")
finally:
    cli.shutdown()
    if proc: proc.wait()
```

---

## AI Agent 框架接入

一键生成任意主流 AI Harness 的配置或工具 Schema：

```bash
# MCP stdio 服务器（Claude Code、Cursor、Antigravity、Windsurf、Cline、Gemini CLI）
agentrender harness-config --target claude-code

# Function Calling 工具定义（OpenAI、Anthropic Claude、Google Gemini）
agentrender harness-config --target openai

# 启动常驻 GPU 守护进程 + 单用户共享工作区 HTTP REST 服务
agentrender serve --scene path/to/scene.glb --port 9912
agentrender api --port 8090 --daemon-port 9912
```

---

## 严谨基准评测（Apple M5 / 16 GB）

以下全部数据均直接来自 [`benchmark_suite/v4_audited_results/v4_audit_results.json`](benchmark_suite/v4_audited_results/v4_audit_results.json)（固定随机种子 `20261220`）：**零乘法外推、全单向正向编辑、零预设 `protected` 白名单**，采用标准 **11×11 高斯滑窗 SSIM**，并与**公平匹配的持久 GPU 基线 `M0_PersistGPU`**（同进程开启 `use_persistent_data=True` + GPU OIDN + GPU 合成 + 相同反弹与样本数）正面对比。

### 1. 完整 8 阶段逐层消融实验（`Unseen_CyberTemple`，960×540，16 spp）

| 阶段 | 暖态中位耗时 (ms) | vs 匹配 `M0_PersistGPU` | vs 冷启动 CLI (`2714 ms`) | PSNR (dB) | 11×11 滑窗 SSIM |
| :--- | ---: | :---: | :---: | ---: | ---: |
| `A0_ColdCLI_Subprocess`（常规 `blender -b`） | 2714.0 | 0.37× | 1.00× | 66.54 | 0.9999 |
| `A1_Daemon_ColdSession`（关闭持久数据） | 2096.2 | 0.48× | 1.29× | — | — |
| `A2_Matched_PersistGPU`（持久 GPU + GPU OIDN） | **1011.7** | **1.00×** | 2.68× | — | — |
| `A3_AgentRender_Strict_Full` *(与 A5 交错；同模式连续约 1.01×)* | 1819.1 | 0.56×* | 1.49× | **62.81** | **0.9999** |
| `A4_AgentRender_Strict_BucketROI`（100% 原画幅 / 16 spp / 12 反弹） | **187.6** | **5.39×** | **14.47×** | **49.76** | **0.9988** |
| `A5_AgentRender_Fast_Full` *(与 A3 交错)* | 1005.3 | 1.01×* | 2.70× | 33.65 | 0.9668 |
| `A6_AgentRender_Fast_BucketROI`（有界近似局部编辑） | **139.0** | **7.28×** | **19.53×** | 33.87 | 0.9674 |
| `A7_Native_Apple_M5_Hardware_RT_Preview`（硬件光追预览档） | **12.9** | **78.55×** | **210.72×** | *(预览档)* | — |

*\*`A3` 与 `A5` 在同一 Cycles 会话中随机交错执行导致分辨率/光树切换重同步；连续同模式 `Strict` 全帧与 `M0_PersistGPU` 持平（约 `1.01×`，`62.9 dB`）。*

### 2. 真实逐步执行的 11 步 AI Agent 完整工作流（5 场景，960×540 @ 16 spp）

| 场景 | 匹配 `M0_PersistGPU` (会话内 / 含启动) | `AgentRender-Strict` (会话内 / 含启动) | **`Strict` 加速比** | **`Strict` 终稿 PSNR / SSIM** | `AgentRender-Fast` (会话内 / 含启动) | **`Fast` 加速比** |
| :--- | ---: | ---: | :---: | :---: | ---: | :---: |
| `S1_Outdoor_Foliage` (482 物体) | 32.37s / 33.66s | **9.37s** / 10.68s | **3.46×** *(含启动 3.15×)* | **66.48 dB / 0.9999** | **7.69s** / 8.74s | **4.21×** *(含启动 3.85×)* |
| `S2_Indoor_CornellGlass` | 10.88s / 11.64s | **3.22s** / 3.99s | **3.37×** *(含启动 2.92×)* | **68.55 dB / 0.9999** | **2.90s** / 3.42s | **3.75×** *(含启动 3.41×)* |
| `S5_Mega_CathedralForest` (1,071 物体) | 17.54s / 18.31s | **6.25s** / 7.40s | **2.81×** *(含启动 2.47×)* | **66.15 dB / 1.0000** | **5.27s** / 6.15s | **3.33×** *(含启动 2.98×)* |
| `S6_Audit_StressLab` *(镜面/玻璃/细线/体积/Glare)* | 22.91s / 23.68s | **5.26s** / 6.04s | **4.35×** *(含启动 3.92×)* | **68.79 dB / 1.0000** | **5.55s** / 6.07s | **4.13×** *(含启动 3.90×)* |
| `Unseen_CyberTemple` (440 物体，零白名单) | 11.71s / 12.48s | **3.39s** / 4.18s | **3.46×** *(含启动 2.98×)* | **62.86 dB / 0.9999** | **2.37s** / 2.91s | **4.95×** *(含启动 4.28×)* |

*归因说明：工作流总节省耗时中约 82% 来自意图分层路由（零像素 3D 射线查询 + Metal 硬件光追构图预览），其余 4 步路径追踪渲染约提速 1.47×（在下方 1080p 局部 ROI 编辑中放大至 `3.4×–21.7×`）。*

### 3. 1080p（`1920×1080 @ 64 spp`）单向正向编辑分区接缝与透明通道复核

| 场景 | `M0_Persist` / `M0_Cold` | `Strict` ROI 编辑 | **`Strict` 加速比 (`vs Persist` / `vs Cold`)** | **`Strict` 整图 / 框内 / 16px 接缝 / 框外 PSNR (11×11 SSIM)** | `Fast` ROI 编辑 | **`Fast` 加速比 (`vs Persist` / `vs Cold`)** |
| :--- | ---: | ---: | :---: | :--- | ---: | :---: |
| `S1_Outdoor_Foliage` | 24.73s / 29.14s | **5.12s** | **4.83×** / 5.70× | 37.66 / 33.75 / **43.02** / 39.23 dB (`0.9963`) | **3.32s** | **7.45×** / 8.78× |
| `S5_Mega_CathedralForest` | 17.52s / 22.81s | **0.81s** | **21.68×** / **28.22×** | **61.30** / 47.69 / **56.14** / 63.49 dB (`0.9998`) | **0.66s** | **26.57×** / **34.60×** |
| `S6_Audit_StressLab` *(镜面+玻璃+细线)* | 18.95s / 22.08s | **5.60s** | **3.38×** / 3.94× | 37.12 / **47.49** / **52.15** / 35.75 dB (`0.9963`) | **2.54s** | **7.47×** / 8.70× |
| `Unseen_CyberTemple` | 13.52s / 21.97s | **1.41s** | **9.59×** / **15.58×** | **51.42** / 51.72 / **56.88** / 51.36 dB (`0.9990`) | **1.02s** | **13.30×** / **21.61×** |

*1080p `film_transparent=True` Straight-RGBA 透明底复核（`S6`）：**`alpha_mae = 0.000 / 255`**、**16px 接缝带 PSNR `51.35 dB`**（超过 20/255 误差像素比例 `0.000%`）、**RGBA PSNR `38.38 dB`**。*

### 4. 统一 `video_auto` 多帧视频评测（`1280×720`，`24 spp`，12 帧，H.264 `.mp4`）

| 视频任务 | `M0_Persist` / `M0_Cold` | `video_auto` (`Strict`) | `Strict` 加速比 | `Strict` PNG PSNR (SSIM) | `video_auto` (`Fast`) | `Fast` 加速比 | `Fast` PNG PSNR (SSIM) |
| :--- | ---: | ---: | :---: | :---: | ---: | :---: | :---: |
| `V1_StaticCam_RoundTrip_StressLab` | 48.55s / 69.20s | **23.26s** (`video_temporal_roi`) | **2.09×** *(vs Cold 2.97×)* | **37.06 dB** (`0.9889`) | **12.46s** (`video_temporal_roi`) | **3.90×** *(vs Cold 5.56×)* | 34.46 dB (`0.9678`) |
| `V2_MovingCam_Dolly_StressLab` | 47.89s / 68.60s | 50.92s (`video_opt`) | 0.94× *(vs Cold 1.35×)* | **42.31 dB** (`0.9932`) | **15.38s** (`video_hybrid_metal`) | **3.11×** *(vs Cold 4.46×)* | 33.87 dB (`0.9569`) |

### 5. Unreal Engine 5.9 Editor 单用户技术预览（`v5.2.0`，Apple M5 — 审后复核版）

以下全部 UE 5.9 实测数据均直接来自 [`benchmark_suite/v5_ue5_audited_results/ue5_v52_audited_results.json`](benchmark_suite/v5_ue5_audited_results/ue5_v52_audited_results.json)（可由 `benchmark_suite/run_ue5_v52_audited_suite.py` 一键复现），基于**常驻离屏 UE 5.9 Editor 守护进程**（`agentrender/backends/ue_daemon.py`）、**C++ 插件直读绕过 UE 中间 PNG 导出**（`ue5_plugin/AgentRenderUE5`）、**RHI 双缓冲排队（`FRHIGPUTextureReadback`）**、**POSIX 共享内存传输（`output_format="shm"`）**以及**阴影锥射线近似 ROI**（全部 4 项实时 P0 探针通过，含 SHM 回退合同；单帧冷启动 CLI = `31.04 s`，不做乘法外推）：

- **同档位随机交错 1080p 全帧 PNG（每档 7 次随机顺序，同相机同场景）**：
  - `Tier 0 UE export_render_target`（基线）：`107.96 ms`（`P95 120.33 ms`，`1.00×`）
  - **`Tier 0 插件回读 + 8 核并行 PNG`** *(与基线完全相同的 Tier 0 `ShowFlags`)*：**`47.32 ms`**（**`2.28×`**，**RGB 最大通道差 = `0`**，逐像素完全一致）
  - **`Tier 1 Strict`**：**`46.06 ms`**（**`2.34×`**，**RGB 最大通道差 = `0`**，逐像素完全一致）
- **同分辨率同档位 16 机位多视角（`16 × 480×270`，相同像素量与 Tier 0 `ShowFlags`）**：`1,137.6 ms`（`71.1 ms/视角`）→ **`273.0 ms`（`17.06 ms/视角`，`4.17×`）**。

| 可见编辑验证场景（UE 5.9） | 可见变化像素 (`>20/255`) | 旧图复用 PSNR | 1080p `Strict` 编辑 (`vs Persist`, `ROI 命中`) | 编辑 PSNR / 11×11 SSIM | 1080p 视频 (`vs Persist`) | 视频旧图 → `AR` 均值 / 最低 PSNR |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| **`UE_S2_IndoorGallery`** | 66,610 px | 21.24 dB | **39.9 ms** (**2.28×**, `0/3` 升级全帧) | **99.99 dB** / **1.0000** | **40.7 FPS** (**3.53×**, 24 帧) | 21.4 → **83.5 / 43.4 dB** |
| **`UE_S3_OutdoorSunset`** | 89,380 px | 20.04 dB | **69.3 ms** (**3.99×**, `3/3` ROI) | **43.02 dB** / **0.9972** | **25.0 FPS** (**6.08×**, 24 帧) | 20.6 → **36.9 / 30.6 dB** |
| **`UE_S4_MegaStressCity`** *(461 actors)* | 65,221 px | 21.56 dB | **91.5 ms** (**2.43×**, `0/3` 升级全帧) | **99.99 dB** / **1.0000** | **23.2 FPS** (**4.75×**, 24 帧) | 21.5 → **97.6 / 42.5 dB** |
| **`UE_S5_PhotorealStudio`** | 165,871 px | 20.65 dB | **106.1 ms** (**2.83×**, `0/3` 升级全帧) | **99.99 dB** / **1.0000** | **15.9 FPS** (**5.21×**, 48 帧) | 18.4 → **47.9 / 46.3 dB** |

- **v5.3 Apple M5 硬件光追 Lumen（`r.RayTracing=1, r.Lumen.HardwareRayTracing=1`）+ 独立常驻 `SceneCapture2D` 子视锥池**（[`ue5_hwrt_pathtracer_results.json`](benchmark_suite/v5_ue5_audited_results/ue5_hwrt_pathtracer_results.json)，`UE_S3_OutdoorSunset`，可见变动 `89,703 px`，旧图复用仅 `20.24 dB`）：
  - **1080p HWRT Lumen**：`M0_PersistGPU = 268.6 ms` → **`37.4 ms` PNG（`7.18×`）** / **`24.8 ms` SHM 零拷贝（`10.82×`）** — **`PSNR 46.06 dB`**、**`11×11 SSIM 0.9987`**、**`16px 接缝 42.57 dB`**。
  - **4K UHD（`3840×2160`）HWRT Lumen**：`M0_PersistGPU = 546.6–1086.2 ms` *(两次独立复测)* → **`88.4–125.0 ms` PNG（`6.18×–8.69×`）** / **`41.3–52.3 ms` SHM 零拷贝（`13.24×–20.76×`）** — **`SSIM 0.9959`**、**`16px 接缝 42.92 dB`**。

![Unreal Engine 5.9 1080p HWRT Lumen Pool-ROI 对比图](comparison_gallery/v5_compare_UE_S3_HWRT_Lumen_1080p.png)
![Unreal Engine 5.9 4K UHD HWRT Lumen Pool-ROI 对比图](comparison_gallery/v5_compare_UE_S3_HWRT_Lumen_4K.png)

> 使用完全相同的 SDK 与 CLI 驱动 UE 5.9：`agentrender serve --scene path/to/Project.uproject --ue-map /Game/Path/Map --port 9922`（或 `AgentRenderClient.connect_or_spawn("Project.uproject", ue_map="/Game/...")`）。

---

## 适用范围、诚实边界与路线图

- **当前版本定位（`v0.5.0-ue`）**：面向**受信单用户本地预览与 AI 场景迭代**的 **Blender 4.x** 与 **Unreal Engine 5.9** 双引擎加速框架（Apple Silicon Metal 3.1 原生加速，Linux/Windows 自动 NumPy 回退）。单个守护进程维护一个共享 3D 工作区；多用户隔离需为每个用户独立启动不同 `--port` 与 `--out` 的进程。
- **ROI 物理边界**：`cycles_roi` / `ue_roi` 在脏包围盒与投影阴影锥之外复用已缓存全帧；框外镜面反射或全局间接光剧变会在执行全帧 `FINAL_RENDER` 时完整更新。
- **后续路线图（`v0.6+`）**：
  - [x] **Unreal Engine 5.9 常驻离屏 Metal GPU 守护进程 + Reverse-Z 非对称子视锥体局部裁剪 + 43.3 FPS 时序 ROI 视频** *（已在 `v0.5.0-ue` 发布！）*
  - [ ] UE 5.9 C++ `FSceneViewExtension` 零拷贝 GPU 回读插件（彻底消除剩余 ~15 ms PNG 导出开销）
  - [ ] NVIDIA CUDA / OptiX 原生 C++ 硬件光追与合成后端（覆盖 Linux / Windows 显卡生态）
  - [ ] 多租户 Worker 隔离池与真实大模型端到端 3D 任务成功率评测套件

---

## 学术引用

如果 AgentRender 帮助了你的研究或 AI Agent 工程，欢迎引用：

```bibtex
@software{agentrender2026,
  title   = {AgentRender: Universal AI-Native 3D Rendering Acceleration Engine},
  author  = {AgentRender Authors},
  year    = {2026},
  version = {4.0.0},
  license = {MIT}
}
```

## 开源协议

MIT License — 详见 [LICENSE](LICENSE)。
