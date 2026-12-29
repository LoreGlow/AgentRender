# AgentRender v5.3.0-alpha.1

**Linux x86-64 · NVIDIA · preview** | Python package `5.3.0a1`

This prerelease adds a CUDA image backend, Blender Cycles OptiX profiles, GPU frame readback for UE 5.9 games and tools for checking batches of scene edits. Use a disposable project for evaluation. The release includes source for both UE plugins. Build them against your local engine.

本版供 Linux 和 NVIDIA 环境试用。新增 CUDA 图像处理、Blender 三档渲染、UE 游戏帧采集与批量空间检查。请在项目副本上验证。两个 UE 插件均提供源码，需用本机引擎构建。

[Linux setup / 安装说明](LINUX_NVIDIA.md) · [Game capture and AI tools / 游戏采集与 AI 接口](AI_FEEDBACK_LINUX.md)

## Getting started / 快速开始

From the repository root, install the Python dependencies and build the native image library with CUDA Toolkit, libpng development headers and a compatible driver. The optional libdeflate path is documented in the setup guide.

在仓库根目录运行以下命令。要求本机已安装 CUDA Toolkit、兼容的驱动和 libpng 开发头文件。UE 游戏独立采集需单独构建并启用 AgentRenderViewport。

```bash
python3 -m pip install -e ".[metrics]"
bash agentrender/native/build_cuda.sh
export AR_BLENDER_BIN=/path/to/blender
export AR_NATIVE_BACKEND=nvidia AGENTRENDER_ACCEL=cuda
```

- Use `transform_many` and `verify_spatial_many` when the agent only needs the final layout. 批量摆放和检查可省去逐条通信，中间状态需单独观察时请逐步调用。
- Use `render_exposures` to compare display exposures of one Blender frame. 曝光对比复用同一张场景线性图像，改变光照或几何后需要重新渲染。
- Launch a standalone UE game with `-ARViewport -ARViewportPipelined`. For paused games use `-ARViewportImmediate`. 独立游戏可用流水线采集，暂停或单次取图时使用立即模式。

## Measured performance / 性能对照

Blender 4.5.3 LTS, UE 5.9 Linux Vulkan, NVIDIA RPBZZZ6, driver 580.126.20. Short local runs, without exclusive GPU reservation. The workloads below have different baselines. Ratios use total elapsed times, including slow and failed pairs.

测试使用本机短时采样，未独占 GPU。不同任务的基线各自独立，均值包含慢帧与失败帧。未全部通过画质验收的组不报加速倍数。

### UE standalone games / 独立游戏

1280 × 720, offscreen, 8-bit back buffer. FPS measures completed work. Age starts at the render callback and ends when Python has copied the pixels. It excludes simulation and model inference. The native synchronous control only reads into the game process.

帧率按 GPU 完成工作计。延迟从渲染回调开始到 Python 复制完成，不含模拟和模型推理。原生同步对照只读到游戏进程。

| Template / 模板 | No capture FPS | Native sync FPS | Async FPS | Pipelined FPS | Async → pipelined P50 ms |
|---|---:|---:|---:|---:|---:|
| First person / 第一人称 | 169.65 | 86.35 | 154.96 | 166.03 | 17.60 → 7.66 |
| Third person / 第三人称 | 167.97 | 87.84 | 166.30 | 166.22 | 13.07 → 7.72 |
| Top down / 俯视角 | 186.56 | 98.77 | 184.65 | 184.62 | 11.59 → 6.74 |

Each phase used 60 callbacks. The last 50 callbacks produced 50 publications in each pipelined run. First-person async published 49. The reader consumes the latest frame and may miss intermediate frames. Same-buffer readback controls matched exactly in 9/9 cases. Independent UE rerenders and packaged games require further validation.

每段 60 次回调，取最后 50 次计时。三个模板的流水线均发布 50/50 帧，第一人称旧异步发布 49/50 帧。客户端只读最新帧，可能跳过中间帧。同一后缓冲读回核对 9/9 像素一致。独立重渲染和打包游戏仍需验证。

### Blender 1080p full-frame PNG / 整帧输出

Fishy Cat, Koro and Pokedstudio. Six edits per scene per tier, using separate persistent processes. The reference uses native PNG. The candidate uses `AR_OPTIX_STABLE_BVH=1` and low-compression PNG. The candidate files were 1.58–7.91 times larger by scene. All 54 requests rendered full frames.

每档每个场景六次相机、物体或光照变化。两端分别常驻。候选启用跨档复用及低压缩 PNG，按场景统计文件体积为原生的 1.58–7.91 倍。全部 54 次请求均走整帧。表中包含请求、渲染和保存，排除编辑命令。

| Tier | Reference ms | Candidate ms | Passed | Speedup |
|---|---:|---:|---:|---:|
| strict | 2559.24 | 2140.23 | 12/18 | — |
| balanced | 2460.32 | 2296.93 | 18/18 | 1.071× |
| relaxed | 2142.72 | 2248.02 | 18/18 | 0.953× |

### Iteration tasks / 迭代任务

| Workload / 任务 | Reference ms | Candidate ms | Check / 验收 |
|---|---:|---:|---|
| UE Interior, 24 placements and spatial queries / 摆放和检查 | 60.18 | 3.41 | 6/6 rounds |
| Blender Classroom, 24 placements and spatial queries / 摆放和检查 | 29.07 | 13.04 | 6/6 rounds |
| Blender BMW27, 24 placements and spatial queries / 摆放和检查 | 8.16 | 4.42 | 6/6 rounds |
| Blender Fishy Cat, 18 placements and spatial queries / 摆放和检查 | 459.05 | 392.69 | 6/6 rounds |
| Blender strict, three exposures / 三张曝光图 | 286.73 | 108.85 | 9/9 frames |
| Blender balanced, three exposures / 三张曝光图 | 299.39 | 108.57 | 9/9 frames |
| Blender relaxed, three exposures / 三张曝光图 | 293.95 | 104.42 | 9/9 frames |

Spatial checks compare individual calls against grouped edits and grouped checks without rendering. Exposure tests compare three independent renders against one render with three native display transforms at 640 × 360.

空间检查比较逐条操作与批量操作，不包含取图。曝光测试采用 640 × 360，对比三次独立渲染和一次渲染加三次原生色彩转换。

## Known issues / 已知问题

- Cross-tier BVH reuse defaults to off. In a 640 × 360 changing-lens sequence that repeatedly switched tiers, strict passed 4/9 pairs, balanced 6/9 and relaxed 9/9. The relaxed ratio of 9.606× applies only to this sequence. 跨档复用默认关闭，频繁切档的结果不能推算为持续渲染速度。
- The Linux test run had **148 passed, 1 skipped, 1 failed**. Apple Metal was unavailable. The existing `test_p0_auditor_probes_reversible_instancing_rgba_and_http_isolation` expects `cycles_roi` on a local edit. The NVIDIA daemon selected the full-frame `cycles_opt` path on both the prior workspace and this alpha. The assertion and fallback are retained. Linux 测试有一项 Apple Metal 跳过、一项局部重绘审计失败。旧工作区与本版均回退到全帧，保留原有断言和保护策略。
- Scene edits can have indirect effects. Validate each tier on your own scenes before enabling experimental ROI policies. 阴影、反射和合成可能影响编辑区域之外的像素，请在目标项目上逐档验收。

Use the scripts in [benchmark_suite](../benchmark_suite) with the [test instructions](AI_FEEDBACK_LINUX.md) to reproduce the comparisons. External sample scenes and game projects are supplied separately.
