# AgentRender 5.3.0-alpha.2

[English README](../README.md) · [中文说明](../README_CN.md) · [Per-scene timings / 分场景数据](alpha2-timings.csv) · [Previous preview](RELEASE_5_3_ALPHA_1.md)

**Source preview · SDK 5.3.0a2**

The standard build keeps both installed editors. It detects libdeflate and can encode large level-1 PNGs in parallel on the CPU. The optional Blender worker changes thread scheduling. The experimental Vulkan patch changes linear color conversion during readback. The SDK includes local build recipes and checks. Engine binaries stay local.

**源码预览版**

常规安装沿用现有编辑器，可在 CPU 上并行压缩大幅 PNG。Blender 专用启动器和 UE Vulkan 引擎补丁均需主动选择。引擎只在本机构建。UE 独立重绘仍未通过发布验收。

## Blender 4.5.3 · Cycles OptiX

![Native OptiX, alpha.1 and alpha.2 by tier](../assets/optix-timing.svg)

Linux x86-64 · NVIDIA RPBZZZ6 · driver 580.126.20 · 21 CPU quota · 2026-12-29

The [comparison runner](../benchmark_suite/compare_optix_png.py) launched a separate process for each configuration. Each process rendered five changing focal lengths with PNG output, at 1280 × 720 and 8 samples. Two scenes and two rounds gave 20 frames per configuration. We reversed the run order across rounds. Timings include the first render and image output. They exclude startup, loading and scoring.

**Native OptiX = 1.00×** for each tier. The official Blender binary runs without AgentRender and with Persistent Data disabled. The runner sets the render device, camera, sampling, resolution, color and output parameters for the test. This is a controlled benchmark with an unmodified engine. Project defaults can differ.

| Profile | Native OptiX | Alpha.1 vs native | Alpha.2 vs native | Passed per version |
|---|---:|---:|---:|---:|
| strict · 1 thread | 2,084 ms | 1,204 ms · 1.73× | 1,032 ms · **2.02×** | 20/20 |
| balanced · 16 threads | 1,182 ms | 438 ms · 2.70× | 304 ms · **3.89×** | 20/20 |
| relaxed · 16 threads | 1,183 ms | 442 ms · 2.68× | 307 ms · **3.86×** | 20/20 |

The optional TBB worker measured 612 ms for strict, or 3.40× relative to the one-thread baseline. Its thread budget differs and it is excluded from the chart.

**Additional controls** help separate persistence from the gain between SDK versions.

| Profile | Persistent OptiX | Alpha.2 vs persistent | Alpha.2 vs alpha.1 |
|---|---:|---:|---:|
| strict | 1,028 ms | 0.996× | 1.17× |
| balanced | 464 ms | 1.53× | 1.44× |
| relaxed | 459 ms | 1.50× | 1.44× |

- Persistent OptiX uses the same native setup with render data retained between frames. Alpha.1 is [96802b8](https://github.com/LoreGlow/AgentRender/commit/96802b86f071f555987c7241845efa40beca4b42). Native output uses Blender compression 15 and SDK output uses level 1. Times are means. Ratios divide summed unrounded timings.
- The strict reference, alpha.1 strict and ordinary alpha.2 strict run with one CPU thread. The TBB worker uses 16 threads with scoped limits. It passed 20/20 against the one-thread reference. In the separate 16-thread comparison it passed 0/10 on Classroom and 10/10 on BMW27 GPU. Even native persistent output passed only 10/20 against native nonpersistent output in that comparison.
- The other two profiles run with 16 threads. Their default full-frame settings coincide. They have [different acceptance thresholds](../agentrender/metrics.py). A passing score can include local pixel differences. This experiment does not measure local edits or video encoding.

每档以未加载 AgentRender、关闭持久化数据的原生 OptiX 为 1×。使用官方未修改的 Blender，测试脚本统一设置设备、分辨率、采样和输出等参数。两张官方场景分别是 Classroom 和 BMW27 GPU。每轮修改五次焦距，计时包含首帧、渲染和 PNG 写出，排除启动、加载与评分。普通 strict 对持久化原生的耗时几乎持平。可选启动器对单线程原生参考通过 20/20，对 16 线程原生参考通过 10/20。后两档的默认全帧设置相同，按各自阈值评分。

## Unreal Engine 5.9 · Vulkan

We built and loaded a local VulkanRHI module against BuildId 61469031, matching the VulkanRHI source tree of revision 3eff67728f3af055923319b71972e86b39cc77bd. The complete source editor build was not tested. We alternated the original and parallel paths on Interior and Interior_Lightmass, reversing the map order in round two.

| Operation | Reference | Candidate | Ratio of totals | Exact pairs |
|---|---:|---:|---:|---:|
| Linear output, 1920 × 1080 | 9.79 ms | 4.55 ms | 2.12× | 48/48 |
| Linear region, 1207 × 651 | 3.50 ms | 2.41 ms | 1.54× | 48/48 |
| Capture + linear output | 18.60 ms | 13.28 ms | 1.37× | 48/48 |
| BGRA, 1920 × 1080 | 3.27 ms | 3.25 ms | 1.02× | 48/48 |
| BGRA region, 251 × 233 | 0.224 ms | 0.233 ms | 0.93× | 48/48 |

These columns show **median** latency. The CSV provides means for recomputing ratios. The measured source was an LDR target. Each capture was checked by reading that same target again with the stock conversion. Other readback measurements reused a synchronized target. The parallel conversion skips small regions and BGRA output. The measurements include normal timing variation on those paths.

**PNG output** used one synchronized 1080p capture per group. All 72 native and SDK pairs decoded identically. In the second round, the previous encoder was also measured on the same 36 targets. Both encoder versions used the same plugin readback. The common capture averaged 11.15 ms and is excluded.

| 1080p readback and PNG export | Mean time | vs native UE | Exact pairs |
|---|---:|---:|---:|
| Native UE export | 249.22 ms | 1.00× | Reference |
| Plugin with alpha.1 encoder | 90.28 ms | 2.76× | 36/36 |
| Plugin with alpha.2 encoder | 17.89 ms | 13.93× | 36/36 |

The two encoder versions differ by 5.05× on this operation. This comparison does not measure a complete alpha.1 editor session.

**Independent rerenders** used 32 warmups and two discarded groups before each set of six measured triples. We tested the original capture, the SDK capture and a second native capture without fixing time. Each tier passed 0/24, including the native repeat control. Balanced and relaxed grade the same frames. These results do not establish a full-frame speedup.

Vulkan 读回表给出中位数，PNG 导出表给出平均值，倍率均按总耗时相除。局部测试测量从渲染目标读取区域的开销。PNG 对照复用同一帧，两版编码器共用同一插件且使用等级 1 压缩。相对原生 UE 导出，alpha.1 和 alpha.2 编码器分别为 2.76× 和 13.93×。两个阶段的加速比不能相乘。独立重绘时，原生复测和候选结果三档各通过 0/24。以上结果不能用来推算游戏帧率。

## Reproduce / 复现

1. Follow [Linux setup](LINUX_NVIDIA.md) and [local build instructions](LOCAL_BUILDS.md) for the local CUDA libraries, matching UE plugins and optional module. Use a disposable project for the diagnostic plugin.
2. Run [the Blender comparison](../benchmark_suite/compare_optix_png.py) with the two local SDK checkouts and [strict worker](STRICT_WORKER.md). Use a separate output directory for the 16-thread control.
3. Run [the UE probe](../benchmark_suite/run_ue_nvidia.py) with the Vulkan option and 12 repeats in each map order. Supply the previous CUDA library for the three-way export measurement.
4. For the separate [release gate](../benchmark_suite/release_gate.py), follow the configuration in the local build guide. It requires independent rerenders and native repeat controls.

The CSV groups by scene. For the main chart, select Blender PNG rows with reference code `native`. The candidate codes `baseline` and `candidate` denote alpha.1 and alpha.2. For the UE PNG table, use the same reference code with `previous` and `plugin` respectively. Within a workload, multiply each mean by its pair count, sum across scenes, then divide the reference total by the candidate total. Blank ratios indicate a failed quality check. Blender rows with different references reuse the same candidate samples. The pass count always uses the native reference for that run.
