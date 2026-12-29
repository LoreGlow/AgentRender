<h1 align="center"><img src="assets/agent-render.svg" alt="AgentRender" width="100%"></h1>

<p align="center">
  <a href="README.md">English</a> · <b>简体中文</b> · <a href="https://loreglow.github.io/AgentRender/">交互演示</a> · <a href="comparison_gallery/promo_demo.mp4">观看视频</a> · <a href="LICENSE">MIT 许可</a>
</p>

**AgentRender 让 AI 在 Blender 和 Unreal Engine 里修改场景、检查布局、查看画面。** 场景可以一直保持打开。AI 摆好物体后，先检查是否悬空或被遮挡，需要看图时再渲染。视觉模型可以直接从共享内存读取像素。

[渲染第一张图](#渲染第一张图) · [接入虚幻引擎](#接入虚幻引擎) · [连接智能体](#连接智能体) · [性能实测](#性能实测) · [本机构建](docs/LOCAL_BUILDS.md)

> **5.3.0-alpha.3 · Linux + NVIDIA 开发快照，尚未发布**
>
> 可直接使用本机编辑器。UE 同帧 PNG 导出通过了 36/36 对像素校验。独立重绘时，**原生 UE 自身复测和加速版对比原生在三档均为 0/24**，发布验收仍未通过。[当前验证结果](docs/VALIDATION.md) · [变更记录](CHANGELOG.md) · [安全说明](SECURITY.md)

## 按任务选择接口

| AI 要做什么 | 接口 | 适用场景 |
|---|---|---|
| 批量布置关卡 | `transform_many` · `verify_spatial_many` | 一次提交多项独立变换，先检查布局，再决定是否渲染。 |
| 检查一次局部修改 | `move` · `render_nvidia("balanced", local_edit=True)` | Blender 可复用符合条件的底图。修改影响全局时可能回退到全帧。 |
| 从多个角度检查关卡 | `render_views` | 在 UE 的同一个模拟时刻采集最多八个视角。 |
| 看玩家实际看到的画面 | `GameViewport.read` | 读取 UE 独立游戏窗口，包括 UI，无需额外相机。 |
| 检查动画 | `render_animation_batch` | 一次请求获取多帧连续的 Blender 画面。 |

[游戏与编辑示例](docs/AI_FEEDBACK_LINUX.md) · [Python 客户端](agentrender/client.py) · [游戏画面读取](agentrender/viewport.py)

## 渲染第一张图

以下示例使用 Blender 4.5.3 和 Linux x86-64。需要支持 OptiX 的 NVIDIA 显卡、兼容驱动、CUDA Toolkit、g++、libpng 和 zlib 开发包，以及 Python 3.9 或更高版本。将 `AR_BLENDER_BIN` 改为本机可执行文件路径。默认流程会在本机构建并验证 CUDA 图像处理库。

```bash
git clone https://github.com/LoreGlow/AgentRender.git
cd AgentRender
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[metrics]'
export AR_BLENDER_BIN=/path/to/blender
agentrender setup --auto --check
agentrender setup --auto
agentrender doctor --require blender cuda
```

确认端口 19912 空闲，在仓库根目录运行下面的 Python 示例。它会加载仓库自带的日景场景，写出 `agentrender_outputs/first.png`。NVIDIA 后端正常启动时，`ping()` 返回的 `accelerator` 为 `cuda`。

```python
from agentrender import AgentRenderClient

client, process = AgentRenderClient.connect_or_spawn(
    "benchmark_suite/scenes/S3_Arch_Daylight.blend",
    port=19912, auto_compact=False, startup_timeout=120,
)
try:
    print(client.ping())
    frame = client.render_nvidia(
        "balanced", w=1280, h=720, samples=8,
        output_format="png", out="first.png",
    )
    if not frame["ok"]:
        raise RuntimeError(frame)
    print(frame["path"])
finally:
    if process is not None:
        client.shutdown()
```

连续编辑时可以保持连接，在关闭服务前调用 `frame = client.render_nvidia("balanced")`，再用 `client.read_shm_frame(frame)` 读取像素，省去 PNG 编码。请在下次请求前完成读取。

<details>
<summary>Apple Silicon 与其他后端</summary>

macOS 用户安装 Xcode Metal 工具和 Python 包后，可运行 `bash agentrender/native/build_metal.sh`，通过 `client.render_auto` 使用[渲染策略](agentrender/router.py)。[加速器模块](agentrender/accelerators/)也支持 CPU 图像处理。本文的 Linux 测速结果仅对应受测的 NVIDIA 环境。

</details>

## 接入虚幻引擎

**编辑关卡**时，先关闭测试项目。将 `UE_ROOT` 设为包含 `Engine/` 的 UE 5.9 安装目录，`GAME_UPROJECT` 设为工程文件的绝对路径，`AR_UE_EDITOR_BIN` 设为编辑器可执行文件路径。把示例地图换成项目里的地图。以下命令在本机构建两个插件，并将它们链接到工程。

```bash
agentrender configure --ue-root "$UE_ROOT" --project "$GAME_UPROJECT" \
  --plugin-source "$PWD/ue5_plugin" --output "$HOME/ar-ue.json"
agentrender setup --auto --config "$HOME/ar-ue.json" --check
agentrender setup --auto --config "$HOME/ar-ue.json" --jobs 4
agentrender serve --scene "$GAME_UPROJECT" --ue-map /Game/Maps/Main --port 9922
```

**观察游戏运行**时，启用 `AgentRenderViewport`，用 `-game -vulkan -ARViewport` 启动独立游戏窗口。读取端通过游戏进程 PID 连接，两个进程需要共享同一 Linux `/dev/shm` 命名空间。[启动参数与连续读帧示例](docs/AI_FEEDBACK_LINUX.md#observe-an-actual-game)

## 连接智能体

在第一个终端启动常驻 Blender 服务。若已启动上面的 UE 服务，可以直接使用它，把下方连接命令的 `--daemon-port` 改为 `9922`。

```bash
agentrender serve --scene benchmark_suite/scenes/S3_Arch_Daylight.blend --port 9912
```

在第二个终端按需选择一条命令。第一条生成 Cursor 的 MCP 配置，第二条启动本机 HTTP 服务。

```bash
agentrender harness-config --target cursor --daemon-port 9912
agentrender api --port 8090 --daemon-port 9912
```

其他接入目标包括 `claude-code`、`openai`、`anthropic` 和 `gemini`。要让 AI 管理构建，需要用 `--build-config` 显式指定可信配置文件。[构建、验证与回滚](docs/LOCAL_BUILDS.md) · [命令行选项](agentrender/cli.py)

## 性能实测

### Unreal Engine 独立重绘 · alpha.3

**原生 UE 连续渲染同一场景，两次结果也未达到三档画质门槛。** 每组以一张原生图为参考，分别与另一张原生图和一张加速版图像比较。下表为两张 Archvis 室内地图的通过数。

| 档位 | 原生复测 vs 原生参考 | 加速版 vs 原生参考 |
|---|---:|---:|
| strict | 0/24 | 0/24 |
| balanced | 0/24 | 0/24 |
| relaxed | 0/24 | 0/24 |

每张地图每档 12 组。balanced 和 relaxed 对同一批图像分别评分。原生波动本身就足以导致验收失败，但相同的通过数不能证明画质等价。两张地图上，加速版相对原生复测都观察到了额外的 SSIM 损失。[分场景耗时与误差分析](docs/VALIDATION.md#unreal-engine) · [原始计时表](docs/alpha3-timings.csv)

**[TODO](TODO.md)** · 后续将进一步研究 UE 评测方法，区分原生帧间波动和加速引入的额外误差，并在未参与调优的场景上验证。

### alpha.2 历史对照

#### Blender 独立全帧重绘

**以未加载 AgentRender 的官方 Blender 4.5.3 为 1×**，使用 Cycles OptiX，关闭持久化数据。每档内，原生、[alpha.1](https://github.com/LoreGlow/AgentRender/commit/96802b86f071f555987c7241845efa40beca4b42) 和 alpha.2 使用同一张显卡、相同 CPU 线程数、分辨率和采样预算。加速比为原生总耗时除以对应版本总耗时。横条越长越快，右侧为每帧平均毫秒数。

![相对原生 Blender，alpha.1 和 alpha.2 的 strict 分别为 1.73×、2.02×，balanced 为 2.70×、3.89×，relaxed 为 2.68×、3.86×。](assets/optix-timing.svg)

**Classroom 与 BMW27 GPU** · 1280 × 720 · 8 次采样 · 五个焦距 · 两轮。两个版本每档均通过 20/20。计时包含首帧、渲染和 PNG 写出，排除启动和场景加载。balanced 和 relaxed 默认渲染设置相同，分别按各自的[画质标准](agentrender/metrics.py)验收。

- **如果原生 Blender 开启持久化数据**，alpha.2 的 strict、balanced、relaxed 分别为 0.996×、1.53×、1.50×。
- **[可选 TBB 启动器](docs/STRICT_WORKER.md)** 使用 16 线程，strict 平均每帧 612 ms。对单线程原生参考为 3.40×，通过 20/20。改用 16 线程原生参考时仅通过 **10/20**。主图只展示同线程对照。

#### Unreal Engine 同帧 PNG 导出

| 1080p 读回与导出 | 平均耗时 | 相对原生 UE |
|---|---:|---:|
| UE 5.9 原生导出 | 249.22 ms | 1.00× |
| 插件搭配 alpha.1 编码器 | 90.28 ms | 2.76× |
| 插件搭配 alpha.2 编码器 | 17.89 ms | **13.93×** |

在两张 Archvis 室内地图中，每条路径都导出同一批 36 张已采集的画面，解码后像素完全一致。两版编码器共用相同插件，计时不含采集。

**UE 独立重绘仍未通过验收。** 三档各通过 0/24，原生复测也各为 0/24。另测可选 Vulkan 补丁时，浮点颜色读回为 2.12×，计入 SceneCapture 后为 1.37×，小块 BGRA 区域读回出现回退。以上计时范围有重叠，不能把倍率相乘或据此推算游戏帧率。

[完整口径与复现方式](docs/RELEASE_5_3_ALPHA_2.md) · [Linux 安装说明](docs/LINUX_NVIDIA.md) · [早期 Apple M5 测试](benchmark_suite/agentrender_bench_v1/AGENTRENDER_BENCH_REPORT.md) · [三档画质研究](benchmark_suite/tier3_benchmark_results/TIER3_BENCHMARK_REPORT.md)

## 参与项目

[贡献指南](CONTRIBUTING.md) · [反馈问题](https://github.com/LoreGlow/AgentRender/issues) · [Blender 审计](AUDIT_PACKAGE.md) · [UE 审计](AUDIT_PACKAGE_UE5.md)

<details>
<summary>引用 AgentRender</summary>

```bibtex
@software{agentrender2026,
  title   = {AgentRender},
  author  = {{LoreGlow and Contributors}},
  year    = {2026},
  version = {5.3.0a3},
  url     = {https://github.com/LoreGlow/AgentRender}
}
```

</details>
