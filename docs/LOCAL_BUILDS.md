# 用 AI 在本机构建 AgentRender

开发版本 `5.3.0a3`。本流程面向 Linux x86-64 和 NVIDIA。发布包包含控制器、Python SDK、原生加速库的源码和构建脚本。Blender、UE、SDK 工具链、项目、模型文件、引擎补丁和编译产物都留在本机。UE 插件的源目录由使用者提供。现有仓库用户可直接使用 `ue5_plugin/`。

## 交给 AI 的任务

> 使用本机 AgentRender CLI。先检查工具链和可用磁盘。只使用我已授权的源码和补丁。若要修改引擎，先把改动导出为本地 Git 补丁，核对 diff 后生成新的构建配置。用 plan 检查输入，用 start 启动对应目标，用 status 检查状态。失败时读取日志、保留当前安装。只有构建和验证通过才执行 activate。重启使用该组件的进程，检查实际生效的版本。报告功能和画质测试结果、耗时以及 rollback 命令。不得上传源码、补丁、引擎或构建目录。

AI 有 shell 权限时可以完成源码编辑和配置生成。只有 MCP 权限时，由操作者预先提供可信配置。MCP 可启动已配置的修改与构建流程。

## Standard 模式

在虚拟环境中安装发行 wheel 或从仓库根目录运行以下命令。

```bash
python -m pip install -e '.[metrics]'
export AR_BUILD_HOME="$HOME/.local/share/agentrender"
agentrender setup --auto --check
agentrender setup --auto
```

默认目标只有 CUDA 图像模块。需有 NVIDIA 驱动、CUDA Toolkit、C++ 编译器及 libpng 开发文件。默认查找 `/usr/local/cuda/bin/nvcc`，可以设置 `CUDA_HOME`。默认 CUDA 架构为 `compute_75`，可通过 `AR_CUDA_ARCH` 指定工具链支持的架构。检查命令不会编译。执行时会在本地构建共享库并实际初始化 CUDA，成功后为新进程选用它。

UE 使用本机安装版时，先关闭目标项目，在仓库根目录生成配置。安装 wheel 的用户应把 `--plugin-source` 改为已取得的匹配版本插件源码目录。

```bash
agentrender configure --output "$HOME/ar-standard.json" \
  --ue-root "$UE_ROOT" --project "$GAME_UPROJECT" \
  --plugin-source "$PWD/ue5_plugin"
agentrender setup --auto --config "$HOME/ar-standard.json" --check
agentrender setup --auto --config "$HOME/ar-standard.json" --jobs 4
```

`UE_ROOT` 是含 Engine 目录的安装根目录，`GAME_UPROJECT` 是项目文件绝对路径。构建只针对 Linux UnrealEditor Development，独立游戏窗口可使用此编辑器的 `-game` 模式。Shipping 目标需另外按项目构建。宿主项目编译 AgentRenderUE5 和 AgentRenderViewport，校验两个 ELF 模块和引擎 BuildId。指定项目后在其 Plugins 下创建两个目录链接，不修改 .uproject 文件，不替换现有目录。省略项目时产物留在 JSON 中的 artifact 目录。当前每个 AR_BUILD_HOME 管理一个项目，可为不同项目设置不同目录。使用同一账号启动编译和编辑器，并让链接目标对该账号可读。

## Extreme 模式

全量重编引擎是可选的。准备可信的本地 Git 源码仓库，UE 要使用有权限的源码版。安装版即使有部分 C++ 文件也不能当成完整源码版。选择源码时注意 Linux 上不要以 root 运行 UnrealEditor。完整编译需要较大磁盘、内存及时间，建议将 AR_BUILD_HOME 放在有足够容量且可执行的本地磁盘。控制器只接受本地输入，上游依赖脚本可能联网下载库或工具链。网络和账号凭据由本机管理。

Blender 配方依据 4.5.3 的构建选项，需要 CMake、Ninja、C++ 编译器、CUDA、OptiX SDK 和 Blender Linux 库。可通过 `--libraries` 指定已有库目录，否则使用 Git LFS 下载源码提交指定的 lib/linux_x64 子模块。UE 使用仓库中的 Setup.sh、GenerateProjectFiles.sh 和 Linux Build.sh。

下面的命令假设 AI 已经在专用本地开发副本修改了源码。导出前人工或自动检查差异。未跟踪文件需要先在开发副本中加入 Git 索引才能出现在 diff 中。只改一个引擎时省略另一个引擎的参数。已提交的改动可以直接固定到 HEAD，省略相应的 patch 参数。

```bash
mkdir -p "$HOME/ar-private"
git -C "$BLENDER_SRC" diff --check HEAD
git -C "$BLENDER_SRC" diff --binary HEAD > "$HOME/ar-private/cycles.patch"
git -C "$UE_SRC" diff --check HEAD
git -C "$UE_SRC" diff --binary HEAD > "$HOME/ar-private/rhi.patch"

agentrender configure --output "$HOME/ar-private/v1.json" \
  --blender-source "$BLENDER_SRC" --optix-root "$OPTIX_ROOT" \
  --blender-patch "$HOME/ar-private/cycles.patch" \
  --ue-source "$UE_SRC" --ue-patch "$HOME/ar-private/rhi.patch" \
  --plugin-source "$PWD/ue5_plugin" --project "$GAME_UPROJECT"
```

支持重复传入 patch 参数，按给定顺序应用。不要传空补丁。配置记录 HEAD 的完整 Git 提交和每个补丁的 SHA-256。保存配置时不会覆盖同名文件。只有已提交的源码和明确指定的补丁会进入构建。每次新构建在独立目录本地克隆，分离检出固定提交，依次执行 git apply --check 和 git apply --index，然后检查暂存差异。原仓库的工作区和索引保持不变。补丁变化时生成新配置。编译过程会执行上游脚本与补丁中的代码，必须信任来源。校验值用于检测变化。

### 使用 CLI 分步管理

```bash
cfg="$HOME/ar-private/v1.json"
agentrender build plan blender --config "$cfg"
agentrender build start blender --config "$cfg" --jobs 4
agentrender build status blender --config "$cfg"
# 仅在 state 为 ready 后激活
agentrender build activate blender --config "$cfg"
agentrender build rollback blender --config "$cfg"
```

所有操作返回 JSON。plan 检查环境、提交和补丁校验值。补丁能否应用在真实检出后验证。start 返回后台进程、状态和日志路径。AI 可按 10–30 秒间隔轮询。queued 和 running 表示执行中，ready 表示配方验证通过，failed 和 interrupted 需要检查日志。run 同步等待。相同配置且产物校验一致时可复用最近一次成功构建。需要强制重新编译或并行测试不同版本时使用不同的 AR_BUILD_HOME。校验只覆盖该配方记录的输入和产物，不能检测系统工具链或运行环境的每一处变化。

目标可选 cuda、blender、ue 和 plugins。Blender 构建会运行 OptiX 小图烟雾测试。UE 编译后会使用 NullRHI 启动临时工程并退出，Vulkan 画质和性能还需要单独测试。源码 UE 与插件使用同一份配置时，先构建并激活 ue，再构建 plugins。这样能使用该次 UE 构建的 BuildId。不要混用另一安装版的插件。

也可以按目标顺序同步执行，成功的目标会分别启用。某个目标失败时保留它之前的选择，已成功的其他目标不会自动撤销。

```bash
agentrender setup --auto --mode extreme --config "$cfg" --check
agentrender setup --auto --mode extreme --config "$cfg" --jobs 4
```

启动新进程后生效。显式调用参数和已有的 AR_BLENDER_BIN、AR_UE_EDITOR_BIN、AR_CUDA_LIB 环境变量优先。要测试自动选择请先检查这些覆盖项。AR_OFFICIAL_ONLY=1 可临时绕过本机选择记录，不会移除项目插件链接。rollback 恢复默认查找顺序，plugins 的 rollback 只移除自身创建且目标未变化的链接。切换 UE 前先回退相关插件。产物和日志保留在构建目录。删除旧构建前请核对 active.json、status.json 和项目链接。

## 本机 MCP 接入

```bash
agentrender harness-config --target cursor --build-config "$HOME/ar-private/v1.json"
agentrender mcp --build-config "$HOME/ar-private/v1.json"
```

第一条输出 MCP 配置，第二条用于直接启动服务。把 AR_BUILD_HOME 等环境设置传给 MCP 宿主。只有显式配置的本机 stdio 服务暴露 manage_local_build。普通 MCP、HTTP 和远程渲染守护进程没有编译权限。该工具只接受两个枚举字段，拒绝命令行片段、路径和未配置的目标。

```json
{"name":"manage_local_build","arguments":{"target":"blender","action":"start"}}
```

允许的 action 为 plan、start、status、activate、rollback。配置文件、源码、工具链和本机账号属于可信环境。不要将可执行任意代码的构建权限暴露给不受信任的客户端。

## 版本发布

1. 在 pyproject.toml 与 agentrender/__init__.py 中保持 SDK 版本一致。使用 GitHub Actions 的 AgentRender SDK 手动运行做预演，只上传构建产物供检查。
2. `sdk-v5.3.0a3` 这样的版本标签触发 SDK 发布。main 只有官网首页或媒体资源变更时才会自动请求网站部署，仍须满足环境权限。发行工作流只从 dist 取单个 wheel 与源码包，校验白名单、版本和 SHA-256。不会上传用户的补丁、引擎、项目、CUDA 动态库和 UE 插件。Mac 用户可在源码环境用原有的 build_metal.sh 构建 Metal 库。
3. GPU 验收是发布必需步骤。在受信任的自托管 Linux x64 运行器上启用仓库变量 `AGENTRENDER_GPU_CI=true`，添加 `agentrender-gpu` 标签，准备 CUDA 开发环境、Python 测试依赖和 `AR_BLENDER_BIN`。将运行器环境变量 `AR_NVIDIA_BENCHMARK_CONFIG` 指向下文的本地配置。限制创建 SDK 标签和操作自托管运行器的权限。GPU 测试跳过、失败或未完成时，不会创建 Release。
4. GitHub Release 默认由推送 SDK 标签触发。若还需发布到 PyPI，请确认项目所有权，配置 [PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/using-a-publisher/)，绑定 sdk-release.yml 和 pypi 环境，设置仓库变量 `AGENTRENDER_PYPI=true`。默认关闭 PyPI 上传。

引擎和插件的授权仍按其各自协议执行。请参阅 [Blender 构建说明](https://developer.blender.org/docs/handbook/building_blender/cycles_gpu_binaries/) 和 [UE 源码构建说明](https://dev.epicgames.com/documentation/unreal-engine/building-unreal-engine-from-source)。

## 可选的 Cycles 后台构建

使用 Blender 4.5.3 的原始 Git 检出和匹配的 Linux 依赖库。先在源码仓库获取 Git LFS 资源。安装 CMake、Ninja、EGL 开发头文件和对应工具链。配置时不会自动替换已有 Blender。

```bash
git -C "$BLENDER_SOURCE" lfs pull -X 'tests/**'
agentrender configure --blender-source "$BLENDER_SOURCE" --libraries "$BLENDER_LIBS" \
  --optix-root "$OPTIX_ROOT" --cycles-strict-sync --blender-headless --output "$HOME/ar-cycles.json"
agentrender build plan blender --config "$HOME/ar-cycles.json"
agentrender build run blender --config "$HOME/ar-cycles.json" --jobs 8
```

控制器从固定的 session.cpp 生成补丁，并核对源码中的 LFS 资源。默认将驱动检测到且 nvcc 支持的本机架构加入 Cycles 编译目标，保留 compute_75。用 `AR_CUDA_ARCH` 可以显式指定一个目标。构建结束时会实际渲染一张 OptiX 图。首次编译和首次启动都可能较慢。

仅在专用后台进程中设置 `AR_CYCLES_STRICT_SYNC=1` 来试验 Cycles 同步和渲染期间的 oneTBB 并行度限制。它在作用期间影响整个进程。合成和写出仍可使用多线程。仅设置构建选项不会启用限制。使用官方 Blender 时，可在独立的 strict 服务进程设置 `AR_BLENDER_THREADS=1` 测量可复现性。该设置对大型场景可能很慢。更换 GPU 内核、编译器或引擎后需要重新和原始版本做像素对照。不要将试验开关加入通用渲染服务默认环境。

UE 插件提供实验性的 Linux Vulkan 控制台变量 `ar.ReadbackFence 1`，默认关闭。它在同步读回时等待当前复制的 GPU 栅栏。静态采样控制只应在专用测试组件使用。独立重绘和同一渲染目标的读回分别验收。

## 运行正式验收

在完整 Git 仓库中执行，保留基线提交 `96802b86f071f555987c7241845efa40beca4b42`。用能够运行 UE 的普通账号，编译和启动使用同一个账号。准备独立的测试项目，避免现有插件和正在编辑的项目。以下配置中的路径按本机替换，ue_base 目录包含 launch_editor.sh，脚本应启动 ue_root 对应的版本。测试机需要可写的临时工作区和足够的磁盘空间。

```json
{
  "blender": "/opt/blender/blender",
  "blender_scenes": ["/data/classroom.blend", "/data/bmw27_gpu.blend"],
  "ue_base": "/opt/UnrealEngine",
  "ue_root": "/opt/UnrealEngine/current",
  "ue_project": "/data/bench/OfficialArchvis.uproject",
  "ue_maps": ["Interior", "Interior_Lightmass"]
}
```

```bash
python benchmark_suite/release_gate.py --config "$AR_NVIDIA_BENCHMARK_CONFIG" --out "$RUNNER_TEMP/ar-check-$RANDOM"
```

完整步骤和判定规则见[验证协议](VALIDATION.md)。两个 SDK 各自构建 CUDA 库和 UE 插件，第二轮回放首轮相机和曝光。可用 --blender-only 单测 Blender，部分通过不能触发正式发布。

默认 strict 两端均使用 1 线程，其他档位两端均使用 16 线程。如需验证自编译引擎替换，加上 `scoped_blender` 字段，指向启用了补丁的可执行文件。此时 strict 候选使用 16 线程并开启上述同步限制。要评估引擎补丁自身，另做同引擎同 SDK 的单变量对照。独立 UE 重新渲染使用原生 PNG、插件 PNG 和第二次原生 PNG。balanced 与 relaxed 共享同一组全质量输入，分别按各自阈值评分。所有地图和场景的结果都保存在本机。每个引擎每档须有完整任务、画质全过、UE 参考重绘全过，且本档总时间下降。未通过的组不作为发布性能结论。

## Linux NVIDIA 的 PNG 和 Vulkan 读回

本机构建 CUDA 时，控制器会检查 g++ 能否定位 libdeflate.so.0，结果计入构建缓存键。
可设置 AR_LIBDEFLATE=0 关闭，或设为 1 要求链接该库和 zlib。直接调用 build_cuda.sh 时需要显式设为 1。
AR_CUDA_PNG_COMPRESSION=1 保持 8 位 RGBA、Sub 过滤和 DEFLATE 等级 1，按连续行分段并行压缩。
每段至少约 384 KiB，最多八路。小图继续走 libpng。分段会影响压缩后字节及文件大小。
大量并发 worker、CPU 限额紧张或内存不足的环境，请同时比较整批吞吐和峰值内存。
压缩级别 0 使用已有的无压缩输出，适合临时磁盘充裕且读写快的机器。

以下命令需要操作者有权使用的本地 UE Git 源码。5.9.0-release 在这次验证中的提交为
`3eff67728f3af055923319b71972e86b39cc77bd`。完整构建按提交检出干净副本，在用户补丁之前校验并应用
内置改动。识别失败时会停止。完整构建仍需 UE 依赖下载和足够的磁盘空间。

```bash
agentrender configure --ue-source "$UE_SRC" --ue-vulkan-readback --output "$WORK/ue.json"
agentrender build plan ue --config "$WORK/ue.json"
agentrender build run ue --config "$WORK/ue.json" --jobs 8
```

也可从 AgentRender 仓库根目录针对已安装的 Linux x86-64 BuildId 61469031 实验性构建单个 VulkanRHI 模块。
脚本要求模块源码文件与当前安装完全匹配，使用 UBT 的临时模块编译，保留原模块注册名。
UBT 会对临时编译名与注册名的差异产生告警。仅在新目录放置本地编辑器入口和修改后的库，其余文件链接到原安装。
请在普通用户下运行。保持原安装路径有效，只在临时项目验证。脚本不会切换系统或 SDK 默认编辑器。

```bash
python scripts/build_vulkan_module.py --ue-root "$UE_ROOT" --ue-source "$UE_SRC" --output "$WORK/isolated" --jobs 8
AR_UE_EDITOR_BIN="$WORK/isolated/current/Engine/Binaries/Linux/UnrealEditor" \
  "$WORK/isolated/current/Engine/Binaries/Linux/UnrealEditor" "$TEST_PROJECT" -vulkan -RenderOffscreen -ExecCmds="r.Vulkan.ARSurfaceReadback 2"
```

控制台变量 r.Vulkan.ARSurfaceReadback 默认 0，设为 2 只并行转换大面积、各行独立的 FLinearColor 数据。
仅处理 B8G8R8A8 或 R8G8B8A8 UNORM，以及 RCM_MinMax 的 RGBA16F 或 RGBA32F。
完整 HDR 归一化、FColor、少于 262144 像素、少于 16 行及非渲染线程走原逻辑。没有改 GPU 同步方式。
先在相同目标交叉读回，再对独立重绘单独验收。设回 0 可关闭，重启原编辑器恢复原模块。
这项优化不会自动加速直接走插件异步读回、着色器执行或游戏帧率。

### 复现实测

用 benchmark_suite/stage_surface_probe.py 在仓库外生成插件副本。它添加了一个仅用于本地受信测试的指针接口，
只在临时项目上按上文 plugins 构建激活流程使用，测试后回滚。请勿将它装到生产或远程服务。
AR_UE_BASE 指向包含 launch_editor.sh 的本机运行目录，启动脚本应透传参数并启动上面构建的编辑器。
第二次启动前使用全新的输出目录。--previous-cuda 是可选的旧库对照，必须来自受信路径。

```bash
python benchmark_suite/stage_surface_probe.py "$WORK/probe-plugins"
agentrender configure --ue-root "$UE_ROOT" --plugin-source "$WORK/probe-plugins" --project "$TEST_PROJECT" --output "$WORK/probe.json"
agentrender build run plugins --config "$WORK/probe.json" --jobs 8
agentrender build activate plugins --config "$WORK/probe.json"
AR_CUDA_LIB="$NEW_LIB" python benchmark_suite/run_ue_nvidia.py --vulkan --project "$TEST_PROJECT" \
  --previous-cuda "$OLD_LIB" --compression 1 --repeats 12 --out "$WORK/rhi"
agentrender build rollback plugins --config "$WORK/probe.json"
python benchmark_suite/compare_optix_png.py --blender "$BLENDER" --worker "$WORKER" \
  --baseline "$OLD_SDK" --baseline-cuda "$OLD_LIB" --candidate-cuda "$NEW_LIB" \
  --scenes "$SCENE_A" "$SCENE_B" --out "$WORK/optix"
```

UE 的 timing.json 为原生读回与开启并行时的同目标字节核对，transfer.json 为同一目标导出，
independent.json 用于 release_gate.ue_samples 的独立重绘和原生复测。三类结果分开报告。
Blender 对照使用 1280×720、8 spp、五个镜头焦距及交叉顺序。默认 strict 参考端 1 线程，其余档 16 线程。
添加 --parallel-control 可让 strict 参考端和启动器都采用 16 线程，并与默认测试分开输出。
若使用固定加载路径的历史 SDK，--baseline-cuda 应指向它实际加载的库。
