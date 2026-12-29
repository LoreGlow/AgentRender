# 官方 Blender 的独立 strict 服务

实验适配面向 Linux x86-64 上的官方 Blender 4.5.3 后台进程。它使用本机程序、GPU 内核和 oneTBB 运行库。只需编译一个小型辅助库。不会改写安装目录。要求 g++ 和与该版本匹配的 oneTBB 头文件，例如 Blender 同版本 Linux 依赖包的 tbb/include。脚本随源码仓库提供。

```bash
python scripts/build_strict_worker.py --blender "$AR_BLENDER_BIN" \
  --tbb-include "$BLENDER_LIBS/tbb/include" --output "$HOME/ar-workers/strict-453"
AR_CYCLES_STRICT_SYNC=1 AR_BLENDER_THREADS=16 \
  agentrender serve --blender "$HOME/ar-workers/strict-453/blender"
```

输出目录必须为新路径。控制器只在显式设置开关、后台运行且使用 Python 作业时注入本地加载器。加载器在当前进程包装私有的 Cycles Python 调用。进入创建、重置、同步或渲染调用时把 oneTBB 最大并行度降为 1，返回时释放限制。oneTBB 的限制在生效时影响进程内其他任务。它对这个服务中的所有请求生效。让普通渲染、交互编辑和动画使用独立的常规服务。停止服务并切回原始可执行文件即可回退。

只有在对比本机官方渲染后再决定是否使用。在本地发布验收配置中，把 `blender` 设为官方可执行文件，`scoped_blender` 设为生成的启动器。这样仅 strict 候选会启用这个选项。其他档位的引擎和线程保持一致。复现命令见 [本机构建](LOCAL_BUILDS.md)。官方版本变化、重型灯光树或大量毛发都可能改变实际收益。启动器不保证跨机器的逐像素确定性。

## 独立的 UE 静态视图实验

使用单独启动的 UE 编辑器进程。构建当前仓库中的 AgentRenderUE5 插件后可执行以下独立对照。

```bash
python benchmark_suite/run_ue_nvidia.py --independent --pin-static \
  --project "$GAME_UPROJECT" --maps Interior Interior_Lightmass \
  --repeats 6 --out "$RUNNER_TEMP/static-$RANDOM"
```

在 UE Python 中，`unreal.AgentRenderBPLibrary.set_still_sample_index(component, True)` 将显式选择的 SceneCapture2D 绑定到当前进程内共享的首个采样时刻和帧号。传入 False 可解除该组件的绑定。新时刻使用新的编辑器进程。只适用于无需推进时间的单次静态任务。移动相机、游戏循环、时变材质、视频、动画和编辑后的验证需要正常时间。测试仍会分别渲染原生、插件和第二次原生参考。固定时间测试不能替代常规发布验收。
