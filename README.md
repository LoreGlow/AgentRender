<h1 align="center"><img src="assets/agent-render.svg" alt="AgentRender" width="100%"></h1>

<p align="center">
  <b>English</b> · <a href="README_CN.md">简体中文</a> · <a href="https://loreglow.github.io/AgentRender/">Interactive demo</a> · <a href="comparison_gallery/promo_demo.mp4">Watch the video</a> · <a href="LICENSE">MIT</a>
</p>

**AgentRender lets AI agents edit 3D scenes and see the results in Blender and Unreal Engine.** Keep the scene open across requests, check placements before rendering, and send pixels straight to a vision model through shared memory.

[First render](#first-render) · [Unreal Engine](#unreal-engine) · [Connect an agent](#connect-an-agent) · [Performance](#performance) · [Local builds](docs/LOCAL_BUILDS.md)

> **5.3.0-alpha.2 · Linux + NVIDIA preview**
>
> Blender and UE can use your installed editors. Engine changes are optional. UE's PNG export passed the same-frame checks, but independent UE renders still fail all three quality targets. [Results and limits](docs/RELEASE_5_3_ALPHA_2.md)

## Pick the right operation

| What the agent needs | API | When to use it |
|---|---|---|
| Arrange a level | `transform_many` · `verify_spatial_many` | Batch independent edits, then check placement before spending a frame on it. |
| Inspect a single change | `move` · `render_nvidia("balanced", local_edit=True)` | Blender can reuse an eligible base. Global effects can force a full render. |
| Inspect a level from several angles | `render_views` | Capture up to eight UE camera poses in one simulation tick. |
| See what a player sees | `GameViewport.read` | Read a standalone UE game's back buffer, including the UI, without a second camera. |
| Check motion | `render_animation_batch` | Request consecutive Blender frames in one call. |

[Game and editing examples](docs/AI_FEEDBACK_LINUX.md) · [Python client](agentrender/client.py) · [Viewport reader](agentrender/viewport.py)

## First render

The example uses Blender 4.5.3, Linux x86-64, an OptiX-capable NVIDIA GPU, a compatible driver, CUDA Toolkit, g++, libpng and zlib development files, and Python 3.9+. Set `AR_BLENDER_BIN` to your executable. The default setup builds and checks the local CUDA image library.

```bash
git clone https://github.com/LoreGlow/AgentRender.git
cd AgentRender
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[metrics]'
export AR_BLENDER_BIN=/path/to/blender
agentrender setup --auto --check
agentrender setup --auto
```

Run this Python example from the repository root with port 19912 free. It uses the included daylight scene and writes `agentrender_outputs/first.png`. A successful NVIDIA setup reports `accelerator` as `cuda`.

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

For a longer session, keep the client open. Use `frame = client.render_nvidia("balanced")` and `client.read_shm_frame(frame)` to skip PNG encoding. Copy the pixels before the next request.

<details>
<summary>Apple Silicon and other backends</summary>

On macOS with the Xcode Metal tools installed, install the Python package and run `bash agentrender/native/build_metal.sh`. Use the [intent router](agentrender/router.py) through `client.render_auto`. The [accelerator registry](agentrender/accelerators/) also provides CPU image operations. The Linux measurements below apply only to the tested NVIDIA setup.

</details>

## Unreal Engine

For **editor automation**, close the test project and set `UE_ROOT` to the UE 5.9 installation containing `Engine/`, `GAME_UPROJECT` to the absolute project file, and `AR_UE_EDITOR_BIN` to your editor executable. Replace the map path with your map. These commands build the two plugins locally and link them into the project.

```bash
agentrender configure --ue-root "$UE_ROOT" --project "$GAME_UPROJECT" \
  --plugin-source "$PWD/ue5_plugin" --output "$HOME/ar-ue.json"
agentrender setup --auto --config "$HOME/ar-ue.json" --check
agentrender setup --auto --config "$HOME/ar-ue.json" --jobs 4
agentrender serve --scene "$GAME_UPROJECT" --ue-map /Game/Maps/Main --port 9922
```

For **game observation**, enable `AgentRenderViewport` and start a standalone game with `-game -vulkan -ARViewport`. The reader uses the game's PID and a shared Linux `/dev/shm` namespace. [Launch options and frame loop](docs/AI_FEEDBACK_LINUX.md#observe-an-actual-game)

## Connect an agent

Start a persistent Blender session in one terminal, or use the UE session above and change the daemon port to `9922`.

```bash
agentrender serve --scene benchmark_suite/scenes/S3_Arch_Daylight.blend --port 9912
```

In a second terminal, choose one command. The first prints an MCP configuration for your client. The second runs the local HTTP bridge.

```bash
agentrender harness-config --target cursor --daemon-port 9912
agentrender api --port 8090 --daemon-port 9912
```

Other targets include `claude-code`, `openai`, `anthropic` and `gemini`. To let an agent manage builds, explicitly supply a trusted manifest with `--build-config`. [Build, verify and roll back](docs/LOCAL_BUILDS.md) · [CLI options](agentrender/cli.py)

## Performance

### Blender · independent full renders

![Mean PNG render time. Compared with alpha.1, strict is 1.17× faster, strict with the optional TBB worker 1.97×, balanced 1.44× and relaxed 1.44×.](assets/optix-timing.svg)

**Classroom and BMW27 GPU** · 1280 × 720 · 8 samples · five focal lengths · two rounds. Each bar shows the mean time including the first render and PNG output. The baseline is [alpha.1](https://github.com/LoreGlow/AgentRender/commit/96802b86f071f555987c7241845efa40beca4b42), which already uses acceleration.

Each configuration passed 20/20 frames against its standard native reference. The strict reference runs with one CPU thread. The [optional TBB worker](docs/STRICT_WORKER.md) uses 16 threads and passed **10/20** against a separate 16-thread native reference. The difference occurred on Classroom. Balanced and relaxed use the same default render settings and different [acceptance thresholds](agentrender/metrics.py).

### Unreal Engine · measured separately

| Operation on two Archvis interiors | Comparison | Speedup |
|---|---|---:|
| 1080p linear color readback | Stock vs parallel conversion | **2.12×** |
| SceneCapture plus linear readback | Stock vs parallel conversion | **1.37×** |
| Readback and PNG export of the same frame | Previous vs new encoder | **5.05×** |
| Independent renders | Each tier passed 0/24, including the native repeat control | Unverified |

The timings overlap. They cannot be multiplied or used to predict game FPS. The experimental Vulkan module is off by default. Small BGRA regions showed a slowdown in this run.

[Benchmark details and reproduction](docs/RELEASE_5_3_ALPHA_2.md) · [Linux setup](docs/LINUX_NVIDIA.md) · [Earlier Apple M5 results](benchmark_suite/agentrender_bench_v1/AGENTRENDER_BENCH_REPORT.md) · [Quality study](benchmark_suite/tier3_benchmark_results/TIER3_BENCHMARK_REPORT.md)

## Contribute

[Contribution guide](CONTRIBUTING.md) · [Report an issue](https://github.com/LoreGlow/AgentRender/issues) · [Blender audit](AUDIT_PACKAGE.md) · [UE audit](AUDIT_PACKAGE_UE5.md)

<details>
<summary>Cite AgentRender</summary>

```bibtex
@software{agentrender2026,
  title   = {AgentRender},
  author  = {{LoreGlow and Contributors}},
  year    = {2026},
  version = {5.3.0a2},
  url     = {https://github.com/LoreGlow/AgentRender}
}
```

</details>
