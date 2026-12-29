# Low-latency observations on Linux and NVIDIA

The editor operations below use the existing AgentRender daemon. Reading a running game uses a separate opt-in UE runtime plugin. No model, asset label, benchmark file or map-specific tuning is required.

## Place objects in Blender or UE

Batch independent changes when the agent only needs the resulting layout. This saves network round trips, avoids computing projected regions that the next full render cannot consume and lets Blender evaluate the dependency graph after the batch.

```python
edits = [
    {"obj": wall_name, "location": [x, y, z]},
    {"obj": prop_name, "dx": delta, "scale": [1.2, 1.2, 1.2]},
]
result = cli.transform_many(edits)
if not result.get("ok"):
    raise RuntimeError(result)
image = cli.render_nvidia("balanced", engine="blender")  # or engine="ue"
if not image.get("ok"):
    raise RuntimeError(image)
rgba = cli.read_shm_frame(image)
```

The same transform_many tool is available via the shared MCP and model tool registry. It accepts 1–512 ordered operations using the existing transform units and axes. Use unique names in the active scene. The service checks inputs and resolves names before moving objects. Blender uses local coordinates and UE uses world locations. In UE, static mesh components become movable as with individual edits. A runtime error can leave a partial edit. Reinspect before retrying. For driven objects, simulation, constraints, intermediate collisions or observations, use separate edits. The batch deliberately invalidates the ROI base. For a single local change use the existing move and guarded local_edit paths.

## Repeated Cycles renders and single edits

On Linux with OptiX, a BVH mode change discards the previous session. Strict renders complete the transition frame without persistence, then enable it on the next frame. Other profiles can reuse the new session immediately. The opt-in stable BVH flag remains off by default. A retained session can use more VRAM between requests.

For NVIDIA native color output, `render_nvidia`, guarded `render_auto` and `render_animation_batch` can temporarily omit extra light, normal and index passes. The response reports the number in `omitted_passes`. Active compositing, nonempty video strips, multiview, Freestyle, render or frame handlers and unsupported animation dependencies keep the original settings. Depth, motion vectors, denoising and custom AOVs are preserved. Set `AR_KEEP_PASSES=1` before starting the daemon if an external tool consumes Render Result. Restoring settings does not recreate omitted buffers.

```python
settings = dict(w=1920, h=1080, samples=32)
base = cli.render_nvidia("balanced", **settings)
if not base["ok"]:
    raise RuntimeError(base)
edit = cli.move(prop_name, dx=0.1)
if not edit["ok"]:
    raise RuntimeError(edit)
result = cli.render_nvidia("balanced", local_edit=True, **settings)
if not result["ok"]:
    raise RuntimeError(result)
print(result["mode"], result.get("promotion_reason"))
```

Strict requests always trace a full frame. Balanced and relaxed auto policies check known nonlocal dependencies before computing the old bounds. When a full refresh is inevitable, further edits skip projection until the next full render. Switching to an explicit crop after bounds were skipped also requires a new base. Supply any explicit policy on the base request as well. A camera-only mesh eligible for automatic cropping can use a native patch copy without GPU blending at the full sample budget. A scene with indirect dependencies through custom drivers, shaders or external scripts still needs validation. Request a full view when in doubt.

## Observe Blender motion

```python
r = cli.render_animation_batch(1, 4, tier="strict", w=1280, h=720, samples=16)
if not r.get("ok"):
    raise RuntimeError(r)
frames = cli.read_shm_frame(r)  # N x H x W x 4, uint8
```

This uses one Cycles animation job with temporary TGA images and a contiguous shared memory result. A complete batch is returned together. Use individual renders for immediate interaction. Request 1–8 frames, at most 128 MiB per batch. Use a trusted single-view scene and a scratch copy for scenes with animation handlers or compositor output nodes. Blender animation callbacks and side effects still run. The daemon restores the timeline and output path. As with render_nvidia the active engine, sampling and resolution may change. All tiers trace every frame. Strict uses fixed samples, balanced and relaxed retain the requested sample limit. The tier is a target and requires validation. Check the scene's layer sample overrides. Output is RGBA8. No frame synthesis, PNG export or video compression is performed.

## Observe an actual game

Build the standalone plugin in ue5_plugin/AgentRenderViewport with the matching UE 5.9 toolchain, or use the tested binary package for the same Linux UnrealEditor BuildId. Copy the entire AgentRenderViewport directory into a test project's Plugins directory. Add an entry to the project's Plugins array with Name set to AgentRenderViewport and Enabled set to true. The existing AgentRenderUE5 editor plugin is independent. Launch a standalone game. Embedded editor viewports are unsupported.

```bash
"$AR_UE_EDITOR_BIN" "$PROJECT" -game -vulkan -RenderOffscreen -windowed \
  -ResX=1280 -ResY=720 -ForceRes -NoVSync -unattended -nosound -ARViewport
```

Use an 8-bit BGRA or RGBA back buffer, dimensions at most 4096 per axis. HDR and 10-bit formats are rejected. The probe used an explicit 8-bit setting on its disposable projects. Keep the game's own color settings in production unless you intend to change them. The plugin only captures the game window, including UI. It does not launch SceneCapture, change the camera or submit input.

The plugin logs Enabled /dev/shm/ar_view_PID. Connect with that PID after startup from the same Linux user or an authorized local process with access to the private file. Use a shared /dev/shm namespace. A forced crash may leave a file behind. The plugin refuses to overwrite an existing file for the same PID.

```python
import time
from agentrender.viewport import GameViewport

with GameViewport(pid) as game:
    previous, storage = 0, None
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        frame = game.read(after=previous, out=storage)
        if frame is None:
            time.sleep(.001)
            continue
        previous, storage = frame.sequence, frame.pixels
        rgb = storage[:, :, 2::-1] if frame.order == "BGRA" else storage[:, :, :3]
        age_ms = (time.monotonic_ns() - frame.submitted_ns) / 1e6
        consume(rgb, age_ms)
```

For full copies the Linux consumer uses a persistent read-only mapping and up to six copy threads, including the caller. Use `GameViewport(pid, copy_threads=1)` on a CPU-constrained host. The shared lock covers every worker. Returned pixels are owned by the consumer or supplied by the caller.

```python
with GameViewport(pid) as game:
    # Exact 480 by 270 crop from a sufficiently large game window.
    detail = game.read(region=(240, 135, 480, 270))
    # Every fourth row and column from a later frame, without interpolation.
    overview = game.read(after=detail.sequence if detail else 0, step=4)
```

Regions use top-left x, y, width and height. The API also accepts both options together. The output shape is (ceil(height / step), ceil(width / step), 4). Sampling may miss thin features. Request all pixels for a full visual check. These options reduce copying in the client. UE still renders and publishes the full viewport.

Copy RGB if the consumer retains it. Pass out=None on resolution changes. GameViewport.read takes a nonblocking lock and returns the latest complete frame, or None if there is no eligible frame. It can skip intermediate observations. Sequence counts presentation callbacks, publication counts completed exports. The skipped count tracks producer drops, excluding intentional sampling intervals. after_ns filters by render-thread submission time. max_age_ms filters at poll time. Neither proves a game action reached simulation. Use an application-level action acknowledgment before selecting its observation.

- The default asynchronous path uses three staging slots. In offscreen mode, a full queue triggers a GPU drain to limit backlog. For windowed rendering a full queue drops the sample.
- Use -ARViewportEvery=4 to sample every fourth presentation. Use -ARViewportImmediate to synchronize each sampled frame when freshness matters more than throughput. -ARViewportNoPace disables the offscreen backlog guard and can produce stale or missing observations.
- Use -ARViewportAudit only for dedicated diagnostics. It changes capture scheduling and inserts GPU synchronization at measurement boundaries. It records a native CPU readback control and three same-target comparisons. Run the probe while the game is running. Use a fresh log for every run.

```bash
# Append these arguments to the standalone game command in a separate terminal.
# -ARViewportAudit -benchmark -fps=60 -benchmarkseconds=9 -abslog=/tmp/ar-game.log
python benchmark_suite/probe_viewport.py /tmp/ar-game.log --out /tmp/viewport-results.json
python benchmark_suite/probe_edits.py /path/to/disposable.blend --out /tmp/layout-blender
python benchmark_suite/probe_edits.py "$PROJECT" --ue /Game/Maps/Test --out /tmp/layout-ue
```

The editor probe requires a fresh local port and a project with AgentRenderUE5 enabled. It edits objects and keys a lens sweep in memory. Use an isolated copy without external output handlers. The scripts return raw times and quality controls. Report edit, render, capture, copy and full observation age separately. Submission rate can exceed actual completed GPU throughput.

## Query a game layout without waiting for a render

Use the same spatial checks as the single-object API. Every item describes the same final layout. The Blender daemon updates its dependency graph once for the group. The UE editor executes the checks in the same tick. Center-ray occlusion and bounding boxes are placement hints and cannot prove a collision-free playable route.

```python
placed = cli.transform_many(edits)
if not placed.get("ok"):
    raise RuntimeError(placed)
checks = cli.verify_spatial_many([{"obj": name, "support": floor_name} for name in prop_names])
if not checks.get("ok"):
    raise RuntimeError(checks)
for item in checks["results"]:
    print(item["obj"], item["in_frame"], item["is_occluded"], item["gap_z_to_support"])
```

The shared tool registry exposes verify_spatial_many and render_exposures. Exposure batches require a local client that can read the daemon’s shared memory. For spatial queries use verify_spatial_many. Supply 1–512 queries with a unique object name and an optional support name. Repeated queries are allowed. A missing target yields an error at its original position and makes the top-level ok false. Missing support yields null contact statistics as in verify_spatial. If no valid still base exists, both backends skip pre-edit projection work. All edits still update the revision and dirty state.

## Reduce standalone game capture latency

Launch the rebuilt plugin with `-ARViewport -ARViewportPipelined` on Linux Vulkan. Use the same GameViewport client. The render thread can submit frame N and then wait for the GPU copy fence of N−1. The queue retains at most one pending copy after each sampled callback. A later callback publishes the last frame, so paused games or one-shot requests should use `-ARViewportImmediate` instead. Immediate takes priority. Profile the frame rate on the deployment GPU because blocking on an older fence can affect rendering under contention.

With `-ARViewportAudit -ARViewportPipelined`, diagnostic block 2 uses the original asynchronous path and block 4 uses the pipeline. The probe reports their completed FPS and client age separately. Block 3 is the native readback control, block 6 uses immediate mode. A latest-frame consumer may see fewer samples than the producer publishes. For controlled comparisons keep resolution, map, GPU traffic, frame progression and back-buffer format fixed.

## Blender iterations on OptiX

`AR_OPTIX_STABLE_BVH=1` in the daemon environment opts into keeping the static BVH setting and persistent data across quality switches. This only affects Linux OptiX optimized requests. The baseline renderer stays unchanged. Use a fresh daemon after changing this setting. A repeated camera or scene edit still performs a new render. This option can reduce rebuilds when alternating fixed and adaptive sampling, with little benefit for steady-state renders at one tier. It is disabled by default because independent renders exceeded strict and balanced tolerances in some tests. Use dedicated sessions for strict output when also iterating with this option.

For exposure selection, request a bracket using one fresh scene-linear render and native Blender color management. The view exposure is restored afterward. The output uses the same layout as render_animation_batch. The input values are absolute exposure settings in stops. This feature handles a single RGB or RGBA view with Follow Scene color management. Use scenes where only display exposure changes. Drivers, compositor effects or handlers that use the exposure to change lighting or geometry require individual renders.

```python
r = cli.render_exposures([-1.5, 0, 1.5], tier="balanced", w=1280, h=720, samples=16)
if not r.get("ok"):
    raise RuntimeError(r)
bracket = cli.read_shm_frame(r)
```

To reproduce, run `python benchmark_suite/probe_iterations.py /path/to/disposable.blend --out /tmp/iterations` with an unused output directory. Run with `--switch-only` to omit exposure and spatial checks, or with `--spatial-only` for placement checks alone. Use `--ue /Game/Maps/Test` and a disposable .uproject to check UE placements only. The Blender test compares two independent daemons and sets the BVH option explicitly. The first two camera positions warm the processes. Remaining positions each use a different focal length. The spatial test compares individual edits and checks, grouped edits with individual checks, and grouped edits with grouped checks. It discards one warm-up pass and keeps six rounds.


## Reproduce the paired measurements

Use fresh processes with identical drivers, assets and thread settings. Copy `benchmark_suite/probe_cycles_work.py` into both source trees. Build the NVIDIA library in each checkout. Run the following once in each checkout with the same working directory layout, distinct output directories and an absolute scene path. The probe changes camera and object transforms in memory. Use a disposable trusted copy since a scene can have output file nodes.

```bash
export AR_NATIVE_BACKEND=nvidia AGENTRENDER_ACCEL=cuda
# Set SIDE to base or opt in the corresponding checkout.
"$AR_BLENDER_BIN" -b --disable-autoexec -t 16 "$SCENE" --python-exit-code 3 \
  -P benchmark_suite/probe_cycles_work.py -- "$RESULTS/model_${SIDE}" 1280 720 8 6
# After both runs, from the updated checkout
python benchmark_suite/score_cycles_work.py "$RESULTS"
```

The trace includes four lens settings, an edit of up to six meshes when available, and a final three-frame relaxed animation. Compare view2 and view3 separately to estimate steady-state cost. Sum elapsed times before dividing. Check image variation, visible edit coverage and the tier verdict for each pair. Keep timeouts and quality failures in the run record. The test calls daemon handlers directly and excludes transport and reading the shared memory on the client.

For a running game, launch with `-ARViewport -ARViewportPipelined` and run the following with a trusted previous version of viewport.py.

```bash
python benchmark_suite/probe_viewport_regions.py "$GAME_LOG" \
  --baseline "$BASE/agentrender/viewport.py" --out "$RESULTS/viewport.json"
```

The probe alternates reader order under an extra shared lock to compare identical publications. The lock can cause missed publications. This measures copy latency only. Use probe_viewport.py for producer overhead and game throughput.
