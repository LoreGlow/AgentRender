# Linux / NVIDIA rendering

See [AI feedback on Linux](AI_FEEDBACK_LINUX.md) for bulk placement, Blender animation batches and direct standalone game observations.
Build the image library from this checkout on the target host. This path uses Cycles OptiX or UE Vulkan for rendering, CUDA for image operations, and CPU PNG encoding. Linux x86-64 requires CUDA Toolkit, a compatible driver, libpng and zlib development files, and Python with NumPy and Pillow for the client. UE's embedded Python may use the ctypes backend without NumPy. The setup command detects libdeflate.so.0 for fast PNG output.

```bash
python3 -m pip install -e ".[metrics]"
agentrender setup --auto --check
agentrender setup --auto
export AR_NATIVE_BACKEND=nvidia AGENTRENDER_ACCEL=cuda AR_CUDA_PNG_COMPRESSION=1
export AR_BLENDER_BIN=/path/to/blender
```

Set AR_LIBDEFLATE=0 before setup to build with libpng alone. With libdeflate enabled, level 0 stores uncompressed blocks, and the default level 1 can compress large images in parallel. Small images at level 1 and all images at levels 2–9 use libpng. Direct builds with build_cuda.sh require AR_LIBDEFLATE=1 to opt in. AR_NVIDIA_DENOISER defaults to scene. Check accelerator=cuda in the Blender ping response and compute_device_type=OPTIX in GPU diagnostics, and accelerator=cuda and cpp_zerocopy=true on UE. UE needs a matching build of ue5_plugin/AgentRenderUE5 installed in the project. No binary is checked into git.

## Blender

```python
from agentrender import AgentRenderClient

cli, process = AgentRenderClient.connect_or_spawn(scene_path, auto_compact=False)
try:
    base = cli.render_nvidia("balanced")
    assert base["ok"], base
    pixels = cli.read_shm_frame(base)
    cli.move(target, dx=0.1)
    edit = cli.render_nvidia("balanced", local_edit=True)
    assert edit["ok"], edit
    cli.read_shm_frame(edit, out=pixels)
    final = cli.render_nvidia("strict", output_format="png", out="final.png")
    assert final["ok"], final
finally:
    if process:
        cli.shutdown()
```

The helper defaults to 1920×1080, 64 samples and shared memory. Copy the frame before the next request. The daemon owns the mapping. Using a reusable writable uint8 RGBA output array avoids client allocations.

On Linux, cli.map_shm_frame(response) returns a read-only NumPy view without copying pixels. The writer may reuse this storage on the next request. Use a single consumer and finish reading before submitting the next request, or use read_shm_frame for an independent snapshot. No benchmark below credits a borrowed view as a copied image.

- strict renders the full frame at the requested fixed sample budget and bypasses still-cache construction. The next local edit may need a new full base.
- balanced and relaxed retain full resolution and the requested sample limit by default. The automatic policy only considers patches for tracked transforms with a prior projection, simple camera-only geometry and no detected nonlocal effects. Motion blur, depth of field, denoising, compositing, secondary rays, unknown materials and other risk signals trigger a full render. The projected area limit tightens for fragmented edits. Inspect roi_promoted_to_full and promotion_reason. Custom dependencies may evade these guards. For arbitrary global edits leave local_edit=False.
- A lower patch_samples value requires an explicit relaxed request. Experimental roi_policy values are safe (keep the compositor canvas), crop (crop all tiles), mixed (keep the canvas for occluded tiles), and visible (may omit occluded tiles). They bypass the automatic risk filter. The visible heuristic can miss reflected, transmitted or indirect effects. All projected tiles must be scored even when skipped.
- The legacy quality_mode="strict" alias maps to near_lossless. Use render_nvidia("strict") or strict_1px to request the one-code-value target.

## UE multiview capture

Use cli.render_views(views, w=1920, h=1080) with one to eight independent camera poses. Each dictionary contains location in UE units, rotation as pitch/yaw/roll in degrees and horizontal fov in degrees. All views share one simulation tick. The operation keeps Tier0 rendering, does not freeze lighting or time, restores the camera and invalidates the ROI base. Disable static sampling first. The C++ readback plugin is required. Limit total RGBA size to 128 MiB. The result has shape (N, H, W, 4), including one-view batches. Validate independent renders separately from the same-target transfer control. Temporal effects can make repeated native renders disagree.

```python
views = [dict(location=[x, y, z], rotation=[pitch, yaw + angle, 0], fov=70)
         for angle in (-15, 0, 15)]
result = cli.render_views(views)
assert result["ok"], result
pixels = cli.read_shm_frame(result)
```

## Generalization checks

The Archvis test runner expects a local `$AR_UE_BASE/projects/OfficialArchvis/OfficialArchvis.uproject` with the editor plugin enabled. Set `AR_UE_BASE` to a directory containing this project and an executable `launch_editor.sh` that forwards all arguments to your UnrealEditor binary as a non-root user. These site-specific files are external to the repository. The standalone game probe uses a separate plugin and does not require Archvis.

The default policies never consult a benchmark label or score file. Freeze the implementation before validation. Reserve separate test assets and pass the same configuration to each scene. The replay uses independent daemons for reference and candidate, repeats camera and object edits and changes the strongest light where available. Both sides default to PNG. The candidate uses a faster compression level with potentially larger files. Use --format shm to measure a different delivery contract. Preserve layer overrides when interpreting the sample limit. Zero-change edits remain in the data.

```bash
python benchmark_suite/replay.py --out /tmp/bl_replay --samples 16 /data/scenes/*.blend
python benchmark_suite/score_general.py /tmp/bl_replay/*/ --out /tmp/bl_metrics
export AR_UE_BASE=/path/to/ue-benchmark-root
python benchmark_suite/run_ue_nvidia.py --views --maps Interior Interior_Lightmass /Engine/Maps/Templates/Template_Default /Engine/Maps/Templates/VR-Basic --out /tmp/ue_views
python benchmark_suite/score_general.py /tmp/ue_views --out /tmp/ue_metrics
```

UE tests include a separate native repeat, same-target RGB readback check, and three independent camera views per batch. The serial control uses a preallocated buffer plus the measured copy time. The reference includes PNG export. Compare medians within a workload and examine quality failures before interpreting any timings. Native temporal variation can dominate independent comparisons.

## UE 5.9 static captures

```python
setup = cli.configure_static_capture("static", tier="strict", warmup=32)
assert setup["ok"], setup
try:
    result = cli.render_static_batch("strict")
    assert result["ok"], result
    frames = cli.read_shm_frame(result)  # (4, 1080, 1920, 4)
finally:
    cli.configure_static_capture("off")
```

Use only for a fixed scene and camera. Warm each view and resolution before enabling fixed temporal sampling. The static option also freezes Lumen surface and world caches. These are editor-wide diagnostic controls, for a dedicated headless session. Always reset before animation, external edits or changing capture settings. The daemon disarms static sampling on scene mutations. Use the same tier and resolution as setup. The single-frame call is cli.render_nvidia("strict", engine="ue"). Balanced and relaxed both preserve full-resolution Tier0 on UE. The lower internal resolution preset failed quality checks on the official interiors. Batching renders four separate frames with two readback slots. Compare against a four-frame reference in the same order. Throughput per frame excludes initial warmup and differs from the wait for a full batch.

## Reproduce the earlier scene-specific experiments

```bash
export AR_AAA_SCENES=/path/to/aaa_scenes
export AR_BLENDER_BIN=/path/to/blender
export AR_BENCH_OUT=/tmp/ar_blender_results
export AR_UE_BASE=/path/to/ue-benchmark-root
python benchmark_suite/run_blender_nvidia.py
python benchmark_suite/score_nvidia.py "$AR_BENCH_OUT/Classroom"
python benchmark_suite/score_nvidia.py "$AR_BENCH_OUT/BMW27"
python benchmark_suite/run_ue_nvidia.py --out /tmp/ar_single
python benchmark_suite/score_nvidia.py /tmp/ar_single --out /tmp/ar_single_metrics
python benchmark_suite/run_ue_nvidia.py --batch --out /tmp/ar_batch
python benchmark_suite/score_nvidia.py /tmp/ar_batch --out /tmp/ar_batch_metrics
```

Use an idle GPU and fresh local result directories. The UE launcher may run as nobody and needs read access to this checkout. Reference PNG timings include encoding. SHM timing includes a client copy and excludes subsequent audit saves. Blender time covers the client call, UE time covers server processing plus copying. The benchmark measures steady-state render requests after editing. Initial base renders, move commands and setup are separate. Check each frame with evaluate_quality_tiers, and verify changed-region PSNR with the original WAM classifier. Always check achieved quality separately.

The offline score_nvidia.py experiment writes recommended.json beside summary.json. It selects the lowest median for each scene, workload, format and tier. At least five samples (five complete batches for UE batch mode) must all pass both grading systems. A null selection means there is no validated candidate for that combination. For strict edits use a full render. A faster balanced profile may also win relaxed. These choices are local to the tested camera, hardware, reference settings and edit sequence.

For UE strict diagnostics use run_ue_nvidia.py --settled --out /tmp/ar_settled followed by score_nvidia.py. This uses warmup=128, then 32 discarded render_static_batch("strict") calls after freezing, then two warmup pairs before measuring. Each test starts from a new warmup. The default readback="dual" queues two copies at a time. readback="sync" waits for each frame in turn. Do not assume that longer warmup always brings independent captures within one code value.

For a PNG-to-PNG transfer control, run the UE multiview command with --transfer in place of --views and a separate output directory. Each pose is rendered once. Both paths include that common synchronized capture and one independently timed export. The order alternates. Check max_rgba and native_std for every row of timing.json. This measures capture plus export from a shared target. It cannot establish equivalence between two independently simulated frames.
