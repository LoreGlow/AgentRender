# AgentRender 5.3.0a3 · validation / 验证

**Development snapshot. Release blocked.** The measurements below cover two Blender scenes, two UE interior maps and three game templates on one Linux NVIDIA host. These are known workloads. Claims about unseen scenes and other GPU families need independent runs.

**开发快照，未通过发布验收。** 现有场景用于回归检查，无法代表所有游戏项目。PNG、编辑与动画、同帧导出、独立重绘和游戏观察分别计时。不可将不同环节的倍数连乘。

## Measurements / 实测

Linux x86-64, NVIDIA RPBZZZ6 (driver 580.126.20), Blender 4.5.3, UE 5.9 Vulkan, Python 3.12.8. The run enabled `AR_LIBDEFLATE=1` and used separately launched stages with matching local libraries and temporary UE projects. It did not run the GitHub release workflow. The alpha.1 reference comes from [96802b8](https://github.com/LoreGlow/AgentRender/commit/96802b86f071f555987c7241845efa40beca4b42). [Download per-scene timings and failures](alpha3-timings.csv).

### Blender

Classroom and BMW27 GPU, mean milliseconds per independent PNG. The ratios in parentheses share the original OptiX reference. All three non-reference arms passed 20/20 frames per tier. Ratios are computed before rounding.

| Tier | Original OptiX | Persistent Data | alpha.1 | alpha.3 candidate |
|---|---:|---:|---:|---:|
| strict | 2192.84 | 1090.36 (2.01×) | 1300.50 (1.69×) | 1088.52 (2.01×) |
| balanced | 1287.47 | 526.30 (2.45×) | 505.51 (2.55×) | 372.80 (3.45×) |
| relaxed | 1252.10 | 525.74 (2.38×) | 502.73 (2.49×) | 349.91 (3.58×) |

Strict is within 0.2% of native Persistent Data here. Balanced and relaxed use the same default quality settings. Their timing difference alone gives no evidence of a faster relaxed algorithm.

Shared-memory agent workloads versus alpha.1 passed 20/20 strict, 20/20 balanced and 24/24 relaxed tasks. Total time ratios were 1.09×, 1.23× and 1.34×. **BMW27 strict regressed 1.5%** (14.12 to 14.33 seconds over ten tasks). Both scenes promoted non-strict edit requests to full renders because of compositor or camera effects. There is no isolated ROI speedup claim. The relaxed three-frame batch ran 1.37× as fast as alpha.1 across four jobs.

三档全帧 PNG 均通过。严格档与原生开启持久化的耗时接近。编辑任务包含自动回退，不能用来证明纯局部重绘的速度。三帧动画只覆盖短序列，未验证视频编码和时间一致性。

### Unreal Engine

**Same-target export** passed 36/36 exact RGBA comparisons across Interior and Interior_Lightmass. The candidate averaged 17.58 ms versus 242.77 ms for UE's native export (13.81×). These measurements exclude capture.

**Independent rerender** results for the same candidate are below. Each cell contains mean native and candidate milliseconds per request. The control and candidate each passed 0/24 per tier. No independent speedup qualified. The balanced and relaxed scores share one set of captures.

| Map | strict | balanced | relaxed |
|---|---:|---:|---:|
| Interior | 276.5 / 31.3 | 271.7 / 27.6 | 271.7 / 27.6 |
| Interior_Lightmass | 258.6 / 42.4 | 252.6 / 25.4 | 252.6 / 25.4 |

Without replay, reversing the map order changed Interior's shutter from 6.7272 to 0.064. The retained comparison used matching cameras and exposures across versions. Earlier runs with a different exposure or a different CUDA binary were excluded. Native temporal variability is measurable. In this paired run the descriptive intervals for additional SSIM loss were positive for both maps, so the results do not establish equivalent visual quality.

A separate fixed-sample diagnostic passed 6/12 strict, 6/12 balanced and 12/12 relaxed. The camera setup and sampling policy differed. These pairs are excluded from the table and the release decision.

同帧导出验证了读回与编码。独立重绘的三档画质均未通过，原生重复采集也失败。候选还有额外误差，不能把差异全部归因于引擎波动。固定采样结果只用于定位问题。

### Game observation / 游戏读帧

All nine verification comparisons were exact. Each measured mode published 50 frames per template with zero producer skips. Each cell shows **client observations out of 50** and frame age **P50 / P95 in ms**. The latest-frame client may miss published frames. The short windows and fixed phase order limit comparisons.

| UE template | Async | Pipelined | Immediate |
|---|---:|---:|---:|
| First Person | 47 · 49.6 / 57.3 | 49 · 18.5 / 20.9 | 50 · 11.3 / 13.7 |
| Third Person | 48 · 20.5 / 22.8 | 49 · 7.4 / 8.6 | 50 · 12.1 / 13.5 |
| Top Down | 48 · 22.0 / 24.3 | 49 · 16.1 / 19.7 | 50 · 11.0 / 12.7 |

表中分别为客户端实读帧数、帧龄中位数和第 95 百分位。即时读取在三个模板中均观察到 50/50 帧。读到最新画面、游戏帧率和执行动作到画面响应的延迟需要分别测量。

## Reproduce / 复现

Use the full Git history, a fresh output directory per run, a trusted user account with access to the GPU, and disposable project copies. Follow the [build and configuration guide](LOCAL_BUILDS.md#运行正式验收) for the JSON fields. The project should start without AgentRender plugin links. The runner builds and activates each version and removes its links on exit. If interrupted, inspect the build status and roll back using the config in the affected stage. Keep original scene files and SDK build logs locally. The full run uses 12 UE triplets per profile and map by default. Set `ue_repeats` to an even value of at least 6 for shorter diagnostics.

```bash
python -m pip install -e '.[dev]'
agentrender doctor
agentrender setup --auto
agentrender doctor --require blender ue cuda
python benchmark_suite/release_gate.py --config "$AR_NVIDIA_BENCHMARK_CONFIG" --out "$WORK/full"
```

The first command for diagnostics inventories the host without starting an editor. `--require` sets the checks that determine the exit status. Requiring CUDA loads the configured library. Editor checks verify executable discovery only. Review paths before sharing output.

For a Blender-only diagnostic, add `--blender-only`. This needs only the `blender` and `blender_scenes` keys. A successful subset cannot authorize release. The full run records `decision.json`, `provenance.json`, `optix.json` and each UE stage's `audit.json`. After a complete run, export the per-scene timing table with `python benchmark_suite/validation_csv.py "$WORK/full" --out timings.csv`. Check exit codes and require a fresh affirmative decision for a complete run. Missing data or an interrupted run never count as a pass.

The pinned alpha.1 SDK loads its CUDA library from its own package directory. Reuse that entire baseline directory across engines. Overriding `AR_CUDA_LIB` alone cannot select another alpha.1 library.

For the current SDK alone, activate its matching plugins in a test project and point `AR_UE_BASE` at the directory containing the editor launcher.

```bash
python benchmark_suite/run_ue_nvidia.py --audit --repeats 12 --project "$TEST_PROJECT" --out "$WORK/ue"
python benchmark_suite/ue_audit.py "$WORK/ue" --output "$WORK/ue-result.json"
```

A failed quality check writes the report and exits 1. To compare SDKs in separate projects, use the matching SDK, CUDA library and plugin for each. Pass `--reference-setup "$WORK/ue/setup.json"` on the second capture. The offline audit reads original PNGs from their recorded directories. Relative timing after copying or replacing the originals has no evidentiary value.

To profile standalone games, activate AgentRenderViewport in each project. Use projects with different names. Each game runs separately.

```bash
python benchmark_suite/run_game_bench.py --editor "$AR_UE_EDITOR_BIN" \
  --projects "$FIRST_PERSON" "$THIRD_PERSON" "$TOP_DOWN" --out "$WORK/games"
```

## Protocol / 验收规则

- **Blender PNG** uses independent Blender processes, 1280 × 720 at eight samples, two rounds of five lenses, and reversed order. Include the first render and output. Exclude process startup and loading. Strict uses one CPU thread across arms. The other tiers use 16. Native uses stock Cycles OptiX with Persistent Data off. Include a native Persistent Data control and two SDKs. Report total reference time divided by total candidate time.
- **Blender agent tasks** compare SDKs using shared memory. Match view changes, object edits and device lists. Hash the selected edits. The relaxed workload adds one three-frame camera animation per scene per round. Frame checks do not measure video compression or temporal stability. A custom strict worker with a different thread budget is diagnostic only.
- **UE export** captures once per view at 1920 × 1080. Alternate export order. Decode both PNGs and compare RGBA including alpha. Capture time stays separate.
- **UE rerender** warms 32 captures per profile and discards two triplets. The native anchor sits between a second native capture and the candidate. Swap the two sides every triplet. Time the client request through a completed PNG. The strict profile uses deterministic rendering flags. Balanced and relaxed apply different thresholds to the same full-quality images. The native repeat and candidate must each pass every pair. Fixed sample indices are a separate diagnostic.
- **Uncertainty** uses adjacent reversed-order triplets as blocks. At six or more blocks, resample blocks 4,000 times with a fixed seed and report a descriptive 95% percentile interval for excess MAE and SSIM loss. A positive value indicates additional candidate error. A small interval cannot establish equivalence or generality. Never subtract noise from the acceptance thresholds.
- **Release** requires at least two scenes per engine, complete trials, passing candidate quality, passing native UE repeats, exact UE transfers and a lower aggregate time in each required group. Report individual scene regressions even when the group improves. For failed groups, the CSV leaves the quality-qualified `speedup` field blank. The README reports raw timing ratios from `reference_ms / arm_ms` alongside the quality outcome. These ratios cannot certify a release. The SDK workflow checks the installed wheel on a trusted GPU runner before publishing.
- **Game observation** runs UE with Vulkan in standalone offscreen mode at 1280 × 720. Each measured mode has 50 publication checks. Compare three verification frames against synchronous reads. Measure frame age from submission through the client's copy. These windows do not measure action-to-photon latency or gameplay speedup.

[Quality implementation](../agentrender/metrics.py) · [Release checks](../benchmark_suite/release_gate.py) · [UE audit](../benchmark_suite/ue_audit.py) · [Previous snapshot](RELEASE_5_3_ALPHA_2.md)

| Tier | Required image checks |
|---|---|
| strict | Maximum absolute RGBA channel difference ≤ 1 |
| balanced | SSIM ≥ 0.995, PSNR ≥ 40 dB, error fraction over 20 ≤ 0.0001, max alpha error ≤ 1. Nonempty edit regions also need SSIM ≥ 0.99, PSNR ≥ 35 dB and fraction ≤ 0.001. |
| relaxed | SSIM ≥ 0.99 |
