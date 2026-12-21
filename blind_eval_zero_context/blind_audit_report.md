# Independent Zero-Context Blind Evaluation Report (`AgentRender v3.0`)

**Environment:** Apple M5 / 16 GB Unified Memory, Blender 4.5.17 LTS + Native `libagentrender_metal.dylib`
**Unseen Test Assets Constructed from Scratch (Zero Prior Context):**
- `unseen_cyber_temple.blend`: 440 objects (420 instanced colonnade/tile/crystal meshes + dielectric refractive glass domes + brushed metallic gold pedestal + neon emissive ring + multiple lights + animated hero + unannounced `+0.541 m` floating defect).
- `unseen_shrine_raw.glb` & `unseen_shrine_raw.obj`: Raw exported 3D geometry with **zero cameras** and **zero lights**.

---

## 1. Blind Test Results Summary (Zero Pre-Existing Cache)

| Blind Test | Baseline (`M0_CLI` / `M0_GPU`) | **`AgentRender v3.0`** | **Speedup (`vs GPU` / `vs CLI`)** | Fidelity (`PSNR` / `SSIM`) |
| :--- | :---: | :---: | :---: | :---: |
| **Test 1: 11-Step Autonomous Workflow** *(960×540, 7 path-traced + 2 WB + 2 Semantic)* | `60.55s` / `26.06s` | **`9.12s`** *(+0.72s cold spawn)* | **`2.86×`** / **`6.64×`** | Mean ROI `32.68 dB` / **`0.9920`** |
| **Test 2A: 1080p Cold Full Still** *(1920×1080 @ 64 spp)* | `61.09s` / `14.26s` | **`4.05s`** | **`3.52×`** / **`15.09×`** | **`36.80 dB`** / **`0.9972`** *(native diag `40.11 dB`)* |
| **Test 2B: 1080p Local ROI Edit** *(1920×1080 @ 64 spp)* | `63.10s` / `14.39s` | **`1.03s`** *(10.8% area)* | **`13.94×`** / **`61.15×`** | ROI **`39.80 dB`** / Seam **`43.69 dB` / `0.9994`** |
| **Test 3A: 720p 12-Frame Static-Cam Video** *(`mode="video_auto"`)* | — / `43.62s` | **`7.70s`** *(`video_temporal_roi`)* | **`5.66×`** *(vs GPU)* | `31.99 dB` / **`0.9905`** |
| **Test 3B: 720p 12-Frame Moving-Cam Orbit** *(`mode="video_auto"`)* | — / `41.87s` | **`7.52s`** *(`video_hybrid_metal`)* | **`5.57×`** *(vs GPU)* | `30.91 dB` / **`0.9881`** |
| **Test 4A: Raw `.glb` Auto-Ingest** *(no camera, no lights)* | — | Spawn+Ingest **`0.71s`**, 1080p **`1.07s`** | Auto-framed + 3-point studio lit | `non_black_frac = 1.0` |
| **Test 4B: Raw `.obj` Hot-Load** *(438 unique meshes)* | — | Hot-load+Batch **`0.14s`**, 540p **`0.66s`** | `438 → 5` objects via Tier-B batch | `non_black_frac = 1.0` |

---

## 2. Audit Findings & Edge-Case Notes
1. **No Scene Overfitting or Hardcoding**: `compact_static_graph` automatically collapsed `440 → 26` objects via Tier-A Geometry-Nodes GPU instancing (`19.12 ms`) on `.blend`, and `438 → 5` objects via Tier-B static batching (`143.94 ms`) on `.obj`.
2. **Autonomous Spatial Grounding**: Without knowing object coordinates beforehand, `verify_spatial` detected `initial_gap_z = +0.541 m` in `3.4 ms` and grounded `Cyber_Relic_Core` onto `Sanctum_Pedestal` (`final_gap_z = -0.001 m`).
3. **Boundary Condition Observed**: On Test 1 Step 9 (increasing an unshielded `260 W` point light illuminating `34.2%` of the room), localized ROI rendering achieved `29.99 dB / SSIM 0.9860` due to wide-area indirect bounce outside the ROI box; all geometric and dielectric glass material edits achieved `32.78–39.80 dB / SSIM 0.9925–0.9994`.

Raw JSON logs: `results_test1_11step.json`, `results_test2_1080p.json`, `results_test3_and_test4.json`.
