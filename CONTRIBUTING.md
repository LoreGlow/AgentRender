# Contributing to AgentRender

Thank you for your interest in contributing to **AgentRender**!

## Development Setup

```bash
# 1. Compile native Apple Metal 3.1 shaders & C++/ObjC++ library (Apple Silicon macOS)
bash agentrender/native/build_metal.sh

# 2. Install editable package with dev dependencies
pip install -e ".[dev]"

# 3. Run the full unit & live-daemon regression test suite (~6s)
python3 -m unittest discover -s tests -v
```

## Engineering & Benchmark Standards

1. **Zero Silent Approximation**: Never alter resolution, sample count, or bounce depth in `quality_mode="strict"`. Perceptual approximations belong exclusively in `quality_mode="fast"` and must be reported in telemetry.
2. **Authoritative Cache Invalidation**: Any change to resolution, frame, camera, lighting, world shader, `samples`, `motion_blur`, or `adaptive_threshold` must invalidate ROI caches and promote to full-frame rendering.
3. **Non-Destructive Scene Operations**: Never delete user `bpy.data.objects` or mutate shared mesh `DATA` material slots when editing a single instance.
4. **Reproducible Benchmarks**: All benchmark PRs must report against a matched `M0_PersistGPU` baseline (`use_persistent_data=True`, GPU OIDN, GPU Compositor) using one-way forward edits, 11×11 Gaussian sliding-window SSIM, and fixed RNG seeds.
