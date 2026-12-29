# Contributing to AgentRender

Start from a full checkout. The SDK wheel contains the client and build recipes. Development tests, UE plugin sources and GPU benchmarks live in this repository.

## Local checks

Use a virtual environment with Python 3.9 or newer. These checks run without downloading any scenes.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]' build
python -m pytest -q -rs tests
python scripts/check_docs.py
python -m build
python scripts/check_sdk.py dist
```

Keep only the current build in `dist/`. Read the skip reasons. Linux contributors can follow [NVIDIA setup](docs/LINUX_NVIDIA.md) and [GPU validation](docs/VALIDATION.md). Apple Silicon contributors can build locally with `bash agentrender/native/build_metal.sh`. Do not commit generated binaries, scene backups, private projects or engine sources.

## Changing a renderer

- Provide a minimal failing example and test a fallback. Preserve scene state, shared meshes, render passes and user preferences. Invalidate cached pixels when changes can affect the whole image.
- Base decisions on observable work such as output dimensions, dirty regions, memory limits and device capabilities. Keep named cameras and scenario choices in benchmark fixtures. Avoid branches keyed on scene files, assets or benchmark order.
- Retain the public [quality checks](agentrender/metrics.py). Report skipped cases, slowdowns and unmeasured values. Document output format, freshness and cache state. Measure full jobs and individual stages separately.
- For speed claims, include the original renderer with matched settings, the last relevant SDK and the candidate. Keep a workload outside the tuning set. Record its selection before testing. Distinct filenames or a high average speedup do not establish generality.
- Separate correctness changes, benchmark changes and optimizations in the review description. Include the relevant tests, hardware and revisions. State what you could not run.

Use [private reporting](SECURITY.md) for sensitive issues. Include only redacted logs in public issues.
