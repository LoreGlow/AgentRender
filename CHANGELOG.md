# Changelog

## 5.3.0a3 (unreleased)

- Added a [validation protocol](docs/VALIDATION.md) with separate SDK builds, independent UE rerenders, native repeat controls and camera replay. Fixed-time experiments cannot pass the release gate.
- Added game viewport observation measurements for producer throughput, client coverage and frame age.
- Added `agentrender doctor` for JSON environment checks. A status query on a fresh installation works without creating a build directory.
- Added CPU checks on pull requests, offline documentation checks and verification of SDK source contents. Removed tracked native builds and a Blender autosave from the current tree.

## 5.3.0a2

The [previous benchmark snapshot](docs/RELEASE_5_3_ALPHA_2.md) covers OptiX PNG renders, UE export and experimental Vulkan readback. Its transfer results exclude scene capture.
