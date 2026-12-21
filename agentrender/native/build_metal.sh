#!/usr/bin/env bash
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
xcrun -sdk macosx metal -std=metal3.1 -O3 -c "$DIR/kernels.metal" -o "$DIR/kernels.air"
xcrun -sdk macosx metallib "$DIR/kernels.air" -o "$DIR/kernels.metallib"
rm -f "$DIR/kernels.air"
clang++ -O3 -std=c++17 -fobjc-arc -dynamiclib \
  -Wl,-install_name,@rpath/libagentrender_metal.dylib \
  "$DIR/agentrender_metal.mm" \
  -lz -framework Foundation -framework Metal -framework CoreGraphics -framework ImageIO \
  -o "$DIR/libagentrender_metal.dylib"
echo "[AgentRender:Native v4.0] Built $DIR/kernels.metallib and $DIR/libagentrender_metal.dylib"
