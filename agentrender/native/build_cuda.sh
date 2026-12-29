#!/usr/bin/env bash
set -euo pipefail
native_dir="$(cd -- "$(dirname -- "$0")" && pwd)"
cuda_home="${CUDA_HOME:-/usr/local/cuda}"
# PTX permits forward-compatible JIT; override for a fixed deployment target.
cuda_arch="${AR_CUDA_ARCH:-compute_75}"
native_tmp="$(mktemp "${native_dir}/.cuda_build_XXXXXX.so")"
trap 'rm -f -- "$native_tmp"' EXIT
extra=()
if [[ ${AR_LIBDEFLATE:-0} == 1 ]]; then extra=(-DAR_LIBDEFLATE -l:libdeflate.so.0 -lz); fi
"${cuda_home}/bin/nvcc" -O3 -std=c++17 --shared -Xcompiler=-fPIC \
  -arch="${cuda_arch}" --cudart=shared \
  "${native_dir}/agentrender_cuda.cu" -lpng "${extra[@]}" \
  -Xlinker -rpath -Xlinker "${cuda_home}/lib64" \
  -o "${native_tmp}"
chmod 644 "${native_tmp}"
mv -- "${native_tmp}" "${native_dir}/libagentrender_cuda.so"
