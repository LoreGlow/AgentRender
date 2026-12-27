"""
NVIDIA CUDA / OptiX Accelerator Plugin Stub (Linux / Windows)
=============================================================
Pluggable drop-in hook for NVIDIA GPUs. Automatically probes for a compiled
`libagentrender_cuda.{so,dll}` (or CuPy runtime). When unavailable, reports
`available = False` so `AcceleratorRegistry` seamlessly falls back to the next
registered plugin (e.g. `CPUFallbackAccelerator`).
"""
import os
import sys
from typing import Any, Optional, Tuple

from .base import HardwareAccelerator


class CUDAAcceleratorPlugin(HardwareAccelerator):
    name = "cuda"
    backend_type = "cuda"
    platform_hint = "linux"
    priority = 95

    def __init__(self) -> None:
        super().__init__()
        if sys.platform == "darwin":
            return
        # Probe for optional compiled native CUDA/OptiX shared library
        ext = ".dll" if sys.platform == "win32" else ".so"
        lib_path = os.path.join(os.path.dirname(__file__), "..", "native", f"libagentrender_cuda{ext}")
        if os.path.isfile(lib_path):
            # Future native ctypes binding loads here
            self.device_name = "NVIDIA CUDA/OptiX GPU"
            self.available = False  # Enable once native CUDA kernel dylib is compiled

    def get_image_size(self, path: str) -> Tuple[int, int]:
        raise NotImplementedError("CUDA native library not compiled on this host.")

    def load_png_rgba8(self, path: str) -> Any:
        raise NotImplementedError("CUDA native library not compiled on this host.")

    def save_png_rgba8(self, path: str, rgba8: Any) -> None:
        raise NotImplementedError("CUDA native library not compiled on this host.")

    def roi_composite_inplace(self, base_rgba8: Any, patch_path_or_buf: Any, out_path: Optional[str], roi: Tuple[float, float, float, float], inset: int = 2, feather: int = 10, compensate_spillover: bool = True) -> Any:
        raise NotImplementedError("CUDA native library not compiled on this host.")

    def lanczos3_upsample(self, src_path_or_buf: Any, out_path: Optional[str], target_w: int, target_h: int, sharpness: float = 0.07, return_array: bool = False, out_buf: Optional[Any] = None) -> Optional[Any]:
        raise NotImplementedError("CUDA native library not compiled on this host.")
