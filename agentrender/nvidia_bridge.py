"""Optional Linux CUDA image backend; independent of the Apple Metal backend.

The native library uses top-down straight RGBA8, matching PNG and the Metal bridge.
Build with native/build_cuda.sh. Missing libraries/devices leave ``available=False``.
"""
import ctypes
import os
import sys

import numpy as np

from .native_bridge import _validate_nonempty_path, _validate_rgba8_array


class NvidiaNativeAccelerator:
    supports_rt = False  # Rendering stays in Blender Cycles/OptiX.
    backend_name = "nvidia_cuda"

    def __init__(self):
        self.available = False
        self.device_name = "CUDA image compositor (device 0)"
        self.unavailable_reason = "Linux CUDA backend is not loaded"
        self._lib = None
        if sys.platform != "linux":
            return
        path = os.path.join(os.path.dirname(__file__), "native", "libagentrender_cuda.so")
        try:
            lib = ctypes.CDLL(path)
            ptr = ctypes.POINTER(ctypes.c_uint8)
            lib.ar_cuda_error.restype = ctypes.c_char_p
            signatures = {
                "ar_cuda_init": [],
                "ar_cuda_upsample": [ptr, ctypes.c_uint, ctypes.c_uint, ptr, ctypes.c_uint, ctypes.c_uint],
                "ar_cuda_size": [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint), ctypes.POINTER(ctypes.c_uint)],
                "ar_cuda_load": [ctypes.c_char_p, ptr, ctypes.c_size_t],
                "ar_cuda_save": [ctypes.c_char_p, ptr, ctypes.c_uint, ctypes.c_uint],
                "ar_cuda_composite": [ptr, ctypes.c_uint, ctypes.c_uint, ctypes.c_char_p, ctypes.c_char_p,
                                      *([ctypes.c_float] * 4), ctypes.c_uint, ctypes.c_uint],
            }
            for name, args in signatures.items():
                fn = getattr(lib, name)
                fn.argtypes = args
                fn.restype = ctypes.c_int
            if hasattr(lib, "ar_cuda_tga_into"):
                lib.ar_cuda_tga_into.argtypes = [ctypes.c_char_p, ptr, ctypes.c_uint, ctypes.c_uint]
                lib.ar_cuda_tga_into.restype = ctypes.c_int
            self._lib = lib
            self._check(lib.ar_cuda_init())
            self.available = True
            self.unavailable_reason = ""
        except (OSError, RuntimeError) as exc:
            self.unavailable_reason = str(exc)
            self._lib = None

    def _check(self, rc):
        if rc:
            message = self._lib.ar_cuda_error()
            raise RuntimeError(message.decode("utf-8", errors="replace") if message else "CUDA image operation failed")

    def _require_available(self):
        if not self.available:
            raise RuntimeError(self.unavailable_reason)

    def get_image_size(self, path):
        self._require_available()
        w, h = ctypes.c_uint(), ctypes.c_uint()
        self._check(self._lib.ar_cuda_size(_validate_nonempty_path(path, must_exist=True), ctypes.byref(w), ctypes.byref(h)))
        return w.value, h.value

    def load_png_rgba8(self, path):
        w, h = self.get_image_size(path)
        arr = np.empty((h, w, 4), dtype=np.uint8)
        self._check(self._lib.ar_cuda_load(os.fsencode(path), arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), arr.nbytes))
        return arr

    def load_tga_into(self, path, dst):
        self._require_available()
        if _validate_rgba8_array(dst) is not dst or not dst.flags.writeable:
            raise ValueError("TGA output must be contiguous and writable")
        h, w, _ = dst.shape
        if not hasattr(self._lib, "ar_cuda_tga_into"):
            np.copyto(dst, self.load_png_rgba8(path))
            return
        self._check(self._lib.ar_cuda_tga_into(_validate_nonempty_path(path, must_exist=True),
                    dst.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h))

    def save_png_rgba8(self, path, arr):
        self._require_available()
        arr = _validate_rgba8_array(arr, "image")
        h, w, _ = arr.shape
        self._check(self._lib.ar_cuda_save(_validate_nonempty_path(path), arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h))

    def roi_composite_inplace(self, arr, patch_path, out_path, roi, inset=2, feather=8, compensate_spillover=False):
        self._require_available()
        arr = _validate_rgba8_array(arr, "image")
        values = np.asarray(roi, dtype=np.float64)
        if values.shape != (4,) or not np.isfinite(values).all() or not (0 <= values[0] < values[2] <= 1 and 0 <= values[1] < values[3] <= 1):
            raise ValueError("ROI must be a finite normalized nonempty rectangle")
        if not isinstance(inset, int) or not isinstance(feather, int) or not (0 <= inset <= 16384 and 0 <= feather <= 16384):
            raise ValueError("inset and feather must be integers in [0, 16384]")
        if compensate_spillover:
            raise ValueError("CUDA compositor does not implement harmonic spillover; use uncropped compositor output")
        h, w, _ = arr.shape
        self._check(self._lib.ar_cuda_composite(
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), w, h,
            _validate_nonempty_path(patch_path, must_exist=True),
            _validate_nonempty_path(out_path) if out_path else None,
            *map(float, values), inset, feather))
        return arr

    def upsample_rgba8(self, arr, width, height):
        """CUDA Lanczos-3 preview resize; returns top-down straight RGBA8."""
        self._require_available()
        arr = _validate_rgba8_array(arr, "image")
        h, w, _ = arr.shape
        if any(isinstance(v, bool) or not isinstance(v, int) for v in (width, height)) or not (w <= width <= 16384 and h <= height <= 16384):
            raise ValueError("Output dimensions must be integers between input size and 16384")
        out = np.empty((height, width, 4), dtype=np.uint8)
        ptr = ctypes.POINTER(ctypes.c_uint8)
        self._check(self._lib.ar_cuda_upsample(arr.ctypes.data_as(ptr), w, h, out.ctypes.data_as(ptr), width, height))
        return out
