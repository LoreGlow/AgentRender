"""
Apple Silicon Metal 3.1 Accelerator Plugin (macOS arm64)
========================================================
Wraps `libagentrender_metal.dylib` behind the pluggable `HardwareAccelerator`
interface so macOS/Apple Silicon optimizations are never hardcoded in daemons.

Works BOTH in Blender/standard Python (NumPy `ndarray`) AND UE5 embedded Python
(`RawRGBA8Buffer`, zero NumPy dependency!).
"""
import ctypes
import os
import sys
from typing import Any, Optional, Tuple

from .base import HardwareAccelerator, RawRGBA8Buffer

try:
    import numpy as _np
except Exception:
    _np = None


def _ptr_and_dims(buf: Any) -> Tuple[Any, int, int]:
    if isinstance(buf, RawRGBA8Buffer):
        return buf.buf, buf.w, buf.h
    if _np is not None and isinstance(buf, _np.ndarray):
        arr = _np.ascontiguousarray(buf, dtype=_np.uint8)
        h, w, _ = arr.shape
        return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)), int(w), int(h)
    raise TypeError(f"Unsupported RGBA8 buffer type: {type(buf)}")


class MetalAcceleratorPlugin(HardwareAccelerator):
    name = "metal"
    backend_type = "metal"
    platform_hint = "darwin"
    priority = 100

    def __init__(self) -> None:
        super().__init__()
        self._native = None
        self._lib: Optional[ctypes.CDLL] = None
        if sys.platform != "darwin":
            return

        # Try full NumPy-backed bridge first when NumPy is available; otherwise load dylib directly via ctypes!
        native_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "native")
        dylib_path = os.path.join(native_dir, "libagentrender_metal.dylib")
        metallib_path = os.path.join(native_dir, "kernels.metallib")

        if _np is not None:
            try:
                from ..native_bridge import MetalNativeAccelerator
                native = MetalNativeAccelerator()
                if native.available:
                    self._native = native
                    self._lib = native._lib
                    self._bind_extra_symbols(self._lib)
                    self.available = True
                    self.supports_rt = bool(native.supports_rt)
                    self.fast_tga_io = True
                    self.gpu_composite = True
                    self.device_name = native.device_name
                    return
            except Exception:
                pass

        # Pure-ctypes path (e.g. UE5 embedded Python without NumPy)
        if os.path.isfile(dylib_path) and os.path.isfile(metallib_path):
            try:
                lib = ctypes.CDLL(dylib_path)
                lib.ar_metal_init.argtypes = [ctypes.c_char_p]
                lib.ar_metal_init.restype = ctypes.c_int
                lib.ar_metal_supports_rt.argtypes = []
                lib.ar_metal_supports_rt.restype = ctypes.c_int
                lib.ar_metal_device_name.argtypes = []
                lib.ar_metal_device_name.restype = ctypes.c_char_p
                lib.ar_get_png_size.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
                lib.ar_get_png_size.restype = ctypes.c_int
                lib.ar_load_png_rgba8.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
                lib.ar_load_png_rgba8.restype = ctypes.c_int
                lib.ar_save_png_rgba8.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32, ctypes.c_uint32]
                lib.ar_save_png_rgba8.restype = ctypes.c_int
                lib.ar_metal_roi_composite_file.argtypes = [
                    ctypes.POINTER(ctypes.c_uint8), ctypes.c_uint32, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_char_p,
                    ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
                ]
                lib.ar_metal_roi_composite_file.restype = ctypes.c_int
                lib.ar_metal_lanczos3_upsample_file.argtypes = [
                    ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.POINTER(ctypes.c_uint8),
                ]
                lib.ar_metal_lanczos3_upsample_file.restype = ctypes.c_int
                self._bind_extra_symbols(lib)
                if lib.ar_metal_init(metallib_path.encode("utf-8")) == 0:
                    self._lib = lib
                    self.available = True
                    self.supports_rt = (lib.ar_metal_supports_rt() == 1)
                    self.fast_tga_io = True
                    self.gpu_composite = True
                    raw = lib.ar_metal_device_name()
                    self.device_name = raw.decode("utf-8", errors="replace") if raw else "Apple Metal GPU"
            except Exception:
                self.available = False

    @staticmethod
    def _bind_extra_symbols(lib: ctypes.CDLL) -> None:
        u8p = ctypes.POINTER(ctypes.c_uint8)
        lib.ar_metal_roi_composite_rgba8.argtypes = [
            u8p, ctypes.c_uint32, ctypes.c_uint32,
            u8p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int,
        ]
        lib.ar_metal_roi_composite_rgba8.restype = ctypes.c_int

        lib.ar_metal_lanczos3_upsample_rgba8.argtypes = [
            u8p, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_char_p,
            ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_float, u8p,
        ]
        lib.ar_metal_lanczos3_upsample_rgba8.restype = ctypes.c_int

        if hasattr(lib, "ar_metal_roi_upsample_composite_rgba8"):
            lib.ar_metal_roi_upsample_composite_rgba8.argtypes = [
                u8p, ctypes.c_uint32, ctypes.c_uint32,
                u8p, ctypes.c_uint32, ctypes.c_uint32,
                ctypes.c_char_p,
                ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_float,
            ]
            lib.ar_metal_roi_upsample_composite_rgba8.restype = ctypes.c_int

        if hasattr(lib, "ar_metal_roi_upsample_composite_file"):
            lib.ar_metal_roi_upsample_composite_file.argtypes = [
                u8p, ctypes.c_uint32, ctypes.c_uint32,
                ctypes.c_char_p, ctypes.c_char_p,
                ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
                ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int, ctypes.c_float,
            ]
            lib.ar_metal_roi_upsample_composite_file.restype = ctypes.c_int

    def get_image_size(self, path: str) -> Tuple[int, int]:
        if self._native is not None:
            return self._native.get_image_size(path)
        w, h = ctypes.c_uint32(0), ctypes.c_uint32(0)
        rc = self._lib.ar_get_png_size(path.encode("utf-8"), ctypes.byref(w), ctypes.byref(h))
        if rc != 0:
            raise RuntimeError(f"ar_get_png_size failed ({rc}) on {path}")
        return int(w.value), int(h.value)

    def load_png_rgba8(self, path: str) -> Any:
        if self._native is not None:
            return self._native.load_png_rgba8(path)
        w, h = self.get_image_size(path)
        n = w * h * 4
        buf = (ctypes.c_uint8 * n)()
        cw, ch = ctypes.c_uint32(w), ctypes.c_uint32(h)
        rc = self._lib.ar_load_png_rgba8(path.encode("utf-8"), buf, ctypes.c_size_t(n), ctypes.byref(cw), ctypes.byref(ch))
        if rc != 0:
            raise RuntimeError(f"ar_load_png_rgba8 failed ({rc}) on {path}")
        return RawRGBA8Buffer(buf, w, h)

    def save_png_rgba8(self, path: str, rgba8: Any) -> None:
        if not path:
            return
        if isinstance(rgba8, RawRGBA8Buffer):
            rc = self._lib.ar_save_png_rgba8(path.encode("utf-8"), rgba8.buf, ctypes.c_uint32(rgba8.w), ctypes.c_uint32(rgba8.h))
            if rc != 0:
                raise RuntimeError(f"ar_save_png_rgba8 failed ({rc}) on {path}")
            return
        self._native.save_png_rgba8(path, rgba8)

    def roi_composite_inplace(
        self,
        base_rgba8: Any,
        patch_path_or_buf: Any,
        out_path: Optional[str],
        roi: Tuple[float, float, float, float],
        inset: int = 2,
        feather: int = 10,
        compensate_spillover: bool = True,
    ) -> Any:
        bptr, bw, bh = _ptr_and_dims(base_rgba8)
        out_b = out_path.encode("utf-8") if out_path else b""
        if isinstance(patch_path_or_buf, str):
            rc = self._lib.ar_metal_roi_composite_file(
                bptr, bw, bh,
                patch_path_or_buf.encode("utf-8"),
                out_b,
                float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3]),
                int(inset), int(feather), 1 if compensate_spillover else 0,
            )
            if rc != 0:
                raise RuntimeError(f"ar_metal_roi_composite_file failed ({rc})")
            return base_rgba8
        # Direct in-memory zero-disk composite!
        pptr, pw, ph = _ptr_and_dims(patch_path_or_buf)
        rc = self._lib.ar_metal_roi_composite_rgba8(
            bptr, bw, bh,
            pptr, pw, ph,
            out_b,
            float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3]),
            int(inset), int(feather), 1 if compensate_spillover else 0,
        )
        if rc != 0:
            raise RuntimeError(f"ar_metal_roi_composite_rgba8 failed ({rc})")
        return base_rgba8

    def roi_composite_rgba8_inplace(
        self,
        base_rgba8: Any,
        patch_rgba8: Any,
        out_path: Optional[str],
        roi: Tuple[float, float, float, float],
        inset: int = 2,
        feather: int = 10,
        compensate_spillover: bool = True,
    ) -> Any:
        return self.roi_composite_inplace(
            base_rgba8, patch_rgba8, out_path, roi,
            inset=inset, feather=feather, compensate_spillover=compensate_spillover,
        )

    def roi_upsample_composite_inplace(
        self,
        base_rgba8: Any,
        patch_path_or_buf: Any,
        out_path: Optional[str],
        roi: Tuple[float, float, float, float],
        inset: int = 2,
        feather: int = 10,
        compensate_spillover: bool = False,
        sharpness: float = 0.06,
    ) -> Any:
        bptr, bw, bh = _ptr_and_dims(base_rgba8)
        out_b = out_path.encode("utf-8") if out_path else b""
        if isinstance(patch_path_or_buf, str):
            rc = self._lib.ar_metal_roi_upsample_composite_file(
                bptr, bw, bh,
                patch_path_or_buf.encode("utf-8"),
                out_b,
                float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3]),
                int(inset), int(feather), 1 if compensate_spillover else 0, float(sharpness),
            )
            if rc != 0:
                raise RuntimeError(f"ar_metal_roi_upsample_composite_file failed ({rc})")
            return base_rgba8
        pptr, pw, ph = _ptr_and_dims(patch_path_or_buf)
        rc = self._lib.ar_metal_roi_upsample_composite_rgba8(
            bptr, bw, bh,
            pptr, pw, ph,
            out_b,
            float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3]),
            int(inset), int(feather), 1 if compensate_spillover else 0, float(sharpness),
        )
        if rc != 0:
            raise RuntimeError(f"ar_metal_roi_upsample_composite_rgba8 failed ({rc})")
        return base_rgba8

    def lanczos3_upsample(
        self,
        src_path_or_buf: Any,
        out_path: Optional[str],
        target_w: int,
        target_h: int,
        sharpness: float = 0.07,
        return_array: bool = False,
        out_buf: Optional[Any] = None,
    ) -> Optional[Any]:
        tw, th = int(target_w), int(target_h)
        out_b = out_path.encode("utf-8") if out_path else b""
        ret_obj = None
        if out_buf is not None:
            ret_obj = out_buf
            out_ptr, _, _ = _ptr_and_dims(out_buf)
        elif return_array:
            if isinstance(src_path_or_buf, RawRGBA8Buffer) or _np is None:
                ret_obj = RawRGBA8Buffer((ctypes.c_uint8 * (tw * th * 4))(), tw, th)
                out_ptr = ret_obj.buf
            else:
                ret_obj = _np.empty((th, tw, 4), dtype=_np.uint8)
                out_ptr = ret_obj.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
        else:
            out_ptr = ctypes.POINTER(ctypes.c_uint8)()

        if isinstance(src_path_or_buf, str):
            rc = self._lib.ar_metal_lanczos3_upsample_file(
                src_path_or_buf.encode("utf-8"), out_b, tw, th, float(sharpness), out_ptr
            )
            if rc != 0:
                raise RuntimeError(f"ar_metal_lanczos3_upsample_file failed ({rc})")
        else:
            sptr, sw, sh = _ptr_and_dims(src_path_or_buf)
            rc = self._lib.ar_metal_lanczos3_upsample_rgba8(
                sptr, sw, sh, out_b, tw, th, float(sharpness), out_ptr
            )
            if rc != 0:
                raise RuntimeError(f"ar_metal_lanczos3_upsample_rgba8 failed ({rc})")
        return ret_obj

    def lanczos3_upsample_file(
        self, in_path: str, out_path: Optional[str], w: int, h: int, sharpness: float = 0.07, return_array: bool = False, out_buf: Optional[Any] = None
    ):
        return self.lanczos3_upsample(in_path, out_path, w, h, sharpness=sharpness, return_array=return_array, out_buf=out_buf)

    def lanczos3_upsample_rgba8(
        self, src: Any, out_path: Optional[str], w: int, h: int, sharpness: float = 0.07, return_array: bool = False, out_buf: Optional[Any] = None
    ):
        return self.lanczos3_upsample(src, out_path, w, h, sharpness=sharpness, return_array=return_array, out_buf=out_buf)

    def hybrid_reproj_fusion(self, *args, **kwargs):
        if self._native is None:
            raise RuntimeError("hybrid_reproj_fusion requires NumPy bridge.")
        return self._native.hybrid_reproj_fusion(*args, **kwargs)

    def rt_upload_mesh(self, verts: Any, tris: Any, tri_norms: Any) -> int:
        return self._native.rt_upload_mesh(verts, tris, tri_norms)

    def rt_build_tlas(self, tfms: Any, mids: Any, mats: Any) -> None:
        return self._native.rt_build_tlas(tfms, mids, mats)

    def rt_render(
        self,
        cam_24f: Any,
        lights_arr: Any,
        w: int,
        h: int,
        out_png_path: str,
        film_transparent: bool = False,
        enable_ao: bool = True,
        return_array: bool = False,
    ) -> Optional[Any]:
        return self._native.rt_render(
            cam_24f, lights_arr, w=w, h=h, out_png_path=out_png_path,
            film_transparent=film_transparent, enable_ao=enable_ao, return_array=return_array,
        )

    def __getattr__(self, item: str) -> Any:
        if self._native is not None:
            return getattr(self._native, item)
        raise AttributeError(f"'{type(self).__name__}' object has no attribute '{item}'")
