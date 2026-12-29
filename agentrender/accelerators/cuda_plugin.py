"""Linux CUDA image backend registered alongside Metal and CPU accelerators."""
import ctypes
import os
import tempfile

from .base import HardwareAccelerator, RawRGBA8Buffer


class CUDAAcceleratorPlugin(HardwareAccelerator):
    name = "cuda"
    backend_type = "cuda"
    backend_name = "nvidia_cuda"
    platform_hint = "linux"
    priority = 95

    def __init__(self):
        super().__init__()
        self.native = None
        self.unavailable_reason = "CUDA backend requires Linux and a compiled native library"
        try:
            from ..nvidia_bridge import NvidiaNativeAccelerator
            self.native = NvidiaNativeAccelerator()
        except ImportError as exc:
            try:
                from ..cuda_raw_bridge import NvidiaRawAccelerator
                self.native = NvidiaRawAccelerator()
            except ImportError:
                self.unavailable_reason = str(exc)
                return
        self.available = self.native.available
        self.unavailable_reason = self.native.unavailable_reason
        self.device_name = self.native.device_name
        self.fast_tga_io = self.available
        self.gpu_composite = self.available

    def _array(self, value):
        if getattr(self.native, "raw_buffers", False):
            return value
        if isinstance(value, RawRGBA8Buffer):
            import numpy as np
            return np.ctypeslib.as_array(value.buf).reshape(value.h, value.w, 4)
        return value

    def get_image_size(self, path):
        return self.native.get_image_size(path)

    def load_png_rgba8(self, path):
        return self.native.load_png_rgba8(path)

    def save_png_rgba8(self, path, rgba8):
        return self.native.save_png_rgba8(path, self._array(rgba8))

    def roi_composite_inplace(self, base_rgba8, patch_path_or_buf, out_path, roi,
                              inset=2, feather=10, compensate_spillover=False):
        # Harmonic spillover is unavailable; callers must use uncropped compositor patches.
        temporary = None
        if not isinstance(patch_path_or_buf, (str, bytes, os.PathLike)):
            fd, temporary = tempfile.mkstemp(suffix=".png")
            os.close(fd)
            try:
                self.save_png_rgba8(temporary, patch_path_or_buf)
            except Exception:
                os.unlink(temporary)
                raise
            patch_path_or_buf = temporary
        try:
            return self.native.roi_composite_inplace(self._array(base_rgba8), patch_path_or_buf,
                out_path, roi, inset=inset, feather=feather,
                compensate_spillover=compensate_spillover)
        finally:
            if temporary is not None:
                os.unlink(temporary)

    def upsample_rgba8(self, arr, width, height):
        return self.native.upsample_rgba8(self._array(arr), width, height)

    def lanczos3_upsample(self, src_path_or_buf, out_path, target_w, target_h,
                          sharpness=.07, return_array=False, out_buf=None):
        src = (self.load_png_rgba8(src_path_or_buf) if isinstance(src_path_or_buf, (str, bytes, os.PathLike))
               else self._array(src_path_or_buf))
        result = self.upsample_rgba8(src, target_w, target_h)
        if out_buf is not None:
            if isinstance(out_buf, RawRGBA8Buffer) and isinstance(result, RawRGBA8Buffer):
                if (out_buf.w, out_buf.h) != (result.w, result.h):
                    raise ValueError("Output buffer dimensions do not match")
                ctypes.memmove(out_buf.buf, result.buf, result.nbytes)
            else:
                import numpy as np
                np.copyto(self._array(out_buf), result)
        if out_path:
            self.save_png_rgba8(out_path, result)
        return result if return_array else None

    def roi_upsample_composite_inplace(self, base_rgba8, patch_path_or_buf, out_path,
                                       roi, inset=2, feather=10,
                                       compensate_spillover=False, sharpness=.06):
        base = self._array(base_rgba8)
        h, w = (base.h, base.w) if isinstance(base, RawRGBA8Buffer) else base.shape[:2]
        width = max(1, round(roi[2]*w)-round(roi[0]*w))
        height = max(1, round(roi[3]*h)-round(roi[1]*h))
        src = (self.load_png_rgba8(patch_path_or_buf)
               if isinstance(patch_path_or_buf, (str, bytes, os.PathLike))
               else self._array(patch_path_or_buf))
        src_shape = (src.h, src.w) if isinstance(src, RawRGBA8Buffer) else src.shape[:2]
        if src_shape == (h, w):
            # Uncropped compositor patches use full-frame upsampling.
            width, height = w, h
        patch = self.upsample_rgba8(src, width, height)
        fd, path = tempfile.mkstemp(suffix='.png')
        os.close(fd)
        try:
            self.save_png_rgba8(path, patch)
            return self.roi_composite_inplace(base, path, out_path, roi, inset, feather,
                                              compensate_spillover)
        finally:
            os.unlink(path)
