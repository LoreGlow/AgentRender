"""ctypes CUDA image operations for UE's Python without NumPy."""
import ctypes
import math
import os
from pathlib import Path
from .accelerators.base import RawRGBA8Buffer


class NvidiaRawAccelerator:
    raw_buffers = True

    def __init__(self):
        self.available = False
        self.device_name = 'NVIDIA CUDA image compositor (device 0)'
        self.unavailable_reason = ''
        try:
            self.lib = ctypes.CDLL(str(Path(__file__).parent/'native/libagentrender_cuda.so'))
            ptr = ctypes.POINTER(ctypes.c_uint8)
            signatures = {
                'ar_cuda_init': [],
                'ar_cuda_upsample': [ptr,ctypes.c_uint,ctypes.c_uint,ptr,ctypes.c_uint,ctypes.c_uint],
                'ar_cuda_size': [ctypes.c_char_p,ctypes.POINTER(ctypes.c_uint),ctypes.POINTER(ctypes.c_uint)],
                'ar_cuda_load': [ctypes.c_char_p,ptr,ctypes.c_size_t],
                'ar_cuda_save': [ctypes.c_char_p,ptr,ctypes.c_uint,ctypes.c_uint],
                'ar_cuda_composite': [ptr,ctypes.c_uint,ctypes.c_uint,ctypes.c_char_p,ctypes.c_char_p,*([ctypes.c_float]*4),ctypes.c_uint,ctypes.c_uint],
            }
            self.lib.ar_cuda_error.restype = ctypes.c_char_p
            for name,args in signatures.items():
                fn=getattr(self.lib,name);fn.argtypes=args;fn.restype=ctypes.c_int
            self._check(self.lib.ar_cuda_init());self.available=True
        except (OSError,RuntimeError) as error:self.unavailable_reason=str(error)

    def _check(self, code):
        if code:
            message=self.lib.ar_cuda_error()
            raise RuntimeError(message.decode(errors='replace') if message else 'CUDA operation failed')

    @staticmethod
    def _buffer(value):
        if not isinstance(value,RawRGBA8Buffer) or value.w<=0 or value.h<=0 or ctypes.sizeof(value.buf)<value.nbytes:
            raise ValueError('Expected a nonempty RGBA8 ctypes buffer with valid dimensions')
        return value

    @staticmethod
    def _path(path):
        if not path:raise ValueError('Image path must be nonempty')
        encoded = os.fsencode(path)
        if b'\0' in encoded:
            raise ValueError('Image path must not contain NUL bytes')
        return encoded

    @staticmethod
    def allocate(w,h):
        w,h=int(w),int(h)
        if w<=0 or h<=0:raise ValueError('Image dimensions must be positive')
        return RawRGBA8Buffer((ctypes.c_uint8*(w*h*4))(),w,h)

    def get_image_size(self,path):
        w,h=ctypes.c_uint(),ctypes.c_uint()
        self._check(self.lib.ar_cuda_size(self._path(path),ctypes.byref(w),ctypes.byref(h)))
        return w.value,h.value

    def load_png_rgba8(self,path):
        out=self.allocate(*self.get_image_size(path))
        self._check(self.lib.ar_cuda_load(self._path(path),out.buf,out.nbytes));return out

    def save_png_rgba8(self,path,value):
        value=self._buffer(value)
        self._check(self.lib.ar_cuda_save(self._path(path),value.buf,value.w,value.h))

    def upsample_rgba8(self,value,w,h):
        value=self._buffer(value);out=self.allocate(w,h)
        self._check(self.lib.ar_cuda_upsample(value.buf,value.w,value.h,out.buf,out.w,out.h));return out

    def roi_composite_inplace(self,value,patch,path,roi,inset=2,feather=8,compensate_spillover=False):
        value=self._buffer(value)
        if compensate_spillover:raise ValueError('CUDA compositor does not implement harmonic spillover')
        if len(roi)!=4 or not all(math.isfinite(x) for x in roi) or not (0<=roi[0]<roi[2]<=1 and 0<=roi[1]<roi[3]<=1):
            raise ValueError('ROI must be a normalized nonempty rectangle')
        if not isinstance(inset,int) or not isinstance(feather,int) or not (0<=inset<=16384 and 0<=feather<=16384):
            raise ValueError('Invalid feather/inset')
        self._check(self.lib.ar_cuda_composite(value.buf,value.w,value.h,self._path(patch),os.fsencode(path) if path else None,*roi,inset,feather))
        return value
