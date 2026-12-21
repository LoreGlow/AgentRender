"""
AgentRender v4.0 Native Metal GPU + Hardware Ray-Tracing Bridge (ctypes)
========================================================================
Loads `libagentrender_metal.dylib` + `kernels.metallib` on Apple Silicon macOS with
strict pre-call boundary/shape/type validation for memory safety:
  1. Straight-Alpha RGBA8 8-Core Parallel Deflate PNG Encode & Direct Lossless Decode
  2. < 1 ms Straight-Alpha GPU Cosine-Feathered + Harmonic Spillover ROI Compositing
  3. < 8 ms Hole-Free Backward 3D Depth Reprojection + 3x3 SVGF Variance-Clamped Fusion
  4. < 0.8 ms 6x6 Lanczos-3 + Micro-CAS Straight-RGBA Upsampler
  5. < 6 ms Native Apple M5 Hardware Ray-Tracing Direct-Preview Engine (BLAS + TLAS)
"""
import ctypes
import math
import numpy as np
import os
from typing import Optional, Sequence, Tuple

_NATIVE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "native")
_DYLIB_PATH = os.path.join(_NATIVE_DIR, "libagentrender_metal.dylib")
_METALLIB_PATH = os.path.join(_NATIVE_DIR, "kernels.metallib")

_MAX_DIM = 16384


def _validate_nonempty_path(path: str, must_exist: bool = False) -> bytes:
    if not isinstance(path, str) or not path.strip():
        raise ValueError("File path must be a non-empty string.")
    if "\x00" in path:
        raise ValueError("File path must not contain NUL bytes.")
    if must_exist and not os.path.isfile(path):
        raise FileNotFoundError(f"Input image file does not exist: {path}")
    return path.encode("utf-8")


def _validate_rgba8_array(arr: np.ndarray, name: str = "image") -> np.ndarray:
    if not isinstance(arr, np.ndarray):
        raise ValueError(f"{name} must be a numpy.ndarray.")
    if arr.ndim != 3 or arr.shape[2] != 4:
        raise ValueError(f"{name} must have shape (H, W, 4), got {arr.shape}.")
    h, w, _ = arr.shape
    if h <= 0 or w <= 0 or h > _MAX_DIM or w > _MAX_DIM:
        raise ValueError(f"{name} dimensions ({w}x{h}) out of valid range [1, {_MAX_DIM}].")
    if arr.dtype != np.uint8:
        raise ValueError(f"{name} must have dtype uint8, got {arr.dtype}.")
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _validate_mat4(m: np.ndarray, name: str) -> np.ndarray:
    arr = np.asarray(m, dtype=np.float32)
    if arr.shape != (4, 4):
        raise ValueError(f"{name} must have shape (4, 4), got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} contains non-finite values.")
    return np.ascontiguousarray(arr, dtype=np.float32)


class MetalNativeAccelerator:
    def __init__(self) -> None:
        self.available = False
        self.supports_rt = False
        self.device_name = "unavailable"
        self._lib: Optional[ctypes.CDLL] = None
        if os.path.exists(_DYLIB_PATH) and os.path.exists(_METALLIB_PATH):
            try:
                lib = ctypes.CDLL(_DYLIB_PATH)
                lib.ar_metal_init.argtypes = [ctypes.c_char_p]
                lib.ar_metal_init.restype = ctypes.c_int

                lib.ar_metal_supports_rt.argtypes = []
                lib.ar_metal_supports_rt.restype = ctypes.c_int

                lib.ar_metal_device_name.argtypes = []
                lib.ar_metal_device_name.restype = ctypes.c_char_p

                lib.ar_get_png_size.argtypes = [
                    ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32),
                ]
                lib.ar_get_png_size.restype = ctypes.c_int

                lib.ar_load_png_rgba8.argtypes = [
                    ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint32),
                ]
                lib.ar_load_png_rgba8.restype = ctypes.c_int

                lib.ar_save_png_rgba8.argtypes = [
                    ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                ]
                lib.ar_save_png_rgba8.restype = ctypes.c_int

                lib.ar_metal_roi_composite_file.argtypes = [
                    ctypes.POINTER(ctypes.c_uint8),
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_float,
                    ctypes.c_float,
                    ctypes.c_float,
                    ctypes.c_float,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_int,
                ]
                lib.ar_metal_roi_composite_file.restype = ctypes.c_int

                lib.ar_metal_lanczos3_upsample_file.argtypes = [
                    ctypes.c_char_p,
                    ctypes.c_char_p,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_float,
                    ctypes.POINTER(ctypes.c_uint8),
                ]
                lib.ar_metal_lanczos3_upsample_file.restype = ctypes.c_int

                fp = ctypes.POINTER(ctypes.c_float)
                lib.ar_metal_hybrid_reproj_fusion.argtypes = [
                    fp, fp, fp, fp, fp, fp, fp, fp, fp, fp, fp, fp,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_float,
                    ctypes.c_float,
                    ctypes.c_float,
                ]
                lib.ar_metal_hybrid_reproj_fusion.restype = ctypes.c_int

                lib.ar_metal_rt_clear.argtypes = []
                lib.ar_metal_rt_clear.restype = ctypes.c_int

                lib.ar_metal_rt_upload_mesh.argtypes = [
                    fp,
                    ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_uint32),
                    fp,
                    ctypes.c_uint32,
                ]
                lib.ar_metal_rt_upload_mesh.restype = ctypes.c_int

                lib.ar_metal_rt_build_tlas.argtypes = [
                    fp,
                    ctypes.POINTER(ctypes.c_uint32),
                    fp,
                    ctypes.c_uint32,
                ]
                lib.ar_metal_rt_build_tlas.restype = ctypes.c_int

                lib.ar_metal_rt_render.argtypes = [
                    fp,
                    fp,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_uint32,
                    ctypes.c_char_p,
                    ctypes.POINTER(ctypes.c_uint8),
                ]
                lib.ar_metal_rt_render.restype = ctypes.c_int

                rc = lib.ar_metal_init(_METALLIB_PATH.encode("utf-8"))
                if rc == 0:
                    self._lib = lib
                    self.available = True
                    self.supports_rt = (lib.ar_metal_supports_rt() == 1)
                    raw_dev = lib.ar_metal_device_name()
                    self.device_name = raw_dev.decode("utf-8", errors="replace") if raw_dev else "Apple Metal GPU"
            except Exception:
                self.available = False
                self.supports_rt = False

    def get_image_size(self, path: str) -> Tuple[int, int]:
        if self._lib is None:
            raise RuntimeError("Native Metal accelerator is not initialized.")
        bpath = _validate_nonempty_path(path, must_exist=True)
        w = ctypes.c_uint32(0)
        h = ctypes.c_uint32(0)
        if self._lib.ar_get_png_size(bpath, ctypes.byref(w), ctypes.byref(h)) != 0:
            raise RuntimeError(f"ar_get_png_size failed on {path}")
        return int(w.value), int(h.value)

    def load_png_rgba8(self, path: str) -> np.ndarray:
        if self._lib is None:
            raise RuntimeError("Native Metal accelerator is not initialized.")
        bpath = _validate_nonempty_path(path, must_exist=True)
        w, h = self.get_image_size(path)
        if w <= 0 or h <= 0 or w > _MAX_DIM or h > _MAX_DIM:
            raise ValueError(f"Invalid decoded image dimensions ({w}x{h}) for {path}")
        arr = np.empty((h, w, 4), dtype=np.uint8)
        cw = ctypes.c_uint32(w)
        ch = ctypes.c_uint32(h)
        rc = self._lib.ar_load_png_rgba8(
            bpath,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            arr.nbytes,
            ctypes.byref(cw),
            ctypes.byref(ch),
        )
        if rc != 0 or cw.value != w or ch.value != h:
            raise RuntimeError(f"ar_load_png_rgba8 failed ({rc}) on {path}")
        return arr

    def save_png_rgba8(self, path: str, arr: np.ndarray) -> None:
        if self._lib is None:
            raise RuntimeError("Native Metal accelerator is not initialized.")
        bpath = _validate_nonempty_path(path, must_exist=False)
        c_arr = _validate_rgba8_array(arr, "save_png_rgba8.arr")
        h, w, _ = c_arr.shape
        rc = self._lib.ar_save_png_rgba8(
            bpath,
            c_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            w,
            h,
        )
        if rc != 0:
            raise RuntimeError(f"ar_save_png_rgba8 failed ({rc}) on {path}")

    def roi_composite_inplace(
        self,
        base_rgba8: np.ndarray,
        patch_png_path: str,
        out_png_path: Optional[str],
        roi: Sequence[float],
        inset: int = 2,
        feather: int = 8,
        compensate_spillover: bool = False,
    ) -> np.ndarray:
        if self._lib is None:
            raise RuntimeError("Native Metal accelerator is not initialized.")
        c_base = _validate_rgba8_array(base_rgba8, "base_rgba8")
        bpatch = _validate_nonempty_path(patch_png_path, must_exist=True)
        bout = _validate_nonempty_path(out_png_path, must_exist=False) if out_png_path else b""
        if len(roi) != 4:
            raise ValueError(f"roi must have 4 elements (u0, v0, u1, v1), got {roi}.")
        u0, v0, u1, v1 = (float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3]))
        if not all(math.isfinite(v) for v in (u0, v0, u1, v1)):
            raise ValueError(f"roi contains non-finite coordinates: {roi}")
        if not (0.0 <= u0 < u1 <= 1.0 and 0.0 <= v0 < v1 <= 1.0):
            raise ValueError(f"roi coordinates must satisfy 0 <= u0 < u1 <= 1 and 0 <= v0 < v1 <= 1, got {roi}")
        if inset < 0 or feather < 0:
            raise ValueError("inset and feather must be non-negative.")

        bh, bw, _ = c_base.shape
        rc = self._lib.ar_metal_roi_composite_file(
            c_base.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bw,
            bh,
            bpatch,
            bout,
            u0,
            v0,
            u1,
            v1,
            int(inset),
            int(feather),
            1 if compensate_spillover else 0,
        )
        if rc != 0:
            raise RuntimeError(f"ar_metal_roi_composite_file failed ({rc})")
        return c_base

    def lanczos3_upsample_file(
        self,
        src_png_path: str,
        dst_png_path: str,
        dst_w: int,
        dst_h: int,
        sharpness: float = 0.06,
        return_array: bool = True,
    ) -> Optional[np.ndarray]:
        if self._lib is None:
            raise RuntimeError("Native Metal accelerator is not initialized.")
        bsrc = _validate_nonempty_path(src_png_path, must_exist=True)
        bdst = _validate_nonempty_path(dst_png_path, must_exist=False) if dst_png_path else b""
        dst_w = int(dst_w)
        dst_h = int(dst_h)
        if dst_w <= 0 or dst_h <= 0 or dst_w > _MAX_DIM or dst_h > _MAX_DIM:
            raise ValueError(f"Invalid target upsample dimensions: {dst_w}x{dst_h}")
        if not math.isfinite(float(sharpness)):
            raise ValueError("sharpness must be finite.")

        out_arr = np.empty((dst_h, dst_w, 4), dtype=np.uint8) if return_array else None
        out_ptr = out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if out_arr is not None else None
        rc = self._lib.ar_metal_lanczos3_upsample_file(
            bsrc,
            bdst,
            dst_w,
            dst_h,
            float(sharpness),
            out_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"ar_metal_lanczos3_upsample_file failed ({rc})")
        return out_arr

    def hybrid_reproj_fusion(
        self,
        kf0_rgba: np.ndarray,
        kf0_depth: np.ndarray,
        kf1_rgba: np.ndarray,
        kf1_depth: np.ndarray,
        guide_rgba: np.ndarray,
        guide_depth: np.ndarray,
        proj_t: np.ndarray,
        mw_t: np.ndarray,
        proj_k0: np.ndarray,
        mw_k0: np.ndarray,
        proj_k1: np.ndarray,
        mw_k1: np.ndarray,
        alpha_time: float,
        depth_thresh: float = 0.06,
        color_thresh: float = 0.12,
    ) -> np.ndarray:
        if self._lib is None:
            raise RuntimeError("Native Metal accelerator is not initialized.")
        for arr_name, arr in (("kf0_rgba", kf0_rgba), ("kf1_rgba", kf1_rgba), ("guide_rgba", guide_rgba)):
            if not isinstance(arr, np.ndarray) or arr.ndim != 3 or arr.shape[2] != 4:
                raise ValueError(f"{arr_name} must be a 3D ndarray of shape (H, W, 4), got {getattr(arr, 'shape', None)}.")

        h, w, _ = kf0_rgba.shape
        if kf1_rgba.shape != (h, w, 4):
            raise ValueError(f"kf1_rgba shape {kf1_rgba.shape} must match kf0_rgba {(h, w, 4)}.")
        gh, gw, _ = guide_rgba.shape
        if h <= 0 or w <= 0 or gh <= 0 or gw <= 0 or h > _MAX_DIM or w > _MAX_DIM or gh > _MAX_DIM or gw > _MAX_DIM:
            raise ValueError(f"Invalid fusion dimensions: full={w}x{h}, guide={gw}x{gh}")
        if not isinstance(kf0_depth, np.ndarray) or kf0_depth.shape != (h, w):
            raise ValueError(f"kf0_depth must have shape {(h, w)}, got {getattr(kf0_depth, 'shape', None)}.")
        if not isinstance(kf1_depth, np.ndarray) or kf1_depth.shape != (h, w):
            raise ValueError(f"kf1_depth must have shape {(h, w)}, got {getattr(kf1_depth, 'shape', None)}.")
        if not isinstance(guide_depth, np.ndarray) or guide_depth.shape != (gh, gw):
            raise ValueError(f"guide_depth must have shape {(gh, gw)}, got {getattr(guide_depth, 'shape', None)}.")

        pt = _validate_mat4(proj_t, "proj_t")
        mwt = _validate_mat4(mw_t, "mw_t")
        pk0 = _validate_mat4(proj_k0, "proj_k0")
        mwk0 = _validate_mat4(mw_k0, "mw_k0")
        pk1 = _validate_mat4(proj_k1, "proj_k1")
        mwk1 = _validate_mat4(mw_k1, "mw_k1")
        if abs(float(pt[0, 0])) < 1e-8 or abs(float(pt[1, 1])) < 1e-8:
            raise ValueError("proj_t focal terms (proj_t[0,0], proj_t[1,1]) must be non-zero.")
        if not (0.0 <= float(alpha_time) <= 1.0) or float(depth_thresh) <= 0.0 or float(color_thresh) <= 0.0:
            raise ValueError("Invalid temporal fusion scalar parameters.")

        try:
            inv_k0 = np.linalg.inv(mwk0.astype(np.float64))
            inv_k1 = np.linalg.inv(mwk1.astype(np.float64))
        except np.linalg.LinAlgError as exc:
            raise ValueError(f"Camera world matrix is singular: {exc}") from exc

        kf0_c = np.ascontiguousarray(kf0_rgba, dtype=np.float32)
        kf0_z = np.ascontiguousarray(kf0_depth, dtype=np.float32)
        kf1_c = np.ascontiguousarray(kf1_rgba, dtype=np.float32)
        kf1_z = np.ascontiguousarray(kf1_depth, dtype=np.float32)
        gc = np.ascontiguousarray(guide_rgba, dtype=np.float32)
        gz = np.ascontiguousarray(guide_depth, dtype=np.float32)

        m_t_to_k0 = np.ascontiguousarray(inv_k0 @ mwt.astype(np.float64), dtype=np.float32)
        m_t_to_k1 = np.ascontiguousarray(inv_k1 @ mwt.astype(np.float64), dtype=np.float32)
        out = np.empty((h, w, 4), dtype=np.float32)

        fp = ctypes.POINTER(ctypes.c_float)
        rc = self._lib.ar_metal_hybrid_reproj_fusion(
            kf0_c.ctypes.data_as(fp),
            kf0_z.ctypes.data_as(fp),
            kf1_c.ctypes.data_as(fp),
            kf1_z.ctypes.data_as(fp),
            gc.ctypes.data_as(fp),
            gz.ctypes.data_as(fp),
            pt.ctypes.data_as(fp),
            m_t_to_k0.ctypes.data_as(fp),
            pk0.ctypes.data_as(fp),
            m_t_to_k1.ctypes.data_as(fp),
            pk1.ctypes.data_as(fp),
            out.ctypes.data_as(fp),
            w,
            h,
            gw,
            gh,
            float(alpha_time),
            float(depth_thresh),
            float(color_thresh),
        )
        if rc != 0:
            raise RuntimeError(f"ar_metal_hybrid_reproj_fusion failed ({rc})")
        return out

    # =====================================================================
    # Native Apple M5 Hardware Ray-Tracing Direct-Preview Interface
    # =====================================================================
    def rt_clear(self) -> None:
        if self._lib is None or not self.supports_rt:
            return
        self._lib.ar_metal_rt_clear()

    def rt_upload_mesh(
        self,
        positions_xyz: np.ndarray,
        tri_indices: np.ndarray,
        tri_normals: np.ndarray,
    ) -> int:
        if self._lib is None or not self.supports_rt:
            raise RuntimeError("Metal Hardware Ray Tracing is not available.")
        pos = np.ascontiguousarray(positions_xyz, dtype=np.float32)
        idx = np.ascontiguousarray(tri_indices, dtype=np.uint32)
        nrm = np.ascontiguousarray(tri_normals, dtype=np.float32)
        if pos.ndim != 2 or pos.shape[1] != 3 or pos.shape[0] < 3:
            raise ValueError(f"positions_xyz must have shape (V>=3, 3), got {pos.shape}")
        if idx.ndim != 2 or idx.shape[1] != 3 or idx.shape[0] < 1:
            raise ValueError(f"tri_indices must have shape (T>=1, 3), got {idx.shape}")
        if int(np.max(idx)) >= pos.shape[0]:
            raise ValueError("tri_indices contains out-of-range vertex index.")
        if nrm.shape != (idx.shape[0], 3, 3) and nrm.shape != (idx.shape[0], 9):
            raise ValueError(f"tri_normals must have shape (T, 3, 3) or (T, 9), got {nrm.shape}")

        fp = ctypes.POINTER(ctypes.c_float)
        mesh_id = self._lib.ar_metal_rt_upload_mesh(
            pos.ctypes.data_as(fp),
            int(pos.shape[0]),
            idx.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            nrm.ctypes.data_as(fp),
            int(idx.shape[0]),
        )
        if mesh_id < 0:
            raise RuntimeError(f"ar_metal_rt_upload_mesh failed ({mesh_id})")
        return int(mesh_id)

    def rt_build_tlas(
        self,
        transforms_4x4: np.ndarray,
        mesh_ids: np.ndarray,
        materials_8f: np.ndarray,
    ) -> None:
        if self._lib is None or not self.supports_rt:
            raise RuntimeError("Metal Hardware Ray Tracing is not available.")
        tfms = np.ascontiguousarray(transforms_4x4, dtype=np.float32)
        mids = np.ascontiguousarray(mesh_ids, dtype=np.uint32)
        mats = np.ascontiguousarray(materials_8f, dtype=np.float32)
        n = int(mids.shape[0])
        if mids.ndim != 1 or n <= 0:
            raise ValueError("mesh_ids must be a non-empty 1D array.")
        if tfms.shape != (n, 4, 4) and tfms.shape != (n, 16):
            raise ValueError(f"transforms_4x4 must have shape ({n}, 4, 4), got {tfms.shape}")
        if mats.shape != (n, 8):
            raise ValueError(f"materials_8f must have shape ({n}, 8), got {mats.shape}")

        fp = ctypes.POINTER(ctypes.c_float)
        rc = self._lib.ar_metal_rt_build_tlas(
            tfms.ctypes.data_as(fp),
            mids.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
            mats.ctypes.data_as(fp),
            n,
        )
        if rc != 0:
            raise RuntimeError(f"ar_metal_rt_build_tlas failed ({rc})")

    def rt_render(
        self,
        cam_24f: np.ndarray,
        lights_8f: Optional[np.ndarray],
        w: int,
        h: int,
        out_png_path: Optional[str] = None,
        film_transparent: bool = False,
        enable_ao: bool = True,
        return_array: bool = False,
    ) -> Optional[np.ndarray]:
        if self._lib is None or not self.supports_rt:
            raise RuntimeError("Metal Hardware Ray Tracing is not available.")
        w = int(w)
        h = int(h)
        if w <= 0 or h <= 0 or w > _MAX_DIM or h > _MAX_DIM:
            raise ValueError(f"Invalid rt_render dimensions: {w}x{h}")
        cam = np.ascontiguousarray(cam_24f, dtype=np.float32).ravel()
        if cam.shape != (24,) or not np.all(np.isfinite(cam)):
            raise ValueError("cam_24f must contain 24 finite float32 values.")

        num_lights = 0
        l_ptr = None
        fp = ctypes.POINTER(ctypes.c_float)
        if lights_8f is not None and len(lights_8f) > 0:
            l_arr = np.ascontiguousarray(lights_8f, dtype=np.float32)
            if l_arr.ndim != 2 or l_arr.shape[1] != 8:
                raise ValueError(f"lights_8f must have shape (L, 8), got {l_arr.shape}")
            num_lights = min(8, int(l_arr.shape[0]))
            l_arr = np.ascontiguousarray(l_arr[:num_lights], dtype=np.float32)
            l_ptr = l_arr.ctypes.data_as(fp)

        bout = _validate_nonempty_path(out_png_path, must_exist=False) if out_png_path else b""
        flags = (1 if film_transparent else 0) | (2 if enable_ao else 0)
        out_arr = np.empty((h, w, 4), dtype=np.uint8) if return_array else None
        out_ptr = out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if out_arr is not None else None

        rc = self._lib.ar_metal_rt_render(
            cam.ctypes.data_as(fp),
            l_ptr,
            num_lights,
            w,
            h,
            flags,
            bout,
            out_ptr,
        )
        if rc != 0:
            raise RuntimeError(f"ar_metal_rt_render failed ({rc})")
        return out_arr
