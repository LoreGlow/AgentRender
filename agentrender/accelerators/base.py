"""
Pluggable Hardware Accelerator Abstraction (Cross-Platform)
===========================================================
Decouples AgentRender's core rendering & ROI algorithms from platform-specific
native libraries (Apple Metal, NVIDIA CUDA/OptiX, AMD HIP, x86 AVX2 / CPU).

Any new device or OS backend simply subclasses `HardwareAccelerator` and registers
itself with `AcceleratorRegistry.register(...)` — zero hardcoded macOS/Metal paths
in engine daemons!
"""
from abc import ABC, abstractmethod
import ctypes
from typing import Any, Callable, Dict, List, Optional, Tuple
import os


class RawRGBA8Buffer:
    """Zero-dependency ctypes RGBA8 image buffer (works in UE5 Python even without NumPy)."""

    def __init__(self, buf: Any, w: int, h: int) -> None:
        self.buf = buf
        self.w = int(w)
        self.h = int(h)

    @property
    def nbytes(self) -> int:
        return self.w * self.h * 4

    def copy(self) -> "RawRGBA8Buffer":
        n = self.w * self.h * 4
        nb = (ctypes.c_uint8 * n)()
        ctypes.memmove(nb, self.buf, n)
        return RawRGBA8Buffer(nb, self.w, self.h)


class HardwareAccelerator(ABC):
    """Abstract interface for pluggable GPU/SIMD image-ops, fast I/O, and hardware RT."""

    name: str = "abstract"
    backend_type: str = "cpu"          # "metal" | "cuda" | "vulkan" | "cpu"
    platform_hint: str = "any"         # "darwin" | "linux" | "win32" | "any"
    priority: int = 0                  # Higher priority is preferred under `auto`

    def __init__(self) -> None:
        self.available: bool = False
        self.supports_rt: bool = False
        self.fast_tga_io: bool = False
        self.gpu_composite: bool = False
        self.device_name: str = "Generic CPU"
        self._buf_pool: Dict[Tuple[int, int], RawRGBA8Buffer] = {}

    def get_scratch_rgba8(self, w: int, h: int) -> RawRGBA8Buffer:
        key = (int(w), int(h))
        b = self._buf_pool.get(key)
        if b is None:
            b = RawRGBA8Buffer((ctypes.c_uint8 * (int(w) * int(h) * 4))(), int(w), int(h))
            self._buf_pool[key] = b
        return b

    @abstractmethod
    def get_image_size(self, path: str) -> Tuple[int, int]:
        """Return (width, height) of an image file on disk."""

    @abstractmethod
    def load_png_rgba8(self, path: str) -> Any:
        """Load PNG/TGA into contiguous (H, W, 4) uint8 RGBA array or RawRGBA8Buffer."""

    @abstractmethod
    def save_png_rgba8(self, path: str, rgba8: Any) -> None:
        """Encode contiguous (H, W, 4) uint8 RGBA array or RawRGBA8Buffer to lossless PNG."""

    @abstractmethod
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
        """Composite a cropped ROI patch into `base_rgba8` with feathered seam blending."""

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
        """Zero-disk direct-memory ROI composite (defaults to `roi_composite_inplace`)."""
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
        """Fused upsample + composite for downscaled Fast-AI ROI patches."""
        return self.roi_composite_inplace(
            base_rgba8, patch_path_or_buf, out_path, roi,
            inset=inset, feather=feather, compensate_spillover=compensate_spillover,
        )

    @abstractmethod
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
        """High-quality Lanczos3 upsampling with optional direct output buffer (zero-copy SHM)."""

    def lanczos3_upsample_file(
        self,
        in_path: str,
        out_path: Optional[str],
        w: int,
        h: int,
        sharpness: float = 0.07,
        return_array: bool = False,
        out_buf: Optional[Any] = None,
    ) -> Optional[Any]:
        return self.lanczos3_upsample(
            in_path, out_path, w, h, sharpness=sharpness, return_array=return_array, out_buf=out_buf
        )

    def lanczos3_upsample_rgba8(
        self,
        src: Any,
        out_path: Optional[str],
        w: int,
        h: int,
        sharpness: float = 0.07,
        return_array: bool = False,
        out_buf: Optional[Any] = None,
    ) -> Optional[Any]:
        return self.lanczos3_upsample(
            src, out_path, w, h, sharpness=sharpness, return_array=return_array, out_buf=out_buf
        )

    def hybrid_reproj_fusion(
        self,
        kf0_rgba: Any,
        kf0_depth: Any,
        kf1_rgba: Any,
        kf1_depth: Any,
        guide_rgba: Any,
        guide_depth: Any,
        proj_t: Any,
        mw_t: Any,
        proj_k0: Any,
        mw_k0: Any,
        proj_k1: Any,
        mw_k1: Any,
        alpha_time: float,
        depth_thresh: float = 0.06,
        color_thresh: float = 0.12,
    ) -> Any:
        """Bidirectional 3D depth reprojection + temporal fusion."""
        raise NotImplementedError(f"{self.name} does not implement hybrid_reproj_fusion.")

    # Optional Hardware Ray-Tracing Preview Hooks (override in Metal / OptiX plugins)
    def rt_upload_mesh(self, verts: Any, tris: Any, tri_norms: Any) -> int:
        raise NotImplementedError(f"{self.name} does not implement hardware RT preview.")

    def rt_build_tlas(self, tfms: Any, mids: Any, mats: Any) -> None:
        raise NotImplementedError(f"{self.name} does not implement hardware RT preview.")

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
        raise NotImplementedError(f"{self.name} does not implement hardware RT preview.")

    def capabilities(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "backend_type": self.backend_type,
            "available": self.available,
            "supports_rt": self.supports_rt,
            "device_name": self.device_name,
            "priority": self.priority,
        }


class AcceleratorRegistry:
    """Dynamic registry for pluggable hardware accelerator backends."""

    _factories: Dict[str, Tuple[int, Callable[[], HardwareAccelerator]]] = {}
    _cached_instance: Optional[HardwareAccelerator] = None
    _cached_key: Optional[str] = None

    @classmethod
    def register(cls, name: str, factory: Callable[[], HardwareAccelerator], priority: int = 10) -> None:
        cls._factories[name.strip().lower()] = (int(priority), factory)
        cls._cached_instance = None
        cls._cached_key = None

    @classmethod
    def list_registered(cls) -> List[str]:
        return [k for k, _ in sorted(cls._factories.items(), key=lambda kv: kv[1][0], reverse=True)]

    @classmethod
    def get(cls, preferred: Optional[str] = None) -> HardwareAccelerator:
        pref = (preferred or os.environ.get("AGENTRENDER_ACCEL", "auto")).strip().lower()
        if cls._cached_instance is not None and cls._cached_key == pref:
            return cls._cached_instance

        if pref != "auto" and pref in cls._factories:
            inst = cls._factories[pref][1]()
            if inst.available:
                cls._cached_instance = inst
                cls._cached_key = pref
                return inst

        # Auto-select highest-priority available plugin
        for _, (_, factory) in sorted(cls._factories.items(), key=lambda kv: kv[1][0], reverse=True):
            try:
                inst = factory()
                if inst.available:
                    cls._cached_instance = inst
                    cls._cached_key = pref
                    return inst
            except Exception:
                continue

        raise RuntimeError("No hardware or CPU fallback accelerator plugin is available.")
