"""
Pluggable Hardware Accelerator Registry & Built-in Plugins
==========================================================
Usage:
    from agentrender.accelerators import get_accelerator, register_accelerator
    accel = get_accelerator()  # respects AGENTRENDER_ACCEL=auto|metal|cuda|cpu
"""
from .base import AcceleratorRegistry, HardwareAccelerator, RawRGBA8Buffer
from .cpu_fallback import CPUFallbackAccelerator
from .metal_plugin import MetalAcceleratorPlugin
from .cuda_plugin import CUDAAcceleratorPlugin

AcceleratorRegistry.register("metal", MetalAcceleratorPlugin, priority=100)
AcceleratorRegistry.register("cuda", CUDAAcceleratorPlugin, priority=95)
AcceleratorRegistry.register("cpu", CPUFallbackAccelerator, priority=10)


def get_accelerator(preferred: str = None) -> HardwareAccelerator:
    return AcceleratorRegistry.get(preferred)


def register_accelerator(name: str, factory, priority: int = 50) -> None:
    AcceleratorRegistry.register(name, factory, priority=priority)


__all__ = [
    "HardwareAccelerator",
    "RawRGBA8Buffer",
    "AcceleratorRegistry",
    "CPUFallbackAccelerator",
    "MetalAcceleratorPlugin",
    "CUDAAcceleratorPlugin",
    "get_accelerator",
    "register_accelerator",
]
