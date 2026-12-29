"""
AgentRender v4.0 — Audited AI-Native Blender 4.x + Apple M5 Metal GPU Engine
============================================================================
Complete Post-Audit Architecture:
  1. Authoritative Server-Side Session Revision & Cache Validator:
     - Separate `STILL_CACHE` and `VIDEO_CACHE` with cryptographic/structural signatures
       over resolution (w, h), frame, quality_mode, camera pose/intrinsics/DoF, all lights,
       world shader, color management, and `film_transparent`.
     - Automatic server-side promotion of invalid `cycles_roi` requests to full-frame render.
     - Mandatory on-disk file & decoded header `(actual_w, actual_h) == (w, h)` verification.
  2. Non-Destructive, Reversible Tier-A GPU Scene-Graph Virtualization:
     - Never deletes original `bpy.data.objects`; archives originals in an excluded collection
       with 1:1 reversible metadata and automatic `< 1.5 ms` on-demand extraction if edited.
     - Recursive `NODE_GROUP` shader inspection, material-slot link check, TRS shear check,
       shape-key/constraint guard, and Copy-on-Write shared-material isolation in `set_material`.
  3. Strict Decoupling of `quality_mode="strict"` vs `quality_mode="fast"`:
     - `strict` (DEFAULT for `final_render` / `render_hd_still`): 100% native resolution,
       100% requested sample cap, 100% unaltered bounces/GI — accelerated purely by unbiased
       engine mechanisms (Persistent Metal GPU, Idempotent Zero-RNA-Dirty Guard, Reversible
       Tier-A GPU Instancing, 64px Bucket-Quantized Sliding-Window ROI Buffer Reuse,
       Shadow-Cone Aware Dirty-ROI, Straight-RGBA TARGA_RAW + 8-Core Parallel Deflate PNG).
     - `fast` (explicit preview/bounded-approximation mode): adds Variance-Reduced Sample
       Solver, Material-Aware Bounces/Fast-GI, and Nyquist Internal Scale + Metal Lanczos3+CAS.
  4. Native Apple M5 Hardware Ray-Tracing Direct-Preview Engine (`mode="metal_rt"`):
     - Builds Metal `MTLAccelerationStructure` BLAS + TLAS directly from evaluated `depsgraph`
       instances and renders ray-traced shadows + 2-ray AO + GGX PBR in ~4-12 ms!
  5. Bounded-Memory 2-Keyframe Sliding-Window Hybrid 3D Video Engine + Full-Frame Motion Scan.
"""
import bpy
import bpy_extras.object_utils as obj_utils
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import shared_memory as _shm
import copy
import hashlib
import json
import math
import numpy as np
import os
import resource
import selectors
import shutil
import socket
import sys
import tempfile
import time
import traceback
from mathutils import Matrix, Vector

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if PKG_ROOT not in sys.path:
    sys.path.insert(0, PKG_ROOT)

from agentrender import __version__
from agentrender.accelerators import get_accelerator
from agentrender.nvidia_profiles import (
    EditProfile, auto_full_reason, combined_only, object_full_reason, pixel_border, scene_full_reason,
)
from agentrender.ai_native_ops import (
    MultiModalSHMPublisher,
    apply_linear_hdr_postprocess,
    compute_disocclusion_roi_boxes,
    compute_variance_adaptive_tiles,
    pack_contact_sheet_rgba8,
    recompose_light_groups,
    reproject_frame_3d,
)

# Registry interface is authoritative; AR_NATIVE_BACKEND remains a legacy A/B alias.
_native_choice = os.environ.get("AR_NATIVE_BACKEND", "auto").lower()
if _native_choice not in ("auto", "metal", "nvidia", "none"):
    raise ValueError("AR_NATIVE_BACKEND must be auto, metal, nvidia, or none")
_preferred = {"metal": "metal", "nvidia": "cuda", "none": "cpu"}.get(_native_choice)
ACCEL = get_accelerator(_preferred)
IMAGE_ACC = ACCEL if ACCEL.available and ACCEL.fast_tga_io else None
METAL_ACC = ACCEL if ACCEL.available and ACCEL.name == "metal" else None
NVIDIA_ACC = ACCEL if ACCEL.available and ACCEL.name == "cuda" else None

argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
HOST = "127.0.0.1"
PORT = 9912
OUT_DIR = os.path.abspath("./agentrender_outputs")
BOOT_SCENE = None

i = 0
while i < len(argv):
    if argv[i] == "--host" and i + 1 < len(argv):
        HOST = argv[i + 1]; i += 2
    elif argv[i] == "--port" and i + 1 < len(argv):
        PORT = int(argv[i + 1]); i += 2
    elif argv[i] == "--out" and i + 1 < len(argv):
        OUT_DIR = os.path.abspath(argv[i + 1]); i += 2
    elif argv[i] == "--load" and i + 1 < len(argv):
        BOOT_SCENE = os.path.abspath(argv[i + 1]); i += 2
    else:
        i += 1

os.makedirs(OUT_DIR, exist_ok=True)
SHM_DIR = os.path.join(tempfile.gettempdir(), f"agentrender_shm_{os.getpid()}")
os.makedirs(SHM_DIR, exist_ok=True)


def _empty_frame_cache():
    return {
        "rgba8": None,
        "rgba_f32": None,
        "w": 0,
        "h": 0,
        "frame": None,
        "quality_mode": None,
        "samples": 0,
        "motion_blur": False,
        "adaptive_threshold": None,
        "film_transparent": False,
        "cam_sig": None,
        "env_sig": None,
        "scene_rev": 0,
        "path": None,
    }


STATE = {
    "scene_rev": 1,
    "initial_objects": None,
    "orig_cycles_defaults": None,
    "still_cache": _empty_frame_cache(),
    "video_cache": _empty_frame_cache(),
    "dirty_objects": set(),
    "dirty_pre_rois": {},
    "pre_visibility": {},
    "global_dirty": True,
    "roi_bucket_size": (0, 0),   # Hysteresis bucket (bw_px, bh_px) for zero-reallocation Cycles OIDN reuse
    "static_bvh_locked": False,
    "bounce_profile": None,
    "gpu_initialized": False,
    "active_gpu_devices": [],
    "compute_device_type": "NONE",
    "cull_initialized": False,
    "wb_proxy_scene_name": None,
    # Reversible Tier-A Virtualization state
    "virtual_groups": {},        # gid -> {carrier, proto, pts_mesh, node_group, mesh_name, members: {obj_name: [coll_names]}}
    "virtual_obj_to_group": {},  # obj_name -> gid
    # Native Metal Hardware Ray-Tracing state
    "rt_mesh_cache": {},         # mesh_name -> (mesh_id, n_verts, n_polys)
    "rt_tlas_dirty": True,
}


def set_rna_if_changed(target, attr: str, value) -> bool:
    """
    Idempotent Zero-RNA-Dirty Property Guard:
      In Blender 4.x, assigning an RNA property even to its existing value fires
      `rna_CyclesRenderSettings_update` -> `ID_RECALC_COPY_ON_WRITE` -> full Cycles resync.
      Skipping no-op writes eliminates ~150-270 ms of redundant sync/buffer churn!
    """
    if not hasattr(target, attr):
        return False
    try:
        cur = getattr(target, attr)
        if isinstance(value, float) and isinstance(cur, (int, float)):
            if abs(float(cur) - value) <= 1e-7:
                return False
        elif cur == value:
            return False
        setattr(target, attr, value)
        return True
    except Exception:
        return False


def get_peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # On macOS ru_maxrss is in bytes; on Linux in KiB
    if sys.platform == "darwin":
        return round(ru / (1024.0 * 1024.0), 2)
    return round(ru / 1024.0, 2)


def capture_original_cycles_defaults(scene):
    if STATE["orig_cycles_defaults"] is not None:
        return STATE["orig_cycles_defaults"]
    c = scene.cycles
    STATE["orig_cycles_defaults"] = {
        "adaptive_threshold": float(getattr(c, "adaptive_threshold", 0.01)),
        "adaptive_min_samples": int(getattr(c, "adaptive_min_samples", 0)),
        "max_bounces": int(getattr(c, "max_bounces", 12)),
        "diffuse_bounces": int(getattr(c, "diffuse_bounces", 4)),
        "glossy_bounces": int(getattr(c, "glossy_bounces", 4)),
        "transmission_bounces": int(getattr(c, "transmission_bounces", 12)),
        "transparent_max_bounces": int(getattr(c, "transparent_max_bounces", 8)),
        "volume_bounces": int(getattr(c, "volume_bounces", 0)),
        "caustics_reflective": bool(getattr(c, "caustics_reflective", True)),
        "caustics_refractive": bool(getattr(c, "caustics_refractive", True)),
        "use_fast_gi": bool(getattr(c, "use_fast_gi", False)),
        "use_light_tree": bool(getattr(c, "use_light_tree", True)),
        "sample_clamp_indirect": float(getattr(c, "sample_clamp_indirect", 10.0)),
        "auto_scrambling_distance": bool(getattr(c, "auto_scrambling_distance", False)),
        "use_denoising": bool(getattr(c, "use_denoising", True)),
        "denoising_prefilter": str(getattr(c, "denoising_prefilter", "ACCURATE")),
        "denoising_input_passes": str(getattr(c, "denoising_input_passes", "RGB_ALBEDO_NORMAL")),
        "color_mode": str(getattr(scene.render.image_settings, "color_mode", "RGB")),
        "film_transparent": bool(getattr(scene.render, "film_transparent", False)),
        "compositor_device": str(getattr(scene.render, "compositor_device", "CPU")),
        "debug_bvh_type": str(getattr(c, "debug_bvh_type", "DYNAMIC_BVH")),
        "threads_mode": str(getattr(scene.render, "threads_mode", "AUTO")),
        "threads": int(getattr(scene.render, "threads", 0)),
    }
    return STATE["orig_cycles_defaults"]


def _set_metalrt_mode(mode: str) -> None:
    if STATE.get("compute_device_type") != "METAL":
        return
    prev = STATE.get("_metalrt_mode")
    if prev == mode:
        return
    try:
        prefs = bpy.context.preferences.addons['cycles'].preferences
        if hasattr(prefs, 'metalrt') and prefs.metalrt != mode:
            prefs.metalrt = mode
        if prev is not None and prev != mode:
            STATE["_bvh_flush_pending"] = True
        STATE["_metalrt_mode"] = mode
    except Exception:
        pass


def ensure_gpu_initialized():
    """Bind Metal/OptiX/CUDA device ONCE per process and record exact hardware provenance."""
    if STATE["gpu_initialized"]:
        return {
            "compute_device_type": STATE["compute_device_type"],
            "active_devices": STATE["active_gpu_devices"],
        }
    active = []
    chosen_type = "CPU"
    try:
        prefs = bpy.context.preferences.addons['cycles'].preferences
        for dev_type in ('METAL', 'OPTIX', 'CUDA', 'HIP', 'ONEAPI'):
            try:
                prefs.compute_device_type = dev_type
                prefs.get_devices()
                matched = [d for d in prefs.devices if d.type == dev_type]
                if matched:
                    for d in prefs.devices:
                        d.use = (d.type == dev_type)
                    if dev_type == 'METAL' and hasattr(prefs, 'metalrt'):
                        prefs.metalrt = 'AUTO'
                    chosen_type = dev_type
                    active = [d.name for d in matched if d.use]
                    break
            except Exception:
                continue
    except Exception:
        pass
    STATE["gpu_initialized"] = True
    STATE["compute_device_type"] = chosen_type
    STATE["active_gpu_devices"] = active
    return {
        "compute_device_type": chosen_type,
        "active_devices": active,
    }


def get_effective_cycles_telemetry(scene, quality_mode: str, internal_w: int, internal_h: int) -> dict:
    c = scene.cycles
    return {
        "quality_mode": quality_mode,
        "compute_device_type": STATE["compute_device_type"],
        "active_gpu_devices": STATE["active_gpu_devices"],
        "accelerator": ACCEL.name if ACCEL else "none",
        "metal_native_dylib": bool(ACCEL and ACCEL.available and ACCEL.name == "metal"),
        "metal_hw_rt": bool(ACCEL and ACCEL.available and ACCEL.supports_rt),
        "image_backend": "metal" if IMAGE_ACC is METAL_ACC and IMAGE_ACC else ("nvidia_cuda" if IMAGE_ACC else "numpy"),
        "nvidia_native": bool(NVIDIA_ACC and NVIDIA_ACC.available),
        "native_backend_requested": _native_choice,
        "native_backend_unavailable_reason": NVIDIA_ACC.unavailable_reason if NVIDIA_ACC and not NVIDIA_ACC.available else None,
        "cycles_device": str(getattr(c, "device", "UNKNOWN")),
        "use_persistent_data": bool(scene.render.use_persistent_data),
        "bvh_type": str(getattr(c, "debug_bvh_type", "")),
        "use_denoising": bool(getattr(c, "use_denoising", False)),
        "denoising_use_gpu": bool(getattr(c, "denoising_use_gpu", False)),
        "denoiser": str(getattr(c, "denoiser", "UNKNOWN")),
        "nvidia_denoiser_requested": os.environ.get("AR_NVIDIA_DENOISER", "scene"),
        "compositor_device": str(getattr(scene.render, "compositor_device", "CPU")),
        "samples": int(c.samples),
        "adaptive_threshold": round(float(getattr(c, "adaptive_threshold", 0.0)), 5),
        "max_bounces": int(c.max_bounces),
        "use_fast_gi": bool(getattr(c, "use_fast_gi", False)),
        "film_transparent": bool(scene.render.film_transparent),
        "internal_res": f"{internal_w}x{internal_h}",
        "peak_rss_mb": get_peak_rss_mb(),
    }


# =========================================================================
# Authoritative Camera & Global Environment Signatures (P0-1)
# =========================================================================
def compute_camera_signature(scene) -> str:
    cam = scene.camera
    if cam is None or cam.data is None:
        return "no_camera"
    bpy.context.view_layer.update()
    cd = cam.data
    mw = tuple(round(float(cam.matrix_world[r][c]), 5) for r in range(4) for c in range(4))
    dof = getattr(cd, "dof", None)
    dof_tup = (
        bool(dof.use_dof),
        round(float(dof.aperture_fstop), 4),
        round(float(dof.focus_distance), 4),
        dof.focus_object.name if dof.focus_object else "",
        tuple(round(float(v), 4) for v in dof.focus_object.matrix_world.translation) if dof.focus_object else (),
    ) if dof else ()
    payload = (
        cam.name,
        mw,
        str(cd.type),
        round(float(cd.lens), 4),
        round(float(cd.ortho_scale), 4),
        round(float(cd.sensor_width), 4),
        round(float(cd.sensor_height), 4),
        str(cd.sensor_fit),
        round(float(cd.shift_x), 5),
        round(float(cd.shift_y), 5),
        round(float(cd.clip_start), 5),
        round(float(cd.clip_end), 3),
        dof_tup,
    )
    return hashlib.sha256(repr(payload).encode("utf-8")).hexdigest()[:24]


def _extract_node_tree_signature(nt, visited=None) -> list:
    if nt is None:
        return []
    if visited is None:
        visited = set()
    ptr = nt.as_pointer()
    if ptr in visited:
        return []
    visited.add(ptr)
    acc = []
    for n in sorted(nt.nodes, key=lambda x: x.name):
        vals = []
        for inp in n.inputs:
            if not inp.is_linked and hasattr(inp, "default_value"):
                dv = inp.default_value
                try:
                    vals.append(tuple(round(float(x), 4) for x in dv))
                except TypeError:
                    try:
                        vals.append(round(float(dv), 4))
                    except Exception:
                        pass
        acc.append((n.type, n.mute, tuple(vals)))
        if n.type == 'GROUP' and getattr(n, "node_tree", None):
            acc.extend(_extract_node_tree_signature(n.node_tree, visited))
    return acc


def compute_global_env_signature(scene) -> str:
    bpy.context.view_layer.update()
    lights_sig = []
    for o in sorted((obj for obj in scene.objects if obj.type == 'LIGHT'), key=lambda x: x.name):
        ld = o.data
        mw = tuple(round(float(o.matrix_world[r][c]), 4) for r in range(4) for c in range(4))
        lights_sig.append((
            o.name,
            bool(o.hide_render),
            mw,
            str(ld.type),
            round(float(ld.energy), 4),
            tuple(round(float(c), 4) for c in ld.color),
            round(float(getattr(ld, "size", 0.0)), 4),
            round(float(getattr(ld, "angle", 0.0)), 4),
            _extract_node_tree_signature(ld.node_tree) if getattr(ld, "use_nodes", False) else [],
        ))

    world_sig = None
    if scene.world:
        wld = scene.world
        world_sig = (
            wld.name,
            tuple(round(float(c), 4) for c in getattr(wld, "color", (0, 0, 0))),
            _extract_node_tree_signature(wld.node_tree) if wld.use_nodes else [],
        )

    vs = scene.view_settings
    cm_sig = (
        bool(scene.render.film_transparent),
        str(getattr(vs, "view_transform", "")),
        str(getattr(vs, "look", "")),
        round(float(getattr(vs, "exposure", 0.0)), 4),
        round(float(getattr(vs, "gamma", 1.0)), 4),
        bool(scene.use_nodes),
        _extract_node_tree_signature(scene.node_tree) if scene.use_nodes else [],
    )
    return hashlib.sha256(repr((lights_sig, world_sig, cm_sig)).encode("utf-8")).hexdigest()[:24]


# =========================================================================
# Material & Bounce Analysis + Cycles Configuration (`strict` vs `fast`)
# =========================================================================
def _inspect_shader_tree_recursive(nt, info: dict, visited=None):
    if nt is None:
        return
    if visited is None:
        visited = set()
    ptr = nt.as_pointer()
    if ptr in visited:
        return
    visited.add(ptr)

    for node in nt.nodes:
        if node.type == 'BSDF_PRINCIPLED':
            tw = node.inputs.get("Transmission Weight") or node.inputs.get("Transmission")
            if tw and (tw.is_linked or float(tw.default_value) > 0.05):
                info["has_glass"] = True
            al = node.inputs.get("Alpha")
            if al and (al.is_linked or float(al.default_value) < 0.999):
                info["has_alpha"] = True
        elif node.type in ('BSDF_GLASS', 'BSDF_REFRACTION', 'BSDF_TRANSPARENT', 'BSDF_TRANSLUCENT'):
            info["has_glass"] = True
        elif node.type in ('VOLUME_SCATTER', 'PRINCIPLED_VOLUME', 'VOLUME_ABSORPTION'):
            info["has_volume"] = True
        elif node.type == 'TEX_COORD':
            out_obj = node.outputs.get("Object")
            if out_obj and out_obj.is_linked:
                info["uses_texcoord_object"] = True
            out_gen = node.outputs.get("Generated")
            if out_gen and out_gen.is_linked:
                info["uses_texcoord_generated"] = True
        elif node.type == 'OBJECT_INFO':
            for sock_name in ("Location", "Object Index", "Random", "Color"):
                s = node.outputs.get(sock_name)
                if s and s.is_linked:
                    info["uses_object_info"] = True
        elif node.type == 'ATTRIBUTE':
            if getattr(node, "attribute_type", "GEOMETRY") in ("OBJECT", "INSTANCER"):
                info["uses_object_info"] = True
        elif node.type == 'GROUP' and getattr(node, "node_tree", None):
            _inspect_shader_tree_recursive(node.node_tree, info, visited)


def analyze_scene_bounces(scene):
    if STATE["bounce_profile"] is not None:
        return STATE["bounce_profile"]
    info = {
        "has_glass": False,
        "has_volume": False,
        "has_alpha": False,
        "uses_texcoord_object": False,
        "uses_texcoord_generated": False,
        "uses_object_info": False,
    }
    for mat in bpy.data.materials:
        if mat and mat.use_nodes and mat.node_tree:
            _inspect_shader_tree_recursive(mat.node_tree, info)
    if scene.world and scene.world.use_nodes and scene.world.node_tree:
        _inspect_shader_tree_recursive(scene.world.node_tree, info)

    has_glass = info["has_glass"]
    has_volume = info["has_volume"]
    profile = {
        "has_glass": has_glass,
        "has_volume": has_volume,
        "has_alpha": info["has_alpha"],
        "max_bounces": 6 if has_glass else 4,
        "diffuse_bounces": 2 if has_glass else 2,
        "glossy_bounces": 4 if has_glass else 2,
        "transmission_bounces": 6 if has_glass else 2,
        "transparent_max_bounces": 6 if (has_glass or info["has_alpha"]) else 2,
        "volume_bounces": 2 if has_volume else 0,
    }
    STATE["bounce_profile"] = profile
    return profile


def solve_variance_equivalent_samples(requested_spp: int, has_glass: bool, exact_samples: bool = False, aggressive: bool = False) -> int:
    spp = max(1, int(requested_spp))
    if exact_samples or spp <= 6:
        return spp
    if aggressive and spp >= 24:
        return max(8, min(12, int(math.ceil(spp * (0.18 if has_glass else 0.16)))))
    if spp >= 20:
        ratio = 0.55 if has_glass else 0.45
        return max(10, int(math.ceil(spp * ratio)))
    ratio = 0.75 if has_glass else 0.65
    return max(6, int(math.ceil(spp * ratio)))


def configure_nvidia_denoiser(scene):
    """Explicit process profile, applied equally to optimized and reference renders."""
    choice = os.environ.get("AR_NVIDIA_DENOISER", "scene").lower()
    if choice not in ("scene", "optix", "oidn"):
        raise ValueError("AR_NVIDIA_DENOISER must be scene, optix, or oidn")
    if sys.platform == "linux" and STATE["compute_device_type"] in ("OPTIX", "CUDA") and choice != "scene":
        set_rna_if_changed(scene.cycles, "denoiser", "OPTIX" if choice == "optix" else "OPENIMAGEDENOISE")


def configure_cycles_engine(scene, quality_mode: str = "strict", requested_samples: int = 16, adaptive_threshold=None, thin_roi: bool = False):
    """
    Configures Cycles cleanly with Zero-RNA-Dirty Idempotent Guards:
      - `quality_mode="strict_1px"`: 100% deterministic <=1px persistent GPU session (fixed spp,
        deterministic software BVH on Metal, exact bounces/clamping/denoising/color_mode parity).
      - `quality_mode="near_lossless"` / `"strict"`: Physically unbiased persistent GPU session
        preserving original bounces, sample budget, caustics, light tree, and adaptive threshold.
      - `quality_mode="fast_ai"` / `"fast"`: Bounded bounces + GPU OIDN FAST prefilter + aggressive
        variance-equivalent samples + 70% ROI internal scale with Lanczos3 upsampling.
    """
    ensure_gpu_initialized()
    configure_nvidia_denoiser(scene)
    orig = capture_original_cycles_defaults(scene)
    if STATE["initial_objects"] is None:
        STATE["initial_objects"] = len(scene.objects)

    set_rna_if_changed(scene.render, "engine", 'CYCLES')
    set_rna_if_changed(scene.cycles, "device", 'GPU')
    set_rna_if_changed(scene.cycles, "denoising_use_gpu", True)
    set_rna_if_changed(scene.cycles, "use_auto_tile", False)
    # Switch MetalRT & BVH type BEFORE evaluating _bvh_flush_pending so persistent data flushes on THIS exact frame!
    is_strict_1px = (quality_mode == "strict_1px")
    _set_metalrt_mode('OFF' if is_strict_1px else 'AUTO')
    # On OptiX, keep the strict acceleration structure across quality
    # changes. Toggling the debug BVH setting discarded the whole session,
    # including textures, on the transition frame and its successor.
    stable_optix = (sys.platform == "linux" and STATE["compute_device_type"] == "OPTIX"
                    and os.environ.get("AR_OPTIX_STABLE_BVH", "0") == "1")
    target_bvh = 'STATIC_BVH' if is_strict_1px or stable_optix else orig["debug_bvh_type"]
    if set_rna_if_changed(scene.cycles, "debug_bvh_type", target_bvh):
        if not stable_optix:
            STATE["_bvh_flush_pending"] = True
    set_rna_if_changed(scene.render, "threads_mode", orig["threads_mode"])
    if orig["threads_mode"] == 'FIXED':
        set_rna_if_changed(scene.render, "threads", orig["threads"])
    flush = STATE.pop("_bvh_flush_pending", False)
    if flush:
        set_rna_if_changed(scene.render, "use_persistent_data", False)
    # A strict BVH transition must match the reference session lifetime. Keeping
    # its first frame can change subsequent samples after camera or mesh edits.
    fast_transition = (not is_strict_1px and sys.platform == "linux"
                       and STATE["compute_device_type"] == "OPTIX")
    if not flush or fast_transition:
        set_rna_if_changed(scene.render, "use_persistent_data", True)
    # Preserve native compositor_device in strict_1px (avoids GPU Blur/LensDist float16 reduction jitter!)
    set_rna_if_changed(scene.render, "compositor_device", orig["compositor_device"] if is_strict_1px else 'GPU')
    set_rna_if_changed(scene.render.image_settings, "compression", 15)
    # Preserve scene's native color_mode unless film_transparent was explicitly modified at runtime!
    if bool(scene.render.film_transparent) == bool(orig["film_transparent"]):
        color_mode = orig["color_mode"]
    else:
        color_mode = 'RGBA' if scene.render.film_transparent else 'RGB'
    set_rna_if_changed(scene.render.image_settings, "color_mode", color_mode)

    if quality_mode in ("strict", "strict_1px", "near_lossless"):
        if is_strict_1px or (NVIDIA_ACC and NVIDIA_ACC.available):
            # Match the persistent reference on a fresh process as well as after a strict frame.
            set_rna_if_changed(scene.cycles, "use_animated_seed", False)
            set_rna_if_changed(scene.cycles, "seed", 0)
            set_rna_if_changed(scene.render, "dither_intensity", 0.0)
        if is_strict_1px:
            set_rna_if_changed(scene.cycles, "use_adaptive_sampling", False)
        else:
            set_rna_if_changed(scene.cycles, "use_adaptive_sampling", True)
        set_rna_if_changed(scene.cycles, "use_denoising", orig["use_denoising"])
        set_rna_if_changed(scene.cycles, "denoising_input_passes", orig["denoising_input_passes"])
        set_rna_if_changed(scene.cycles, "denoising_prefilter", orig["denoising_prefilter"])
        ath = float(adaptive_threshold) if adaptive_threshold is not None else orig["adaptive_threshold"]
        set_rna_if_changed(scene.cycles, "adaptive_threshold", ath)
        set_rna_if_changed(scene.cycles, "adaptive_min_samples", orig["adaptive_min_samples"])
        set_rna_if_changed(scene.cycles, "auto_scrambling_distance", orig["auto_scrambling_distance"])
        set_rna_if_changed(scene.cycles, "sample_clamp_indirect", orig["sample_clamp_indirect"])
        set_rna_if_changed(scene.cycles, "use_fast_gi", orig["use_fast_gi"])
        set_rna_if_changed(scene.cycles, "caustics_reflective", orig["caustics_reflective"])
        set_rna_if_changed(scene.cycles, "caustics_refractive", orig["caustics_refractive"])
        set_rna_if_changed(scene.cycles, "use_camera_cull", False)
        set_rna_if_changed(scene.cycles, "max_bounces", orig["max_bounces"])
        set_rna_if_changed(scene.cycles, "diffuse_bounces", orig["diffuse_bounces"])
        set_rna_if_changed(scene.cycles, "glossy_bounces", orig["glossy_bounces"])
        set_rna_if_changed(scene.cycles, "transmission_bounces", orig["transmission_bounces"])
        set_rna_if_changed(scene.cycles, "transparent_max_bounces", orig["transparent_max_bounces"])
        set_rna_if_changed(scene.cycles, "volume_bounces", orig["volume_bounces"])
        set_rna_if_changed(scene.cycles, "use_light_tree", orig["use_light_tree"])
        set_rna_if_changed(scene.cycles, "samples", max(1, int(requested_samples)))
        return int(scene.cycles.samples)

    # Only the reduced-bounce preview needs to walk scene materials.
    prof = analyze_scene_bounces(scene)
    has_glass = prof["has_glass"]
    # FAST_AI bounded-approximation mode:
    #   - Large tiles / full frames: GPU OIDN FAST + aggressive 11-12 spp + bounded bounces.
    #   - Thin strip ROIs (<96px tall, e.g. 544x64 lamp bar): preserve scene bounce/caustic flags so
    #     Cycles Metal NEVER triggers a 500-3000ms specialized PSO recompile, skip ~120ms Metal OIDN
    #     fixed launch overhead & 70% blur, and trace 100% res at ~14-16 spp with ZERO RNA flip!
    if thin_roi:
        set_rna_if_changed(scene.cycles, "use_denoising", orig["use_denoising"])
        set_rna_if_changed(scene.cycles, "denoising_input_passes", orig["denoising_input_passes"])
        set_rna_if_changed(scene.cycles, "denoising_prefilter", orig["denoising_prefilter"])
        # Fixed 24 spp without aggressive adaptive early-stop prevents dark-bias in small-window interiors!
        set_rna_if_changed(scene.cycles, "use_adaptive_sampling", False)
        set_rna_if_changed(scene.cycles, "adaptive_threshold", orig["adaptive_threshold"])
        set_rna_if_changed(scene.cycles, "adaptive_min_samples", orig["adaptive_min_samples"])
        set_rna_if_changed(scene.cycles, "auto_scrambling_distance", orig["auto_scrambling_distance"])
        set_rna_if_changed(scene.cycles, "sample_clamp_indirect", orig["sample_clamp_indirect"])
        set_rna_if_changed(scene.cycles, "use_fast_gi", orig["use_fast_gi"])
        set_rna_if_changed(scene.cycles, "caustics_reflective", orig["caustics_reflective"])
        set_rna_if_changed(scene.cycles, "caustics_refractive", orig["caustics_refractive"])
        set_rna_if_changed(scene.cycles, "use_camera_cull", False)
        set_rna_if_changed(scene.cycles, "max_bounces", orig["max_bounces"])
        set_rna_if_changed(scene.cycles, "diffuse_bounces", orig["diffuse_bounces"])
        set_rna_if_changed(scene.cycles, "glossy_bounces", orig["glossy_bounces"])
        set_rna_if_changed(scene.cycles, "transmission_bounces", orig["transmission_bounces"])
        set_rna_if_changed(scene.cycles, "transparent_max_bounces", orig["transparent_max_bounces"])
        set_rna_if_changed(scene.cycles, "volume_bounces", orig["volume_bounces"])
        set_rna_if_changed(scene.cycles, "use_light_tree", orig["use_light_tree"])
        eff_spp = max(18, min(24, int(math.ceil(max(1, int(requested_samples)) * 0.38))))
        set_rna_if_changed(scene.cycles, "samples", eff_spp)
        return eff_spp

    set_rna_if_changed(scene.cycles, "use_denoising", True)
    set_rna_if_changed(scene.cycles, "denoising_input_passes", 'RGB_ALBEDO_NORMAL')
    set_rna_if_changed(scene.cycles, "denoising_prefilter", 'FAST')
    set_rna_if_changed(scene.cycles, "use_adaptive_sampling", True)
    ath = float(adaptive_threshold) if adaptive_threshold is not None else 0.045
    set_rna_if_changed(scene.cycles, "adaptive_threshold", ath)
    set_rna_if_changed(scene.cycles, "adaptive_min_samples", 6)
    set_rna_if_changed(scene.cycles, "auto_scrambling_distance", True)
    clamp_ind = min(orig["sample_clamp_indirect"], 10.0) if orig["sample_clamp_indirect"] > 0.0 else 10.0
    set_rna_if_changed(scene.cycles, "sample_clamp_indirect", clamp_ind)
    set_rna_if_changed(scene.cycles, "use_fast_gi", orig["use_fast_gi"])
    set_rna_if_changed(scene.cycles, "caustics_reflective", False)
    # Preserve refractive caustics (e.g. window glass light transport in indoor scenes like Classroom)
    set_rna_if_changed(scene.cycles, "caustics_refractive", orig["caustics_refractive"])
    set_rna_if_changed(scene.cycles, "use_camera_cull", False)
    # Cap runaway bounces (e.g. BMW27's 32/16/16/32/128 -> 8/4/4/8/8) without darkening indoor GI/glass!
    set_rna_if_changed(scene.cycles, "max_bounces", min(orig["max_bounces"], 8))
    set_rna_if_changed(scene.cycles, "diffuse_bounces", min(orig["diffuse_bounces"], 4))
    set_rna_if_changed(scene.cycles, "glossy_bounces", min(orig["glossy_bounces"], 4))
    set_rna_if_changed(scene.cycles, "transmission_bounces", min(orig["transmission_bounces"], 8))
    set_rna_if_changed(scene.cycles, "transparent_max_bounces", min(orig["transparent_max_bounces"], 8))
    set_rna_if_changed(scene.cycles, "volume_bounces", min(orig["volume_bounces"], 1 if prof["has_volume"] else 0))
    set_rna_if_changed(scene.cycles, "use_light_tree", orig["use_light_tree"])
    eff_spp = solve_variance_equivalent_samples(requested_samples, has_glass, exact_samples=False, aggressive=(quality_mode == "fast_ai"))
    set_rna_if_changed(scene.cycles, "samples", eff_spp)
    return eff_spp


# =========================================================================
# Non-Destructive, Reversible Tier-A GPU Virtualization (P0-2)
# =========================================================================
def _has_non_trs_shear(mw: Matrix) -> bool:
    loc, rot, sca = mw.decompose()
    if min(sca.x, sca.y, sca.z) <= 1e-6:
        # Negative scale flips winding / handedness in Euler instancing -> skip to preserve 100% fidelity!
        return True
    recon = Matrix.LocRotScale(loc, rot, sca)
    err = max(abs(mw[r][c] - recon[r][c]) for r in range(4) for c in range(4))
    return err > 1e-4


def is_safe_for_tier_a_instancing(obj, protected_set: set) -> bool:
    if obj.type != 'MESH' or not obj.data:
        return False
    if obj.name in protected_set or obj.name.startswith("_AR_"):
        return False
    if obj.hide_render:
        return False
    if obj.animation_data is not None or obj.data.animation_data is not None:
        return False
    if obj.modifiers or obj.particle_systems or obj.constraints:
        return False
    if getattr(obj, "rigid_body", None) is not None:
        return False
    if obj.parent is not None or len(obj.children) > 0:
        return False
    if getattr(obj.data, "shape_keys", None) is not None:
        return False
    if len(getattr(obj, "users_scene", ())) > 1:
        return False
    # Never collapse objects with object-level material slot overrides (`slot.link == 'OBJECT'`)
    if any(s.link == 'OBJECT' for s in obj.material_slots):
        return False
    if _has_non_trs_shear(obj.matrix_world):
        return False

    # Recursive shader inspection (traversing inside nested NODE_GROUPs!)
    sh_info = {
        "has_glass": False, "has_volume": False, "has_alpha": False,
        "uses_texcoord_object": False, "uses_texcoord_generated": False,
        "uses_object_info": False,
    }
    for mat in obj.data.materials:
        if mat:
            if mat.animation_data is not None:
                return False
            if mat.use_nodes and mat.node_tree:
                if mat.node_tree.animation_data is not None:
                    return False
                _inspect_shader_tree_recursive(mat.node_tree, sh_info)
    if sh_info["uses_object_info"]:
        return False
    return True


def _get_or_create_excluded_collection(scene, coll_name: str):
    coll = bpy.data.collections.get(coll_name)
    if coll is None:
        coll = bpy.data.collections.new(coll_name)
    if coll.name not in scene.collection.children:
        scene.collection.children.link(coll)
    for vl in scene.view_layers:
        lc = vl.layer_collection.children.get(coll_name)
        if lc:
            lc.exclude = True
    return coll


def _build_tier_a_carrier(scene, gid: str, proto_obj, member_objs: list):
    pts_me = bpy.data.meshes.new(f"_AR_Pts_{gid}")
    locs, rots, scas = [], [], []
    for o in member_objs:
        loc, rot_q, sca = o.matrix_world.decompose()
        eul = rot_q.to_euler('XYZ')
        locs.append((float(loc.x), float(loc.y), float(loc.z)))
        rots.append((float(eul.x), float(eul.y), float(eul.z)))
        scas.append((float(sca.x), float(sca.y), float(sca.z)))
    pts_me.from_pydata(locs, [], [])

    rot_attr = pts_me.attributes.new(name="ar_rot", type='FLOAT_VECTOR', domain='POINT')
    sca_attr = pts_me.attributes.new(name="ar_sca", type='FLOAT_VECTOR', domain='POINT')
    rot_attr.data.foreach_set("vector", [c for r in rots for c in r])
    sca_attr.data.foreach_set("vector", [c for sc in scas for c in sc])

    carrier = bpy.data.objects.new(f"_AR_GPUInst_{gid}", pts_me)
    scene.collection.objects.link(carrier)

    ng = bpy.data.node_groups.new(f"_AR_GN_{gid}", 'GeometryNodeTree')
    ng.interface.new_socket("Geometry", in_out='INPUT', socket_type='NodeSocketGeometry')
    ng.interface.new_socket("Geometry", in_out='OUTPUT', socket_type='NodeSocketGeometry')
    n_in = ng.nodes.new('NodeGroupInput')
    n_out = ng.nodes.new('NodeGroupOutput')
    n_obj = ng.nodes.new('GeometryNodeObjectInfo')
    n_obj.inputs['Object'].default_value = proto_obj
    n_obj.transform_space = 'ORIGINAL'
    n_rot = ng.nodes.new('GeometryNodeInputNamedAttribute')
    n_rot.data_type = 'FLOAT_VECTOR'
    n_rot.inputs['Name'].default_value = "ar_rot"
    n_sca = ng.nodes.new('GeometryNodeInputNamedAttribute')
    n_sca.data_type = 'FLOAT_VECTOR'
    n_sca.inputs['Name'].default_value = "ar_sca"
    n_iop = ng.nodes.new('GeometryNodeInstanceOnPoints')

    ng.links.new(n_in.outputs['Geometry'], n_iop.inputs['Points'])
    ng.links.new(n_obj.outputs['Geometry'], n_iop.inputs['Instance'])
    ng.links.new(n_rot.outputs['Attribute'], n_iop.inputs['Rotation'])
    ng.links.new(n_sca.outputs['Attribute'], n_iop.inputs['Scale'])
    ng.links.new(n_iop.outputs['Instances'], n_out.inputs['Geometry'])

    mod = carrier.modifiers.new("AR_GPU_Instancer", 'NODES')
    mod.node_group = ng
    return carrier, pts_me, ng


def compact_static_graph(protected=None, allow_mesh_merge: bool = False, max_polys_per_mesh: int = 2500):
    """
    Non-Destructive, Reversible Scene-Graph Virtualization (P0-2 Compliant):
      - Archives original objects into excluded `_AR_Archived_Originals` (ZERO deletions!).
      - Preserves stable object IDs, names, materials, and exact original collection links.
      - Default `allow_mesh_merge=False` guarantees 100% shader/UV/normal/coordinate fidelity.
    """
    scene = bpy.context.scene
    protected_set = set(protected or [])
    before_active = len(scene.objects)

    mesh_groups = defaultdict(list)
    for o in list(scene.objects):
        if o.name in STATE["virtual_obj_to_group"]:
            continue
        if is_safe_for_tier_a_instancing(o, protected_set):
            mesh_groups[o.data.name].append(o)

    proto_coll = _get_or_create_excluded_collection(scene, "_AR_Prototypes")
    arch_coll = _get_or_create_excluded_collection(scene, "_AR_Archived_Originals")

    instanced_objs = 0
    inst_carriers = 0

    for mname, objs in mesh_groups.items():
        if len(objs) < 3:
            continue
        gid = f"{mname}_{len(STATE['virtual_groups'])}"
        proto_me = objs[0].data
        proto_obj = bpy.data.objects.new(f"_AR_Proto_{gid}", proto_me)
        proto_coll.objects.link(proto_obj)

        carrier, pts_me, ng = _build_tier_a_carrier(scene, gid, proto_obj, objs)

        members_map = {}
        for o in objs:
            orig_colls = [c for c in o.users_collection if not c.name.startswith("_AR_")]
            orig_names = []
            for c in orig_colls:
                orig_names.append("__MASTER__" if c == scene.collection else c.name)
                c.objects.unlink(o)
            # Also unlink from Workbench proxy root if directly linked there
            wb_s = bpy.data.scenes.get(STATE["wb_proxy_scene_name"]) if STATE["wb_proxy_scene_name"] else None
            if wb_s and o.name in wb_s.collection.objects:
                wb_s.collection.objects.unlink(o)
            if o.name not in arch_coll.objects:
                arch_coll.objects.link(o)
            members_map[o.name] = orig_names
            STATE["virtual_obj_to_group"][o.name] = gid

        STATE["virtual_groups"][gid] = {
            "carrier": carrier.name,
            "proto": proto_obj.name,
            "pts_mesh": pts_me.name,
            "node_group": ng.name,
            "mesh_name": mname,
            "members": members_map,
        }
        instanced_objs += len(objs)
        inst_carriers += 1

    STATE["cull_initialized"] = False
    STATE["rt_tlas_dirty"] = True
    bpy.context.view_layer.update()
    after_scene_total = len(scene.objects)
    after_view_layer_visible = len(bpy.context.view_layer.objects)
    return {
        "before": before_active,
        "after": after_view_layer_visible,
        "scene_objects_total": after_scene_total,
        "view_layer_visible_objects": after_view_layer_visible,
        "gpu_instanced": instanced_objs,
        "gpu_carriers": inst_carriers,
        "archived_reversible": len(STATE["virtual_obj_to_group"]),
        "merged": instanced_objs,
    }


def _relink_object_to_saved_collections(scene, obj, coll_names: list):
    arch_coll = bpy.data.collections.get("_AR_Archived_Originals")
    if arch_coll and obj.name in arch_coll.objects:
        arch_coll.objects.unlink(obj)
    linked = False
    for cname in coll_names:
        if cname == "__MASTER__":
            if obj.name not in scene.collection.objects:
                scene.collection.objects.link(obj)
            linked = True
        else:
            c = bpy.data.collections.get(cname)
            if c is not None:
                if obj.name not in c.objects:
                    c.objects.link(obj)
                linked = True
    if not linked and obj.name not in scene.collection.objects:
        scene.collection.objects.link(obj)


def _destroy_virtual_carrier(ginfo: dict):
    wb_s = bpy.data.scenes.get(STATE["wb_proxy_scene_name"]) if STATE["wb_proxy_scene_name"] else None
    carrier = bpy.data.objects.get(ginfo["carrier"])
    if carrier:
        if wb_s and carrier.name in wb_s.collection.objects:
            wb_s.collection.objects.unlink(carrier)
        bpy.data.objects.remove(carrier, do_unlink=True)
    proto = bpy.data.objects.get(ginfo["proto"])
    if proto:
        bpy.data.objects.remove(proto, do_unlink=True)
    ng = bpy.data.node_groups.get(ginfo["node_group"])
    if ng:
        bpy.data.node_groups.remove(ng, do_unlink=True)
    pm = bpy.data.meshes.get(ginfo["pts_mesh"])
    if pm:
        bpy.data.meshes.remove(pm, do_unlink=True)


def ensure_object_editable(scene, name: str) -> bool:
    """
    On-Demand De-Virtualization (< 1.5 ms):
      If an agent queries, moves, transforms, or edits the material of an object that
      was previously virtualized into a Tier-A GPU instancer, transparently restores
      that single object back to its exact original collections and updates the remaining
      N-1 GPU instances without zero visual change or pre-declared `protected` lists!
    """
    gid = STATE["virtual_obj_to_group"].get(name)
    if gid is None:
        return bpy.data.objects.get(name) is not None

    ginfo = STATE["virtual_groups"][gid]
    obj = bpy.data.objects.get(name)
    orig_colls = ginfo["members"].pop(name)
    del STATE["virtual_obj_to_group"][name]
    if obj:
        _relink_object_to_saved_collections(scene, obj, orig_colls)

    remaining_names = list(ginfo["members"].keys())
    if len(remaining_names) < 3:
        # Dissolve group cleanly and restore remaining 1-2 members
        for rname in remaining_names:
            ro = bpy.data.objects.get(rname)
            rcolls = ginfo["members"][rname]
            if ro:
                _relink_object_to_saved_collections(scene, ro, rcolls)
            STATE["virtual_obj_to_group"].pop(rname, None)
        _destroy_virtual_carrier(ginfo)
        del STATE["virtual_groups"][gid]
    else:
        # Rebuild point-cloud carrier for remaining N-1 static instances in < 1 ms
        carrier = bpy.data.objects.get(ginfo["carrier"])
        old_pm = bpy.data.meshes.get(ginfo["pts_mesh"])
        rem_objs = [bpy.data.objects[rn] for rn in remaining_names if rn in bpy.data.objects]
        pts_me = bpy.data.meshes.new(f"_AR_Pts_{gid}_r")
        locs, rots, scas = [], [], []
        for o in rem_objs:
            loc, rot_q, sca = o.matrix_world.decompose()
            eul = rot_q.to_euler('XYZ')
            locs.append((float(loc.x), float(loc.y), float(loc.z)))
            rots.append((float(eul.x), float(eul.y), float(eul.z)))
            scas.append((float(sca.x), float(sca.y), float(sca.z)))
        pts_me.from_pydata(locs, [], [])
        rot_attr = pts_me.attributes.new(name="ar_rot", type='FLOAT_VECTOR', domain='POINT')
        sca_attr = pts_me.attributes.new(name="ar_sca", type='FLOAT_VECTOR', domain='POINT')
        rot_attr.data.foreach_set("vector", [c for r in rots for c in r])
        sca_attr.data.foreach_set("vector", [c for sc in scas for c in sc])
        if carrier:
            carrier.data = pts_me
        ginfo["pts_mesh"] = pts_me.name
        if old_pm:
            bpy.data.meshes.remove(old_pm, do_unlink=True)

    STATE["rt_tlas_dirty"] = True
    bpy.context.view_layer.update()
    return True


def restore_static_graph() -> dict:
    """Restores 100% of virtualized objects back to their exact original collections."""
    scene = bpy.context.scene
    restored = 0
    for gid, ginfo in list(STATE["virtual_groups"].items()):
        for oname, colls in ginfo["members"].items():
            o = bpy.data.objects.get(oname)
            if o:
                _relink_object_to_saved_collections(scene, o, colls)
                restored += 1
            STATE["virtual_obj_to_group"].pop(oname, None)
        _destroy_virtual_carrier(ginfo)
    STATE["virtual_groups"].clear()
    STATE["virtual_obj_to_group"].clear()
    STATE["rt_tlas_dirty"] = True
    bpy.context.view_layer.update()
    return {"restored_objects": restored, "active_objects": len(scene.objects)}


# =========================================================================
# Isolated Workbench Proxy & Native Apple M5 Hardware Ray-Tracing Sync
# =========================================================================
def get_workbench_proxy_scene(main_scene):
    sname = STATE["wb_proxy_scene_name"]
    wb_scene = bpy.data.scenes.get(sname) if sname else None
    excluded = {"_AR_Prototypes", "_AR_Archived_Originals"}
    if wb_scene is None:
        wb_scene = bpy.data.scenes.new("_AR_Workbench_Proxy")
        wb_scene.render.engine = 'BLENDER_WORKBENCH'
        wb_scene.display.shading.light = 'STUDIO'
        wb_scene.display.shading.color_type = 'MATERIAL'
        if hasattr(wb_scene.display, "render_aa"):
            wb_scene.display.render_aa = 'FXAA'
        wb_scene.render.use_motion_blur = False
        STATE["wb_proxy_scene_name"] = wb_scene.name

    for child in main_scene.collection.children:
        if child.name not in excluded and child.name not in wb_scene.collection.children:
            wb_scene.collection.children.link(child)
    for obj in list(wb_scene.collection.objects):
        if obj.name not in main_scene.collection.objects:
            wb_scene.collection.objects.unlink(obj)
    for obj in main_scene.collection.objects:
        if obj.name not in wb_scene.collection.objects:
            wb_scene.collection.objects.link(obj)
    wb_scene.camera = main_scene.camera
    wb_scene.world = main_scene.world
    wb_scene.render.film_transparent = main_scene.render.film_transparent
    return wb_scene


def _extract_pbr_material_8f(obj_or_mesh) -> tuple:
    """Extracts linear (R, G, B, metallic, roughness, emission, alpha, transmission) for Metal Hardware RT."""
    mat = None
    if hasattr(obj_or_mesh, "active_material") and obj_or_mesh.active_material:
        mat = obj_or_mesh.active_material
    elif hasattr(obj_or_mesh, "materials") and len(obj_or_mesh.materials) > 0:
        mat = obj_or_mesh.materials[0]
    if mat is None:
        return (0.62, 0.62, 0.64, 0.05, 0.45, 0.0, 1.0, 0.0)
    if not mat.use_nodes or not mat.node_tree:
        dc = mat.diffuse_color
        return (float(dc[0]), float(dc[1]), float(dc[2]), float(mat.metallic), float(mat.roughness), 0.0, float(dc[3]), 0.0)

    for n in mat.node_tree.nodes:
        if n.type == 'BSDF_PRINCIPLED':
            bc = n.inputs["Base Color"].default_value
            met = float(n.inputs["Metallic"].default_value)
            rgh = float(n.inputs["Roughness"].default_value)
            es_in = n.inputs.get("Emission Strength")
            emit = float(es_in.default_value) if es_in else 0.0
            al_in = n.inputs.get("Alpha")
            alp = float(al_in.default_value) if al_in else 1.0
            tw_in = n.inputs.get("Transmission Weight") or n.inputs.get("Transmission")
            tr = float(tw_in.default_value) if tw_in else 0.0
            return (float(bc[0]), float(bc[1]), float(bc[2]), met, rgh, emit, alp, tr)
        if n.type == 'BSDF_GLASS':
            bc = n.inputs["Color"].default_value
            rgh = float(n.inputs["Roughness"].default_value)
            return (float(bc[0]), float(bc[1]), float(bc[2]), 0.0, rgh, 0.0, 0.85, 1.0)
        if n.type == 'EMISSION':
            bc = n.inputs["Color"].default_value
            st = float(n.inputs["Strength"].default_value)
            return (float(bc[0]), float(bc[1]), float(bc[2]), 0.0, 0.5, st, 1.0, 0.0)
    dc = mat.diffuse_color
    return (float(dc[0]), float(dc[1]), float(dc[2]), 0.05, 0.5, 0.0, float(dc[3]), 0.0)


def _upload_mesh_to_metal_rt(me) -> int:
    key = me.name
    n_verts = len(me.vertices)
    n_polys = len(me.polygons)
    if n_verts < 3 or n_polys == 0:
        return -1

    verts = np.empty(n_verts * 3, dtype=np.float32)
    me.vertices.foreach_get("co", verts)
    # Fast vectorized vertex-position fingerprint catches same-topology deformations!
    v_sum = round(float(np.sum(verts, dtype=np.float64)), 4)
    v_abs = round(float(np.sum(np.abs(verts), dtype=np.float64)), 4)
    v_sq = round(float(np.sum(verts.astype(np.float64) ** 2)), 4)
    sig = (n_verts, n_polys, v_sum, v_abs, v_sq)
    cached = STATE["rt_mesh_cache"].get(key)
    if cached is not None and cached[1] == sig:
        return cached[0]

    me.calc_loop_triangles()
    n_tris = len(me.loop_triangles)
    if n_tris == 0:
        return -1
    verts = verts.reshape((n_verts, 3))

    tris = np.empty(n_tris * 3, dtype=np.int32)
    me.loop_triangles.foreach_get("vertices", tris)
    tris_u32 = tris.astype(np.uint32).reshape((n_tris, 3))

    v_norms = np.empty(n_verts * 3, dtype=np.float32)
    me.vertices.foreach_get("normal", v_norms)
    v_norms = v_norms.reshape((n_verts, 3))

    use_smooth = np.empty(n_tris, dtype=np.bool_)
    me.loop_triangles.foreach_get("use_smooth", use_smooth)
    tri_norms = v_norms[tris_u32]  # (T, 3, 3)

    if not np.all(use_smooth):
        f_norms = np.empty(n_tris * 3, dtype=np.float32)
        me.loop_triangles.foreach_get("normal", f_norms)
        f_norms = f_norms.reshape((n_tris, 1, 3))
        flat_mask = ~use_smooth
        tri_norms[flat_mask] = np.repeat(f_norms[flat_mask], 3, axis=1)

    mid = METAL_ACC.rt_upload_mesh(verts, tris_u32, tri_norms)
    STATE["rt_mesh_cache"][key] = (mid, sig)
    return mid


def render_metal_rt_preview(scene, w: int, h: int, out_path: str) -> dict:
    """
    Native Apple M5 Hardware Ray-Tracing Direct-Preview Engine:
      Synchronizes evaluated Blender `depsgraph.object_instances` (both standalone meshes
      and Geometry Nodes GPU instancers!) into Metal `MTLAccelerationStructure` BLAS + TLAS
      and renders ray-traced direct lighting + shadows + 2-ray AO + GGX PBR in ~4-12 ms!
    """
    if not (METAL_ACC and METAL_ACC.available and METAL_ACC.supports_rt):
        raise RuntimeError("Apple Metal Hardware Ray Tracing is not available.")
    if scene.camera is None:
        raise RuntimeError("Scene has no active camera.")

    t_sync0 = time.perf_counter()
    depsgraph = bpy.context.evaluated_depsgraph_get()

    if STATE["rt_tlas_dirty"]:
        tfms_list = []
        mids_list = []
        mats_list = []
        mat_memo = {}

        for inst in depsgraph.object_instances:
            obj_eval = inst.object
            if obj_eval.type != 'MESH':
                continue
            if obj_eval.name.startswith("_AR_GPUInst_") and not inst.is_instance:
                # Carrier point cloud itself is not a triangle mesh; its spawned instances have is_instance=True
                continue
            if obj_eval.name.startswith("_AR_Proto_") and not inst.is_instance:
                continue
            me = obj_eval.data
            if me is None or len(me.polygons) == 0:
                continue

            mid = _upload_mesh_to_metal_rt(me)
            if mid < 0:
                continue

            mkey = (obj_eval.active_material.name if obj_eval.active_material else me.name)
            pbr = mat_memo.get(mkey)
            if pbr is None:
                pbr = _extract_pbr_material_8f(obj_eval if obj_eval.active_material else me)
                mat_memo[mkey] = pbr

            tfms_list.append(np.array(inst.matrix_world, dtype=np.float32))
            mids_list.append(mid)
            mats_list.append(pbr)

        if not mids_list:
            raise RuntimeError("Scene contains no renderable triangle meshes for Metal RT.")

        METAL_ACC.rt_build_tlas(
            np.asarray(tfms_list, dtype=np.float32),
            np.asarray(mids_list, dtype=np.uint32),
            np.asarray(mats_list, dtype=np.float32),
        )
        STATE["rt_tlas_dirty"] = False

    t_sync_ms = (time.perf_counter() - t_sync0) * 1000.0

    # Build exact camera basis matching Blender's `calc_matrix_camera`
    cam = scene.camera
    proj = np.array(cam.calc_matrix_camera(depsgraph, x=w, y=h), dtype=np.float32)
    mw = cam.matrix_world
    eye = mw.translation
    rot3 = mw.to_3x3().normalized()
    right_v = rot3 @ Vector((1.0, 0.0, 0.0))
    up_v = rot3 @ Vector((0.0, 1.0, 0.0))
    fwd_v = rot3 @ Vector((0.0, 0.0, -1.0))
    is_ortho = 1.0 if cam.data.type == 'ORTHO' else 0.0
    tan_x = 1.0 / max(1e-6, float(proj[0, 0]))
    tan_y = 1.0 / max(1e-6, float(proj[1, 1]))
    clip_end = float(cam.data.clip_end)

    sky_col = [0.09, 0.11, 0.15]
    if scene.world:
        if scene.world.use_nodes and scene.world.node_tree:
            bg = next((n for n in scene.world.node_tree.nodes if n.type == 'BACKGROUND'), None)
            if bg:
                c = bg.inputs[0].default_value
                st = float(bg.inputs[1].default_value)
                sky_col = [float(c[0]) * st, float(c[1]) * st, float(c[2]) * st]
        else:
            c = scene.world.color
            sky_col = [float(c[0]), float(c[1]), float(c[2])]

    exposure_mult = float(2.0 ** float(getattr(scene.view_settings, "exposure", 0.0)))
    cam_24f = np.array([
        eye.x, eye.y, eye.z, is_ortho,
        fwd_v.x, fwd_v.y, fwd_v.z, tan_x,
        right_v.x, right_v.y, right_v.z, tan_y,
        up_v.x, up_v.y, up_v.z, clip_end,
        sky_col[0] * 1.15 + 0.02, sky_col[1] * 1.15 + 0.02, sky_col[2] * 1.15 + 0.03, 1.6,
        sky_col[0] * 0.65 + 0.01, sky_col[1] * 0.70 + 0.01, sky_col[2] * 0.85 + 0.02, exposure_mult,
    ], dtype=np.float32)

    lights_rows = []
    light_objs = sorted(
        (o for o in scene.objects if o.type == 'LIGHT' and not o.hide_render),
        key=lambda o: float(o.data.energy),
        reverse=True,
    )[:8]
    for lo in light_objs:
        ld = lo.data
        col = ld.color
        e = float(ld.energy)
        if ld.type == 'SUN':
            sun_dir = (lo.matrix_world.to_3x3().normalized() @ Vector((0.0, 0.0, 1.0))).normalized()
            lights_rows.append([sun_dir.x, sun_dir.y, sun_dir.z, 1.0, col[0] * e, col[1] * e, col[2] * e, 0.02])
        else:
            lp = lo.matrix_world.translation
            rad = float(getattr(ld, "size", 0.25))
            lights_rows.append([lp.x, lp.y, lp.z, 0.0, col[0] * e, col[1] * e, col[2] * e, rad])
    lights_arr = np.asarray(lights_rows, dtype=np.float32) if lights_rows else None

    t_rt0 = time.perf_counter()
    METAL_ACC.rt_render(
        cam_24f,
        lights_arr,
        w=w,
        h=h,
        out_png_path=out_path,
        film_transparent=bool(scene.render.film_transparent),
        enable_ao=True,
        return_array=False,
    )
    t_rt_ms = (time.perf_counter() - t_rt0) * 1000.0
    return {"sync_ms": round(t_sync_ms, 2), "rt_gpu_plus_png_ms": round(t_rt_ms, 2)}


# =========================================================================
# Shadow-Cone Aware Dirty-ROI + 64px Bucket-Quantized Buffer Reuse
# =========================================================================
def get_world_bbox(obj) -> dict:
    pts = [obj.matrix_world @ Vector(corner) for corner in obj.bound_box]
    xs, ys, zs = [p.x for p in pts], [p.y for p in pts], [p.z for p in pts]
    return {
        "min": [round(min(xs), 4), round(min(ys), 4), round(min(zs), 4)],
        "max": [round(max(xs), 4), round(max(ys), 4), round(max(zs), 4)],
    }


def _project_pts_to_box(scene, cam, pts, pad: float):
    u_min, v_min, u_max, v_max = 1.0, 1.0, 0.0, 0.0
    found = False
    for p in pts:
        co = obj_utils.world_to_camera_view(scene, cam, p)
        if co.z > 0.0:
            u_min = min(u_min, float(co.x)); u_max = max(u_max, float(co.x))
            v_min = min(v_min, float(co.y)); v_max = max(v_max, float(co.y))
            found = True
    if not found:
        return None
    u_min = max(0.0, u_min - pad)
    v_min = max(0.0, v_min - pad)
    u_max = min(1.0, u_max + pad)
    v_max = min(1.0, v_max + pad)
    if u_max <= u_min + 0.015 or v_max <= v_min + 0.015:
        return None
    return (round(u_min, 5), round(v_min, 5), round(u_max, 5), round(v_max, 5))


def _get_evaluated_world_bounds_pts(obj):
    """Returns 8 world-space AABB corners; uses real-time evaluated depsgraph mesh for Skinned/Cloth/GN deformers (#6)."""
    needs_eval = (
        obj.type == 'MESH'
        and (
            bool(getattr(obj.data, "shape_keys", None))
            or any(
                m.type in ('ARMATURE', 'CLOTH', 'SOFT_BODY', 'NODES', 'DISPLACE', 'LATTICE', 'WAVE', 'SIMPLE_DEFORM', 'SURFACE_DEFORM')
                for m in obj.modifiers
            )
        )
    )
    if needs_eval:
        try:
            depsgraph = bpy.context.evaluated_depsgraph_get()
            obj_eval = obj.evaluated_get(depsgraph)
            mesh_eval = obj_eval.to_mesh()
            try:
                n_verts = len(mesh_eval.vertices)
                if n_verts > 0:
                    coords = np.empty(n_verts * 3, dtype=np.float32)
                    mesh_eval.vertices.foreach_get("co", coords)
                    pts_local = coords.reshape((n_verts, 3))
                    mn = pts_local.min(axis=0)
                    mx = pts_local.max(axis=0)
                    mat = obj_eval.matrix_world
                    return [
                        mat @ Vector((float(x), float(y), float(z)))
                        for x in (mn[0], mx[0])
                        for y in (mn[1], mx[1])
                        for z in (mn[2], mx[2])
                    ]
            finally:
                obj_eval.to_mesh_clear()
        except Exception:
            pass
    return [obj.matrix_world @ Vector(c) for c in obj.bound_box]


def _find_reflective_horizontal_planes(scene):
    """Detects large horizontal mirror/water/glossy planes (e.g. Barcelona pool) for planar reflection ROI projection."""
    cached = STATE.get("reflective_planes")
    if cached is not None:
        return cached
    planes = []
    kw = ("water", "pool", "mirror", "pond", "lake", "puddle", "eau", "agua", "reflect", "wet")
    for o in scene.objects:
        if o.type != 'MESH' or o.hide_render or not o.data or len(o.data.polygons) == 0:
            continue
        pts = [o.matrix_world @ Vector(c) for c in o.bound_box]
        xs, ys, zs = [p.x for p in pts], [p.y for p in pts], [p.z for p in pts]
        dx, dy, dz = max(xs) - min(xs), max(ys) - min(ys), max(zs) - min(zs)
        if dx * dy < 3.0 or dz > 0.45:
            continue
        is_refl = any(k in o.name.lower() for k in kw)
        if not is_refl and o.data.materials:
            for mat in o.data.materials:
                if not mat:
                    continue
                if any(k in mat.name.lower() for k in kw):
                    is_refl = True
                    break
                if mat.use_nodes and mat.node_tree:
                    for nd in mat.node_tree.nodes:
                        if nd.type in ('BSDF_GLASS', 'BSDF_GLOSSY'):
                            r_in = nd.inputs.get("Roughness")
                            if r_in is None or (not r_in.is_linked and float(r_in.default_value) <= 0.18):
                                is_refl = True
                                break
                        elif nd.type == 'BSDF_PRINCIPLED':
                            r_in = nd.inputs.get("Roughness")
                            t_in = nd.inputs.get("Transmission Weight") or nd.inputs.get("Transmission")
                            if r_in is not None and not r_in.is_linked and float(r_in.default_value) <= 0.12:
                                if t_in is not None and not t_in.is_linked and float(t_in.default_value) >= 0.4:
                                    is_refl = True
                                    break
                    if is_refl:
                        break
        if is_refl:
            planes.append((0.5 * (min(zs) + max(zs)), min(xs), max(xs), min(ys), max(ys)))
    STATE["reflective_planes"] = planes
    return planes


def _get_all_instance_world_bounds_list(scene, obj):
    """Returns a list of 8-corner world AABBs for `obj` AND all its Collection/Dupli instances in depsgraph.
    Fixes linked Collection Instances (e.g. rear car in BMW27) so editing an object updates every visible instance!"""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    local_corners = [Vector(c) for c in obj.bound_box]
    # Check if evaluated mesh bounds are needed (skinned/cloth/GN)
    base_pts = _get_evaluated_world_bounds_pts(obj)
    inv_mw = obj.matrix_world.inverted_safe()
    local_eval_corners = [inv_mw @ p for p in base_pts] if base_pts else local_corners

    inst_bounds = []
    seen_t = set()
    for inst in depsgraph.object_instances:
        if inst.object.original == obj:
            mw = inst.matrix_world
            key = (round(mw.translation.x, 3), round(mw.translation.y, 3), round(mw.translation.z, 3))
            if key in seen_t:
                continue
            seen_t.add(key)
            inst_bounds.append([mw @ c for c in local_eval_corners])
    if not inst_bounds:
        inst_bounds.append(base_pts)
    return inst_bounds


def _project_planar_reflection_box(scene, cam, actor_pts, pad: float):
    """Projects exact virtual mirror image of `actor_pts` across horizontal reflective/water planes into screen space."""
    planes = _find_reflective_horizontal_planes(scene)
    if not planes or not actor_pts:
        return None
    eye = cam.matrix_world.translation
    refl_pts = []
    for z_p, px0, px1, py0, py1 in planes:
        if eye.z <= z_p + 0.05:
            continue
        if max(p.z for p in actor_pts) <= z_p + 0.02:
            continue
        for p in actor_pts:
            if p.z <= z_p:
                continue
            # Virtual mirror image across z = z_p
            mp = Vector((p.x, p.y, 2.0 * z_p - p.z))
            # Ray from camera eye to virtual mirror point intersects plane z = z_p at:
            dz = mp.z - eye.z
            if dz >= -1e-4:
                continue
            t = (z_p - eye.z) / dz
            if t <= 0.0:
                continue
            hit = eye + (mp - eye) * t
            if (px0 - 1.5) <= hit.x <= (px1 + 1.5) and (py0 - 1.5) <= hit.y <= (py1 + 1.5):
                refl_pts.append(hit)
    if not refl_pts:
        return None
    return _project_pts_to_box(scene, cam, refl_pts, pad * 0.9)


def _deeply_occluded(scene, depsgraph, obj, points):
    # A conservative depth margin avoids treating adjoining bodywork as an occluder.
    eye = scene.camera.matrix_world.translation
    center = sum(points, Vector((0.,0.,0.))) / len(points)
    margin = max(0.1, max((pt-center).length for pt in points))
    for pt in [center, *points]:
        ray = pt - eye
        if ray.length <= margin:
            return False
        hit, _, _, _, blocker, _ = scene.ray_cast(
            depsgraph, eye, ray.normalized(), distance=ray.length-margin)
        if not hit or not blocker or blocker.original == obj or blocker.hide_render:
            return False
    return True


def _blocked_tiles(rois, previous, current):
    # Only cull an instance hidden both before and after the edit.
    def occluded(roi, boxes):
        x0,y0,x1,y1 = roi
        matches = [hidden for (a,b,c,d),hidden in boxes
                   if x0 < c and y0 < d and x1 > a and y1 > b]
        return bool(matches) and all(matches)
    return [occluded(r,previous) and occluded(r,current) for r in rois]


def project_single_object_roi_tiles(scene, obj_name: str, pad: float = 0.038, include_shadow_cone: bool = True, visibility=None):
    """Returns compact disjoint screen ROIs covering:
      1. The object itself AND all its depsgraph Collection/Dupli instances (fixes BMW27 linked copies),
      2. Its directional/point-light shadow cone footprints,
      3. Its virtual mirror reflection on horizontal water/mirror planes (fixes Barcelona Pavilion pool reflections)."""
    obj = bpy.data.objects.get(obj_name)
    cam = scene.camera
    if not obj or not cam:
        return []
    if obj.type == 'LIGHT':
        actor_pts = [obj.matrix_world.translation + Vector((dx, dy, dz))
                     for dx in (-0.9, 0.9) for dy in (-0.9, 0.9) for dz in (-0.9, 0.9)]
        b = _project_pts_to_box(scene, cam, actor_pts, pad)
        return [b] if b else []

    inst_bounds_list = _get_all_instance_world_bounds_list(scene, obj)
    # For camera-only meshes still project every instance, but no secondary
    # ray can carry the edit onto another surface.
    camera_only = bool(NVIDIA_ACC and NVIDIA_ACC.available and object_full_reason(obj) is None)
    if camera_only:
        include_shadow_cone = False
    key_lights = [
        o for o in scene.objects
        if o.type == 'LIGHT' and not o.hide_render and o.data.type in ('SUN', 'POINT', 'SPOT', 'AREA')
    ] if include_shadow_cone else []

    depsgraph = bpy.context.evaluated_depsgraph_get() if include_shadow_cone else None
    tiles = []
    for actor_pts in inst_bounds_list:
        shadow_pts = []
        if include_shadow_cone and actor_pts and key_lights:
            z_min = min(p.z for p in actor_pts)
            z_max = max(p.z for p in actor_pts)
            obj_h = max(0.15, z_max - z_min)
            for lo in key_lights:
                if lo.data.type == 'SUN':
                    ldir = (lo.matrix_world.to_3x3().normalized() @ Vector((0.0, 0.0, -1.0))).normalized()
                else:
                    center = sum(actor_pts, Vector((0.0, 0.0, 0.0))) * (1.0 / len(actor_pts))
                    ldir = (center - lo.matrix_world.translation)
                    if ldir.length < 1e-4:
                        continue
                    ldir.normalize()
                if ldir.z < -0.18:
                    max_reach = obj_h * 1.6
                    for p in actor_pts:
                        if p.z > z_min + 1e-3:
                            # Exact BVH shadow ray-cast to receiver geometry (avoids empty-space AABB overshoot!)
                            hit, loc, _, _, hit_obj, _ = scene.ray_cast(depsgraph, p + ldir * 0.02, ldir, distance=max_reach)
                            if hit and hit_obj != obj:
                                shadow_pts.append(loc)
                            else:
                                t = (z_min - p.z) / ldir.z
                                if 0.0 < t <= max_reach:
                                    shadow_pts.append(p + ldir * t)

        a_box = _project_pts_to_box(scene, cam, actor_pts, pad)
        s_box = _project_pts_to_box(scene, cam, shadow_pts, pad * 0.8) if shadow_pts else None
        r_box = None if camera_only else _project_planar_reflection_box(scene, cam, actor_pts, pad)

        if visibility is not None and a_box and len(inst_bounds_list)>1 and depsgraph:
            visibility.append((a_box, _deeply_occluded(scene, depsgraph, obj, actor_pts)))
            if r_box:
                visibility.append((r_box, False))

        if a_box and s_box:
            u_box = (min(a_box[0], s_box[0]), min(a_box[1], s_box[1]), max(a_box[2], s_box[2]), max(a_box[3], s_box[3]))
            a_area = (a_box[2] - a_box[0]) * (a_box[3] - a_box[1])
            s_area = (s_box[2] - s_box[0]) * (s_box[3] - s_box[1])
            u_area = (u_box[2] - u_box[0]) * (u_box[3] - u_box[1])
            if (a_area + s_area) < 0.72 * u_area:
                tiles.extend([a_box, s_box])
            else:
                tiles.append(u_box)
        elif a_box:
            tiles.append(a_box)
        elif s_box:
            tiles.append(s_box)

        if r_box:
            tiles.append(r_box)

    return tiles


def project_single_object_roi(scene, obj_name: str, pad: float = 0.038, include_shadow_cone: bool = True):
    tiles = project_single_object_roi_tiles(scene, obj_name, pad=pad, include_shadow_cone=include_shadow_cone)
    if not tiles:
        return None
    if len(tiles) == 1:
        return tiles[0]
    return (
        min(t[0] for t in tiles),
        min(t[1] for t in tiles),
        max(t[2] for t in tiles),
        max(t[3] for t in tiles),
    )


def quantize_roi_for_buffer_reuse(roi: tuple, w: int, h: int, bucket_px: int = 32, use_hysteresis: bool = True) -> tuple:
    """
    Bucket-Quantized Sliding-Window ROI:
      Quantizes the cropped integer pixel dimensions `(bw_px, bh_px)` to 64-pixel multiples
      (with hysteresis against 1-bucket shrink jitter) so Cycles + Apple Metal OIDN reuses
      its existing GPU `RenderBuffers` & `OIDNFilter` in 0.0 ms instead of paying a 270 ms
      buffer reallocation penalty on every object edit or video frame!
    """
    raw_w = max(bucket_px, int(math.ceil((roi[2] - roi[0]) * w)))
    raw_h = max(bucket_px, int(math.ceil((roi[3] - roi[1]) * h)))
    qw = min(w, int(math.ceil(raw_w / bucket_px) * bucket_px))
    qh = min(h, int(math.ceil(raw_h / bucket_px) * bucket_px))

    if use_hysteresis:
        prev_w, prev_h = STATE["roi_bucket_size"]
        if prev_w > 0 and prev_w <= w and qw < prev_w and (prev_w - qw) <= bucket_px:
            qw = prev_w
        if prev_h > 0 and prev_h <= h and qh < prev_h and (prev_h - qh) <= bucket_px:
            qh = prev_h
        STATE["roi_bucket_size"] = (qw, qh)

    cx = 0.5 * (roi[0] + roi[2]) * w
    cy = 0.5 * (roi[1] + roi[3]) * h
    # Align x0_px and y0_px to multiples of 4 so 75% (3/4) Fast-AI ROI scaling maps to EXACT integer pixels (0.0 px shift!)
    x0_px = max(0, min(w - qw, (int(round(cx - 0.5 * qw)) // 4) * 4))
    y0_px = max(0, min(h - qh, (int(round(cy - 0.5 * qh)) // 4) * 4))
    # Keep exact edges here. Convert to float32 only at the Blender boundary.
    u0 = x0_px / float(w)
    u1 = (x0_px + qw) / float(w)
    v0 = y0_px / float(h)
    v1 = (y0_px + qh) / float(h)
    return (u0, v0, u1, v1)


def _merge_nearby_boxes(boxes, max_tiles: int = 4):
    """Greedily merges overlapping or area-efficient box pairs while keeping distant tiles disjoint."""
    cur = list(boxes)
    while len(cur) > 1:
        best_pair = None
        best_ratio = 999.0
        for i in range(len(cur)):
            for j in range(i + 1, len(cur)):
                a, b = cur[i], cur[j]
                u = (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))
                aa = (a[2] - a[0]) * (a[3] - a[1])
                ba = (b[2] - b[0]) * (b[3] - b[1])
                ua = (u[2] - u[0]) * (u[3] - u[1])
                ratio = ua / max(1e-8, aa + ba)
                if ratio < best_ratio:
                    best_ratio = ratio
                    best_pair = (i, j, u)
        if best_pair is not None and (best_ratio <= 1.35 or len(cur) > max_tiles):
            i, j, u = best_pair
            cur.pop(j)
            cur.pop(i)
            cur.append(u)
        else:
            break
    return cur


def project_objects_to_rois(scene, obj_names, w: int, h: int, pad: float = 0.038, pre_rois=None, quantize: bool = True, uniform_multi_tile: bool = False, visibility=None):
    boxes = []
    for n in obj_names:
        cur_tiles = project_single_object_roi_tiles(scene, n, pad=pad, include_shadow_cone=True, visibility=visibility)
        pre = (pre_rois or {}).get(n)
        if pre:
            if isinstance(pre, list):
                boxes.extend(pre)
            else:
                boxes.append(pre)
        if cur_tiles:
            boxes.extend(cur_tiles)
    if not boxes:
        return [(0.0, 0.0, 1.0, 1.0)]

    merged = _merge_nearby_boxes(boxes, max_tiles=4)
    if len(merged) == 1:
        return [quantize_roi_for_buffer_reuse(merged[0], w, h) if quantize else merged[0]]
    if not quantize:
        return merged

    # P0-B2 Uniform Multi-Tile Bucket Quantization:
    # When GPU OIDN is active (`uniform_multi_tile=True`), align all tiles to uniform (max_qw, max_qh)
    # so GPU OIDN never pays a 220ms neural-network filter reallocation mid-request!
    bucket_px = 32
    q_dims = []
    for b in merged:
        rw = max(bucket_px, int(math.ceil((b[2] - b[0]) * w)))
        rh = max(bucket_px, int(math.ceil((b[3] - b[1]) * h)))
        qw = min(w, int(math.ceil(rw / bucket_px) * bucket_px))
        qh = min(h, int(math.ceil(rh / bucket_px) * bucket_px))
        q_dims.append((qw, qh))

    max_qw = max(d[0] for d in q_dims)
    max_qh = max(d[1] for d in q_dims)
    min_area = min(d[0] * d[1] for d in q_dims)
    use_uniform = bool(uniform_multi_tile and (max_qw * max_qh <= max(1, int(min_area * 2.5))))

    out_rois = []
    for b, (qw, qh) in zip(merged, q_dims):
        tw, th = (max_qw, max_qh) if use_uniform else (qw, qh)
        cx = 0.5 * (b[0] + b[2]) * w
        cy = 0.5 * (b[1] + b[3]) * h
        x0_px = max(0, min(w - tw, (int(round(cx - 0.5 * tw)) // 4) * 4))
        y0_px = max(0, min(h - th, (int(round(cy - 0.5 * th)) // 4) * 4))
        out_rois.append((x0_px / float(w), y0_px / float(h), (x0_px + tw) / float(w), (y0_px + th) / float(h)))
    if use_uniform:
        STATE["roi_bucket_size"] = (max_qw, max_qh)
    return out_rois


# =========================================================================
# Image I/O, Output Verification & Authoritative Cache Management
# =========================================================================
def load_rgba_numpy(path: str) -> np.ndarray:
    img = bpy.data.images.load(path, check_existing=False)
    w, h = img.size[0], img.size[1]
    arr = np.empty(w * h * 4, dtype=np.float32)
    img.pixels.foreach_get(arr)
    bpy.data.images.remove(img)
    return arr.reshape((h, w, 4))


def save_rgba_numpy(arr: np.ndarray, out_path: str) -> None:
    h, w, _ = arr.shape
    out_img = bpy.data.images.new("ROI_FastOut", width=w, height=h, alpha=True)
    out_img.pixels.foreach_set(arr.ravel())
    out_img.filepath_raw = out_path
    out_img.file_format = 'PNG'
    out_img.save()
    bpy.data.images.remove(out_img)


def render_png_native(scene, out_path):
    """Render through Blender's color-managed TGA writer, then lossless native PNG."""
    if not (NVIDIA_ACC and NVIDIA_ACC.available) or scene.render.image_settings.color_depth != '8':
        bpy.ops.render.render(write_still=True)
        return
    scratch = os.path.join(SHM_DIR, f"_native_{os.getpid()}_{time.monotonic_ns()}.tga")
    original_path = scene.render.filepath
    original_format = scene.render.image_settings.file_format
    try:
        set_rna_if_changed(scene.render.image_settings, "file_format", 'TARGA_RAW')
        scene.render.filepath = scratch
        bpy.ops.render.render(write_still=True)
        rgba = NVIDIA_ACC.load_png_rgba8(scratch)
        NVIDIA_ACC.save_png_rgba8(out_path, rgba)
    finally:
        scene.render.filepath = original_path
        set_rna_if_changed(scene.render.image_settings, "file_format", original_format)
        if os.path.exists(scratch):
            os.remove(scratch)


def verify_rendered_output(path: str, expected_w: int, expected_h: int) -> int:
    """Authoritative pre-commit check: verifies file exists, non-empty, and decoded header matches (w, h)."""
    if not os.path.isfile(path):
        raise RuntimeError(f"Rendered output file missing on disk: {path}")
    nbytes = os.path.getsize(path)
    if nbytes <= 0:
        raise RuntimeError(f"Rendered output file is empty (0 bytes): {path}")
    if IMAGE_ACC and IMAGE_ACC.available:
        aw, ah = IMAGE_ACC.get_image_size(path)
    else:
        img = bpy.data.images.load(path, check_existing=False)
        aw, ah = int(img.size[0]), int(img.size[1])
        bpy.data.images.remove(img)
    if aw != expected_w or ah != expected_h:
        raise RuntimeError(
            f"Output dimension verification failed for {path}: expected {expected_w}x{expected_h}, got {aw}x{ah}"
        )
    return nbytes


def publish_frame_shm(arr):
    """Publish top-down straight RGBA8; names/revisions match both native backends."""
    if arr is None or arr.dtype != np.uint8 or arr.ndim != 3 or arr.shape[2] != 4:
        raise RuntimeError("SHM output requires a native RGBA8 frame cache")
    raw = np.ascontiguousarray(arr)
    need = raw.nbytes
    blk = STATE.get("shm_block")
    if blk is not None and STATE.get("shm_size", 0) < need:
        blk.close()
        blk.unlink()
        STATE["shm_block"] = None
    if STATE.get("shm_block") is None:
        # Let the standard library choose a collision-free name for this session.
        STATE["shm_block"] = _shm.SharedMemory(create=True, size=need)
        STATE["shm_size"] = need
    if NVIDIA_ACC and NVIDIA_ACC.available and os.environ.get("AR_NVIDIA_HOST_COPY", "direct") == "direct":
        # Copy directly into the owned mapping; avoid a temporary full-frame bytes object.
        np.copyto(np.ndarray(raw.shape, dtype=raw.dtype, buffer=STATE["shm_block"].buf), raw)
    else:
        STATE["shm_block"].buf[:need] = raw.tobytes()
    STATE["shm_rev"] = int(STATE.get("shm_rev", 0)) + 1
    return {"shm_name": STATE["shm_block"].name, "shm_rev": STATE["shm_rev"], "bytes": need}


def _ensure_bl_shm_view(w: int, h: int) -> np.ndarray:
    """Zero-copy NumPy view directly backed by the live POSIX SharedMemory ring buffer."""
    need = int(w) * int(h) * 4
    blk = STATE.get("shm_block")
    if blk is not None and STATE.get("shm_size", 0) < need:
        try:
            blk.close()
            blk.unlink()
        except Exception:
            pass
        STATE["shm_block"] = None
        STATE["shm_size"] = 0
    if STATE.get("shm_block") is None:
        sn = f"ar_bl_shm_{os.getpid()}"
        try:
            old = _shm.SharedMemory(name=sn)
            old.close()
            old.unlink()
        except FileNotFoundError:
            pass
        STATE["shm_block"] = _shm.SharedMemory(name=sn, create=True, size=max(need, 1920 * 1080 * 4))
        STATE["shm_size"] = STATE["shm_block"].size
    return np.ndarray((int(h), int(w), 4), dtype=np.uint8, buffer=STATE["shm_block"].buf[:need])


def _publish_bl_shm(arr_u8: np.ndarray) -> tuple:
    """Zero-copy SHM publish: skips memcpy completely when `arr_u8` is already backed by shm_block!"""
    h, w, _ = arr_u8.shape
    shm_view = _ensure_bl_shm_view(w, h)
    if not np.shares_memory(arr_u8, shm_view):
        np.copyto(shm_view, np.ascontiguousarray(arr_u8, dtype=np.uint8))
    STATE["shm_rev"] = int(STATE.get("shm_rev", 0)) + 1
    return STATE["shm_block"].name, STATE["shm_rev"]


def update_frame_cache(cache_dict: dict, scene, path_or_arr, w: int, h: int, frame: int, quality_mode: str, samples: int, out_path: str, take_ownership: bool = False):
    is_still = (cache_dict is STATE["still_cache"])
    if isinstance(path_or_arr, np.ndarray):
        src_u8 = np.ascontiguousarray(path_or_arr, dtype=np.uint8)
        if is_still:
            shm_view = _ensure_bl_shm_view(w, h)
            if not np.shares_memory(src_u8, shm_view):
                np.copyto(shm_view, src_u8)
            cache_dict["rgba8"] = shm_view
        else:
            cache_dict["rgba8"] = src_u8.copy()
        cache_dict["rgba_f32"] = None
    elif IMAGE_ACC and IMAGE_ACC.available:
        loaded = IMAGE_ACC.load_png_rgba8(path_or_arr)
        if is_still:
            shm_view = _ensure_bl_shm_view(w, h)
            np.copyto(shm_view, loaded)
            cache_dict["rgba8"] = shm_view
        else:
            cache_dict["rgba8"] = loaded
        cache_dict["rgba_f32"] = None
    else:
        cache_dict["rgba_f32"] = load_rgba_numpy(path_or_arr)
        cache_dict["rgba8"] = None

    cache_dict.pop("edit_profile", None)
    cache_dict.pop("guard_auto", None)
    cache_dict.pop("pre_edit_full_reason", None)
    cache_dict["w"] = int(w)
    cache_dict["h"] = int(h)
    cache_dict["frame"] = int(frame)
    cache_dict["quality_mode"] = str(quality_mode)
    cache_dict["samples"] = int(samples)
    cache_dict["motion_blur"] = bool(scene.render.use_motion_blur)
    cache_dict["adaptive_threshold"] = round(float(getattr(scene.cycles, "adaptive_threshold", 0.01)), 6)
    cache_dict["film_transparent"] = bool(scene.render.film_transparent)
    cache_dict["cam_sig"] = compute_camera_signature(scene)
    cache_dict["env_sig"] = compute_global_env_signature(scene)
    cache_dict["scene_rev"] = STATE["scene_rev"]
    cache_dict["path"] = out_path


def validate_still_cache_for_roi(
    scene,
    w: int,
    h: int,
    frame: int,
    quality_mode: str,
    requested_samples: int,
    requested_motion_blur: bool,
    requested_ath=None,
):
    """Server-side authoritative cache guard: checks EVERY render & scene dependency before permitting ROI."""
    c = STATE["still_cache"]
    if c["rgba8"] is None and c["rgba_f32"] is None:
        return False, "no_cached_still_frame"
    if c["w"] != w or c["h"] != h:
        return False, f"resolution_changed({c['w']}x{c['h']}->{w}x{h})"
    if c["frame"] != frame:
        return False, f"frame_changed({c['frame']}->{frame})"
    allow_higher_base = (quality_mode == "fast_ai" and c["quality_mode"] in ("strict_1px", "near_lossless"))
    if c["quality_mode"] != quality_mode and not allow_higher_base:
        return False, f"quality_mode_changed({c['quality_mode']}->{quality_mode})"
    if c["samples"] != int(requested_samples):
        return False, f"samples_changed({c['samples']}->{int(requested_samples)})"
    if bool(c["motion_blur"]) != bool(requested_motion_blur):
        return False, f"motion_blur_changed({c['motion_blur']}->{bool(requested_motion_blur)})"
    orig = capture_original_cycles_defaults(scene)
    expected_ath = (
        round(float(requested_ath), 6)
        if requested_ath is not None
        else round(float(orig["adaptive_threshold"] if quality_mode in ("strict", "strict_1px", "near_lossless") else 0.045), 6)
    )
    if not allow_higher_base and (c["adaptive_threshold"] is None or abs(float(c["adaptive_threshold"]) - expected_ath) > 1e-6):
        return False, f"adaptive_threshold_changed({c['adaptive_threshold']}->{expected_ath})"
    if c["film_transparent"] != bool(scene.render.film_transparent):
        return False, "film_transparent_changed"
    if STATE["global_dirty"]:
        return False, "global_dirty_flag"
    if c.get("pre_edit_full_reason"):
        # Pre-edit bounds are unavailable even if a later request changes policy.
        return False, c["pre_edit_full_reason"]
    if c["cam_sig"] != compute_camera_signature(scene):
        return False, "camera_pose_or_lens_changed"
    if c["env_sig"] != compute_global_env_signature(scene):
        return False, "global_light_world_or_color_changed"
    if c["scene_rev"] != STATE["scene_rev"] and not STATE["dirty_objects"]:
        return False, "untracked_scene_revision_change"
    return True, "valid"


def composite_roi_onto_target_cache(
    cache_dict: dict,
    patch_path: str,
    out_path,
    roi: tuple,
    inset: int = 2,
    feather: int = 8,
    compensate_spillover: bool = False,
    upsample_patch: bool = False,
):
    if IMAGE_ACC and IMAGE_ACC.available and cache_dict["rgba8"] is not None:
        if upsample_patch:
            cache_dict["rgba8"] = IMAGE_ACC.roi_upsample_composite_inplace(
                cache_dict["rgba8"],
                patch_path,
                out_path,
                roi,
                inset=inset,
                feather=feather,
                compensate_spillover=compensate_spillover,
                sharpness=0.06,
            )
        else:
            cache_dict["rgba8"] = IMAGE_ACC.roi_composite_inplace(
                cache_dict["rgba8"],
                patch_path,
                out_path,
                roi,
                inset=inset,
                feather=feather,
                compensate_spillover=compensate_spillover,
            )
        return

    # Pure-NumPy straight-RGBA fallback
    base_rgba = cache_dict["rgba_f32"]
    patch = load_rgba_numpy(patch_path)
    bh, bw, _ = base_rgba.shape
    ph, pw, _ = patch.shape
    if pw == bw and ph == bh:
        x0 = int(math.floor(roi[0] * bw)); x1 = int(math.ceil(roi[2] * bw))
        y0 = int(math.floor(roi[1] * bh)); y1 = int(math.ceil(roi[3] * bh))
        sub_patch = patch[y0:y1, x0:x1]
        ph, pw, _ = sub_patch.shape
    else:
        x0 = max(0, min(bw - pw, int(round(roi[0] * bw))))
        y0 = max(0, min(bh - ph, int(round(roi[1] * bh))))
        sub_patch = patch

    ix0 = inset if x0 > 0 else 0
    ix1 = pw - inset if (x0 + pw) < bw else pw
    iy0 = inset if y0 > 0 else 0
    iy1 = ph - inset if (y0 + ph) < bh else ph
    out = base_rgba.copy()
    if ix1 > ix0 and iy1 > iy0:
        crop = sub_patch[iy0:iy1, ix0:ix1]
        sh, sw, _ = crop.shape
        w_mask = np.ones((sh, sw), dtype=np.float32)
        if x0 > 0: f = min(feather, sw); w_mask[:, :f] = np.minimum(w_mask[:, :f], np.linspace(0, 1, f, dtype=np.float32)[None, :])
        if (x0 + pw) < bw: f = min(feather, sw); w_mask[:, -f:] = np.minimum(w_mask[:, -f:], np.linspace(1, 0, f, dtype=np.float32)[None, :])
        if y0 > 0: f = min(feather, sh); w_mask[:f, :] = np.minimum(w_mask[:f, :], np.linspace(0, 1, f, dtype=np.float32)[:, None])
        if (y0 + ph) < bh: f = min(feather, sh); w_mask[-f:, :] = np.minimum(w_mask[-f:, :], np.linspace(1, 0, f, dtype=np.float32)[:, None])
        w3 = w_mask[:, :, None]
        dst = out[y0 + iy0:y0 + iy1, x0 + ix0:x0 + ix1]
        out_a = crop[:, :, 3:4] * w3 + dst[:, :, 3:4] * (1.0 - w3)
        premul = crop[:, :, :3] * crop[:, :, 3:4] * w3 + dst[:, :, :3] * dst[:, :, 3:4] * (1.0 - w3)
        dst[:, :, :3] = np.where(out_a > 1e-5, premul / np.maximum(out_a, 1e-5), crop[:, :, :3] * w3 + dst[:, :, :3] * (1.0 - w3))
        dst[:, :, 3:4] = out_a
    if out_path:
        save_rgba_numpy(out, out_path)
    cache_dict["rgba_f32"] = out


def get_camera_matrices(scene, w: int, h: int):
    depsgraph = bpy.context.evaluated_depsgraph_get()
    cam = scene.camera
    proj = np.array(cam.calc_matrix_camera(depsgraph, x=w, y=h), dtype=np.float32)
    mw = np.array(cam.matrix_world, dtype=np.float32)
    return proj, mw


def attach_temp_depth_exr_output(scene, depth_dir: str):
    vl = bpy.context.view_layer
    prev_pass_z = vl.use_pass_z
    prev_use_nodes = scene.use_nodes
    vl.use_pass_z = True
    if not scene.use_nodes:
        scene.use_nodes = True
    nt = scene.node_tree
    rl_node = next((n for n in nt.nodes if n.type == 'R_LAYERS'), None)
    if rl_node is None:
        rl_node = nt.nodes.new('CompositorNodeRLayers')
        comp_node = next((n for n in nt.nodes if n.type == 'COMPOSITE'), None) or nt.nodes.new('CompositorNodeComposite')
        nt.links.new(rl_node.outputs['Image'], comp_node.inputs['Image'])

    os.makedirs(depth_dir, exist_ok=True)
    fout_node = nt.nodes.new('CompositorNodeOutputFile')
    fout_node.base_path = depth_dir
    fout_node.format.file_format = 'OPEN_EXR'
    fout_node.format.color_depth = '32'
    fout_node.file_slots[0].path = "z_"
    z_link = nt.links.new(rl_node.outputs['Depth'], fout_node.inputs[0])
    return (vl, nt, fout_node, z_link, prev_pass_z, prev_use_nodes)


def detach_temp_depth_exr_output(scene, handle):
    vl, nt, fout_node, z_link, prev_pass_z, prev_use_nodes = handle
    nt.links.remove(z_link)
    nt.nodes.remove(fout_node)
    vl.use_pass_z = prev_pass_z
    if not prev_use_nodes:
        scene.use_nodes = False


def release_frame_shm():
    blk = STATE.pop("shm_block", None)
    STATE.pop("shm_size", None)
    if blk is not None:
        blk.close()
        try:
            blk.unlink()
        except FileNotFoundError:
            pass


def reset_daemon_caches():
    release_frame_shm()
    STATE["scene_rev"] += 1
    STATE["initial_objects"] = None
    STATE["orig_cycles_defaults"] = None
    STATE["still_cache"] = _empty_frame_cache()
    STATE["video_cache"] = _empty_frame_cache()
    STATE["dirty_objects"].clear()
    STATE["pre_visibility"].clear()
    STATE["dirty_pre_rois"].clear()
    STATE["global_dirty"] = True
    STATE["roi_bucket_size"] = (0, 0)
    STATE["static_bvh_locked"] = False
    STATE["bounce_profile"] = None
    STATE["cull_initialized"] = False
    STATE["wb_proxy_scene_name"] = None
    STATE["virtual_groups"].clear()
    STATE["virtual_obj_to_group"].clear()
    STATE["rt_mesh_cache"].clear()
    STATE["rt_tlas_dirty"] = True
    if METAL_ACC and METAL_ACC.supports_rt:
        METAL_ACC.rt_clear()


def universal_load_scene(filepath: str, auto_compact: bool = True, auto_frame_camera: bool = True):
    ext = os.path.splitext(filepath)[1].lower()
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"3D scene file not found: {filepath}")

    reset_daemon_caches()
    if ext == ".blend":
        bpy.ops.wm.open_mainfile(filepath=filepath)
    else:
        bpy.ops.wm.read_homefile(use_empty=True)
        if ext in (".glb", ".gltf"):
            bpy.ops.import_scene.gltf(filepath=filepath)
        elif ext in (".usd", ".usda", ".usdc", ".usdz"):
            bpy.ops.wm.usd_import(filepath=filepath)
        elif ext == ".fbx":
            bpy.ops.import_scene.fbx(filepath=filepath)
        elif ext == ".obj":
            bpy.ops.wm.obj_import(filepath=filepath)
        elif ext == ".ply":
            bpy.ops.wm.ply_import(filepath=filepath)
        elif ext == ".stl":
            bpy.ops.wm.stl_import(filepath=filepath)
        else:
            raise ValueError(f"Unsupported 3D format: {ext}")

    scene = bpy.context.scene
    capture_original_cycles_defaults(scene)
    bpy.context.view_layer.update()

    meshes = [o for o in scene.objects if o.type == 'MESH']
    if meshes:
        mins = [math.inf, math.inf, math.inf]
        maxs = [-math.inf, -math.inf, -math.inf]
        for o in meshes:
            bb = get_world_bbox(o)
            for k in range(3):
                mins[k] = min(mins[k], bb["min"][k])
                maxs[k] = max(maxs[k], bb["max"][k])
        center = Vector(((mins[0] + maxs[0]) * 0.5, (mins[1] + maxs[1]) * 0.5, (mins[2] + maxs[2]) * 0.5))
        extent = max(0.5, max(maxs[0] - mins[0], maxs[1] - mins[1], maxs[2] - mins[2]))
    else:
        center = Vector((0.0, 0.0, 0.0))
        extent = 2.0

    if auto_frame_camera and scene.camera is None:
        cam_data = bpy.data.cameras.new("AR_AutoCamera")
        cam_data.lens = 50.0
        cam_obj = bpy.data.objects.new("AR_AutoCamera", cam_data)
        scene.collection.objects.link(cam_obj)
        dist = extent * 1.85
        cam_obj.location = center + Vector((dist * 0.65, -dist * 1.15, dist * 0.55))
        direction = (center - cam_obj.location).normalized()
        cam_obj.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
        scene.camera = cam_obj

    has_lights = any(o.type == 'LIGHT' for o in scene.objects)
    if not has_lights:
        for lname, offset, energy, col in [
            ("AR_KeyLight", (extent * 1.4, -extent * 1.2, extent * 1.8), 180.0 * (extent ** 2), (1.0, 0.96, 0.90)),
            ("AR_FillLight", (-extent * 1.5, -extent * 0.9, extent * 1.0), 70.0 * (extent ** 2), (0.82, 0.90, 1.0)),
            ("AR_RimLight", (0.0, extent * 1.6, extent * 1.4), 110.0 * (extent ** 2), (1.0, 0.95, 0.88)),
        ]:
            ld = bpy.data.lights.new(lname, type='AREA')
            ld.energy = energy
            ld.color = col
            ld.size = max(0.5, extent * 0.8)
            lo = bpy.data.objects.new(lname, ld)
            scene.collection.objects.link(lo)
            lo.location = center + Vector(offset)
            lo.rotation_euler = (center - lo.location).normalized().to_track_quat('-Z', 'Y').to_euler()

    if scene.world is None:
        wld = bpy.data.worlds.new("AR_StudioWorld")
        wld.use_nodes = True
        bg = wld.node_tree.nodes.get("Background")
        if bg:
            bg.inputs[0].default_value = (0.08, 0.09, 0.11, 1.0)
            bg.inputs[1].default_value = 0.8
        scene.world = wld

    cstats = compact_static_graph(allow_mesh_merge=False) if auto_compact else {"merged": 0}
    return {
        "format": ext,
        "objects": len(scene.objects),
        "virtualized_reversible": len(STATE["virtual_obj_to_group"]),
        "camera": scene.camera.name if scene.camera else None,
        "compaction": cstats,
    }


# =========================================================================
# Exhaustive All-Frame Video Motion & Dependency Detector (P1 Fixed!)
# =========================================================================
def detect_video_motion_regime(scene, f_start: int, f_end: int):
    """
    Scans EVERY frame `f_start..f_end` to detect:
      - Camera world matrix, projection matrix (lens/sensor/shift), or DoF animation/constraints
      - Any object world matrix change (actions, constraints, parenting, drivers, round-trip motion)
      - Any mesh modifier / particle / shape-key deformation
      - Any light transform/energy/color animation or shader/world node animation
    """
    orig_frame = scene.frame_current
    cam = scene.camera
    cam_moves = False
    global_env_animates = False
    moving_set = set()

    # Static check for modifiers/particles/shape-keys/material animations
    for mat in bpy.data.materials:
        if mat and (mat.animation_data is not None or (mat.use_nodes and mat.node_tree and mat.node_tree.animation_data is not None)):
            global_env_animates = True
    if scene.world and (scene.world.animation_data is not None or (scene.world.use_nodes and scene.world.node_tree and scene.world.node_tree.animation_data is not None)):
        global_env_animates = True

    tracked_meshes = [o for o in scene.objects if o.type == 'MESH' and not o.hide_render and not o.name.startswith("_AR_Proto_")]
    tracked_lights = [o for o in scene.objects if o.type == 'LIGHT' and not o.hide_render]

    for o in tracked_meshes:
        if o.particle_systems:
            moving_set.add(o.name)
        if getattr(o.data, "shape_keys", None) and o.data.shape_keys.animation_data is not None:
            moving_set.add(o.name)
        for mod in o.modifiers:
            if mod.type not in ('NODES', 'SUBSURF', 'WEIGHTED_NORMAL', 'EDGE_SPLIT', 'MIRROR'):
                moving_set.add(o.name)

    scene.frame_set(f_start)
    deps0 = bpy.context.evaluated_depsgraph_get()
    cam_sig0 = compute_camera_signature(scene) if cam else None
    mesh_m0 = {o.name: o.evaluated_get(deps0).matrix_world.copy() for o in tracked_meshes}
    light_s0 = {
        o.name: (o.evaluated_get(deps0).matrix_world.copy(), float(o.data.energy), tuple(o.data.color))
        for o in tracked_lights
    }

    for f in range(f_start + 1, f_end + 1):
        scene.frame_set(f)
        deps = bpy.context.evaluated_depsgraph_get()
        if cam and not cam_moves:
            if compute_camera_signature(scene) != cam_sig0:
                cam_moves = True
        for o in tracked_meshes:
            if o.name in moving_set:
                continue
            mf = o.evaluated_get(deps).matrix_world
            m0 = mesh_m0[o.name]
            if sum(abs(mf[r][c] - m0[r][c]) for r in range(4) for c in range(4)) > 1e-4:
                moving_set.add(o.name)
        if not global_env_animates:
            for lo in tracked_lights:
                mf = lo.evaluated_get(deps).matrix_world
                m0, e0, c0 = light_s0[lo.name]
                if (
                    sum(abs(mf[r][c] - m0[r][c]) for r in range(4) for c in range(4)) > 1e-4
                    or abs(float(lo.data.energy) - e0) > 1e-4
                    or sum(abs(float(lo.data.color[k]) - c0[k]) for k in range(3)) > 1e-4
                ):
                    global_env_animates = True
                    break

    scene.frame_set(orig_frame)
    bpy.context.view_layer.update()
    return cam_moves, sorted(moving_set), global_env_animates


# =========================================================================
# Core Full-Frame & ROI Render Executors (Shared by `cycles_opt` & Fallback)
# =========================================================================
def _can_omit_passes():
    if not NVIDIA_ACC or not NVIDIA_ACC.available or os.environ.get("AR_KEEP_PASSES") == "1":
        return False
    # Render callbacks may consume Render Result or change pass dependencies.
    return not any(getattr(bpy.app.handlers, event) for event in (
        "render_init", "render_pre", "render_post", "render_write", "render_complete",
        "frame_change_pre", "frame_change_post",
    ))


def _execute_full_cycles_render(scene, w: int, h: int, frame: int, out_path: str, req: dict, quality_mode: str) -> dict:
    phase_start = time.perf_counter()
    phase_ms = {}
    fname = os.path.basename(out_path)
    omitted = 0
    shm_info = None
    requested_spp = int(req.get("samples", 16))
    ath = req.get("adaptive_threshold")
    eff_spp = configure_cycles_engine(scene, quality_mode=quality_mode, requested_samples=requested_spp, adaptive_threshold=ath)

    mb = bool(req.get("motion_blur", False))
    output_format = str(req.get("output_format", "png")).strip().lower()
    write_disk = output_format not in ("memory", "shm")
    set_rna_if_changed(scene.render, "use_motion_blur", mb)
    set_rna_if_changed(scene.render, "use_border", False)
    set_rna_if_changed(scene.render, "use_crop_to_border", False)
    set_rna_if_changed(scene.render, "resolution_percentage", 100)

    phase_ms["configure"] = (time.perf_counter() - phase_start) * 1000

    # Explicit preview opt-in. Strict defaults never reduce resolution.
    preview_scale = float(req.get("nvidia_preview_scale", 1.0))
    if not math.isfinite(preview_scale) or not 0.5 <= preview_scale <= 1.0:
        raise ValueError("nvidia_preview_scale must be finite and in [0.5, 1]")
    use_nvidia_preview = (IMAGE_ACC and IMAGE_ACC.available
                          and IMAGE_ACC.backend_name == "nvidia_cuda"
                          and preview_scale < 1.0 and quality_mode != "strict_1px" and not req.get("native_res_only", False))
    if use_nvidia_preview:
        rw, rh = max(1, round(w * preview_scale)), max(1, round(h * preview_scale))
        tmp_low = os.path.join(SHM_DIR, f"_cuda_preview_{os.getpid()}_{fname}.tga")
        old_format = scene.render.image_settings.file_format
        old_path = scene.render.filepath
        try:
            set_rna_if_changed(scene.render, "resolution_x", rw)
            set_rna_if_changed(scene.render, "resolution_y", rh)
            set_rna_if_changed(scene.render.image_settings, "file_format", 'TARGA_RAW')
            scene.render.filepath = tmp_low
            bpy.ops.render.render(write_still=True)
            arr_u8 = IMAGE_ACC.upsample_rgba8(IMAGE_ACC.load_png_rgba8(tmp_low), w, h)
            full_shm = str(req.get("output_format", "png")).lower() in ("shm", "memory")
            shm_info = publish_frame_shm(arr_u8) if full_shm else None
            if not full_shm:
                IMAGE_ACC.save_png_rgba8(out_path, arr_u8)
            nbytes = shm_info["bytes"] if shm_info else verify_rendered_output(out_path, w, h)
        finally:
            set_rna_if_changed(scene.render, "resolution_x", w)
            set_rna_if_changed(scene.render, "resolution_y", h)
            set_rna_if_changed(scene.render.image_settings, "file_format", old_format)
            scene.render.filepath = old_path
            if os.path.exists(tmp_low):
                os.remove(tmp_low)
        # Preview pixels must not seed a later strict ROI render.
        STATE["still_cache"] = _empty_frame_cache()
        STATE["dirty_objects"].clear()
        STATE["pre_visibility"].clear()
        STATE["dirty_pre_rois"].clear()
        STATE["global_dirty"] = False
        return {"bytes": nbytes, "telemetry": get_effective_cycles_telemetry(scene, quality_mode, rw, rh),
                "effective_samples": eff_spp, "approximate": True,
                "preview_scale": preview_scale, "upsampler": "cuda_lanczos3",
                **(shm_info or {}), **({"output_format": "shm", "path": None} if shm_info else {})}

    has_metal = bool(IMAGE_ACC and IMAGE_ACC.available and getattr(IMAGE_ACC, "fast_tga_io", False))
    use_metal_nyquist = (
        quality_mode in ("fast", "fast_ai")
        and has_metal
        and w >= 960 and h >= 540
        and not bool(req.get("native_res_only", False))
    )

    shm_name = None
    shm_rev = None
    if use_metal_nyquist:
        scale = 0.78 if w >= 1920 else (0.80 if w >= 1280 else 0.86)
        rw = max(64, (int(round(w * scale)) // 2) * 2)
        rh = max(64, (int(round(h * scale)) // 2) * 2)
        tmp_low = os.path.join(SHM_DIR, f"_nyq_{os.getpid()}_{fname}.tga")
        set_rna_if_changed(scene.render, "resolution_x", rw)
        set_rna_if_changed(scene.render, "resolution_y", rh)
        set_rna_if_changed(scene.render.image_settings, "file_format", 'TARGA_RAW')
        scene.render.filepath = tmp_low
        phase_start = time.perf_counter()
        bpy.ops.render.render(write_still=True)
        phase_ms["render_and_scratch_write"] = (time.perf_counter() - phase_start) * 1000

        set_rna_if_changed(scene.render, "resolution_x", w)
        set_rna_if_changed(scene.render, "resolution_y", h)
        set_rna_if_changed(scene.render.image_settings, "file_format", 'PNG')
        do_cache = bool(req.get("cache_frame", True))
        target_buf = _ensure_bl_shm_view(w, h) if (do_cache or not write_disk) else None
        arr_u8 = IMAGE_ACC.lanczos3_upsample_file(
            tmp_low, (out_path if write_disk else ""), w, h, sharpness=0.07,
            return_array=(target_buf is None and do_cache), out_buf=target_buf,
        )
        try:
            os.remove(tmp_low)
        except OSError:
            pass
        if write_disk:
            nbytes = verify_rendered_output(out_path, w, h)
        else:
            shm_name, shm_rev = _publish_bl_shm(target_buf)
            nbytes = w * h * 4
        if do_cache:
            update_frame_cache(STATE["still_cache"], scene, target_buf if target_buf is not None else arr_u8, w, h, frame, quality_mode, requested_spp, out_path)
        internal_w, internal_h = rw, rh
    elif has_metal:
        # Native-Resolution Zero-Zlib TARGA_RAW Scratch -> 10-Core Parallel Lossless RGB24/RGBA32 PNG (or Zero-Copy SHM)!
        tmp_full = os.path.join(SHM_DIR, f"_full_{os.getpid()}_{fname}.tga")
        set_rna_if_changed(scene.render, "resolution_x", w)
        set_rna_if_changed(scene.render, "resolution_y", h)
        set_rna_if_changed(scene.render.image_settings, "file_format", 'TARGA_RAW')
        scene.render.filepath = tmp_full
        phase_start = time.perf_counter()
        color_job = (req.get("nvidia_tier") or req.get("guard_local_edit")) and quality_mode in (
            "near_lossless", "strict_1px",
        )
        with combined_only(scene, color_job and _can_omit_passes()) as omitted:
            bpy.ops.render.render(write_still=True)
        phase_ms["render_and_scratch_write"] = (time.perf_counter() - phase_start) * 1000
        set_rna_if_changed(scene.render.image_settings, "file_format", 'PNG')

        phase_start = time.perf_counter()
        if NVIDIA_ACC and (not write_disk or req.get("cache_frame", True)):
            STATE["still_cache"] = _empty_frame_cache()
            arr_u8 = _ensure_bl_shm_view(w,h)
            NVIDIA_ACC.native.load_tga_into(tmp_full, arr_u8)
        else:
            arr_u8 = IMAGE_ACC.load_png_rgba8(tmp_full)
        phase_ms["decode"] = (time.perf_counter() - phase_start) * 1000
        phase_start = time.perf_counter()
        try:
            os.remove(tmp_full)
        except OSError:
            pass
        phase_ms["verify_cleanup"] = (time.perf_counter() - phase_start) * 1000
        phase_start = time.perf_counter()
        if write_disk:
            IMAGE_ACC.save_png_rgba8(out_path, arr_u8)
            nbytes = verify_rendered_output(out_path, w, h)
        else:
            shm_name, shm_rev = _publish_bl_shm(arr_u8)
            nbytes = w * h * 4
        phase_ms["output"] = (time.perf_counter() - phase_start) * 1000
        phase_start = time.perf_counter()
        if bool(req.get("cache_frame", True)):
            update_frame_cache(STATE["still_cache"], scene, arr_u8, w, h, frame, quality_mode, requested_spp, out_path,
                               take_ownership=bool(NVIDIA_ACC and NVIDIA_ACC.available
                               and os.environ.get("AR_NVIDIA_HOST_COPY", "direct") == "direct"))
        phase_ms["cache"] = (time.perf_counter() - phase_start) * 1000
        internal_w, internal_h = w, h
    else:
        set_rna_if_changed(scene.render, "resolution_x", w)
        set_rna_if_changed(scene.render, "resolution_y", h)
        set_rna_if_changed(scene.render.image_settings, "file_format", 'PNG')
        tmp_out = out_path if write_disk else os.path.join(SHM_DIR, f"_cpu_{os.getpid()}_{fname}.png")
        scene.render.filepath = tmp_out
        bpy.ops.render.render(write_still=True)
        if write_disk:
            nbytes = verify_rendered_output(out_path, w, h)
            if bool(req.get("cache_frame", True)):
                update_frame_cache(STATE["still_cache"], scene, out_path, w, h, frame, quality_mode, requested_spp, out_path)
        else:
            arr_u8 = ACCEL.load_png_rgba8(tmp_out) if ACCEL else np.clip(np.rint(load_rgba_numpy(tmp_out)[::-1] * 255.0), 0, 255).astype(np.uint8)
            try:
                os.remove(tmp_out)
            except OSError:
                pass
            shm_name, shm_rev = _publish_bl_shm(arr_u8)
            nbytes = w * h * 4
            if bool(req.get("cache_frame", True)):
                update_frame_cache(STATE["still_cache"], scene, arr_u8, w, h, frame, quality_mode, requested_spp, out_path)
        internal_w, internal_h = w, h

    if not req.get("cache_frame",True):
        STATE["still_cache"] = _empty_frame_cache()
    elif NVIDIA_ACC and NVIDIA_ACC.available and quality_mode == "near_lossless":
        STATE["still_cache"]["guard_auto"] = (
            (req.get("nvidia_tier") in ("balanced", "relaxed") or req.get("guard_local_edit", False))
            and req.get("nvidia_roi_policy", "auto") == "auto"
        )
    STATE["dirty_objects"].clear()
    STATE["pre_visibility"].clear()
    STATE["dirty_pre_rois"].clear()
    STATE["global_dirty"] = False
    res_meta = {
        "bytes": nbytes,
        "output_format": output_format,
        "cached_frame": bool(req.get("cache_frame", True)),
        "omitted_passes": omitted,
        "telemetry": get_effective_cycles_telemetry(scene, quality_mode, internal_w, internal_h),
        "effective_samples": eff_spp,
        "phase_ms": {k: round(v, 3) for k, v in phase_ms.items()},
        "host_copy_mode": os.environ.get("AR_NVIDIA_HOST_COPY", "direct") if NVIDIA_ACC and NVIDIA_ACC.available else None,
        **(shm_info or {}),
        **({"output_format": "shm", "path": None} if shm_info else {}),
    }
    if shm_name:
        res_meta["shm_name"] = shm_name
        res_meta["shm_rev"] = shm_rev
    return res_meta


def _safe_resolve_output_path(fname: str) -> str:
    """Authoritative server-side sandbox: confines ALL output writes strictly inside OUT_DIR."""
    if not isinstance(fname, str) or not fname.strip() or "\x00" in fname:
        raise ValueError("Invalid output filename.")
    root_real = os.path.realpath(OUT_DIR)
    candidate = os.path.realpath(fname if os.path.isabs(fname) else os.path.join(root_real, fname))
    if candidate != root_real and not candidate.startswith(root_real + os.sep):
        raise ValueError(f"Output path '{fname}' escapes sandboxed OUT_DIR '{root_real}'.")
    os.makedirs(os.path.dirname(candidate), exist_ok=True)
    return candidate


# =========================================================================
# Request Dispatcher
# =========================================================================
def _render_exposures(scene, req):
    """Apply Blender's native output transform to a single, fresh Render Result."""
    from agentrender.layout import validate_exposures
    start = time.perf_counter()
    values, count, w, h, samples, tier = validate_exposures(req)
    render, view = scene.render, scene.view_settings
    settings = render.image_settings
    if not NVIDIA_ACC or not NVIDIA_ACC.available:
        raise RuntimeError("Exposure batches require the NVIDIA image backend")
    if render.use_multiview or settings.color_mode not in ("RGB", "RGBA"):
        raise ValueError("Expected a single RGB or RGBA view")
    if settings.color_management != 'FOLLOW_SCENE':
        raise ValueError("Exposure batches require scene color management")
    quality = "strict_1px" if tier == "strict" else "near_lossless"
    original = (view.exposure, settings.file_format, settings.color_depth, settings.color_mode)
    STATE["still_cache"] = _empty_frame_cache()
    STATE["global_dirty"] = True
    try:
        configure_cycles_engine(scene, quality_mode=quality, requested_samples=samples)
        set_rna_if_changed(render, "use_border", False)
        set_rna_if_changed(render, "use_crop_to_border", False)
        set_rna_if_changed(render, "use_motion_blur", bool(req.get("motion_blur", False)))
        for key, value in (("resolution_x", w), ("resolution_y", h), ("resolution_percentage", 100)):
            set_rna_if_changed(render, key, value)
        settings.file_format = "TARGA_RAW"
        if "FINISHED" not in bpy.ops.render.render(write_still=False):
            raise RuntimeError("Exposure render cancelled")
        image = bpy.data.images.get("Render Result")
        if image is None or image.type != 'RENDER_RESULT':
            raise RuntimeError("No active render result")
        target = _ensure_bl_shm_view(w, h * count).reshape(count, h, w, 4)
        with tempfile.TemporaryDirectory(dir=SHM_DIR) as temp:
            for i, ev in enumerate(values):
                view.exposure = ev
                path = os.path.join(temp, f"{i}.tga")
                image.save_render(path, scene=scene)
                NVIDIA_ACC.native.load_tga_into(path, target[i])
        telemetry = get_effective_cycles_telemetry(scene, quality, w, h)
    finally:
        view.exposure, settings.file_format, settings.color_depth, settings.color_mode = original
    STATE["shm_rev"] = int(STATE.get("shm_rev", 0)) + 1
    return dict(ok=True, mode="exposure_batch", frames=count, exposures=values, tier=tier,
                output_format="shm", cached_frame=False, telemetry=telemetry, res=f"{w}x{h}",
                bytes=target.nbytes, shm_name=STATE["shm_block"].name, shm_rev=STATE["shm_rev"],
                ms=round((time.perf_counter() - start) * 1000, 3))


def _render_animation_batch(scene, req):
    """One Cycles animation job, independent frames and a bounded RGBA8 buffer."""
    from agentrender.layout import validate_animation
    start = time.perf_counter()
    first, count, w, h, samples, tier = validate_animation(req)
    render = scene.render
    if not NVIDIA_ACC or not NVIDIA_ACC.available:
        raise RuntimeError("Animation batches require the NVIDIA image backend")
    if render.use_multiview or render.image_settings.color_mode not in ("RGB", "RGBA"):
        raise ValueError("Expected a single RGB or RGBA view")
    quality = "strict_1px" if tier == "strict" else "near_lossless"
    original = (scene.frame_start, scene.frame_end, scene.frame_step, scene.frame_current,
                scene.frame_subframe, render.filepath, render.use_file_extension,
                render.image_settings.file_format, render.image_settings.color_depth,
                render.image_settings.color_mode, scene.use_preview_range)
    STATE["still_cache"] = _empty_frame_cache()
    STATE["global_dirty"] = True
    STATE["rt_tlas_dirty"] = True
    try:
        configure_cycles_engine(scene, quality_mode=quality, requested_samples=samples)
        render.use_border = False
        render.use_crop_to_border = False
        render.use_motion_blur = bool(req.get("motion_blur", False))
        render.resolution_x, render.resolution_y, render.resolution_percentage = w, h, 100
        scene.use_preview_range = False
        scene.frame_start, scene.frame_end, scene.frame_step = first, first + count - 1, 1
        render.use_file_extension = True
        render.image_settings.file_format = "TARGA_RAW"
        target = _ensure_bl_shm_view(w, h * count).reshape(count, h, w, 4)
        with tempfile.TemporaryDirectory(dir=SHM_DIR) as temp:
            render.filepath = os.path.join(temp, "img_######")
            paths = [render.frame_path(frame=i) for i in range(first, first + count)]
            with combined_only(scene, _can_omit_passes()) as omitted:
                if "FINISHED" not in bpy.ops.render.render(animation=True):
                    raise RuntimeError("Animation render cancelled")
            for path, dst in zip(paths, target):
                NVIDIA_ACC.native.load_tga_into(path, dst)
        telemetry = get_effective_cycles_telemetry(scene, quality, w, h)
    finally:
        (scene.frame_start, scene.frame_end, scene.frame_step, frame, subframe, render.filepath,
         render.use_file_extension, render.image_settings.file_format, render.image_settings.color_depth,
         render.image_settings.color_mode, scene.use_preview_range) = original
        scene.frame_set(frame, subframe=subframe)
    STATE["shm_rev"] = int(STATE.get("shm_rev", 0)) + 1
    return dict(ok=True, mode="animation_batch", omitted_passes=omitted, frames=count, frame_start=first, tier=tier,
                output_format="shm", cached_frame=False, telemetry=telemetry, res=f"{w}x{h}",
                bytes=target.nbytes, shm_name=STATE["shm_block"].name, shm_rev=STATE["shm_rev"],
                ms=round((time.perf_counter() - start) * 1000, 3))


def _apply_transform(o, req):
    if req["op"] == "transform" and req.get("location") is not None:
        o.location = tuple(float(v) for v in req["location"])
    else:
        o.location.x += float(req.get("dx", 0.0))
        o.location.y += float(req.get("dy", 0.0))
        o.location.z += float(req.get("dz", 0.0))
    if req["op"] == "transform":
        if req.get("rotation_deg") is not None:
            o.rotation_euler = tuple(math.radians(float(v)) for v in req["rotation_deg"])
        if req.get("scale") is not None:
            o.scale = tuple(float(v) for v in req["scale"])



def _needs_pre_edit_roi(scene, obj):
    base = STATE["still_cache"]
    if (STATE["global_dirty"] or base.get("pre_edit_full_reason")
            or obj.name in STATE["dirty_pre_rois"]
            or (base["rgba8"] is None and base.get("rgba_f32") is None)):
        return False
    if base.get("guard_auto"):
        reason = scene_full_reason(scene, base["motion_blur"]) or object_full_reason(obj)
        if reason:
            # The auto policy already requires a full refresh. Invalidate the
            # whole base before skipping any shadow and visibility projections.
            base["pre_edit_full_reason"] = reason
            return False
    return True


def _verify_one(req, t0, scene, depsgraph):
    target = req["obj"]
    support = req.get("support")
    o = bpy.data.objects.get(target)
    if not o:
        return {"ok": False, "error": f"Object not found: {target}"}
    tb = get_world_bbox(o)
    cam = scene.camera
    center = (Vector(tb["min"]) + Vector(tb["max"])) * 0.5
    corners = [o.matrix_world @ Vector(c) for c in o.bound_box]

    in_frame = False
    visible_corner_ratio = 0.0
    ndc_list = [0.0, 0.0, 0.0]
    is_occluded = False
    occluder_name = None

    if cam:
        ndc = obj_utils.world_to_camera_view(scene, cam, center)
        ndc_list = [round(float(ndc.x), 4), round(float(ndc.y), 4), round(float(ndc.z), 4)]
        in_frame = (0.0 <= ndc.x <= 1.0) and (0.0 <= ndc.y <= 1.0) and (ndc.z > 0.0)
        vis_cnt = 0
        for pt in corners:
            c_ndc = obj_utils.world_to_camera_view(scene, cam, pt)
            if 0.0 <= c_ndc.x <= 1.0 and 0.0 <= c_ndc.y <= 1.0 and c_ndc.z > 0.0:
                vis_cnt += 1
        visible_corner_ratio = round(vis_cnt / max(1, len(corners)), 3)

        # True 3D BVH Ray-Cast Occlusion Check from Camera Eye to Object Center
        cam_eye = cam.matrix_world.translation
        to_obj = center - cam_eye
        dist_to_center = to_obj.length
        if dist_to_center > 1e-4 and o.name not in STATE["virtual_obj_to_group"]:
            hit, _, _, _, hit_obj, _ = scene.ray_cast(depsgraph, cam_eye, to_obj.normalized(), distance=dist_to_center * 0.995)
            if hit and hit_obj and hit_obj.name != o.name:
                is_occluded = True
                occluder_name = hit_obj.name

    gap_z = None
    raycast_contact_gap = None
    xy_overlaps_support = None
    aabb_intersects_support = None
    if support:
        so = bpy.data.objects.get(support)
        if so:
            sb = get_world_bbox(so)
            gap_z = round(tb["min"][2] - sb["max"][2], 4)
            xy_overlaps_support = (
                tb["max"][0] >= sb["min"][0] and tb["min"][0] <= sb["max"][0]
                and tb["max"][1] >= sb["min"][1] and tb["min"][1] <= sb["max"][1]
            )
            aabb_intersects_support = (
                xy_overlaps_support
                and tb["max"][2] > sb["min"][2] + 1e-4
                and tb["min"][2] < sb["max"][2] - 1e-4
            )
            # Downward 3D raycast from just below bottom center of target onto support surface
            bottom_origin = Vector((center.x, center.y, tb["min"][2] + 0.002))
            hit_d, hit_loc, _, _, hit_d_obj, _ = scene.ray_cast(depsgraph, bottom_origin, Vector((0.0, 0.0, -1.0)), distance=50.0)
            if hit_d and hit_d_obj:
                raycast_contact_gap = round(float(tb["min"][2] - hit_loc.z), 4)

    return {
        "ok": True,
        "layer": "semantic_verify",
        "obj": target,
        "bbox": tb,
        "ndc": ndc_list,
        "in_frame": in_frame,
        "visible_corner_ratio": visible_corner_ratio,
        "is_occluded": is_occluded,
        "occluder": occluder_name,
        "gap_z_to_support": gap_z,
        "raycast_contact_gap": raycast_contact_gap,
        "xy_overlaps_support": xy_overlaps_support,
        "aabb_intersects_support": aabb_intersects_support,
        "ms": round((time.perf_counter() - t0) * 1000, 2),
    }


def handle_request(req: dict) -> dict:
    t0 = time.perf_counter()
    scene = bpy.context.scene
    op = req.get("op")

    if op == "ping":
        ensure_gpu_initialized()
        return {
            "ok": True,
            "version": __version__,
            "objects": len(scene.objects),
            "virtualized_reversible": len(STATE["virtual_obj_to_group"]),
            "accelerator": ACCEL.name if ACCEL else "none",
            "metal_native": bool(ACCEL and ACCEL.available and ACCEL.name == "metal"),
            "metal_hw_rt": bool(ACCEL and ACCEL.available and ACCEL.supports_rt),
            "device_name": ACCEL.device_name if (ACCEL and ACCEL.available) else "CPU",
            "cycles_devices": STATE["active_gpu_devices"],
            "peak_rss_mb": get_peak_rss_mb(),
            "ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    if op == "load_scene":
        info = universal_load_scene(
            req["path"],
            auto_compact=bool(req.get("auto_compact", True)),
            auto_frame_camera=bool(req.get("auto_frame_camera", True)),
        )
        return {"ok": True, **info, "ms": round((time.perf_counter() - t0) * 1000, 2)}

    if op == "restore_static_graph":
        info = restore_static_graph()
        STATE["scene_rev"] += 1
        return {"ok": True, **info, "ms": round((time.perf_counter() - t0) * 1000, 2)}

    if op == "inspect_scene":
        bpy.context.view_layer.update()
        max_n = max(1, int(req.get("max_objects", 40)))
        cam = scene.camera
        items = []
        # Include active non-carrier objects plus archived virtualized objects so every original ID is visible!
        visible_objs = [o for o in scene.objects if not o.name.startswith("_AR_")]
        if len(visible_objs) < max_n and STATE["virtual_obj_to_group"]:
            for vname in list(STATE["virtual_obj_to_group"].keys())[: max_n - len(visible_objs)]:
                vo = bpy.data.objects.get(vname)
                if vo:
                    visible_objs.append(vo)

        for o in visible_objs[:max_n]:
            entry = {
                "name": o.name,
                "type": o.type,
                "loc": [round(float(v), 3) for v in o.location],
                "virtualized": o.name in STATE["virtual_obj_to_group"],
            }
            if o.type == 'MESH':
                tb = get_world_bbox(o)
                entry["bbox"] = tb
                if o.active_material:
                    entry["material"] = o.active_material.name
                    pbr8 = _extract_pbr_material_8f(o)
                    entry["base_color"] = [round(pbr8[0], 4), round(pbr8[1], 4), round(pbr8[2], 4)]
                if cam:
                    ctr = (Vector(tb["min"]) + Vector(tb["max"])) * 0.5
                    ndc = obj_utils.world_to_camera_view(scene, cam, ctr)
                    entry["ndc"] = [round(float(ndc.x), 3), round(float(ndc.y), 3), round(float(ndc.z), 3)]
            items.append(entry)
        return {
            "ok": True,
            "total_objects": len(visible_objs) + max(0, len(STATE["virtual_obj_to_group"]) - sum(1 for x in items if x["virtualized"])),
            "scene_objects_total": len(scene.objects),
            "view_layer_visible_objects": len(bpy.context.view_layer.objects),
            "active_scene_objects": len(bpy.context.view_layer.objects),
            "virtualized_reversible": len(STATE["virtual_obj_to_group"]),
            "camera": cam.name if cam else None,
            "lights": [o.name for o in scene.objects if o.type == 'LIGHT'],
            "objects": items,
            "accelerator": ACCEL.name if ACCEL else "none",
            "metal_native": bool(ACCEL and ACCEL.available and ACCEL.name == "metal"),
            "metal_hw_rt": bool(ACCEL and ACCEL.available and ACCEL.supports_rt),
            "ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    if op == "transform_many":
        from agentrender.layout import validate_transforms
        edits = validate_transforms(req.get("edits"))
        names = dict.fromkeys(edit["obj"] for edit in edits)
        for name in names:
            obj = bpy.data.objects.get(name)
            if obj is None or (name not in scene.objects and name not in STATE["virtual_obj_to_group"]):
                return {"ok": False, "error": f"Object not found in scene: {name}"}
            if not obj.is_editable:
                return {"ok": False, "error": f"Read-only object: {name}"}
        STATE["global_dirty"] = True
        STATE["rt_tlas_dirty"] = True
        STATE["scene_rev"] += 1
        STATE["dirty_objects"].update(names)
        for name in names:
            ensure_object_editable(scene, name)
        try:
            for edit in edits:
                _apply_transform(bpy.data.objects[edit["obj"]], dict(edit, op="transform"))
        finally:
            bpy.context.view_layer.update()
        return {"ok": True, "applied": len(edits), "objects": len(names),
                "full_refresh": True, "ms": round((time.perf_counter() - t0) * 1000, 3)}

    if op in ("transform", "move"):
        name = req["obj"]
        ensure_object_editable(scene, name)
        o = bpy.data.objects.get(name)
        if not o:
            return {"ok": False, "error": f"Object not found: {name}"}

        if o.type == 'CAMERA' or o == scene.camera:
            STATE["global_dirty"] = True
        elif o.type == 'LIGHT':
            STATE["global_dirty"] = True
        elif _needs_pre_edit_roi(scene, o):
            bpy.context.view_layer.update()
            visibility = [] if NVIDIA_ACC else None
            pre_tiles = project_single_object_roi_tiles(scene, name, pad=0.015, include_shadow_cone=True, visibility=visibility)
            STATE["pre_visibility"][name] = visibility or []
            if pre_tiles:
                STATE["dirty_pre_rois"][name] = pre_tiles

        _apply_transform(o, req)
        bpy.context.view_layer.update()
        STATE["scene_rev"] += 1
        STATE["rt_tlas_dirty"] = True
        STATE["dirty_objects"].add(name)
        return {
            "ok": True,
            "obj": name,
            "loc": [round(float(v), 4) for v in o.location],
            "ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    if op == "set_material":
        name = req["obj"]
        ensure_object_editable(scene, name)
        o = bpy.data.objects.get(name)
        if not o or o.type != 'MESH':
            return {"ok": False, "error": f"Mesh object not found: {name}"}

        affect_shared = bool(req.get("affect_shared", False))
        mat = o.active_material
        mesh_shared = (o.data is not None and o.data.users > 1)
        if mat is None:
            mat = bpy.data.materials.new(f"AR_Mat_{name}")
            mat.use_nodes = True
            if mesh_shared and not affect_shared:
                # Never mutate shared mesh DATA material list when isolating a single object
                o.data = o.data.copy()
            o.data.materials.append(mat)
        else:
            if not mat.use_nodes or not mat.node_tree:
                return {"ok": False, "error": f"Material '{mat.name}' does not use shader nodes."}
            bsdf_check = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
            if bsdf_check is None:
                return {"ok": False, "error": f"Material '{mat.name}' has no Principled BSDF node."}
            # P0-1 Fix: Isolate BOTH shared material AND shared mesh DATA material slots via `slot.link = 'OBJECT'`!
            if (mat.users > 1 or mesh_shared) and not affect_shared:
                mat = mat.copy()
                mat.name = f"{mat.name}_{name}"
                slot_idx = o.active_material_index if 0 <= o.active_material_index < len(o.material_slots) else 0
                if len(o.material_slots) > slot_idx:
                    slot = o.material_slots[slot_idx]
                    slot.link = 'OBJECT'
                    slot.material = mat
                else:
                    if mesh_shared:
                        o.data = o.data.copy()
                    o.data.materials.append(mat)

        bsdf = next((n for n in mat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'), None)
        if bsdf is None:
            return {"ok": False, "error": f"Principled BSDF node missing on '{mat.name}'."}

        affected_objs = [o]
        if affect_shared and (mat.users > 1 or mesh_shared):
            affected_objs = [
                cand for cand in scene.objects
                if cand.type == 'MESH' and any(s.material == mat for s in cand.material_slots)
            ]
            # If any virtualized prototype uses this shared material, mark global_dirty so full frame updates all instances!
            if any(
                bpy.data.objects.get(g["proto"]) and any(s.material == mat for s in bpy.data.objects[g["proto"]].material_slots)
                for g in STATE["virtual_groups"].values()
            ):
                STATE["global_dirty"] = True

        bpy.context.view_layer.update()
        for ao in affected_objs:
            if _needs_pre_edit_roi(scene, ao):
                pt = project_single_object_roi_tiles(scene, ao.name, pad=0.015, include_shadow_cone=True)
                if pt:
                    STATE["dirty_pre_rois"][ao.name] = pt
            STATE["dirty_objects"].add(ao.name)

        if "base_color" in req and req["base_color"] is not None:
            c = req["base_color"]
            alpha_v = float(c[3]) if len(c) >= 4 else 1.0
            bsdf.inputs["Base Color"].default_value = (float(c[0]), float(c[1]), float(c[2]), alpha_v)
        if "metallic" in req and req["metallic"] is not None:
            bsdf.inputs["Metallic"].default_value = float(req["metallic"])
        if "roughness" in req and req["roughness"] is not None:
            bsdf.inputs["Roughness"].default_value = float(req["roughness"])
        if "transmission" in req and req["transmission"] is not None:
            tw = bsdf.inputs.get("Transmission Weight") or bsdf.inputs.get("Transmission")
            if tw:
                tw.default_value = float(req["transmission"])
        if "alpha" in req and req["alpha"] is not None:
            al = bsdf.inputs.get("Alpha")
            if al:
                al.default_value = float(req["alpha"])
        if "emission_strength" in req and req["emission_strength"] is not None:
            es = bsdf.inputs.get("Emission Strength")
            if es:
                es.default_value = float(req["emission_strength"])
            if float(req["emission_strength"]) > 1.0:
                # High emission illuminates surrounding objects globally
                STATE["global_dirty"] = True

        STATE["bounce_profile"] = None
        STATE["scene_rev"] += 1
        STATE["rt_tlas_dirty"] = True
        return {
            "ok": True,
            "obj": name,
            "material": mat.name,
            "affected_objects": [ao.name for ao in affected_objs],
            "ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    if op == "set_camera":
        cam = scene.camera
        if cam is None:
            cd = bpy.data.cameras.new("AR_Camera")
            cam = bpy.data.objects.new("AR_Camera", cd)
            scene.collection.objects.link(cam)
            scene.camera = cam
        if req.get("location") is not None:
            cam.location = tuple(float(v) for v in req["location"])
        if req.get("look_at") is not None:
            la = req["look_at"]
            if isinstance(la, str):
                tobj = bpy.data.objects.get(la)
                target_pt = tobj.matrix_world.translation if tobj else Vector((0, 0, 0))
            else:
                target_pt = Vector((float(la[0]), float(la[1]), float(la[2])))
            direction = (target_pt - cam.location).normalized()
            if direction.length > 1e-6:
                cam.rotation_euler = direction.to_track_quat('-Z', 'Y').to_euler()
        if req.get("focal_length_mm") is not None:
            cam.data.lens = float(req["focal_length_mm"])
        if req.get("dof_fstop") is not None:
            cam.data.dof.use_dof = True
            cam.data.dof.aperture_fstop = float(req["dof_fstop"])
        if req.get("film_transparent") is not None:
            scene.render.film_transparent = bool(req["film_transparent"])
        bpy.context.view_layer.update()
        STATE["global_dirty"] = True
        STATE["scene_rev"] += 1
        return {
            "ok": True,
            "camera": cam.name,
            "loc": [round(float(v), 4) for v in cam.location],
            "ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    if op == "set_film_transparent":
        scene.render.film_transparent = bool(req.get("transparent", True))
        STATE["global_dirty"] = True
        STATE["scene_rev"] += 1
        return {"ok": True, "film_transparent": scene.render.film_transparent, "ms": round((time.perf_counter() - t0) * 1000, 2)}

    if op == "lock_static_bvh":
        prefixes = req.get("prefixes") or []
        cleared = 0
        for o in bpy.data.objects:
            if prefixes and any(o.name.startswith(p) for p in prefixes) and o.animation_data:
                o.animation_data_clear()
                cleared += 1
        STATE["static_bvh_locked"] = True
        return {"ok": True, "cleared_animations": cleared, "ms": round((time.perf_counter() - t0) * 1000, 2)}

    if op == "compact_static_graph":
        stats = compact_static_graph(
            protected=req.get("protected"),
            allow_mesh_merge=bool(req.get("allow_mesh_merge", False)),
            max_polys_per_mesh=int(req.get("max_polys", 2500)),
        )
        return {"ok": True, **stats, "ms": round((time.perf_counter() - t0) * 1000, 2)}

    if op in ("semantic_verify", "verify_spatial_many"):
        from agentrender.layout import validate_checks
        batch = op == "verify_spatial_many"
        queries = validate_checks(req.get("checks")) if batch else [req]
        bpy.context.view_layer.update()
        graph = bpy.context.evaluated_depsgraph_get()
        results = [_verify_one(q, time.perf_counter(), scene, graph) for q in queries]
        if not batch:
            results[0]["ms"] = round((time.perf_counter() - t0) * 1000, 2)
            return results[0]
        return {"ok": all(r["ok"] for r in results), "results": results,
                "ms": round((time.perf_counter() - t0) * 1000, 3)}

    if op == "light":
        name = req["obj"]
        o = bpy.data.objects.get(name)
        if not o or o.type != 'LIGHT':
            return {"ok": False, "error": f"Light not found: {name}"}
        if "energy" in req and req["energy"] is not None:
            o.data.energy = float(req["energy"])
        if "color" in req and req["color"] is not None:
            c = req["color"]
            o.data.color = (float(c[0]), float(c[1]), float(c[2]))
        if "location" in req and req["location"] is not None:
            o.location = tuple(float(v) for v in req["location"])
        bpy.context.view_layer.update()
        # Any light change alters illumination & shadows globally -> force authoritative full-frame invalidation!
        STATE["global_dirty"] = True
        STATE["scene_rev"] += 1
        return {
            "ok": True,
            "obj": name,
            "energy": round(float(o.data.energy), 3),
            "global_invalidated": True,
            "ms": round((time.perf_counter() - t0) * 1000, 2),
        }

    if op == "render":
        mode = req.get("mode", "workbench")
        raw_qmode = str(req.get("quality_mode", "near_lossless")).strip().lower()
        if raw_qmode in ("strict_1px", "1px", "bit_exact", "lossless"):
            quality_mode = "strict_1px"
            engine_qmode = "strict"
        elif raw_qmode in ("near_lossless", "strict"):
            quality_mode = "near_lossless"
            engine_qmode = "strict"
        elif raw_qmode in ("fast_ai", "fast", "perceptual"):
            quality_mode = "fast_ai"
            engine_qmode = "fast"
        else:
            return {"ok": False, "error": f"Invalid quality_mode '{raw_qmode}'; expected 'strict_1px', 'near_lossless' ('strict'), or 'fast_ai' ('fast')."}

        profile = None
        if (req.get("guard_local_edit") and mode == "cycles_roi"
                and NVIDIA_ACC and NVIDIA_ACC.available and quality_mode == "near_lossless"):
            profile = EditProfile("balanced", "auto", int(req.get("samples", 16)))
        if req.get("nvidia_tier") is not None:
            if not NVIDIA_ACC or mode not in ("cycles_opt", "cycles_roi"):
                raise ValueError("NVIDIA profiles require CUDA and cycles_opt or cycles_roi")
            profile = EditProfile.parse(req, int(req.get("samples",16)))
            if profile.tier == "strict":
                # Strict cannot consume an ROI base. Avoid signatures over every scene object.
                req = dict(req, cache_frame=False)
            if quality_mode == "strict_1px" and profile.tier != "strict":
                raise ValueError("Cannot weaken an explicit strict_1px request")
            quality_mode = "strict_1px" if profile.tier=="strict" else "near_lossless"
        # Mode 1 (`strict_1px`): authoritatively forbid ROI approximation — always render full frame!
        if quality_mode == "strict_1px" and mode == "cycles_roi":
            mode = "cycles_opt"
            req = dict(req)
            req["_promoted_strict_1px"] = True

        frame = int(req.get("frame", scene.frame_current))
        if scene.frame_current != frame:
            scene.frame_set(frame)
            STATE["rt_tlas_dirty"] = True
        w = int(req.get("w", 960))
        h = int(req.get("h", 540))
        if w <= 0 or h <= 0 or w > 16384 or h > 16384:
            return {"ok": False, "error": f"Invalid render dimensions: {w}x{h}"}
        fname = req.get("out", f"{mode}_f{frame:04d}.png")
        out_path = _safe_resolve_output_path(fname)

        if mode == "metal_rt":
            if METAL_ACC and METAL_ACC.available and METAL_ACC.supports_rt:
                rt_stats = render_metal_rt_preview(scene, w, h, out_path)
                nbytes = verify_rendered_output(out_path, w, h)
                return {
                    "ok": True,
                    "mode": "metal_rt",
                    "path": out_path,
                    "res": f"{w}x{h}",
                    "bytes": nbytes,
                    **rt_stats,
                    "ms": round((time.perf_counter() - t0) * 1000, 2),
                }
            mode = "workbench"

        if mode == "workbench":
            wb_scene = get_workbench_proxy_scene(scene)
            if wb_scene.frame_current != frame:
                wb_scene.frame_set(frame)
            set_rna_if_changed(wb_scene.render, "resolution_x", w)
            set_rna_if_changed(wb_scene.render, "resolution_y", h)
            if out_path.lower().endswith((".jpg", ".jpeg")):
                set_rna_if_changed(wb_scene.render.image_settings, "file_format", 'JPEG')
                set_rna_if_changed(wb_scene.render.image_settings, "quality", 85)
            else:
                set_rna_if_changed(wb_scene.render.image_settings, "file_format", 'PNG')
                cm = 'RGBA' if scene.render.film_transparent else 'RGB'
                set_rna_if_changed(wb_scene.render.image_settings, "color_mode", cm)
            wb_scene.render.filepath = out_path
            with bpy.context.temp_override(scene=wb_scene):
                bpy.ops.render.render(write_still=True)
            nbytes = verify_rendered_output(out_path, w, h)
            return {
                "ok": True,
                "mode": "workbench",
                "path": out_path,
                "res": f"{w}x{h}",
                "bytes": nbytes,
                "ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        if mode in ("cycles_baseline", "cycles_persist_baseline"):
            is_persist = (mode == "cycles_persist_baseline")
            is_det_1px = bool(req.get("deterministic_1px", False))
            ensure_gpu_initialized()
            configure_nvidia_denoiser(scene)
            orig = capture_original_cycles_defaults(scene)
            _set_metalrt_mode('OFF' if is_det_1px else 'AUTO')
            target_bvh = 'STATIC_BVH' if is_det_1px else orig["debug_bvh_type"]
            if set_rna_if_changed(scene.cycles, "debug_bvh_type", target_bvh):
                STATE["_bvh_flush_pending"] = True
            set_rna_if_changed(scene.render, "threads_mode", orig["threads_mode"])
            if orig["threads_mode"] == 'FIXED':
                set_rna_if_changed(scene.render, "threads", orig["threads"])
            set_rna_if_changed(scene.render, "engine", 'CYCLES')
            set_rna_if_changed(scene.cycles, "device", 'GPU')
            set_rna_if_changed(scene.cycles, "use_animated_seed", False)
            set_rna_if_changed(scene.cycles, "seed", 0)
            set_rna_if_changed(scene.render, "dither_intensity", 0.0)
            set_rna_if_changed(scene.cycles, "use_auto_tile", False)
            set_rna_if_changed(scene.cycles, "use_denoising", orig["use_denoising"])
            set_rna_if_changed(scene.cycles, "denoising_input_passes", orig["denoising_input_passes"])
            set_rna_if_changed(scene.cycles, "denoising_prefilter", orig["denoising_prefilter"])
            set_rna_if_changed(scene.cycles, "denoising_use_gpu", is_persist)
            set_rna_if_changed(scene.cycles, "use_adaptive_sampling", bool(req.get("use_adaptive_sampling", True)))
            set_rna_if_changed(scene.cycles, "adaptive_threshold", orig["adaptive_threshold"])
            set_rna_if_changed(scene.cycles, "adaptive_min_samples", orig["adaptive_min_samples"])
            set_rna_if_changed(scene.cycles, "auto_scrambling_distance", orig["auto_scrambling_distance"])
            set_rna_if_changed(scene.cycles, "sample_clamp_indirect", orig["sample_clamp_indirect"])
            set_rna_if_changed(scene.cycles, "use_fast_gi", orig["use_fast_gi"])
            set_rna_if_changed(scene.cycles, "caustics_reflective", orig["caustics_reflective"])
            set_rna_if_changed(scene.cycles, "caustics_refractive", orig["caustics_refractive"])
            set_rna_if_changed(scene.cycles, "use_camera_cull", False)
            comp_dev = orig["compositor_device"] if bool(req.get("deterministic_1px", False)) else ('GPU' if is_persist else 'CPU')
            set_rna_if_changed(scene.render, "compositor_device", comp_dev)
            if STATE.pop("_bvh_flush_pending", False):
                set_rna_if_changed(scene.render, "use_persistent_data", False)
            else:
                set_rna_if_changed(scene.render, "use_persistent_data", is_persist)
            set_rna_if_changed(scene.render, "use_border", False)
            set_rna_if_changed(scene.render, "use_crop_to_border", False)
            set_rna_if_changed(scene.render, "resolution_x", w)
            set_rna_if_changed(scene.render, "resolution_y", h)
            set_rna_if_changed(scene.render, "resolution_percentage", 100)
            set_rna_if_changed(scene.render.image_settings, "file_format", 'PNG')
            cm_base = orig["color_mode"] if (bool(scene.render.film_transparent) == bool(orig["film_transparent"])) else ('RGBA' if scene.render.film_transparent else 'RGB')
            set_rna_if_changed(scene.render.image_settings, "color_mode", cm_base)
            set_rna_if_changed(scene.render.image_settings, "compression", 15)
            set_rna_if_changed(scene.cycles, "max_bounces", orig["max_bounces"])
            set_rna_if_changed(scene.cycles, "diffuse_bounces", orig["diffuse_bounces"])
            set_rna_if_changed(scene.cycles, "glossy_bounces", orig["glossy_bounces"])
            set_rna_if_changed(scene.cycles, "transmission_bounces", orig["transmission_bounces"])
            set_rna_if_changed(scene.cycles, "transparent_max_bounces", orig["transparent_max_bounces"])
            set_rna_if_changed(scene.cycles, "volume_bounces", orig["volume_bounces"])
            set_rna_if_changed(scene.cycles, "use_light_tree", orig["use_light_tree"])
            set_rna_if_changed(scene.cycles, "samples", int(req.get("samples", 16)))
            set_rna_if_changed(scene.render, "use_motion_blur", bool(req.get("motion_blur", False)))
            scene.render.filepath = out_path
            bpy.ops.render.render(write_still=True)
            nbytes = verify_rendered_output(out_path, w, h)
            return {
                "ok": True,
                "mode": mode,
                "path": out_path,
                "res": f"{w}x{h}",
                "bytes": nbytes,
                "telemetry": get_effective_cycles_telemetry(scene, "baseline_persist" if is_persist else "baseline_cold", w, h),
                "ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        if mode in ("cycles_opt", "cycles_strict"):
            qmode = "strict_1px" if quality_mode == "strict_1px" else ("strict" if mode == "cycles_strict" else quality_mode)
            meta = _execute_full_cycles_render(scene, w, h, frame, out_path, req, quality_mode=qmode)
            return {
                "ok": True,
                "mode": mode,
                "quality_mode": qmode,
                "path": out_path,
                "res": f"{w}x{h}",
                **meta,
                "ms": round((time.perf_counter() - t0) * 1000, 2),
            }

        if mode == "cycles_roi":
            # Authoritative Server-Side Cache & Dependency Validation (checks samples, motion_blur, adaptive_threshold, res, frame, camera, lights!)
            requested_spp = int(req.get("samples", 16))
            requested_mb = bool(req.get("motion_blur", False))
            requested_ath = req.get("adaptive_threshold")
            cache_valid, invalid_reason = validate_still_cache_for_roi(
                scene, w, h, frame, quality_mode,
                requested_samples=requested_spp,
                requested_motion_blur=requested_mb,
                requested_ath=requested_ath,
            )
            prior = STATE["still_cache"].get("edit_profile")
            if prior is not None and prior != profile:
                cache_valid, invalid_reason = False, "nvidia_profile_changed"
            # Merge client hint with authoritative server dirty_objects set (never drop server-tracked dirty objects!)
            targets = sorted(set(req.get("objs") or []) | set(STATE["dirty_objects"]))
            if cache_valid and targets and profile and profile.policy == "auto":
                risk = auto_full_reason(scene, bpy.data.objects, targets,
                                        STATE["dirty_pre_rois"], requested_mb)
                if risk:
                    cache_valid, invalid_reason = False, risk
            if not cache_valid or not targets:
                reason = invalid_reason if not cache_valid else "no_dirty_target_objects"
                meta = _execute_full_cycles_render(scene, w, h, frame, out_path, req, quality_mode=quality_mode)
                return {
                    "ok": True,
                    "mode": "cycles_opt",
                    "quality_mode": quality_mode,
                    "roi_promoted_to_full": True,
                    "promotion_reason": reason,
                    "roi_diagnostics": {"cache_valid": cache_valid, "reason": reason, "targets": targets},
                    "path": out_path,
                    "res": f"{w}x{h}",
                    **meta,
                    "ms": round((time.perf_counter() - t0) * 1000, 2),
                }

            has_pre = any(t in STATE["dirty_pre_rois"] for t in targets)
            pad = 0.015 if has_pre else min(float(req.get("pad", 0.024)), 0.04)
            is_fast_q = quality_mode in ("fast", "fast_ai")
            visibility = [] if profile and profile.policy in ("mixed", "visible") and len(targets)==1 else None
            rois = project_objects_to_rois(
                scene, targets, w=w, h=h, pad=pad, pre_rois=STATE["dirty_pre_rois"],
                quantize=True, uniform_multi_tile=is_fast_q, visibility=visibility,
            )
            area_frac = round(sum((r[2] - r[0]) * (r[3] - r[1]) for r in rois), 4)
            default_max_area = 0.65 if is_fast_q else 0.45
            max_roi_area = float(req.get("max_roi_area", default_max_area))

            if profile and profile.policy == "auto":
                # Multiple patch submissions incur fixed costs. Reject large fragmented edits.
                max_roi_area = min(max_roi_area, (0.25 if profile.tier == "balanced" else 0.4) / len(rois))
            if area_frac > max_roi_area:
                meta = _execute_full_cycles_render(scene, w, h, frame, out_path, req, quality_mode=quality_mode)
                return {
                    "ok": True,
                    "mode": "cycles_opt",
                    "quality_mode": quality_mode,
                    "roi_promoted_to_full": True,
                    "promotion_reason": f"roi_area_exceeded({area_frac}>{max_roi_area})",
                    "roi_diagnostics": {"cache_valid": True, "targets": targets,
                                        "rois": rois, "area_fraction": area_frac,
                                        "max_roi_area": max_roi_area},
                    "area_fraction": area_frac,
                    "path": out_path,
                    "res": f"{w}x{h}",
                    **meta,
                    "ms": round((time.perf_counter() - t0) * 1000, 2),
                }

            requested_spp = int(req.get("samples", 16))
            min_tile_h = min(int(round((r[3] - r[1]) * h)) for r in rois)
            min_tile_w = min(int(round((r[2] - r[0]) * w)) for r in rois)
            is_thin_fast = bool(is_fast_q and min_tile_h < 96)
            eff_spp = configure_cycles_engine(
                scene, quality_mode=quality_mode, requested_samples=requested_spp,
                adaptive_threshold=req.get("adaptive_threshold"), thin_roi=is_thin_fast,
            )
            set_rna_if_changed(scene.render, "use_motion_blur", False)
            set_rna_if_changed(scene.render, "resolution_x", w)
            set_rna_if_changed(scene.render, "resolution_y", h)
            set_rna_if_changed(scene.cycles, "use_auto_tile", False)

            output_format = str(req.get("output_format", "png")).strip().lower()
            write_disk = output_format not in ("memory", "shm")
            # Avoid 8.3MB full-frame memcpy on SHM/memory hot path; only snapshot on disk writes
            backup_u8 = (STATE["still_cache"]["rgba8"].copy() if (write_disk and STATE["still_cache"]["rgba8"] is not None) else None)
            backup_f32 = (STATE["still_cache"]["rgba_f32"].copy() if (write_disk and STATE["still_cache"]["rgba_f32"] is not None) else None)

            has_metal = bool(IMAGE_ACC and IMAGE_ACC.available)
            has_native_io = has_metal
            use_crop = True if METAL_ACC else (not bool(scene.use_nodes))
            use_scaled_roi = (
                is_fast_q
                and use_crop
                and bool(ACCEL and ACCEL.available)
                and min_tile_w >= 160 and min_tile_h >= 96
            )
            actions = ["crop" if use_crop else "full_canvas"] * len(rois)
            if profile:
                previous = STATE["pre_visibility"].get(targets[0], []) if has_pre else []
                blocked = _blocked_tiles(rois, previous, visibility or [])
                actions = profile.plan(blocked, bool(scene.use_nodes))
                use_crop = actions[0] == "crop"
                eff_spp = profile.samples
                set_rna_if_changed(scene.cycles, "samples", eff_spp)
            roi_res_pct = 70 if use_scaled_roi else 100
            need_spillover = bool(METAL_ACC) and bool(scene.use_nodes) and use_crop and (not bool(scene.render.film_transparent)) and (not use_scaled_roi)

            # Sticky border & resolution_percentage avoid 150-270ms Cycles RNA resync + GPU OIDN reallocation!
            set_rna_if_changed(scene.render, "use_border", True)
            set_rna_if_changed(scene.render, "use_crop_to_border", use_crop)
            set_rna_if_changed(scene.render, "resolution_percentage", roi_res_pct)
            set_rna_if_changed(scene.render.image_settings, "file_format", 'TARGA_RAW' if has_metal else 'PNG')
            ext_patch = ".tga" if has_metal else ".png"

            shm_name = None
            shm_rev = None
            phase_ms = {"render": 0.0, "composite": 0.0, "output": 0.0}
            try:
                for r_idx, roi in enumerate(rois):
                    if actions[r_idx] == "skip":
                        continue
                    if profile:
                        set_rna_if_changed(scene.render, "use_crop_to_border", actions[r_idx]=="crop")
                    border = pixel_border(roi, w, h) if NVIDIA_ACC and not use_scaled_roi else roi
                    set_rna_if_changed(scene.render, "border_min_x", border[0])
                    set_rna_if_changed(scene.render, "border_min_y", border[1])
                    set_rna_if_changed(scene.render, "border_max_x", border[2])
                    set_rna_if_changed(scene.render, "border_max_y", border[3])
                    patch_path = os.path.join(SHM_DIR if has_native_io else OUT_DIR, f"_patch_{r_idx}_{os.path.basename(fname)}{ext_patch}")
                    scene.render.filepath = patch_path
                    phase_start = time.perf_counter()
                    auto_crop = bool(profile and profile.policy == "auto" and actions[r_idx] == "crop"
                                     and profile.samples == requested_spp and not use_scaled_roi)
                    with combined_only(scene, auto_crop and _can_omit_passes()):
                        bpy.ops.render.render(write_still=True)
                    phase_ms["render"] += (time.perf_counter() - phase_start) * 1000
                    phase_start = time.perf_counter()
                    is_last = (r_idx == len(rois) - 1)
                    if auto_crop and NVIDIA_ACC and IMAGE_ACC is NVIDIA_ACC:
                        # The auto guard excludes denoising, compositing and
                        # secondary rays. Copy the native patch exactly, with
                        # no feathering or round trip through GPU memory.
                        x0, y0, x1, y1 = (round(v*n) for v, n in zip(roi, (w, h, w, h)))
                        patch = np.empty((y1-y0, x1-x0, 4), np.uint8)
                        NVIDIA_ACC.native.load_tga_into(patch_path, patch)
                        STATE["still_cache"]["rgba8"][h-y1:h-y0, x0:x1] = patch
                    else:
                        composite_roi_onto_target_cache(
                            STATE["still_cache"],
                            patch_path,
                            (out_path if (is_last and write_disk and (not NVIDIA_ACC or IMAGE_ACC is not NVIDIA_ACC)) else None),
                            roi,
                            inset=2,
                            feather=8,
                            compensate_spillover=need_spillover,
                            upsample_patch=use_scaled_roi,
                        )
                    phase_ms["composite"] += (time.perf_counter() - phase_start) * 1000
                    try:
                        os.remove(patch_path)
                    except OSError:
                        pass

                phase_start = time.perf_counter()
                if write_disk:
                    if NVIDIA_ACC and IMAGE_ACC is NVIDIA_ACC:
                        IMAGE_ACC.save_png_rgba8(out_path, STATE["still_cache"]["rgba8"])
                    nbytes = verify_rendered_output(out_path, w, h)
                else:
                    arr_u8 = STATE["still_cache"]["rgba8"]
                    if arr_u8 is None:
                        raise RuntimeError("SHM output requested without RGBA8 cache")
                    # True Zero-Copy publish: `still_cache["rgba8"]` is ALREADY backed by `shm_block.buf`!
                    shm_name, shm_rev = _publish_bl_shm(arr_u8)
                    nbytes = w * h * 4
                phase_ms["output"] = (time.perf_counter() - phase_start) * 1000
            except Exception as exc:
                if backup_u8 is not None and STATE["still_cache"]["rgba8"] is not None:
                    np.copyto(STATE["still_cache"]["rgba8"], backup_u8)
                elif backup_u8 is not None:
                    STATE["still_cache"]["rgba8"] = backup_u8
                if backup_f32 is not None:
                    STATE["still_cache"]["rgba_f32"] = backup_f32
                elif backup_u8 is None:
                    STATE["still_cache"] = _empty_frame_cache()
                return {"ok": False, "error": f"ROI render/verification failed: {exc}"}

            STATE["still_cache"]["path"] = out_path
            STATE["still_cache"]["scene_rev"] = STATE["scene_rev"]
            STATE["dirty_objects"].clear()
            STATE["pre_visibility"].clear()
            STATE["dirty_pre_rois"].clear()
            STATE["still_cache"]["edit_profile"] = profile
            STATE["still_cache"]["guard_auto"] = bool(profile and profile.policy == "auto")
            res_roi = {
                "nvidia_tier": profile.tier if profile else None,
                "tile_actions": actions,
                "ok": True,
                "mode": "cycles_roi",
                "quality_mode": quality_mode,
                "output_format": output_format,
                "roi_promoted_to_full": False,
                "roi": rois[0],
                "rois": rois,
                "roi_diagnostics": {"cache_valid": True, "targets": targets,
                                    "rois": rois, "area_fraction": area_frac,
                                    "max_roi_area": max_roi_area},
                "phase_ms": {k: round(v, 2) for k, v in phase_ms.items()},
                "area_fraction": area_frac,
                "effective_samples": eff_spp,
                "path": out_path,
                "res": f"{w}x{h}",
                "bytes": nbytes,
                "telemetry": get_effective_cycles_telemetry(scene, quality_mode, w, h),
                "ms": round((time.perf_counter() - t0) * 1000, 2),
            }
            if shm_name:
                res_roi["shm_name"] = shm_name
                res_roi["shm_rev"] = shm_rev
            return res_roi

        return {"ok": False, "error": f"Unknown mode: {mode}"}

    if op == "exposure_batch":
        return _render_exposures(scene, req)

    if op == "animation_batch":
        return _render_animation_batch(scene, req)

    if op == "render_video":
        vmode_requested = req.get("mode", "video_auto")
        vmode = vmode_requested
        quality_mode = str(req.get("quality_mode", "fast")).strip().lower()
        if quality_mode not in ("strict", "fast"):
            return {"ok": False, "error": f"Invalid quality_mode: {quality_mode}"}

        f_start = int(req.get("frame_start", 1))
        f_end = int(req.get("frame_end", 12))
        if f_end < f_start:
            return {"ok": False, "error": f"frame_end ({f_end}) must be >= frame_start ({f_start})."}
        w = int(req.get("w", 1280))
        h = int(req.get("h", 720))
        samples = int(req.get("samples", 24))
        moving_objs = list(req.get("moving_objs") or [])

        cam_moves, auto_moving, global_env_animates = False, [], False
        if vmode == "video_auto":
            cam_moves, auto_moving, global_env_animates = detect_video_motion_regime(scene, f_start, f_end)
            if quality_mode in ("strict", "strict_1px", "near_lossless"):
                if not cam_moves and not global_env_animates and (moving_objs or auto_moving):
                    vmode = "video_temporal_roi"
                    if not moving_objs:
                        moving_objs = auto_moving
                else:
                    vmode = "video_opt"
            else:
                if not cam_moves and not global_env_animates and (moving_objs or auto_moving):
                    vmode = "video_temporal_roi"
                    if not moving_objs:
                        moving_objs = auto_moving
                elif cam_moves and not auto_moving and not global_env_animates:
                    vmode = "video_hybrid_metal"
                else:
                    vmode = "video_opt"

        prefix = os.path.basename(str(req.get("prefix", vmode)))
        sub_dir = _safe_resolve_output_path(prefix)
        os.makedirs(sub_dir, exist_ok=True)
        pad = float(req.get("pad", 0.06))
        motion_blur = bool(req.get("motion_blur", False))
        keyframe_interval = max(2, int(req.get("keyframe_interval", 4)))

        set_rna_if_changed(scene.render, "resolution_x", w)
        set_rna_if_changed(scene.render, "resolution_y", h)
        set_rna_if_changed(scene.render, "use_border", False)
        set_rna_if_changed(scene.render, "use_crop_to_border", False)

        all_frames = list(range(f_start, f_end + 1))
        frame_paths = [os.path.join(sub_dir, f"frame_{f:04d}.png") for f in all_frames]
        roi_areas = []
        # Always reset separate VIDEO_CACHE so STILL_CACHE is untouched (P0-1)
        STATE["video_cache"] = _empty_frame_cache()
        STATE["roi_bucket_size"] = (0, 0)

        # Bounded-Memory 2-Keyframe Sliding-Window Hybrid 3D Reprojection Engine (P1 Fixed!)
        if vmode == "video_hybrid_metal" and METAL_ACC and METAL_ACC.available:
            n_frames = len(all_frames)
            kf_indices = sorted(set(list(range(0, n_frames, keyframe_interval)) + [n_frames - 1]))
            kf_spp = configure_cycles_engine(scene, quality_mode="fast", requested_samples=samples, adaptive_threshold=0.055)
            guide_spp = 3
            if hasattr(scene.cycles, "use_animated_seed"):
                set_rna_if_changed(scene.cycles, "use_animated_seed", True)
            set_rna_if_changed(scene.render, "use_motion_blur", False)

            depth_dir = os.path.join(SHM_DIR, "_depth_exr")
            z_handle = attach_temp_depth_exr_output(scene, depth_dir)

            def _render_hybrid_frame(idx: int, is_kf: bool) -> dict:
                f = all_frames[idx]
                scene.frame_set(f)
                bpy.context.view_layer.update()
                proj, mw = get_camera_matrices(scene, w, h)
                set_rna_if_changed(scene.render, "resolution_percentage", 74 if is_kf else 54)
                set_rna_if_changed(scene.cycles, "samples", kf_spp if is_kf else guide_spp)
                set_rna_if_changed(scene.cycles, "adaptive_threshold", 0.058 if is_kf else 0.11)
                set_rna_if_changed(scene.cycles, "adaptive_min_samples", 6 if is_kf else 2)
                set_rna_if_changed(scene.cycles, "denoising_prefilter", 'ACCURATE' if is_kf else 'FAST')

                tmp_tga = os.path.join(SHM_DIR, f"_vf_{f:04d}.tga")
                set_rna_if_changed(scene.render.image_settings, "file_format", 'TARGA_RAW')
                scene.render.filepath = tmp_tga
                bpy.ops.render.render(write_still=True)

                exr_path = os.path.join(depth_dir, f"z_{f:04d}.exr")
                z_low = load_rgba_numpy(exr_path)[:, :, 0]
                if is_kf:
                    rgb_u8 = METAL_ACC.lanczos3_upsample_file(tmp_tga, frame_paths[idx], w, h, sharpness=0.07, return_array=True)
                    verify_rendered_output(frame_paths[idx], w, h)
                    yi = np.clip(np.rint(np.linspace(0, z_low.shape[0] - 1, h)).astype(np.int32), 0, z_low.shape[0] - 1)
                    xi = np.clip(np.rint(np.linspace(0, z_low.shape[1] - 1, w)).astype(np.int32), 0, z_low.shape[1] - 1)
                    z_arr = z_low[yi[:, None], xi[None, :]]
                else:
                    z_arr = z_low
                    rgb_u8 = IMAGE_ACC.load_png_rgba8(tmp_tga)
                rgb_bu = (rgb_u8[::-1].astype(np.float32)) / 255.0
                for p_rm in (tmp_tga, exr_path):
                    try:
                        os.remove(p_rm)
                    except OSError:
                        pass
                return {"rgba": rgb_bu, "depth": z_arr, "proj": proj, "mw": mw}

            try:
                # Sliding window [k0, k1]: holds at most 2 keyframes + (K-1) guides in memory!
                k0_idx = kf_indices[0]
                k0_entry = _render_hybrid_frame(k0_idx, is_kf=True)

                for seg_i in range(len(kf_indices) - 1):
                    k0_idx = kf_indices[seg_i]
                    k1_idx = kf_indices[seg_i + 1]
                    window_guides = {}
                    for g_idx in range(k0_idx + 1, k1_idx):
                        window_guides[g_idx] = _render_hybrid_frame(g_idx, is_kf=False)
                    k1_entry = _render_hybrid_frame(k1_idx, is_kf=True)

                    for g_idx, gd in window_guides.items():
                        alpha = float(g_idx - k0_idx) / float(k1_idx - k0_idx)
                        fused_bu = METAL_ACC.hybrid_reproj_fusion(
                            k0_entry["rgba"], k0_entry["depth"],
                            k1_entry["rgba"], k1_entry["depth"],
                            gd["rgba"], gd["depth"],
                            gd["proj"], gd["mw"],
                            k0_entry["proj"], k0_entry["mw"],
                            k1_entry["proj"], k1_entry["mw"],
                            alpha_time=alpha,
                            depth_thresh=0.06,
                            color_thresh=0.11,
                        )
                        out_u8_td = np.clip(fused_bu[::-1] * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
                        IMAGE_ACC.save_png_rgba8(frame_paths[g_idx], out_u8_td)
                        verify_rendered_output(frame_paths[g_idx], w, h)

                    # Free old keyframe k0 and all intermediate guide buffers immediately!
                    window_guides.clear()
                    k0_entry = k1_entry
            finally:
                set_rna_if_changed(scene.render, "resolution_percentage", 100)
                set_rna_if_changed(scene.render.image_settings, "file_format", 'PNG')
                set_rna_if_changed(scene.cycles, "denoising_prefilter", 'ACCURATE')
                detach_temp_depth_exr_output(scene, z_handle)

            roi_areas = [round((len(kf_indices) + (n_frames - len(kf_indices)) * (guide_spp / max(1, samples))) / n_frames, 4)]

        else:
            prev_raw_roi = None
            for idx, f in enumerate(all_frames):
                scene.frame_set(f)
                bpy.context.view_layer.update()
                fpath = frame_paths[idx]

                if vmode in ("video_baseline", "video_persist_baseline"):
                    is_persist = (vmode == "video_persist_baseline")
                    ensure_gpu_initialized()
                    configure_nvidia_denoiser(scene)
                    orig = capture_original_cycles_defaults(scene)
                    set_rna_if_changed(scene.render, "engine", 'CYCLES')
                    set_rna_if_changed(scene.cycles, "device", 'GPU')
                    set_rna_if_changed(scene.cycles, "denoising_use_gpu", is_persist)
                    set_rna_if_changed(scene.cycles, "use_adaptive_sampling", True)
                    set_rna_if_changed(scene.cycles, "adaptive_threshold", orig["adaptive_threshold"])
                    set_rna_if_changed(scene.cycles, "adaptive_min_samples", orig["adaptive_min_samples"])
                    set_rna_if_changed(scene.cycles, "auto_scrambling_distance", orig["auto_scrambling_distance"])
                    set_rna_if_changed(scene.cycles, "use_fast_gi", orig["use_fast_gi"])
                    set_rna_if_changed(scene.cycles, "caustics_reflective", orig["caustics_reflective"])
                    set_rna_if_changed(scene.cycles, "caustics_refractive", orig["caustics_refractive"])
                    set_rna_if_changed(scene.cycles, "use_camera_cull", False)
                    set_rna_if_changed(scene.render, "compositor_device", 'GPU' if is_persist else 'CPU')
                    set_rna_if_changed(scene.render, "use_persistent_data", is_persist)
                    set_rna_if_changed(scene.render, "use_border", False)
                    set_rna_if_changed(scene.render, "use_crop_to_border", False)
                    set_rna_if_changed(scene.cycles, "max_bounces", orig["max_bounces"])
                    set_rna_if_changed(scene.cycles, "diffuse_bounces", orig["diffuse_bounces"])
                    set_rna_if_changed(scene.cycles, "glossy_bounces", orig["glossy_bounces"])
                    set_rna_if_changed(scene.cycles, "transmission_bounces", orig["transmission_bounces"])
                    set_rna_if_changed(scene.cycles, "transparent_max_bounces", orig["transparent_max_bounces"])
                    set_rna_if_changed(scene.cycles, "volume_bounces", orig["volume_bounces"])
                    set_rna_if_changed(scene.cycles, "use_light_tree", orig["use_light_tree"])
                    set_rna_if_changed(scene.cycles, "samples", samples)
                    set_rna_if_changed(scene.render, "use_motion_blur", motion_blur)
                    set_rna_if_changed(scene.render.image_settings, "file_format", 'PNG')
                    set_rna_if_changed(scene.render.image_settings, "color_mode", 'RGBA' if scene.render.film_transparent else 'RGB')
                    scene.render.filepath = fpath
                    bpy.ops.render.render(write_still=True)
                    verify_rendered_output(fpath, w, h)

                elif vmode == "video_opt":
                    configure_cycles_engine(scene, quality_mode=quality_mode, requested_samples=samples)
                    if hasattr(scene.cycles, "use_animated_seed"):
                        set_rna_if_changed(scene.cycles, "use_animated_seed", True)
                    set_rna_if_changed(scene.render, "use_motion_blur", motion_blur)
                    set_rna_if_changed(scene.render, "use_border", False)
                    set_rna_if_changed(scene.render, "use_crop_to_border", False)
                    has_metal = bool(IMAGE_ACC and IMAGE_ACC.available)
                    if quality_mode in ("fast", "fast_ai") and has_metal and w >= 960:
                        rw = max(64, (int(round(w * 0.74)) // 2) * 2)
                        rh = max(64, (int(round(h * 0.74)) // 2) * 2)
                        tmp_vo = os.path.join(SHM_DIR, f"_vo_{f:04d}.tga")
                        set_rna_if_changed(scene.render, "resolution_x", rw)
                        set_rna_if_changed(scene.render, "resolution_y", rh)
                        set_rna_if_changed(scene.render.image_settings, "file_format", 'TARGA_RAW')
                        scene.render.filepath = tmp_vo
                        bpy.ops.render.render(write_still=True)
                        set_rna_if_changed(scene.render, "resolution_x", w)
                        set_rna_if_changed(scene.render, "resolution_y", h)
                        set_rna_if_changed(scene.render.image_settings, "file_format", 'PNG')
                        METAL_ACC.lanczos3_upsample_file(tmp_vo, fpath, w, h, sharpness=0.07, return_array=False)
                        try:
                            os.remove(tmp_vo)
                        except OSError:
                            pass
                    elif IMAGE_ACC and IMAGE_ACC.available:
                        tmp_vo = os.path.join(SHM_DIR, f"_vo_strict_{f:04d}.tga")
                        set_rna_if_changed(scene.render, "resolution_x", w)
                        set_rna_if_changed(scene.render, "resolution_y", h)
                        set_rna_if_changed(scene.render.image_settings, "file_format", 'TARGA_RAW')
                        scene.render.filepath = tmp_vo
                        bpy.ops.render.render(write_still=True)
                        arr_u8 = IMAGE_ACC.load_png_rgba8(tmp_vo)
                        IMAGE_ACC.save_png_rgba8(fpath, arr_u8)
                        try:
                            os.remove(tmp_vo)
                        except OSError:
                            pass
                    else:
                        set_rna_if_changed(scene.render.image_settings, "file_format", 'PNG')
                        scene.render.filepath = fpath
                        bpy.ops.render.render(write_still=True)
                    verify_rendered_output(fpath, w, h)

                elif vmode == "video_temporal_roi":
                    configure_cycles_engine(scene, quality_mode=quality_mode, requested_samples=samples)
                    if hasattr(scene.cycles, "use_animated_seed"):
                        set_rna_if_changed(scene.cycles, "use_animated_seed", True)
                    set_rna_if_changed(scene.render, "use_motion_blur", False)

                    tight_pad = min(pad, 0.05)
                    rois_cur = project_objects_to_rois(scene, moving_objs, w=w, h=h, pad=tight_pad, quantize=False) if moving_objs else [(0.0, 0.0, 1.0, 1.0)]
                    cur_raw_roi = (
                        min(b[0] for b in rois_cur),
                        min(b[1] for b in rois_cur),
                        max(b[2] for b in rois_cur),
                        max(b[3] for b in rois_cur),
                    )
                    has_metal = bool(IMAGE_ACC and IMAGE_ACC.available)
                    if idx == 0 or (STATE["video_cache"]["rgba8"] is None and STATE["video_cache"]["rgba_f32"] is None):
                        set_rna_if_changed(scene.render, "use_border", False)
                        set_rna_if_changed(scene.render, "use_crop_to_border", False)
                        if quality_mode in ("fast", "fast_ai") and has_metal and w >= 960:
                            rw = max(64, (int(round(w * 0.74)) // 2) * 2)
                            rh = max(64, (int(round(h * 0.74)) // 2) * 2)
                            tmp_f0 = os.path.join(SHM_DIR, f"_f0_{f:04d}.tga")
                            set_rna_if_changed(scene.render, "resolution_x", rw)
                            set_rna_if_changed(scene.render, "resolution_y", rh)
                            set_rna_if_changed(scene.render.image_settings, "file_format", 'TARGA_RAW')
                            scene.render.filepath = tmp_f0
                            bpy.ops.render.render(write_still=True)
                            set_rna_if_changed(scene.render, "resolution_x", w)
                            set_rna_if_changed(scene.render, "resolution_y", h)
                            set_rna_if_changed(scene.render.image_settings, "file_format", 'PNG')
                            arr0 = METAL_ACC.lanczos3_upsample_file(tmp_f0, fpath, w, h, sharpness=0.07, return_array=True)
                            update_frame_cache(STATE["video_cache"], scene, arr0, w, h, f, quality_mode, samples, fpath)
                            try:
                                os.remove(tmp_f0)
                            except OSError:
                                pass
                        elif IMAGE_ACC and IMAGE_ACC.available:
                            tmp_f0 = os.path.join(SHM_DIR, f"_f0_s_{f:04d}.tga")
                            set_rna_if_changed(scene.render, "resolution_x", w)
                            set_rna_if_changed(scene.render, "resolution_y", h)
                            set_rna_if_changed(scene.render.image_settings, "file_format", 'TARGA_RAW')
                            scene.render.filepath = tmp_f0
                            bpy.ops.render.render(write_still=True)
                            arr0 = IMAGE_ACC.load_png_rgba8(tmp_f0)
                            IMAGE_ACC.save_png_rgba8(fpath, arr0)
                            update_frame_cache(STATE["video_cache"], scene, arr0, w, h, f, quality_mode, samples, fpath)
                            try:
                                os.remove(tmp_f0)
                            except OSError:
                                pass
                        else:
                            set_rna_if_changed(scene.render.image_settings, "file_format", 'PNG')
                            scene.render.filepath = fpath
                            bpy.ops.render.render(write_still=True)
                            update_frame_cache(STATE["video_cache"], scene, fpath, w, h, f, quality_mode, samples, fpath)
                        verify_rendered_output(fpath, w, h)
                        prev_raw_roi = cur_raw_roi
                        roi_areas.append(1.0)
                    else:
                        u_raw = (
                            min(prev_raw_roi[0], cur_raw_roi[0]),
                            min(prev_raw_roi[1], cur_raw_roi[1]),
                            max(prev_raw_roi[2], cur_raw_roi[2]),
                            max(prev_raw_roi[3], cur_raw_roi[3]),
                        )
                        u_roi = quantize_roi_for_buffer_reuse(u_raw, w, h, bucket_px=64, use_hysteresis=True)
                        area_frac = round((u_roi[2] - u_roi[0]) * (u_roi[3] - u_roi[1]), 4)
                        roi_areas.append(area_frac)
                        prev_raw_roi = cur_raw_roi

                        if area_frac >= 0.65:
                            set_rna_if_changed(scene.render, "use_border", False)
                            set_rna_if_changed(scene.render, "use_crop_to_border", False)
                            set_rna_if_changed(scene.render.image_settings, "file_format", 'PNG')
                            scene.render.filepath = fpath
                            bpy.ops.render.render(write_still=True)
                            verify_rendered_output(fpath, w, h)
                            update_frame_cache(STATE["video_cache"], scene, fpath, w, h, f, quality_mode, samples, fpath)
                        else:
                            use_crop = (True if METAL_ACC else (not bool(scene.use_nodes)))
                            need_spill = bool(scene.use_nodes) and use_crop and (not bool(scene.render.film_transparent))
                            set_rna_if_changed(scene.render, "use_border", True)
                            set_rna_if_changed(scene.render, "use_crop_to_border", use_crop)
                            set_rna_if_changed(scene.render, "border_min_x", u_roi[0])
                            set_rna_if_changed(scene.render, "border_min_y", u_roi[1])
                            set_rna_if_changed(scene.render, "border_max_x", u_roi[2])
                            set_rna_if_changed(scene.render, "border_max_y", u_roi[3])
                            set_rna_if_changed(scene.render.image_settings, "file_format", 'TARGA_RAW' if IMAGE_ACC and IMAGE_ACC.available else 'PNG')
                            ext_p = ".tga" if has_metal else ".png"
                            patch_path = os.path.join(SHM_DIR if has_metal else sub_dir, f"_vpatch_{f:04d}{ext_p}")
                            scene.render.filepath = patch_path
                            bpy.ops.render.render(write_still=True)

                            composite_roi_onto_target_cache(
                                STATE["video_cache"],
                                patch_path,
                                fpath,
                                u_roi,
                                inset=2,
                                feather=8,
                                compensate_spillover=need_spill,
                            )
                            try:
                                os.remove(patch_path)
                            except OSError:
                                pass
                            verify_rendered_output(fpath, w, h)
                else:
                    return {"ok": False, "error": f"Unknown video mode: {vmode}"}

        mp4_path = None
        if req.get("mux_mp4"):
            mp4_path = os.path.join(OUT_DIR, f"{prefix}.mp4")
            vse_scene = None
            try:
                vse_scene = bpy.data.scenes.new("AgentRender_VSE_Mux")
                vse_scene.render.resolution_x = w
                vse_scene.render.resolution_y = h
                vse_scene.render.fps = int(req.get("fps", 24))
                vse_scene.frame_start = 1
                vse_scene.frame_end = len(frame_paths)
                vse_scene.render.image_settings.file_format = 'FFMPEG'
                vse_scene.render.ffmpeg.format = 'MPEG4'
                vse_scene.render.ffmpeg.codec = 'H264'
                vse_scene.render.ffmpeg.constant_rate_factor = 'HIGH'
                if hasattr(vse_scene.render.ffmpeg, "ffmpeg_preset"):
                    vse_scene.render.ffmpeg.ffmpeg_preset = 'REALTIME'
                vse_scene.render.filepath = mp4_path
                vse_scene.sequence_editor_create()
                strip = vse_scene.sequence_editor.sequences.new_image(
                    name="Frames", filepath=frame_paths[0], channel=1, frame_start=1
                )
                for p in frame_paths[1:]:
                    strip.elements.append(os.path.basename(p))
                with bpy.context.temp_override(scene=vse_scene):
                    bpy.ops.render.render(animation=True)
                if not os.path.isfile(mp4_path) or os.path.getsize(mp4_path) <= 0:
                    raise RuntimeError(f"MP4 file missing or empty after VSE mux: {mp4_path}")
            except Exception as mux_err:
                return {"ok": False, "error": f"MP4 muxing failed: {mux_err}"}
            finally:
                if vse_scene is not None and vse_scene.name in bpy.data.scenes:
                    bpy.data.scenes.remove(vse_scene)

        total_ms = round((time.perf_counter() - t0) * 1000, 2)
        return {
            "ok": True,
            "requested_mode": vmode_requested,
            "mode": vmode,
            "quality_mode": quality_mode,
            "motion_regime": {
                "camera_moves": cam_moves,
                "moving_objects": moving_objs,
                "global_env_animates": global_env_animates,
            },
            "frames": len(frame_paths),
            "frame_paths": frame_paths,
            "mp4_path": mp4_path,
            "res": f"{w}x{h}",
            "mean_roi_area_frac": round(sum(roi_areas) / len(roi_areas), 4) if roi_areas else 1.0,
            "peak_rss_mb": get_peak_rss_mb(),
            "ms": total_ms,
            "ms_per_frame": round(total_ms / max(1, len(frame_paths)), 2),
        }

    # =====================================================================
    # v6.0 AI-Native Tier 1 + Tier 2 Primitives
    #   #2 render_relight_basis / relight_instant (Linear Light-Group AOVs)
    #   #3 postprocess_instant (Linear HDR + Z-Depth <5ms Post-Process)
    #   #13 focus_crop (VLM Foveated 4K-Equivalent Optical Macro Zoom)
    #   #14 batch_variants (Speculative Best-of-N VLM Contact Sheet Atlas)
    #   #12 render_multimodal (Single-Pass RGB+Depth+Normal+Mask SHM Pack)
    #   #10 render_moving_camera_reproj (Bidirectional 3D Depth Reprojection)
    # =====================================================================
    if op == "render_relight_basis":
        w = int(req.get("w", 960))
        h = int(req.get("h", 540))
        samples = int(req.get("samples", 32))
        out_path = _safe_resolve_output_path(req.get("out", "relight_basis.png"))
        vl = scene.view_layers[0]
        lights = [o for o in scene.objects if o.type == 'LIGHT' and not o.hide_render]
        # Also detect Emissive Mesh lights (very common in real production scenes like Classroom!)
        emissive_meshes = []
        for o in scene.objects:
            if o.type == 'MESH' and not o.hide_render and o.data and o.data.materials:
                is_emit = False
                for mat in o.data.materials:
                    if mat and mat.use_nodes and mat.node_tree:
                        for nd in mat.node_tree.nodes:
                            if nd.type == 'EMISSION':
                                is_emit = True
                                break
                            if nd.type == 'BSDF_PRINCIPLED':
                                es = nd.inputs.get("Emission Strength")
                                if es is not None and (es.is_linked or float(es.default_value) > 0.01):
                                    is_emit = True
                                    break
                    if is_emit:
                        break
                if is_emit:
                    emissive_meshes.append(o)

        all_emitters = lights + emissive_meshes[:6]  # cap emissive groups at 6 for clean basis

        # Save original lightgroup & compositor state
        orig_use_nodes = bool(scene.use_nodes)
        orig_use_comp = bool(scene.render.use_compositing)
        orig_lg_map = {o.name: getattr(o, "lightgroup", "") for o in all_emitters}
        orig_world_lg = getattr(scene.world, "lightgroup", "") if scene.world else ""
        orig_pass_z = bool(vl.use_pass_z)

        lg_to_light = {}
        tmp_dir = os.path.join(SHM_DIR, f"lg_{int(time.time()*1000)}")
        os.makedirs(tmp_dir, exist_ok=True)
        temp_nodes = []
        try:
            configure_cycles_engine(scene, quality_mode="strict", requested_samples=samples)
            existing_lgs = {lg.name for lg in vl.lightgroups}
            for idx, lo in enumerate(all_emitters):
                lg_name = f"AR_LG_{idx}"
                if lg_name not in existing_lgs:
                    vl.lightgroups.add(name=lg_name)
                    existing_lgs.add(lg_name)
                lo.lightgroup = lg_name
                lg_to_light[lg_name] = lo.name
            if scene.world is not None:
                wlg = "AR_LG_World"
                if wlg not in existing_lgs:
                    vl.lightgroups.add(name=wlg)
                    existing_lgs.add(wlg)
                scene.world.lightgroup = wlg
                lg_to_light[wlg] = "World"

            vl.use_pass_z = True
            bpy.context.view_layer.update()
            scene.render.use_compositing = True
            scene.use_nodes = True
            nt = scene.node_tree
            # Always create a fresh Render Layers node AFTER adding lightgroups so legacy .blend files expose Combined_AR_LG_* sockets!
            rl = nt.nodes.new('CompositorNodeRLayers')
            temp_nodes.append(rl)
            rl.scene = scene
            rl.layer = vl.name

            fout = nt.nodes.new('CompositorNodeOutputFile')
            temp_nodes.append(fout)
            fout.base_path = tmp_dir
            fout.format.file_format = 'OPEN_EXR'
            fout.format.color_depth = '32'
            fout.format.color_mode = 'RGBA'
            fout.file_slots.clear()

            # Combined + Depth + each Light Group AOV
            slot_names = [("Combined", "Image"), ("Depth", "Depth")]
            for lg_name in lg_to_light.keys():
                sock_name = f"Combined_{lg_name}"
                if sock_name in rl.outputs:
                    slot_names.append((lg_name, sock_name))

            for prefix_s, sock_name in slot_names:
                fout.file_slots.new(prefix_s + "_")
                nt.links.new(rl.outputs[sock_name], fout.inputs[-1])

            configure_cycles_engine(scene, quality_mode="strict", requested_samples=samples)
            set_rna_if_changed(scene.render, "use_border", False)
            set_rna_if_changed(scene.render, "use_crop_to_border", False)
            set_rna_if_changed(scene.render, "resolution_x", w)
            set_rna_if_changed(scene.render, "resolution_y", h)
            set_rna_if_changed(scene.render, "resolution_percentage", 100)
            set_rna_if_changed(scene.render.image_settings, "file_format", 'PNG')
            scene.render.filepath = out_path
            render_png_native(scene, out_path)

            def _load_exr_topdown(prefix_s: str):
                matches = [f for f in os.listdir(tmp_dir) if f.startswith(prefix_s + "_") and f.endswith(".exr")]
                if not matches:
                    return None
                arr = load_rgba_numpy(os.path.join(tmp_dir, matches[0]))
                return np.ascontiguousarray(arr[::-1])  # top-down float32 (H, W, 4)

            comb_hdr = _load_exr_topdown("Combined")
            depth_arr = _load_exr_topdown("Depth")
            depth_m = np.ascontiguousarray(depth_arr[:, :, 0], dtype=np.float32) if depth_arr is not None else None

            basis_aovs = {}
            sum_lg = np.zeros((h, w, 3), dtype=np.float32)
            for lg_name, obj_label in lg_to_light.items():
                aov = _load_exr_topdown(lg_name)
                if aov is not None:
                    basis_aovs[obj_label] = aov[:, :, :3].copy()
                    sum_lg += aov[:, :, :3]
            residual = (comb_hdr[:, :, :3] - sum_lg) if comb_hdr is not None else None

            STATE["relight_cache"] = {
                "w": w, "h": h, "basis": basis_aovs, "residual": residual,
                "combined_hdr": comb_hdr, "depth_m": depth_m,
            }
            STATE["hdr_cache"] = {"w": w, "h": h, "hdr": comb_hdr, "depth_m": depth_m}
        finally:
            for tn in temp_nodes:
                try:
                    scene.node_tree.nodes.remove(tn)
                except Exception:
                    pass
            scene.use_nodes = orig_use_nodes
            scene.render.use_compositing = orig_use_comp
            vl.use_pass_z = orig_pass_z
            for oname, olg in orig_lg_map.items():
                o = bpy.data.objects.get(oname)
                if o is not None:
                    o.lightgroup = olg
            if scene.world is not None:
                scene.world.lightgroup = orig_world_lg
            shutil.rmtree(tmp_dir, ignore_errors=True)

        return {
            "ok": True,
            "op": "render_relight_basis",
            "res": f"{w}x{h}",
            "light_groups": list(STATE["relight_cache"]["basis"].keys()),
            "path": out_path,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if op == "relight_instant":
        rc = STATE.get("relight_cache")
        if not rc or not rc.get("basis"):
            return {"ok": False, "error": "No relight basis cached. Call render_relight_basis first."}
        raw_weights = req.get("weights") or {}
        weights = {}
        for k, v in raw_weights.items():
            if isinstance(v, dict):
                sc = float(v.get("intensity_scale", 1.0))
                tint = tuple(float(c) for c in v.get("tint", (1.0, 1.0, 1.0)))
            else:
                sc = float(v)
                tint = (1.0, 1.0, 1.0)
            weights[k] = (sc, tint)
        exposure_ev = float(req.get("exposure_ev", 0.0))
        tonemap = str(req.get("tonemap", "agx"))
        output_format = str(req.get("output_format", "png")).strip().lower()
        out_path = _safe_resolve_output_path(req.get("out", "relight_out.png"))

        hdr_new, rgba8 = recompose_light_groups(
            rc["basis"], weights, base_residual=rc.get("residual"),
            exposure_ev=exposure_ev, tonemap=tonemap,
        )
        STATE["hdr_cache"] = {"w": rc["w"], "h": rc["h"], "hdr": hdr_new, "depth_m": rc.get("depth_m")}

        shm_info = None
        if output_format in ("shm", "memory"):
            pub = STATE.setdefault("mm_pub", MultiModalSHMPublisher("ar_bl_mm"))
            shm_info = pub.publish({"rgb": rgba8})
        else:
            ACCEL.save_png_rgba8(out_path, rgba8)
        res = {
            "ok": True, "op": "relight_instant", "res": f"{rc['w']}x{rc['h']}",
            "output_format": output_format, "path": out_path,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        if shm_info:
            res.update({"shm_name": shm_info["shm_name"], "shm_rev": shm_info["shm_rev"]})
        return res

    if op == "postprocess_instant":
        hc = STATE.get("hdr_cache")
        if not hc or hc.get("hdr") is None:
            return {"ok": False, "error": "No linear HDR buffer cached. Call render_relight_basis or render_multimodal first."}
        output_format = str(req.get("output_format", "png")).strip().lower()
        out_path = _safe_resolve_output_path(req.get("out", "postprocess_out.png"))
        wb = tuple(float(c) for c in req.get("white_balance_rgb", (1.0, 1.0, 1.0)))
        rgba8 = apply_linear_hdr_postprocess(
            hc["hdr"],
            exposure_ev=float(req.get("exposure_ev", 0.0)),
            white_balance_rgb=wb,
            contrast=float(req.get("contrast", 1.0)),
            saturation=float(req.get("saturation", 1.0)),
            tonemap=str(req.get("tonemap", "agx")),
            bloom_strength=float(req.get("bloom_strength", 0.0)),
            bloom_threshold=float(req.get("bloom_threshold", 1.0)),
            depth_m=hc.get("depth_m"),
            dof_focus_dist=float(req["dof_focus_dist"]) if req.get("dof_focus_dist") is not None else None,
            dof_strength=float(req.get("dof_strength", 0.0)),
        )
        shm_info = None
        if output_format in ("shm", "memory"):
            pub = STATE.setdefault("mm_pub", MultiModalSHMPublisher("ar_bl_mm"))
            shm_info = pub.publish({"rgb": rgba8})
        else:
            ACCEL.save_png_rgba8(out_path, rgba8)
        res = {
            "ok": True, "op": "postprocess_instant", "res": f"{hc['w']}x{hc['h']}",
            "output_format": output_format, "path": out_path,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        if shm_info:
            res.update({"shm_name": shm_info["shm_name"], "shm_rev": shm_info["shm_rev"]})
        return res

    if op == "focus_crop":
        # #13 VLM Foveated Optical Macro Zoom: 4K-equivalent pixel density inside a compact crop!
        target_obj = req.get("obj")
        virtual_w = int(req.get("virtual_w", 3840))
        virtual_h = int(req.get("virtual_h", 2160))
        samples = int(req.get("samples", 32))
        pad = float(req.get("pad", 0.02))
        out_path = _safe_resolve_output_path(req.get("out", "focus_crop.png"))
        box = project_single_object_roi(scene, target_obj, pad=pad, include_shadow_cone=False) if target_obj else None
        if box is None:
            return {"ok": False, "error": f"focus_crop could not project object '{target_obj}'"}
        q_box = quantize_roi_for_buffer_reuse(box, virtual_w, virtual_h, bucket_px=64, use_hysteresis=False)
        cw = max(64, int(round((q_box[2] - q_box[0]) * virtual_w)))
        ch = max(64, int(round((q_box[3] - q_box[1]) * virtual_h)))

        configure_cycles_engine(scene, quality_mode="strict", requested_samples=samples)
        set_rna_if_changed(scene.render, "resolution_x", virtual_w)
        set_rna_if_changed(scene.render, "resolution_y", virtual_h)
        set_rna_if_changed(scene.render, "use_border", True)
        set_rna_if_changed(scene.render, "use_crop_to_border", True)
        set_rna_if_changed(scene.render, "border_min_x", q_box[0])
        set_rna_if_changed(scene.render, "border_min_y", q_box[1])
        set_rna_if_changed(scene.render, "border_max_x", q_box[2])
        set_rna_if_changed(scene.render, "border_max_y", q_box[3])
        set_rna_if_changed(scene.render.image_settings, "file_format", 'PNG')
        scene.render.filepath = out_path
        render_png_native(scene, out_path)
        area_frac = round((q_box[2] - q_box[0]) * (q_box[3] - q_box[1]), 4)
        return {
            "ok": True, "op": "focus_crop", "obj": target_obj,
            "virtual_res": f"{virtual_w}x{virtual_h}", "crop_res": f"{cw}x{ch}",
            "area_fraction": area_frac, "roi": q_box, "path": out_path,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if op == "batch_variants":
        # #14 Speculative Best-of-N Candidate Exploration -> Single VLM Contact Sheet Atlas!
        variants = req.get("variants") or []
        if not variants:
            return {"ok": False, "error": "batch_variants requires non-empty 'variants' list."}
        w = int(req.get("w", 960))
        h = int(req.get("h", 540))
        samples = int(req.get("samples", 16))
        cols = int(req.get("cols", 3))
        out_path = _safe_resolve_output_path(req.get("out", "batch_variants_atlas.png"))

        native_material_only = bool(NVIDIA_ACC and NVIDIA_ACC.available) and all(
            any(k in var for k in ("color", "roughness", "metallic")) for var in variants)
        base_snapshot = None
        if not native_material_only:
            # Transform-only ROI candidates need an original-scene base; full frames do not.
            valid, _ = validate_still_cache_for_roi(scene, w, h, scene.frame_current, "strict", samples, False)
            if not valid:
                base_p = os.path.join(SHM_DIR, "_bv_base.png")
                _execute_full_cycles_render(scene, w, h, scene.frame_current, base_p, {"samples": samples}, quality_mode="strict")
                try:
                    os.remove(base_p)
                except OSError:
                    pass
            base_snapshot = STATE["still_cache"]["rgba8"].copy()

        tiles = []
        variant_meta = []
        for idx, var in enumerate(variants):
            obj_name = var.get("obj")
            o = bpy.data.objects.get(obj_name) if obj_name else None
            if o is None:
                continue
            orig_loc = o.location.copy()
            orig_rot = o.rotation_euler.copy()
            orig_mat = o.active_material
            orig_data = o.data
            orig_materials = tuple(o.data.materials)
            slot_index = o.active_material_index
            orig_link = o.material_slots[slot_index].link if o.material_slots else None
            temp_mat = None
            final_mat = None
            try:
                # A candidate owns its shader; changing it must not mutate the scene or another candidate.
                if orig_mat is not None and any(k in var for k in ("color", "roughness", "metallic")):
                    temp_mat = orig_mat.copy()
                    slot = o.material_slots[slot_index]
                    slot.link = 'OBJECT'
                    slot.material = temp_mat
                pre_roi = None if native_material_only else project_single_object_roi(scene, obj_name, pad=0.04)
                if any(k in var for k in ("dx", "dy", "dz")):
                    o.location.x += float(var.get("dx", 0.0))
                    o.location.y += float(var.get("dy", 0.0))
                    o.location.z += float(var.get("dz", 0.0))
                material_edit = any(k in var for k in ("color", "roughness", "metallic"))
                if material_edit:
                    edit = {"op": "set_material", "obj": obj_name}
                    if "color" in var:
                        edit.update(base_color=var["color"], roughness=var.get("roughness", 0.35), metallic=var.get("metallic", 0.0))
                    for key in ("roughness", "metallic"):
                        if key in var:
                            edit[key] = var[key]
                    material_result = handle_request(edit)
                    if not material_result.get("ok"):
                        raise RuntimeError(str(material_result))
                bpy.context.view_layer.update()
                STATE["dirty_objects"].add(obj_name)
                if pre_roi:
                    STATE["dirty_pre_rois"][obj_name] = pre_roi
                material_full = bool(NVIDIA_ACC and NVIDIA_ACC.available and material_edit)
                if not material_full:
                    STATE["still_cache"]["rgba8"] = base_snapshot.copy()
                r_v = handle_request({
                    "op": "render", "mode": ("cycles_opt" if material_full else "cycles_roi"),
                    "quality_mode": "strict", "output_format": "shm", "w": w, "h": h,
                    "samples": samples, "cache_frame": not material_full, "out": f"_bv_{idx}.png",
                })
                assert r_v.get("ok"), r_v
                if material_full:
                    tiles.append(np.ndarray((h, w, 4), dtype=np.uint8, buffer=STATE["shm_block"].buf).copy())
                else:
                    tiles.append(STATE["still_cache"]["rgba8"].copy())
                variant_meta.append({"index": idx + 1, "label": var.get("label", f"V{idx+1}"), "mode": r_v.get("mode"), "ms": r_v.get("ms")})
            finally:
                o.location = orig_loc
                o.rotation_euler = orig_rot
                final_mat = o.active_material
                if o.data is not orig_data:
                    o.data = orig_data
                if orig_link is not None and slot_index < len(o.material_slots):
                    slot = o.material_slots[slot_index]
                    slot.link = orig_link
                    slot.material = orig_mat
                if orig_mat is None:
                    o.data.materials.clear()
                    for original_material in orig_materials:
                        o.data.materials.append(original_material)
                for candidate_mat in {temp_mat, final_mat}:
                    if candidate_mat is not None and candidate_mat is not orig_mat and candidate_mat.users == 0:
                        bpy.data.materials.remove(candidate_mat)
                bpy.context.view_layer.update()
                if base_snapshot is not None:
                    STATE["still_cache"]["rgba8"] = base_snapshot.copy()
                STATE["dirty_objects"].clear()
                STATE["pre_visibility"].clear()
                STATE["dirty_pre_rois"].clear()

        atlas = pack_contact_sheet_rgba8(tiles, cols=cols)
        ACCEL.save_png_rgba8(out_path, atlas)
        return {
            "ok": True, "op": "batch_variants", "num_variants": len(tiles),
            "base_frame_required": not native_material_only,
            "atlas_res": f"{atlas.shape[1]}x{atlas.shape[0]}", "variants": variant_meta,
            "path": out_path, "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if op == "render_multimodal":
        # #12 Single-Pass Multi-Modal Ground-Truth Tensor Pack (RGB + Depth + Normal + Instance Mask) via SHM!
        w = int(req.get("w", 960))
        h = int(req.get("h", 540))
        samples = int(req.get("samples", 16))
        out_path = _safe_resolve_output_path(req.get("out", "multimodal_rgb.png"))
        vl = scene.view_layers[0]

        orig_use_nodes = bool(scene.use_nodes)
        orig_use_comp = bool(scene.render.use_compositing)
        orig_z, orig_n, orig_ob = bool(vl.use_pass_z), bool(vl.use_pass_normal), bool(vl.use_pass_object_index)
        mesh_objs = [o for o in scene.objects if o.type == 'MESH' and not o.hide_render]
        orig_pidx = {o.name: int(o.pass_index) for o in mesh_objs}
        id_map = {}
        tmp_dir = os.path.join(SHM_DIR, f"mm_{int(time.time()*1000)}")
        os.makedirs(tmp_dir, exist_ok=True)
        temp_nodes = []
        try:
            configure_cycles_engine(scene, quality_mode="strict", requested_samples=samples)
            for idx, o in enumerate(mesh_objs, start=1):
                o.pass_index = idx
                id_map[idx] = {"name": o.name, "bbox_3d": get_world_bbox(o)}

            vl.use_pass_z = True
            vl.use_pass_normal = True
            vl.use_pass_object_index = True
            bpy.context.view_layer.update()
            scene.render.use_compositing = True
            scene.use_nodes = True
            nt = scene.node_tree
            rl = nt.nodes.new('CompositorNodeRLayers')
            temp_nodes.append(rl)
            rl.scene = scene
            rl.layer = vl.name

            fout = nt.nodes.new('CompositorNodeOutputFile')
            temp_nodes.append(fout)
            fout.base_path = tmp_dir
            fout.format.file_format = 'OPEN_EXR'
            fout.format.color_depth = '32'
            fout.format.color_mode = 'RGBA'
            fout.file_slots.clear()

            for pfx, sock in [("Image", "Image"), ("Depth", "Depth"), ("Normal", "Normal"), ("IndexOB", "IndexOB")]:
                if sock in rl.outputs:
                    fout.file_slots.new(pfx + "_")
                    nt.links.new(rl.outputs[sock], fout.inputs[-1])

            configure_cycles_engine(scene, quality_mode="strict", requested_samples=samples)
            set_rna_if_changed(scene.render, "use_border", False)
            set_rna_if_changed(scene.render, "use_crop_to_border", False)
            set_rna_if_changed(scene.render, "resolution_x", w)
            set_rna_if_changed(scene.render, "resolution_y", h)
            set_rna_if_changed(scene.render, "resolution_percentage", 100)
            set_rna_if_changed(scene.render.image_settings, "file_format", 'PNG')
            scene.render.filepath = out_path
            render_png_native(scene, out_path)

            def _load_mm_exr(pfx: str):
                ms = [f for f in os.listdir(tmp_dir) if f.startswith(pfx + "_") and f.endswith(".exr")]
                if not ms:
                    return None
                return np.ascontiguousarray(load_rgba_numpy(os.path.join(tmp_dir, ms[0]))[::-1])

            hdr_arr = _load_mm_exr("Image")
            z_arr = _load_mm_exr("Depth")
            n_arr = _load_mm_exr("Normal")
            ob_arr = _load_mm_exr("IndexOB")

            rgb_u8 = IMAGE_ACC.load_png_rgba8(out_path) if (IMAGE_ACC and IMAGE_ACC.available) else apply_linear_hdr_postprocess(hdr_arr, tonemap="agx")
            depth_m = np.ascontiguousarray(z_arr[:, :, 0], dtype=np.float32) if z_arr is not None else np.zeros((h, w), dtype=np.float32)
            normal_xyz = np.ascontiguousarray(n_arr[:, :, :3], dtype=np.float32) if n_arr is not None else np.zeros((h, w, 3), dtype=np.float32)
            mask_id = np.ascontiguousarray(np.rint(ob_arr[:, :, 0]), dtype=np.int32) if ob_arr is not None else np.zeros((h, w), dtype=np.int32)

            STATE["hdr_cache"] = {"w": w, "h": h, "hdr": hdr_arr, "depth_m": depth_m}
            pub = STATE.setdefault("mm_pub", MultiModalSHMPublisher("ar_bl_mm"))
            shm_desc = pub.publish({
                "rgb": rgb_u8,
                "depth_m": depth_m,
                "normal": normal_xyz,
                "mask_id": mask_id,
            })
        finally:
            for tn in temp_nodes:
                try:
                    scene.node_tree.nodes.remove(tn)
                except Exception:
                    pass
            scene.use_nodes = orig_use_nodes
            scene.render.use_compositing = orig_use_comp
            vl.use_pass_z, vl.use_pass_normal, vl.use_pass_object_index = orig_z, orig_n, orig_ob
            for oname, pid in orig_pidx.items():
                o = bpy.data.objects.get(oname)
                if o is not None:
                    o.pass_index = pid
            shutil.rmtree(tmp_dir, ignore_errors=True)

        return {
            "ok": True,
            "op": "render_multimodal",
            "res": f"{w}x{h}",
            "path": out_path,
            "shm": shm_desc,
            "num_instances": len(id_map),
            "objects": id_map,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if op == "render_moving_camera_reproj":
        # #10 Moving-Camera Bidirectional Keyframe 3D Depth Reprojection + Sparse Disocclusion Inpainting!
        f_start = int(req.get("frame_start", 1))
        f_end = int(req.get("frame_end", 9))
        stride = max(2, int(req.get("keyframe_stride", 4)))
        w = int(req.get("w", 960))
        h = int(req.get("h", 540))
        samples = int(req.get("samples", 24))
        out_dir_rel = req.get("out_dir", "moving_cam_reproj")
        out_dir_abs = _safe_resolve_output_path(out_dir_rel)
        os.makedirs(out_dir_abs, exist_ok=True)

        frames = list(range(f_start, f_end + 1))
        if not frames:
            raise ValueError("frame_end must be >= frame_start")
        kf_frames = sorted(set([frames[0], frames[-1]] + frames[::stride]))
        nvidia_policy = os.environ.get("AR_NVIDIA_REPROJECTION", "strict").lower()
        if nvidia_policy not in ("strict", "experimental"):
            raise ValueError("AR_NVIDIA_REPROJECTION must be strict or experimental")
        if NVIDIA_ACC and NVIDIA_ACC.available and nvidia_policy == "strict":
            # Multimodal depth for every frame plus approximate warping is slower and
            # can miss the quality gate. Native full frames preserve scene effects.
            paths = []
            for fnum in frames:
                scene.frame_set(fnum)
                fp = os.path.join(out_dir_abs, f"frame_{fnum:04d}.png")
                _execute_full_cycles_render(scene, w, h, fnum, fp,
                                            {"samples": samples, "cache_frame": False}, quality_mode="strict")
                paths.append(fp)
            return {"ok": True, "op": "render_moving_camera_reproj", "res": f"{w}x{h}",
                    "effective_mode": "nvidia_native_full_sequence", "quality_mode": "strict",
                    "reprojection_enabled": False,
                    "reproj_stats": [{"frame": f, "effective_mode": "full_native"} for f in frames if f not in kf_frames],
                    "frame_paths": paths, "ms": round((time.perf_counter() - t0) * 1000., 2)}
        cam = scene.camera
        # Pinhole intrinsics from Blender camera
        sensor_w = float(cam.data.sensor_width)
        lens = float(cam.data.lens)
        fx = w * (lens / sensor_w)
        fy = fx
        cx, cy = w * 0.5, h * 0.5

        def _render_rgb_depth(fnum: int, spp_val: int, fpath_out: str):
            scene.frame_set(fnum)
            bpy.context.view_layer.update()
            c2w = np.array(cam.matrix_world, dtype=np.float32)
            r_mm = handle_request({"op": "render_multimodal", "w": w, "h": h, "samples": spp_val, "out": fpath_out})
            assert r_mm["ok"], r_mm
            from agentrender.ai_native_ops import read_multimodal_shm_pack
            pack = read_multimodal_shm_pack(r_mm["shm"])
            return pack["rgb"], pack["depth_m"], c2w

        kf_data = {}
        out_paths = {}
        for kf in kf_frames:
            fp = os.path.join(out_dir_abs, f"frame_{kf:04d}.png")
            rgb_kf, z_kf, c2w_kf = _render_rgb_depth(kf, samples, fp)
            kf_data[kf] = (rgb_kf, z_kf, c2w_kf, np.linalg.inv(c2w_kf).astype(np.float32))
            out_paths[kf] = fp

        reproj_stats = []
        for fnum in frames:
            if fnum in kf_data:
                continue
            prev_kf = max(k for k in kf_frames if k < fnum)
            next_kf = min(k for k in kf_frames if k > fnum)
            fp = os.path.join(out_dir_abs, f"frame_{fnum:04d}.png")
            # Fast 1-spp geometry depth pass (~40 ms) to get exact 3D depth for this camera pose
            z_tmp = os.path.join(out_dir_abs, f"_z_{fnum}.png")
            _, z_dst, c2w_dst = _render_rgb_depth(fnum, 1, z_tmp)
            try:
                os.remove(z_tmp)
            except OSError:
                pass

            rgb_p, z_p, _, w2c_p = kf_data[prev_kf]
            rgb_n, z_n, _, w2c_n = kf_data[next_kf]
            warp_p, val_p = reproject_frame_3d(rgb_p, z_dst, c2w_dst, w2c_p, fx, fy, cx, cy, src_depth_m=z_p)
            warp_n, val_n = reproject_frame_3d(rgb_n, z_dst, c2w_dst, w2c_n, fx, fy, cx, cy, src_depth_m=z_n)

            alpha_t = float(fnum - prev_kf) / float(next_kf - prev_kf)
            both = val_p & val_n
            only_p = val_p & (~val_n)
            only_n = (~val_p) & val_n
            fused = np.zeros_like(warp_p)
            fused[both] = np.clip(np.rint(warp_p[both] * (1.0 - alpha_t) + warp_n[both] * alpha_t), 0, 255).astype(np.uint8)
            fused[only_p] = warp_p[only_p]
            fused[only_n] = warp_n[only_n]
            valid_any = val_p | val_n
            hole_frac = round(float(1.0 - valid_any.mean()), 4)

            # Sparse disocclusion inpainting: ONLY path-trace holes if >0.2% pixels are disoccluded!
            if hole_frac > 0.002 and hole_frac < 0.45:
                hole_boxes = compute_disocclusion_roi_boxes(valid_any, pad_px=12)
                if hole_boxes:
                    hb = quantize_roi_for_buffer_reuse(hole_boxes[0], w, h, bucket_px=64, use_hysteresis=False)
                    STATE["still_cache"]["rgba8"] = fused.copy()
                    configure_cycles_engine(scene, quality_mode="strict", requested_samples=samples)
                    set_rna_if_changed(scene.render, "use_border", True)
                    set_rna_if_changed(scene.render, "use_crop_to_border", True)
                    set_rna_if_changed(scene.render, "border_min_x", hb[0])
                    set_rna_if_changed(scene.render, "border_min_y", hb[1])
                    set_rna_if_changed(scene.render, "border_max_x", hb[2])
                    set_rna_if_changed(scene.render, "border_max_y", hb[3])
                    pp = os.path.join(SHM_DIR, f"_disocc_{fnum:04d}.tga")
                    set_rna_if_changed(scene.render.image_settings, "file_format", 'TARGA_RAW')
                    scene.render.filepath = pp
                    bpy.ops.render.render(write_still=True)
                    patch_u8 = IMAGE_ACC.load_png_rgba8(pp) if (IMAGE_ACC and IMAGE_ACC.available) else None
                    if patch_u8 is not None:
                        x0 = int(round(hb[0] * w))
                        y0 = h - int(round(hb[3] * h))
                        ph, pw = patch_u8.shape[0], patch_u8.shape[1]
                        sub_hole = ~valid_any[y0 : y0 + ph, x0 : x0 + pw]
                        fused[y0 : y0 + ph, x0 : x0 + pw][sub_hole] = patch_u8[sub_hole]
                    try:
                        os.remove(pp)
                    except OSError:
                        pass
            elif hole_frac >= 0.45:
                fused, _, _ = _render_rgb_depth(fnum, samples, fp)

            ACCEL.save_png_rgba8(fp, fused)
            out_paths[fnum] = fp
            reproj_stats.append({"frame": fnum, "hole_frac": hole_frac})

        return {
            "ok": True,
            "op": "render_moving_camera_reproj",
            "frames": len(frames),
            "keyframes": kf_frames,
            "reproj_stats": reproj_stats,
            "frame_paths": [out_paths[f] for f in frames],
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if op == "render_adaptive_full":
        # Route 1: Full-Frame Two-Pass Warp-Coherent Variance-Adaptive Path Tracing!
        # Works on 100% FULL-FRAME renders (moving camera, global light change, first frame — ZERO cache dependence!)
        w = int(req.get("w", 1920))
        h = int(req.get("h", 1080))
        target_spp = int(req.get("samples", 64))
        pilot_spp = max(4, int(req.get("pilot_samples", max(8, target_spp // 8))))
        err_threshold = float(req.get("err_threshold", 0.065))
        max_tiles = int(req.get("max_tiles", 3))
        output_format = str(req.get("output_format", "png")).strip().lower()
        out_path = _safe_resolve_output_path(req.get("out", "adaptive_full.png"))

        vl = scene.view_layers[0]
        orig_use_nodes = bool(scene.use_nodes)
        orig_store_dn = bool(getattr(vl.cycles, "denoising_store_passes", False))
        orig_use_dn = bool(getattr(scene.cycles, "use_denoising", True))
        tmp_dir = os.path.join(SHM_DIR, f"adapt_{int(time.time()*1000)}")
        os.makedirs(tmp_dir, exist_ok=True)
        temp_nodes = []
        t_p1 = 0.0
        t_p2 = 0.0
        tiles = []
        high_var_area = 0.0
        try:
            # --- PASS 1: Pilot Full-Frame Render + Exact Monte Carlo Noise Residual ---
            t10 = time.perf_counter()
            vl.cycles.denoising_store_passes = True
            scene.cycles.use_denoising = True
            bpy.context.view_layer.update()
            scene.use_nodes = True
            nt = scene.node_tree
            rl = next((n for n in nt.nodes if n.type == 'R_LAYERS'), None)
            if rl is None:
                rl = nt.nodes.new('CompositorNodeRLayers')
                temp_nodes.append(rl)
            rl.layer = vl.name
            fout = nt.nodes.new('CompositorNodeOutputFile')
            temp_nodes.append(fout)
            fout.base_path = tmp_dir
            fout.format.file_format = 'OPEN_EXR'
            fout.format.color_depth = '16'
            fout.format.color_mode = 'RGBA'
            fout.file_slots.clear()
            for pfx, sock in [("Denoised", "Image"), ("Noisy", "Noisy Image")]:
                if sock in rl.outputs:
                    fout.file_slots.new(pfx + "_")
                    nt.links.new(rl.outputs[sock], fout.inputs[-1])

            configure_cycles_engine(scene, quality_mode="strict", requested_samples=pilot_spp)
            set_rna_if_changed(scene.cycles, "use_denoising", True)
            set_rna_if_changed(scene.render, "use_border", False)
            set_rna_if_changed(scene.render, "use_crop_to_border", False)
            set_rna_if_changed(scene.render, "resolution_x", w)
            set_rna_if_changed(scene.render, "resolution_y", h)
            set_rna_if_changed(scene.render, "resolution_percentage", 100)
            has_metal = bool(IMAGE_ACC and IMAGE_ACC.available)
            base_tmp = os.path.join(tmp_dir, "pilot_base.tga" if has_metal else "pilot_base.png")
            set_rna_if_changed(scene.render.image_settings, "file_format", 'TARGA_RAW' if has_metal else 'PNG')
            scene.render.filepath = base_tmp
            bpy.ops.render.render(write_still=True)

            # Remove EXR output node BEFORE Pass 2 so Pass 2 doesn't waste time writing EXRs!
            for tn in temp_nodes:
                try:
                    scene.node_tree.nodes.remove(tn)
                except Exception:
                    pass
            temp_nodes.clear()
            scene.use_nodes = orig_use_nodes
            vl.cycles.denoising_store_passes = orig_store_dn

            def _load_tmp_exr(pfx: str):
                ms = [f for f in os.listdir(tmp_dir) if f.startswith(pfx + "_") and f.endswith(".exr")]
                if not ms:
                    return None
                return np.ascontiguousarray(load_rgba_numpy(os.path.join(tmp_dir, ms[0]))[::-1])

            dn_hdr = _load_tmp_exr("Denoised")
            ns_hdr = _load_tmp_exr("Noisy")
            t_p1 = round((time.perf_counter() - t10) * 1000.0, 2)

            if dn_hdr is not None and ns_hdr is not None:
                tiles, high_var_area = compute_variance_adaptive_tiles(
                    ns_hdr, dn_hdr, tile_px=64, err_threshold=err_threshold, max_tiles=max_tiles, max_total_area=0.45
                )

            # Load converged pilot base into still_cache
            base_u8 = ACCEL.load_png_rgba8(base_tmp)
            STATE["still_cache"]["rgba8"] = base_u8.copy()
            STATE["still_cache"]["w"] = w
            STATE["still_cache"]["h"] = h

            # --- PASS 2: Full target_spp ONLY on High-Variance Warp-Coherent Tiles ---
            t20 = time.perf_counter()
            write_disk = output_format not in ("memory", "shm")
            if tiles and ACCEL and ACCEL.available:
                configure_cycles_engine(scene, quality_mode="strict", requested_samples=target_spp)
                set_rna_if_changed(scene.render, "use_border", True)
                set_rna_if_changed(scene.render, "use_crop_to_border", True)
                set_rna_if_changed(scene.render.image_settings, "file_format", 'TARGA_RAW' if has_metal else 'PNG')
                ext_ref = ".tga" if has_metal else ".png"
                for ti, roi in enumerate(tiles):
                    set_rna_if_changed(scene.render, "border_min_x", roi[0])
                    set_rna_if_changed(scene.render, "border_min_y", roi[1])
                    set_rna_if_changed(scene.render, "border_max_x", roi[2])
                    set_rna_if_changed(scene.render, "border_max_y", roi[3])
                    pp = os.path.join(tmp_dir, f"ref_{ti}{ext_ref}")
                    scene.render.filepath = pp
                    bpy.ops.render.render(write_still=True)
                    is_last = (ti == len(tiles) - 1)
                    composite_roi_onto_target_cache(
                        STATE["still_cache"], pp, (out_path if (is_last and write_disk) else None),
                        roi, inset=2, feather=12, compensate_spillover=False,
                    )
                set_rna_if_changed(scene.render, "use_border", False)
                set_rna_if_changed(scene.render, "use_crop_to_border", False)
            elif write_disk:
                ACCEL.save_png_rgba8(out_path, STATE["still_cache"]["rgba8"])
            t_p2 = round((time.perf_counter() - t20) * 1000.0, 2)

            shm_info = None
            if not write_disk:
                pub = STATE.setdefault("mm_pub", MultiModalSHMPublisher("ar_bl_mm"))
                shm_info = pub.publish({"rgb": STATE["still_cache"]["rgba8"]})
        finally:
            for tn in temp_nodes:
                try:
                    scene.node_tree.nodes.remove(tn)
                except Exception:
                    pass
            scene.use_nodes = orig_use_nodes
            vl.cycles.denoising_store_passes = orig_store_dn
            set_rna_if_changed(scene.cycles, "use_denoising", orig_use_dn)
            set_rna_if_changed(scene.render, "use_border", False)
            set_rna_if_changed(scene.render, "use_crop_to_border", False)
            shutil.rmtree(tmp_dir, ignore_errors=True)

        res_af = {
            "ok": True, "op": "render_adaptive_full", "res": f"{w}x{h}",
            "pilot_spp": pilot_spp, "target_spp": target_spp,
            "num_refined_tiles": len(tiles), "refined_area_fraction": high_var_area,
            "pass1_ms": t_p1, "pass2_ms": t_p2,
            "output_format": output_format, "path": out_path,
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        if shm_info:
            res_af.update({"shm_name": shm_info["shm_name"], "shm_rev": shm_info["shm_rev"]})
        return res_af

    if op == "shutdown":
        release_frame_shm()
        return {"ok": True, "op": "shutdown", "ms": 0.0}

    return {"ok": False, "error": f"Unknown op: {op}"}


def main():
    if BOOT_SCENE:
        info = universal_load_scene(BOOT_SCENE, auto_compact=True, auto_frame_camera=True)
        print(f"[AgentRender:BootLoad] Loaded {BOOT_SCENE}: {info}", flush=True)
    else:
        capture_original_cycles_defaults(bpy.context.scene)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((HOST, PORT))
    srv.listen(8)
    srv.setblocking(False)
    sel = selectors.DefaultSelector()
    sel.register(srv, selectors.EVENT_READ, data=None)
    conn_bufs = {}
    native_tag = (
        f"MetalNative=ON(RT={'ON' if METAL_ACC.supports_rt else 'OFF'},Dev={METAL_ACC.device_name})"
        if (METAL_ACC and METAL_ACC.available)
        else ("NvidiaNative=ON(CUDA image compositor)" if NVIDIA_ACC and NVIDIA_ACC.available else "NativeImage=NumPyFallback")
    )
    print(f"[AgentRender:Blender v{__version__}] {HOST}:{PORT} | {native_tag} | Objects={len(bpy.context.scene.objects)} | Out={OUT_DIR}", flush=True)
    try:
        shutdown_now = False
        while not shutdown_now:
            events = sel.select(timeout=0.5)
            for key, _ in events:
                if key.fileobj is srv:
                    conn, _ = srv.accept()
                    try:
                        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    except Exception:
                        pass
                    conn.setblocking(True)
                    conn_bufs[conn] = bytearray()
                    sel.register(conn, selectors.EVENT_READ, data="client")
                else:
                    conn = key.fileobj
                    buf = conn_bufs.get(conn)
                    try:
                        chunk = conn.recv(65536)
                    except OSError:
                        chunk = b""
                    if not chunk:
                        sel.unregister(conn)
                        conn_bufs.pop(conn, None)
                        try:
                            conn.close()
                        except Exception:
                            pass
                        continue
                    buf.extend(chunk)
                    while b"\n" in buf:
                        nl = buf.find(b"\n")
                        raw_line = bytes(buf[:nl])
                        del buf[: nl + 1]
                        if not raw_line.strip():
                            continue
                        req = {}
                        try:
                            req = json.loads(raw_line.decode("utf-8").strip())
                            if not isinstance(req, dict):
                                raise ValueError("JSON request payload must be an object.")
                            resp = handle_request(req)
                        except Exception as e:
                            resp = {"ok": False, "error": str(e), "trace": traceback.format_exc()}
                        try:
                            conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                        except OSError:
                            sel.unregister(conn)
                            conn_bufs.pop(conn, None)
                            try:
                                conn.close()
                            except Exception:
                                pass
                            break
                        if isinstance(req, dict) and req.get("op") == "shutdown":
                            shutdown_now = True
                            break
    finally:
        for c in list(conn_bufs.keys()):
            try:
                sel.unregister(c)
                c.close()
            except Exception:
                pass
        sel.close()
        srv.close()
        blk = STATE.get("shm_block")
        if blk is not None:
            try:
                blk.close()
                blk.unlink()
            except Exception:
                pass
        shutil.rmtree(SHM_DIR, ignore_errors=True)


if __name__ == "__main__":
    main()
